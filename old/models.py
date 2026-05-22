import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GATConv,GlobalAttention,LayerNorm

from torch.utils.checkpoint import checkpoint
from torch.amp import autocast, GradScaler
from torch_geometric.nn import global_mean_pool, global_max_pool, global_add_pool

# -----------------------------
# Autoencoder Construction
# -----------------------------

class GraphAutoencoder(nn.Module):
    def __init__(self, in_dim, hidden_dim, num_layers=3, dropout=0.2):
        super().__init__()
        self.mask_token = nn.Parameter(torch.randn(in_dim))  # Learnable [in_dim] vector
        self.dropout = dropout

        self.gat_layers = nn.ModuleList()
        self.gat_layers.append(GATConv(in_dim, hidden_dim))
        for _ in range(num_layers - 1):
            self.gat_layers.append(GATConv(hidden_dim, hidden_dim))
        
        self.decoder_gat = GATConv(hidden_dim, hidden_dim)
        self.decoder_output = nn.Linear(hidden_dim, 1)

    def forward(self, x, edge_index, mask):
        x = x.clone()
        x[mask] = self.mask_token  

        for gat in self.gat_layers:
            x = F.elu(gat(x, edge_index))
            x = F.dropout(x, p=self.dropout, training=self.training)

        x = F.elu(self.decoder_gat(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        
        return self.decoder_output(x).squeeze(-1)



class UpgradedGraphAutoencoder(nn.Module):
    def __init__(self, in_dim, hidden_dim, num_layers=3, dropout=0.2, heads=4, log=False):
        super().__init__()
        # self.mask_token should still be in_dim (3) because the input projection expects it
        # even though we only use mask_token[0] for masking
        self.mask_token = nn.Parameter(torch.randn(in_dim)*0.1)  # Learnable mask token
        self.dropout_rate = dropout
        self.heads = heads
        self.num_layers = num_layers
        self.in_dim = in_dim
        self.log = log

        #an initial linear projection if input_dim is very different from hidden_dim * heads
        self.input_projection = nn.Linear(in_dim, hidden_dim * heads)
        # For input_projection:
        if self.log: print(f"DEBUG: input_projection will map to {hidden_dim * heads} features.")


        # GAT Encoder layers
        self.gat_layers = nn.ModuleList()
        self.norms = nn.ModuleList()

        # First GAT layer: input -> hidden (with heads)
        self.gat_layers.append(GATConv(hidden_dim * heads, hidden_dim, heads=heads, concat=True,dropout=dropout))
        if self.log: print(f"DEBUG: GATConv_0 input: {hidden_dim * heads}, hidden_dim: {hidden_dim}, heads: {heads}, concat: {True}. Expected output dim: {hidden_dim * heads}")
        self.norms.append(LayerNorm(hidden_dim * heads))
        

        # Hidden GAT layers
        for _ in range(num_layers - 1):
            self.gat_layers.append(GATConv(hidden_dim * heads, hidden_dim, heads=heads, concat=True,dropout=dropout))
            self.norms.append(LayerNorm(hidden_dim * heads))

        # Final GAT layer before decoding (hidden_dim * heads -> hidden_dim)
        self.final_gat = GATConv(hidden_dim * heads, hidden_dim, heads=1, concat=True, dropout=dropout)
        if self.log: print(f"DEBUG: Final GATConv input: {hidden_dim * heads}, hidden_dim: {hidden_dim}, heads: {1}, concat: {True}. Expected output dim: {hidden_dim}") # Note: if heads=1 and concat=True, output is just hidden_dim
        self.final_norm = LayerNorm(hidden_dim)

        # Decoder (MLP after final GAT)
        # Input to decoder is `hidden_dim` (from final_gat)
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LeakyReLU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(hidden_dim//2, 1) # output dimension is 1 (scalar)
        )

    def forward(self, x, edge_index, mask, mask_orog=None):
        if self.log:
            print(f"Input x: {x.shape}, Memory: {x.element_size() * x.numel() / (1024**2):.2f} MB")
            print(f"Input edge_index: {edge_index.shape}, Memory: {edge_index.element_size() * edge_index.numel() / (1024**2):.2f} MB")
    
        # create the input tensor by cloning it
        x_masked = x.clone()

        # Apply mask token only to the 'value' feature (index 0)
        if mask_orog is not None:
            # If mask_orog is provided, combine it with the main mask
            combined_mask = mask | ~mask_orog
        else:
            combined_mask = mask       
        x_masked[combined_mask, 0] = self.mask_token[0] # Masking the entire feature vector for masked nodes

        # Apply initial projection
        x_encoded = self.input_projection(x_masked)
        if self.log: print(f"After input_projection: {x_encoded.shape}, Memory: {x_encoded.element_size() * x_encoded.numel() / (1024**2):.2f} MB")
        
        for i, (gat, norm) in enumerate(zip(self.gat_layers, self.norms)):
            def create_layer_forward(gat_layer, norm_layer):
                def layer_forward(x_in):
                    x_out = gat_layer(x_in, edge_index)
                    x_out = norm_layer(x_out)
                    return F.leaky_relu(x_out)
                return layer_forward
            
            layer_fn = create_layer_forward(gat, norm)
            x_encoded = checkpoint(layer_fn, x_encoded, use_reentrant=False)
        
            if self.log: print(f"After GAT layer: {x_encoded.shape}, Memory: {x_encoded.element_size() * x_encoded.numel() / (1024**2):.2f} MB")
            
        # Final GAT + normalization
        def final_forward(x_in):
            x_out = self.final_gat(x_in, edge_index)
            x_out = self.final_norm(x_out)
            return F.leaky_relu(x_out)
        
        x_encoded = checkpoint(final_forward, x_encoded, use_reentrant=False)
        
        if self.log: print(f"After final GAT layer: {x_encoded.shape}, Memory: {x_encoded.element_size() * x_encoded.numel() / (1024**2):.2f} MB")

        # Decode to reconstruct the single 'value' feature
        reconstructed_value = self.decoder(x_encoded).squeeze(-1) # Squeeze(-1) is correct here as output is 1

        # The loss calculation will be on `reconstructed_value` vs `x_original_value`
        # and only for the `mask` (or relevant subset of nodes).
        return reconstructed_value
    
class UpgradedGraphAutoencoderDebug(nn.Module):
    def __init__(self, in_dim, hidden_dim, num_layers=3, dropout=0.2, heads=4, log=False):
        super().__init__()
        self.mask_token = nn.Parameter(torch.randn(in_dim)*0.1)
        self.dropout_rate = dropout
        self.heads = heads
        self.num_layers = num_layers
        self.in_dim = in_dim
        self.log = log

        self.input_projection = nn.Linear(in_dim, hidden_dim * heads)
        
        # GAT Encoder layers
        self.gat_layers = nn.ModuleList()
        self.norms = nn.ModuleList()

        self.gat_layers.append(GATConv(hidden_dim * heads, hidden_dim, heads=heads, concat=True,dropout=dropout))
        self.norms.append(LayerNorm(hidden_dim * heads))

        for _ in range(num_layers - 1):
            self.gat_layers.append(GATConv(hidden_dim * heads, hidden_dim, heads=heads, concat=True,dropout=dropout))
            self.norms.append(LayerNorm(hidden_dim * heads))

        self.final_gat = GATConv(hidden_dim * heads, hidden_dim, heads=1, concat=True, dropout=dropout)
        self.final_norm = LayerNorm(hidden_dim)

        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LeakyReLU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(hidden_dim//2, 1)
        )

    def forward(self, x, edge_index, mask, mask_orog):
        print("="*50)
        print("DEBUGGING VALUES AND MASKING")
        print("="*50)
        
        # Check input statistics
        print(f"Original input x shape: {x.shape}")
        print(f"Original x - min: {x.min():.4f}, max: {x.max():.4f}, mean: {x.mean():.4f}, std: {x.std():.4f}")
        print(f"Original x feature 0 - min: {x[:, 0].min():.4f}, max: {x[:, 0].max():.4f}")
        if x.shape[1] > 1:
            print(f"Original x feature 1 - min: {x[:, 1].min():.4f}, max: {x[:, 1].max():.4f}")
        
        # Check mask statistics
        print(f"\nMask statistics:")
        print(f"mask shape: {mask.shape}, mask_orog shape: {mask_orog.shape}")
        print(f"mask sum: {mask.sum()}, mask_orog sum: {mask_orog.sum()}")
        print(f"Combined mask (mask | mask_orog) sum: {(mask | mask_orog).sum()}")

        # Check mask token
        print(f"\nMask token values: {self.mask_token}")
        print(f"Mask token[0] (used for masking): {self.mask_token[0]:.4f}")
        

        # Create masked input
        x_masked = x.clone()
        print("Max before masking: ",x_masked.max())
        print("Mean before masking: ",x_masked.mean())
        
        combined_mask = mask | ~mask_orog
        print("mask", mask.sum())
        # Show some examples of what gets masked
        if combined_mask.sum() > 0:
            print(f"\nMasking statistics: ", combined_mask.sum(), "nodes will be masked out.")
            print(f"\nBefore masking - sample values that will be masked:")
            masked_indices = torch.where(combined_mask)[0][:5]  # Show first 5 masked nodes
            for idx in masked_indices:
                print(f"  Node {idx}: original value[0] = {x[idx, 0]:.4f}")
        
        # Apply masking
        x_masked[combined_mask, 0] = self.mask_token[0]
        print("Max after masking: ",x_masked.max())
        print("Mean after masking: ",x_masked.mean())
        
        # Verify masking worked
        if combined_mask.sum() > 0:
            print(f"\nAfter masking - verification:")
            for idx in masked_indices:
                print(f"  Node {idx}: masked value[0] = {x_masked[idx, 0]:.4f} (should be {self.mask_token[0]:.4f})")
        
        print(f"\nMasked input statistics:")
        print(f"x_masked - min: {x_masked.min():.4f}, max: {x_masked.max():.4f}, mean: {x_masked.mean():.4f}")
        
        # Apply initial projection
        x_encoded = self.input_projection(x_masked)
        print(f"\nAfter input_projection:")
        print(f"Shape: {x_encoded.shape}")
        print(f"Min: {x_encoded.min():.4f}, Max: {x_encoded.max():.4f}, Mean: {x_encoded.mean():.4f}")
        
        # Check for NaN or Inf values
        if torch.isnan(x_encoded).any():
            print(f"WARNING: NaN values detected after input projection!")
        if torch.isinf(x_encoded).any():
            print(f"WARNING: Inf values detected after input projection!")
        
        # Track values through GAT layers
        for i, (gat, norm) in enumerate(zip(self.gat_layers, self.norms)):
            def create_layer_forward(gat_layer, norm_layer, layer_idx):
                def layer_forward(x_in):
                    print(f"\n--- GAT Layer {layer_idx} ---")
                    print(f"Input - Min: {x_in.min():.4f}, Max: {x_in.max():.4f}, Mean: {x_in.mean():.4f}")
                    
                    x_out = gat_layer(x_in, edge_index)
                    print(f"After GAT - Min: {x_out.min():.4f}, Max: {x_out.max():.4f}, Mean: {x_out.mean():.4f}")
                    
                    x_out = norm_layer(x_out)
                    print(f"After Norm - Min: {x_out.min():.4f}, Max: {x_out.max():.4f}, Mean: {x_out.mean():.4f}")
                    
                    x_out = F.leaky_relu(x_out)
                    print(f"After LeakyReLU - Min: {x_out.min():.4f}, Max: {x_out.max():.4f}, Mean: {x_out.mean():.4f}")
                    
                    # Check for problematic values
                    if torch.isnan(x_out).any():
                        print(f"WARNING: NaN values detected in layer {layer_idx}!")
                    if torch.isinf(x_out).any():
                        print(f"WARNING: Inf values detected in layer {layer_idx}!")
                    if x_out.max() > 1000:
                        print(f"WARNING: Very large values detected in layer {layer_idx}!")
                    
                    return x_out
                return layer_forward
            
            layer_fn = create_layer_forward(gat, norm, i)
            x_encoded = checkpoint(layer_fn, x_encoded, use_reentrant=False)
        
        # Final GAT layer
        def final_forward(x_in):
            print(f"\n--- Final GAT Layer ---")
            print(f"Input - Min: {x_in.min():.4f}, Max: {x_in.max():.4f}, Mean: {x_in.mean():.4f}")
            
            x_out = self.final_gat(x_in, edge_index)
            print(f"After Final GAT - Min: {x_out.min():.4f}, Max: {x_out.max():.4f}, Mean: {x_out.mean():.4f}")
            
            x_out = self.final_norm(x_out)
            print(f"After Final Norm - Min: {x_out.min():.4f}, Max: {x_out.max():.4f}, Mean: {x_out.mean():.4f}")
            
            x_out = F.leaky_relu(x_out)
            print(f"After Final LeakyReLU - Min: {x_out.min():.4f}, Max: {x_out.max():.4f}, Mean: {x_out.mean():.4f}")
            
            return x_out
        
        x_encoded = checkpoint(final_forward, x_encoded, use_reentrant=False)
        
        # Decode
        print(f"\n--- Decoder ---")
        print(f"Decoder input - Min: {x_encoded.min():.4f}, Max: {x_encoded.max():.4f}, Mean: {x_encoded.mean():.4f}")
        
        reconstructed_value = self.decoder(x_encoded).squeeze(-1)
        
        print(f"Final output - Min: {reconstructed_value.min():.4f}, Max: {reconstructed_value.max():.4f}, Mean: {reconstructed_value.mean():.4f}")
        
        # Check reconstruction quality for masked vs unmasked nodes
        if combined_mask.sum() > 0:
            print(f"\n--- Reconstruction Analysis ---")
            masked_reconstructed = reconstructed_value[combined_mask]
            unmasked_reconstructed = reconstructed_value[~combined_mask]
            
            print(f"Masked nodes reconstruction - Min: {masked_reconstructed.min():.4f}, Max: {masked_reconstructed.max():.4f}")
            print(f"Unmasked nodes reconstruction - Min: {unmasked_reconstructed.min():.4f}, Max: {unmasked_reconstructed.max():.4f}")
            
            # Compare with original values
            original_masked_values = x[combined_mask, 0]
            print(f"Original masked values - Min: {original_masked_values.min():.4f}, Max: {original_masked_values.max():.4f}")
        
        print("="*50)
        
        return reconstructed_value
    


class DecoderGAT(nn.Module):
    """
    Decoder module for the Graph Autoencoder.
    It takes a latent representation and reconstructs the original node features
    using Graph Attention Network (GAT) layers.
    """
    def __init__(self, latent_dim: int, hidden_dim: int, out_dim: int = 1, num_layers: int = 3):
        """
        Initializes the Decoder.

        Args:
            latent_dim (int): Dimension of the input latent space.
            hidden_dim (int): Dimension of hidden layers in GAT.
            out_dim (int): Dimension of the reconstructed output features.
                           Typically 1 for scalar reconstruction (e.g., a single feature).
            num_layers (int): Number of GAT layers in the decoder.
        """
        super().__init__()
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        self.num_layers = num_layers

        # Linear layer to transform the latent space back to a higher-dimensional feature space
        #self.from_latent = nn.Linear(latent_dim, hidden_dim)

        # Graph Attention Network (GAT) layers for decoding
        self.gat_layers = nn.ModuleList()
        # First GAT layer takes latent_dim and outputs hidden_dim
        self.gat_layers.append(GATConv(latent_dim, hidden_dim))
        # Subsequent GAT layers take hidden_dim and output hidden_dim
        for _ in range(num_layers - 1):
            self.gat_layers.append(GATConv(hidden_dim, hidden_dim))

        # Linear layer to reconstruct the final output features from the last GAT output
        self.to_output = nn.Linear(hidden_dim, out_dim)

    def forward(self, latent: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for the Decoder.

        Args:
            latent (torch.Tensor): The latent representation from the encoder
                                   (shape: [num_nodes, latent_dim]).
            edge_index (torch.Tensor): Graph connectivity in COO format (shape: [2, num_edges]).

        Returns:
            torch.Tensor: The reconstructed node features (shape: [num_nodes, out_dim]).
        """
        x_decoded = latent#F.elu(self.from_latent(latent))
        # Pass through each GAT layer with ELU activation
        for gat in self.gat_layers:
            x_decoded = F.elu(gat(x_decoded, edge_index))

        # Project the decoded features to the final output dimension
        reconstructed = self.to_output(x_decoded)
        return reconstructed


class GraphAutoencoder_v3_Refactored(nn.Module):
    """Refactored Graph Autoencoder combining separate Encoder and Decoder modules."""
    def __init__(self, in_dim: int, hidden_dim: int, latent_dim: int = 3, num_layers: int = 3, out_dim: int = 1):
        """Initializes the refactored Graph Autoencoder."""
        super().__init__()
        self.latent_dim = latent_dim
        self.in_dim = in_dim
        self.out_dim = out_dim

        # Instantiate the Encoder module
        self.encoder = Encoder(in_dim, hidden_dim, latent_dim, num_layers)

        # Instantiate the Decoder module
        self.decoder = DecoderGAT(latent_dim, hidden_dim, out_dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, return_latent: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass for the Graph Autoencoder."""
        # Store original values for loss calculation (assuming first feature is the target)
        x_original = x[:, 0].clone()

        # Encode the input features to latent space
        latent = self.encoder(x, edge_index)

        # Decode the latent representation to reconstruct features
        reconstructed = self.decoder(latent, edge_index).squeeze(-1)  # Squeeze to [num_nodes] if out_dim is 1

        if return_latent:
            return reconstructed, latent
        return reconstructed
    


class UpgradedGraphAutoencoder_symmetric(nn.Module):
    def __init__(self, in_dim, hidden_dim, num_layers=3, dropout=0.2, heads=4, log=False):
        super().__init__()
        # self.mask_token should still be in_dim (3) because the input projection expects it
        # even though we only use mask_token[0] for masking
        self.mask_token = nn.Parameter(torch.randn(in_dim)*0.1)  # Learnable mask token
        self.dropout_rate = dropout
        self.heads = heads
        self.num_layers = num_layers
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.log = log

        # ENCODER: Input projection
        self.input_projection = nn.Linear(in_dim, hidden_dim * heads)
        if self.log: print(f"DEBUG: input_projection will map to {hidden_dim * heads} features.")

        # ENCODER: GAT layers
        self.encoder_gat_layers = nn.ModuleList()
        self.encoder_norms = nn.ModuleList()

        # First GAT layer: input -> hidden (with heads)
        self.encoder_gat_layers.append(GATConv(hidden_dim * heads, hidden_dim, heads=heads, concat=True, dropout=dropout))
        if self.log: print(f"DEBUG: Encoder GATConv_0 input: {hidden_dim * heads}, hidden_dim: {hidden_dim}, heads: {heads}, concat: {True}. Expected output dim: {hidden_dim * heads}")
        self.encoder_norms.append(LayerNorm(hidden_dim * heads))

        # Hidden GAT layers (encoder)
        for i in range(num_layers - 1):
            self.encoder_gat_layers.append(GATConv(hidden_dim * heads, hidden_dim, heads=heads, concat=True, dropout=dropout))
            self.encoder_norms.append(LayerNorm(hidden_dim * heads))

        # Final encoder layer: compress to bottleneck
        self.encoder_final_gat = GATConv(hidden_dim * heads, hidden_dim, heads=1, concat=True, dropout=dropout)
        if self.log: print(f"DEBUG: Encoder Final GATConv input: {hidden_dim * heads}, hidden_dim: {hidden_dim}, heads: {1}, concat: {True}. Expected output dim: {hidden_dim}")
        self.encoder_final_norm = LayerNorm(hidden_dim)

        # DECODER: Mirror the encoder structure
        # First decoder layer: expand from bottleneck
        self.decoder_initial_gat = GATConv(hidden_dim, hidden_dim, heads=heads, concat=True, dropout=dropout)
        if self.log: print(f"DEBUG: Decoder Initial GATConv input: {hidden_dim}, hidden_dim: {hidden_dim}, heads: {heads}, concat: {True}. Expected output dim: {hidden_dim * heads}")
        self.decoder_initial_norm = LayerNorm(hidden_dim * heads)

        # Hidden GAT layers (decoder) - mirror of encoder
        self.decoder_gat_layers = nn.ModuleList()
        self.decoder_norms = nn.ModuleList()
        
        for i in range(num_layers - 1):
            self.decoder_gat_layers.append(GATConv(hidden_dim * heads, hidden_dim, heads=heads, concat=True, dropout=dropout))
            self.decoder_norms.append(LayerNorm(hidden_dim * heads))

        # Final decoder layer: output projection (symmetric to input projection)
        self.decoder_final_gat = GATConv(hidden_dim * heads, hidden_dim, heads=heads, concat=True, dropout=dropout)
        self.decoder_final_norm = LayerNorm(hidden_dim * heads)
        
        # Output projection: mirror of input projection
        self.output_projection = nn.Linear(hidden_dim * heads, 1)  # Project to single value output
        if self.log: print(f"DEBUG: output_projection will map from {hidden_dim * heads} to 1 feature.")

    def forward(self, x, edge_index, mask, mask_orog=None):
        if self.log:
            print(f"Input x: {x.shape}, Memory: {x.element_size() * x.numel() / (1024**2):.2f} MB")
            print(f"Input edge_index: {edge_index.shape}, Memory: {edge_index.element_size() * edge_index.numel() / (1024**2):.2f} MB")
    
        # Create the input tensor by cloning it
        x_masked = x.clone()

        # Apply mask token only to the 'value' feature (index 0)
        if mask_orog is not None:
            # If mask_orog is provided, combine it with the main mask
            combined_mask = mask | ~mask_orog
        else:
            combined_mask = mask       
        x_masked[combined_mask, 0] = self.mask_token[0]

        # ENCODER FORWARD PASS
        # Apply initial projection
        x_encoded = self.input_projection(x_masked)
        if self.log: print(f"After input_projection: {x_encoded.shape}, Memory: {x_encoded.element_size() * x_encoded.numel() / (1024**2):.2f} MB")
        
        # Encoder GAT layers
        for i, (gat, norm) in enumerate(zip(self.encoder_gat_layers, self.encoder_norms)):
            def create_encoder_layer_forward(gat_layer, norm_layer):
                def layer_forward(x_in):
                    x_out = gat_layer(x_in, edge_index)
                    x_out = norm_layer(x_out)
                    return F.leaky_relu(x_out)
                return layer_forward
            
            layer_fn = create_encoder_layer_forward(gat, norm)
            x_encoded = checkpoint(layer_fn, x_encoded, use_reentrant=False)
        
            if self.log: print(f"After Encoder GAT layer {i}: {x_encoded.shape}, Memory: {x_encoded.element_size() * x_encoded.numel() / (1024**2):.2f} MB")
            
        # Final encoder GAT + normalization (bottleneck)
        def encoder_final_forward(x_in):
            x_out = self.encoder_final_gat(x_in, edge_index)
            x_out = self.encoder_final_norm(x_out)
            return F.leaky_relu(x_out)
        
        x_bottleneck = checkpoint(encoder_final_forward, x_encoded, use_reentrant=False)
        
        if self.log: print(f"After encoder final GAT layer (bottleneck): {x_bottleneck.shape}, Memory: {x_bottleneck.element_size() * x_bottleneck.numel() / (1024**2):.2f} MB")

        # DECODER FORWARD PASS
        # Initial decoder GAT (expand from bottleneck)
        def decoder_initial_forward(x_in):
            x_out = self.decoder_initial_gat(x_in, edge_index)
            x_out = self.decoder_initial_norm(x_out)
            return F.leaky_relu(x_out)
        
        x_decoded = checkpoint(decoder_initial_forward, x_bottleneck, use_reentrant=False)
        
        if self.log: print(f"After decoder initial GAT layer: {x_decoded.shape}, Memory: {x_decoded.element_size() * x_decoded.numel() / (1024**2):.2f} MB")

        # Decoder GAT layers (mirror of encoder layers in reverse)
        for i, (gat, norm) in enumerate(zip(self.decoder_gat_layers, self.decoder_norms)):
            def create_decoder_layer_forward(gat_layer, norm_layer):
                def layer_forward(x_in):
                    x_out = gat_layer(x_in, edge_index)
                    x_out = norm_layer(x_out)
                    return F.leaky_relu(x_out)
                return layer_forward
            
            layer_fn = create_decoder_layer_forward(gat, norm)
            x_decoded = checkpoint(layer_fn, x_decoded, use_reentrant=False)
        
            if self.log: print(f"After Decoder GAT layer {i}: {x_decoded.shape}, Memory: {x_decoded.element_size() * x_decoded.numel() / (1024**2):.2f} MB")

        # Final decoder GAT layer
        def decoder_final_forward(x_in):
            x_out = self.decoder_final_gat(x_in, edge_index)
            x_out = self.decoder_final_norm(x_out)
            return F.leaky_relu(x_out)
        
        x_decoded = checkpoint(decoder_final_forward, x_decoded, use_reentrant=False)
        
        if self.log: print(f"After decoder final GAT layer: {x_decoded.shape}, Memory: {x_decoded.element_size() * x_decoded.numel() / (1024**2):.2f} MB")

        # Output projection (mirror of input projection)
        reconstructed_value = self.output_projection(x_decoded).squeeze(-1)
        
        if self.log: print(f"After output_projection: {reconstructed_value.shape}")

        return reconstructed_value
    
class UpgradedGraphAutoencoder_symmetric_context(nn.Module):
    def __init__(self, in_dim, hidden_dim, num_layers=3, dropout=0.2, heads=4, global_dim=1, log=False):
        super().__init__()
        # self.mask_token should still be in_dim (3) because the input projection expects it
        # even though we only use mask_token[0] for masking
        self.mask_token = nn.Parameter(torch.randn(in_dim)*0.1)  # Learnable mask token
        self.dropout_rate = dropout
        self.heads = heads
        self.num_layers = num_layers
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.global_dim = global_dim  # Dimension of global features (pressure level)
        self.log = log

        # Global feature processing
        self.global_projection = nn.Sequential(
            nn.Linear(global_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        if self.log: print(f"DEBUG: global_projection will map from {global_dim} to {hidden_dim} features.")

        # ENCODER: Input projection
        self.input_projection = nn.Linear(in_dim, hidden_dim * heads)
        if self.log: print(f"DEBUG: input_projection will map to {hidden_dim * heads} features.")

        # ENCODER: GAT layers
        self.encoder_gat_layers = nn.ModuleList()
        self.encoder_norms = nn.ModuleList()
        self.encoder_global_fusion = nn.ModuleList()  # For fusing global context at each layer

        # First GAT layer: input -> hidden (with heads)
        self.encoder_gat_layers.append(GATConv(hidden_dim * heads, hidden_dim, heads=heads, concat=True, dropout=dropout))
        if self.log: print(f"DEBUG: Encoder GATConv_0 input: {hidden_dim * heads}, hidden_dim: {hidden_dim}, heads: {heads}, concat: {True}. Expected output dim: {hidden_dim * heads}")
        self.encoder_norms.append(LayerNorm(hidden_dim * heads))
        
        # Global fusion layer for each encoder layer
        self.encoder_global_fusion.append(nn.Linear(hidden_dim * heads + hidden_dim, hidden_dim * heads))

        # Hidden GAT layers (encoder)
        for i in range(num_layers - 1):
            self.encoder_gat_layers.append(GATConv(hidden_dim * heads, hidden_dim, heads=heads, concat=True, dropout=dropout))
            self.encoder_norms.append(LayerNorm(hidden_dim * heads))
            self.encoder_global_fusion.append(nn.Linear(hidden_dim * heads + hidden_dim, hidden_dim * heads))

        # Final encoder layer: compress to bottleneck
        self.encoder_final_gat = GATConv(hidden_dim * heads, hidden_dim, heads=1, concat=True, dropout=dropout)
        if self.log: print(f"DEBUG: Encoder Final GATConv input: {hidden_dim * heads}, hidden_dim: {hidden_dim}, heads: {1}, concat: {True}. Expected output dim: {hidden_dim}")
        self.encoder_final_norm = LayerNorm(hidden_dim)
        self.encoder_final_global_fusion = nn.Linear(hidden_dim + hidden_dim, hidden_dim)

        # DECODER: Mirror the encoder structure
        self.decoder_global_fusion = nn.ModuleList()  # For fusing global context at each decoder layer
        
        # First decoder layer: expand from bottleneck
        self.decoder_initial_gat = GATConv(hidden_dim, hidden_dim, heads=heads, concat=True, dropout=dropout)
        if self.log: print(f"DEBUG: Decoder Initial GATConv input: {hidden_dim}, hidden_dim: {hidden_dim}, heads: {heads}, concat: {True}. Expected output dim: {hidden_dim * heads}")
        self.decoder_initial_norm = LayerNorm(hidden_dim * heads)
        self.decoder_initial_global_fusion = nn.Linear(hidden_dim * heads + hidden_dim, hidden_dim * heads)

        # Hidden GAT layers (decoder) - mirror of encoder
        self.decoder_gat_layers = nn.ModuleList()
        self.decoder_norms = nn.ModuleList()
        
        for i in range(num_layers - 1):
            self.decoder_gat_layers.append(GATConv(hidden_dim * heads, hidden_dim, heads=heads, concat=True, dropout=dropout))
            self.decoder_norms.append(LayerNorm(hidden_dim * heads))
            self.decoder_global_fusion.append(nn.Linear(hidden_dim * heads + hidden_dim, hidden_dim * heads))

        # Final decoder layer: output projection (symmetric to input projection)
        self.decoder_final_gat = GATConv(hidden_dim * heads, hidden_dim, heads=heads, concat=True, dropout=dropout)
        self.decoder_final_norm = LayerNorm(hidden_dim * heads)
        self.decoder_final_global_fusion = nn.Linear(hidden_dim * heads + hidden_dim, hidden_dim * heads)
        
        # Output projection: mirror of input projection
        self.output_projection = nn.Linear(hidden_dim * heads, 1)  # Project to single value output
        if self.log: print(f"DEBUG: output_projection will map from {hidden_dim * heads} to 1 feature.")

    def forward(self, x, edge_index, global_features, mask, mask_orog=None):
        """
        Args:
            x: Node features [num_nodes, in_dim]
            edge_index: Graph edges [2, num_edges]
            mask: Boolean mask for nodes to reconstruct [num_nodes]
            global_features: Global context features [global_dim] (e.g., pressure level)
            mask_orog: Optional orography mask [num_nodes]
        """
        if self.log:
            print(f"Input x: {x.shape}, Memory: {x.element_size() * x.numel() / (1024**2):.2f} MB")
            print(f"Input edge_index: {edge_index.shape}, Memory: {edge_index.element_size() * edge_index.numel() / (1024**2):.2f} MB")
            print(f"Global features: {global_features.shape}")
    
        # Process global features
        global_context = self.global_projection(global_features)  # [hidden_dim]
        if self.log: print(f"Global context: {global_context.shape}")
        
        # Expand global context to match batch size (number of nodes)
        num_nodes = x.size(0)
        global_context_expanded = global_context.unsqueeze(0).expand(num_nodes, -1)  # [num_nodes, hidden_dim]
        
        # Create the input tensor by cloning it
        x_masked = x.clone()

        # Apply mask token only to the 'value' feature (index 0)
        if mask_orog is not None:
            # If mask_orog is provided, combine it with the main mask
            combined_mask = mask | ~mask_orog
        else:
            combined_mask = mask       
        x_masked[combined_mask, 0] = self.mask_token[0]

        # ENCODER FORWARD PASS
        # Apply initial projection
        x_encoded = self.input_projection(x_masked)
        if self.log: print(f"After input_projection: {x_encoded.shape}, Memory: {x_encoded.element_size() * x_encoded.numel() / (1024**2):.2f} MB")
        
        # Encoder GAT layers with global context fusion
        for i, (gat, norm, global_fusion) in enumerate(zip(self.encoder_gat_layers, self.encoder_norms, self.encoder_global_fusion)):
            def create_encoder_layer_forward(gat_layer, norm_layer, fusion_layer, global_ctx):
                def layer_forward(x_in):
                    # GAT forward
                    x_out = gat_layer(x_in, edge_index)
                    x_out = norm_layer(x_out)
                    x_out = F.leaky_relu(x_out)
                    
                    # Fuse with global context
                    x_fused = torch.cat([x_out, global_ctx], dim=-1)  # [num_nodes, hidden_dim*heads + hidden_dim]
                    x_out = fusion_layer(x_fused)  # [num_nodes, hidden_dim*heads]
                    return x_out
                return layer_forward
            
            layer_fn = create_encoder_layer_forward(gat, norm, global_fusion, global_context_expanded)
            x_encoded = checkpoint(layer_fn, x_encoded, use_reentrant=False)
        
            if self.log: print(f"After Encoder GAT layer {i} (with global fusion): {x_encoded.shape}, Memory: {x_encoded.element_size() * x_encoded.numel() / (1024**2):.2f} MB")
            
        # Final encoder GAT + normalization (bottleneck) with global context
        def encoder_final_forward(x_in):
            x_out = self.encoder_final_gat(x_in, edge_index)
            x_out = self.encoder_final_norm(x_out)
            x_out = F.leaky_relu(x_out)
            
            # Fuse with global context
            x_fused = torch.cat([x_out, global_context_expanded], dim=-1)
            x_out = self.encoder_final_global_fusion(x_fused)
            return x_out
        
        x_bottleneck = checkpoint(encoder_final_forward, x_encoded, use_reentrant=False)
        
        if self.log: print(f"After encoder final GAT layer (bottleneck with global): {x_bottleneck.shape}, Memory: {x_bottleneck.element_size() * x_bottleneck.numel() / (1024**2):.2f} MB")

        # DECODER FORWARD PASS
        # Initial decoder GAT (expand from bottleneck) with global context
        def decoder_initial_forward(x_in):
            x_out = self.decoder_initial_gat(x_in, edge_index)
            x_out = self.decoder_initial_norm(x_out)
            x_out = F.leaky_relu(x_out)
            
            # Fuse with global context
            x_fused = torch.cat([x_out, global_context_expanded], dim=-1)
            x_out = self.decoder_initial_global_fusion(x_fused)
            return x_out
        
        x_decoded = checkpoint(decoder_initial_forward, x_bottleneck, use_reentrant=False)
        
        if self.log: print(f"After decoder initial GAT layer (with global): {x_decoded.shape}, Memory: {x_decoded.element_size() * x_decoded.numel() / (1024**2):.2f} MB")

        # Decoder GAT layers (mirror of encoder layers in reverse) with global context
        for i, (gat, norm, global_fusion) in enumerate(zip(self.decoder_gat_layers, self.decoder_norms, self.decoder_global_fusion)):
            def create_decoder_layer_forward(gat_layer, norm_layer, fusion_layer, global_ctx):
                def layer_forward(x_in):
                    # GAT forward
                    x_out = gat_layer(x_in, edge_index)
                    x_out = norm_layer(x_out)
                    x_out = F.leaky_relu(x_out)
                    
                    # Fuse with global context
                    x_fused = torch.cat([x_out, global_ctx], dim=-1)
                    x_out = fusion_layer(x_fused)
                    return x_out
                return layer_forward
            
            layer_fn = create_decoder_layer_forward(gat, norm, global_fusion, global_context_expanded)
            x_decoded = checkpoint(layer_fn, x_decoded, use_reentrant=False)
        
            if self.log: print(f"After Decoder GAT layer {i} (with global fusion): {x_decoded.shape}, Memory: {x_decoded.element_size() * x_decoded.numel() / (1024**2):.2f} MB")

        # Final decoder GAT layer with global context
        def decoder_final_forward(x_in):
            x_out = self.decoder_final_gat(x_in, edge_index)
            x_out = self.decoder_final_norm(x_out)
            x_out = F.leaky_relu(x_out)
            
            # Fuse with global context
            x_fused = torch.cat([x_out, global_context_expanded], dim=-1)
            x_out = self.decoder_final_global_fusion(x_fused)
            return x_out
        
        x_decoded = checkpoint(decoder_final_forward, x_decoded, use_reentrant=False)
        
        if self.log: print(f"After decoder final GAT layer (with global): {x_decoded.shape}, Memory: {x_decoded.element_size() * x_decoded.numel() / (1024**2):.2f} MB")

        # Output projection (mirror of input projection)
        reconstructed_value = self.output_projection(x_decoded).squeeze(-1)
        
        if self.log: print(f"After output_projection: {reconstructed_value.shape}")

        return reconstructed_value

class UpgradedGraphAutoencoder_symmetric_improved(nn.Module):
    def __init__(self, in_dim, hidden_dim, num_layers=3, dropout=0.2, heads=4, 
                bottleneck_factor=0.5, use_skip_connections=True, 
                attention_dropout=0.1, log=False):
        super().__init__()
        # Enhanced hyperparameters
        self.mask_token = nn.Parameter(torch.randn(in_dim) * 0.1)
        self.dropout_rate = dropout
        self.attention_dropout = attention_dropout
        self.heads = heads
        self.num_layers = num_layers
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.bottleneck_dim = max(1, int(hidden_dim * bottleneck_factor))
        self.use_skip_connections = use_skip_connections
        self.log = log

        # Input projection with batch normalization
        self.input_projection = nn.Sequential(
            nn.Linear(in_dim, hidden_dim * heads),
            nn.BatchNorm1d(hidden_dim * heads),
            nn.LeakyReLU(0.2)
        )
        if self.log: print(f"DEBUG: input_projection will map to {hidden_dim * heads} features.")

        # ENCODER: Progressive dimension reduction
        self.encoder_gat_layers = nn.ModuleList()
        self.encoder_norms = nn.ModuleList()
        self.encoder_dropouts = nn.ModuleList()

        # Calculate progressive dimensions for better bottleneck compression
        encoder_dims = self._calculate_progressive_dims(hidden_dim * heads, self.bottleneck_dim, num_layers + 1)
        
        for i in range(num_layers):
            in_dim_layer = encoder_dims[i]
            out_dim_layer = encoder_dims[i + 1] // heads if i < num_layers - 1 else self.bottleneck_dim // heads
            
            self.encoder_gat_layers.append(
                GATConv(in_dim_layer, out_dim_layer, heads=heads if i < num_layers - 1 else 1, 
                    concat=True, dropout=attention_dropout, add_self_loops=True)
            )
            out_features = out_dim_layer * heads if i < num_layers - 1 else self.bottleneck_dim
            self.encoder_norms.append(LayerNorm(out_features))
            self.encoder_dropouts.append(nn.Dropout(dropout))
            
            if self.log: 
                print(f"DEBUG: Encoder layer {i}: {in_dim_layer} -> {out_features}")

        # DECODER: Progressive dimension expansion (symmetric to encoder)
        self.decoder_gat_layers = nn.ModuleList()
        self.decoder_norms = nn.ModuleList()
        self.decoder_dropouts = nn.ModuleList()
        
        # Reverse the encoder dimensions for symmetric decoder
        decoder_dims = list(reversed(encoder_dims))
        
        for i in range(num_layers):
            in_dim_layer = decoder_dims[i] if i == 0 else decoder_dims[i]
            out_dim_layer = decoder_dims[i + 1] // heads
            
            self.decoder_gat_layers.append(
                GATConv(in_dim_layer, out_dim_layer, heads=heads, 
                    concat=True, dropout=attention_dropout, add_self_loops=True)
            )
            self.decoder_norms.append(LayerNorm(decoder_dims[i + 1]))
            self.decoder_dropouts.append(nn.Dropout(dropout))
            
            if self.log: 
                print(f"DEBUG: Decoder layer {i}: {in_dim_layer} -> {decoder_dims[i + 1]}")

        # Skip connection projection layers (if dimensions don't match)
        if self.use_skip_connections:
            self.skip_projections = nn.ModuleList()
            for i in range(num_layers):
                encoder_out_dim = encoder_dims[i + 1] if i < num_layers - 1 else self.bottleneck_dim
                decoder_out_dim = decoder_dims[num_layers - i]
                
                if encoder_out_dim != decoder_out_dim:
                    self.skip_projections.append(nn.Linear(encoder_out_dim, decoder_out_dim))
                else:
                    self.skip_projections.append(nn.Identity())

        # Enhanced output projection with residual connection
        self.output_projection = nn.Sequential(
            nn.Linear(hidden_dim * heads, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout * 0.5),  # Reduced dropout for final layer
            nn.Linear(hidden_dim, 1)
        )
        
        # Learnable reconstruction loss weighting
        self.reconstruction_weight = nn.Parameter(torch.ones(1))
        
        # Initialize weights
        self._initialize_weights()

    def _calculate_progressive_dims(self, start_dim, end_dim, num_steps):
        """Calculate progressive dimension reduction/expansion"""
        if num_steps <= 1:
            return [start_dim, end_dim]
        
        ratio = (end_dim / start_dim) ** (1.0 / (num_steps - 1))
        dims = [start_dim]
        
        for i in range(1, num_steps):
            next_dim = max(end_dim, int(dims[-1] * ratio))
            dims.append(next_dim)
        
        dims[-1] = end_dim  # Ensure exact end dimension
        return dims

    def _initialize_weights(self):
        """Initialize weights using Xavier/He initialization"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                if hasattr(module, 'weight') and module.weight is not None:
                    nn.init.xavier_uniform_(module.weight)
                if hasattr(module, 'bias') and module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x, edge_index, mask, mask_orog=None):
        if self.log:
            print(f"Input x: {x.shape}, Memory: {x.element_size() * x.numel() / (1024**2):.2f} MB")
            print(f"Input edge_index: {edge_index.shape}")
    
        # Create masked input
        x_masked = x.clone()
        if mask_orog is not None:
            combined_mask = mask | ~mask_orog
        else:
            combined_mask = mask       
        x_masked[combined_mask, 0] = self.mask_token[0]

        # Input projection
        x_encoded = self.input_projection(x_masked)
        if self.log: print(f"After input_projection: {x_encoded.shape}")
        
        # Store encoder outputs for skip connections
        encoder_outputs = []
        
        # ENCODER FORWARD PASS
        for i, (gat, norm, dropout) in enumerate(zip(self.encoder_gat_layers, 
                                                self.encoder_norms, 
                                                self.encoder_dropouts)):
            def create_encoder_layer(gat_layer, norm_layer, dropout_layer):
                def layer_forward(x_in):
                    # GAT with residual connection (if dimensions match)
                    x_out = gat_layer(x_in, edge_index)
                    x_out = norm_layer(x_out)
                    x_out = F.leaky_relu(x_out, 0.2)
                    x_out = dropout_layer(x_out)
                    
                    # Residual connection if dimensions match
                    if x_in.shape[-1] == x_out.shape[-1]:
                        x_out = x_out + x_in
                    
                    return x_out
                return layer_forward
            
            layer_fn = create_encoder_layer(gat, norm, dropout)
            x_encoded = checkpoint(layer_fn, x_encoded, use_reentrant=False)
            encoder_outputs.append(x_encoded)
            
            if self.log: print(f"After Encoder layer {i}: {x_encoded.shape}")

        # DECODER FORWARD PASS with skip connections
        x_decoded = x_encoded  # Start from bottleneck
        
        for i, (gat, norm, dropout) in enumerate(zip(self.decoder_gat_layers, 
                                                self.decoder_norms, 
                                                self.decoder_dropouts)):
            def create_decoder_layer(gat_layer, norm_layer, dropout_layer, skip_idx):
                def layer_forward(x_in):
                    x_out = gat_layer(x_in, edge_index)
                    x_out = norm_layer(x_out)
                    x_out = F.leaky_relu(x_out, 0.2)
                    x_out = dropout_layer(x_out)
                    
                    # Add skip connection from corresponding encoder layer
                    if self.use_skip_connections and skip_idx >= 0:
                        skip_connection = encoder_outputs[skip_idx]
                        skip_connection = self.skip_projections[i](skip_connection)
                        x_out = x_out + skip_connection
                    
                    return x_out
                return layer_forward
            
            # Skip connection from corresponding encoder layer (in reverse order)
            skip_idx = self.num_layers - 2 - i if i < self.num_layers - 1 else -1
            layer_fn = create_decoder_layer(gat, norm, dropout, skip_idx)
            x_decoded = checkpoint(layer_fn, x_decoded, use_reentrant=False)
            
            if self.log: print(f"After Decoder layer {i}: {x_decoded.shape}")

        # Output projection with learnable weighting
        reconstructed_value = self.output_projection(x_decoded).squeeze(-1)
        reconstructed_value = reconstructed_value * self.reconstruction_weight
        
        if self.log: print(f"Final output: {reconstructed_value.shape}")

        return reconstructed_value

    def get_embeddings(self, x, edge_index):
        """Extract embeddings from the bottleneck layer"""
        with torch.no_grad():
            x_encoded = self.input_projection(x)
            
            for gat, norm, dropout in zip(self.encoder_gat_layers, 
                                        self.encoder_norms, 
                                        self.encoder_dropouts):
                x_encoded = gat(x_encoded, edge_index)
                x_encoded = norm(x_encoded)
                x_encoded = F.leaky_relu(x_encoded, 0.2)
                # Skip dropout during inference
                
            return x_encoded

    def compute_reconstruction_loss(self, reconstructed, target, mask, loss_type='mse'):
        """Compute reconstruction loss with multiple options"""
        if loss_type == 'mse':
            loss = F.mse_loss(reconstructed[mask], target[mask])
        elif loss_type == 'mae':
            loss = F.l1_loss(reconstructed[mask], target[mask])
        elif loss_type == 'huber':
            loss = F.huber_loss(reconstructed[mask], target[mask])
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")
        
        return loss