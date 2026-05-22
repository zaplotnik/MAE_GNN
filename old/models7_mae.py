import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GATConv, LayerNorm, DiffGroupNorm
from torch.utils.checkpoint import checkpoint

class ResidualBlock(nn.Module):
    """Residual block with dimension matching for progressive architectures."""
    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.1):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        
        # Projection layer for dimension mismatch
        if in_dim != out_dim:
            self.projection = nn.Linear(in_dim, out_dim)
        else:
            self.projection = nn.Identity()
            
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x_in: torch.Tensor, x_out: torch.Tensor) -> torch.Tensor:
        """Apply residual connection with optional projection."""
        residual = self.projection(x_in)
        residual = self.dropout(residual)
        return x_out + residual

class ProgressiveEncoder(nn.Module):
    """
    Progressive Encoder that gradually compresses information through decreasing hidden dimensions.
    Enhanced to preserve fine details and reduce smoothing.
    """
    def __init__(self, in_dim: int, hidden_dims: list[int], latent_dim: int,
                 graph: torch.Tensor, heads: int = 4, gat_dropout: float = 0.2, 
                 feature_dropout: float = 0.3, latent_dropout: float = 0.1, 
                 latent_noise_std: float = 0.05, preserve_details: bool = True, 
                 use_residuals: bool = True, log: bool = False):
        """
        Args:
            in_dim (int): Input feature dimension
            hidden_dims (list[int]): List of hidden dimensions in decreasing order
                                   e.g., [512, 256, 128, 64] for progressive compression
            latent_dim (int): Final latent dimension
            graph (torch.Tensor): Graph edge indices for GAT layers
            heads (int): Number of attention heads for GAT layers
            gat_dropout (float): Dropout rate for GAT layers
            feature_dropout (float): Dropout rate for feature layers
            latent_dropout (float): Dropout rate for latent layer
            latent_noise_std (float): Standard deviation for latent noise
            preserve_details (bool): Use enhanced techniques to preserve fine-grained details
                                   - Uses DiffGroupNorm instead of LayerNorm
                                   - Adds intermediate layers for gradual compression
            use_residuals (bool): Enable residual connections where appropriate
            log (bool): Debug logging flag
        """
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dims = hidden_dims
        self.latent_dim = latent_dim
        self.graph = graph
        self.heads = heads
        self.gat_dropout = gat_dropout
        self.feature_dropout = feature_dropout
        self.latent_dropout = latent_dropout
        self.latent_noise_std = latent_noise_std
        self.log = log
        self.preserve_details = preserve_details
        self.use_residuals = use_residuals

        # Build the progressive architecture
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.residuals = nn.ModuleList()  # Residual connections
        
        # Create dimensions list: [in_dim] + hidden_dims + [latent_dim]
        all_dims = [in_dim] + hidden_dims + [latent_dim]
        
        for i in range(len(all_dims) - 1):
            in_features = all_dims[i]
            out_features = all_dims[i + 1]
            
            if i == 0:
                # First layer: direct projection with optional residual path
                self.layers.append(nn.Linear(in_features, out_features))
                # Residual connection for first layer (helps with gradient flow)
                if use_residuals:
                    self.residuals.append(ResidualBlock(in_features, out_features, feature_dropout * 0.5))
                else:
                    self.residuals.append(None)
                    
            elif i == len(all_dims) - 2:
                # Last layer: project to latent (no GAT)
                # Use larger latent bottleneck for better detail preservation
                if preserve_details:
                    # Add an intermediate layer to better preserve information flow
                    intermediate_dim = max(latent_dim * 2, out_features)
                    self.layers.append(nn.Sequential(
                        nn.Linear(in_features, intermediate_dim),
                        nn.GELU(approximate='tanh'),
                        nn.Dropout(feature_dropout),
                        nn.Linear(intermediate_dim, out_features)
                    ))
                else:
                    self.layers.append(nn.Linear(in_features, out_features))
                # No residual for bottleneck layer - we want clean compression
                self.residuals.append(None)
                
            else:
                # Middle layers: GAT with enhanced attention
                gat_out_per_head = out_features // heads
                if preserve_details:
                    # Use edge attention and add self-loops for better local detail preservation
                    self.layers.append(GATConv(in_features, gat_out_per_head, 
                                             heads=heads, concat=True, dropout=gat_dropout,
                                             add_self_loops=True, bias=True, residual=use_residuals))
                else:
                    self.layers.append(GATConv(in_features, gat_out_per_head, 
                                             heads=heads, concat=True, dropout=gat_dropout))
                
                # Residual connections for GAT layers (in addition to GAT's internal residual)
                if use_residuals:
                    self.residuals.append(ResidualBlock(in_features, out_features, gat_dropout))
                else:
                    self.residuals.append(None)
            
            # Add normalization for all but the last layer
            if i < len(all_dims) - 2:
                if preserve_details:
                    # Use DiffGroupNorm from PyG for better graph-aware normalization
                    num_groups = min(8, out_features // 4)  # Adaptive group size
                    if num_groups > 0 and out_features % num_groups == 0:
                        self.norms.append(DiffGroupNorm(out_features, num_groups))
                    else:
                        self.norms.append(LayerNorm(out_features))
                else:
                    self.norms.append(LayerNorm(out_features))
            
            if self.log:
                layer_type = "Linear" if (i == 0 or i == len(all_dims) - 2) else "GAT"
                residual_info = "with residual" if self.residuals[i] is not None else "no residual"
                print(f"Encoder Layer {i}: {layer_type} {in_features} -> {out_features} ({residual_info})")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.log: print(f"Encoder input: {x.shape}")
        
        for i, layer in enumerate(self.layers):
            x_input = x  # Store input for potential residual connection
            
            if i == 0:
                # First layer: (non)linear projection
                x = layer(x)
                x = self.norms[i](x)
                x = F.dropout(x, p=self.feature_dropout, training=self.training)
                x = F.gelu(x, approximate='tanh')
                
                # Apply residual connection if enabled
                if self.residuals[i] is not None:
                    x = self.residuals[i](x_input, x)
                    
            elif i == len(self.layers) - 1:
                # Last layer: to latent space (no residual for clean bottleneck)
                x = layer(x)
                if self.training:
                    x = F.dropout(x, p=self.latent_dropout)
                    if self.latent_noise_std > 0:
                        x = x + torch.randn_like(x) * self.latent_noise_std

            else:
                # Middle GAT layers with checkpointing and residuals
                def create_layer_forward(gat_layer, norm_layer, residual_layer, edge_idx, feature_dropout):
                    def layer_forward(x_in):
                        x_input_inner = x_in
                        x_out = gat_layer(x_in, edge_idx)
                        x_out = norm_layer(x_out)
                        x_out = F.dropout(x_out, p=feature_dropout, training=self.training)
                        # Use different activation for better detail preservation
                        x_out = F.gelu(x_out, approximate='tanh')
                        
                        # Apply residual connection if available
                        if residual_layer is not None:
                            x_out = residual_layer(x_input_inner, x_out)
                            
                        return x_out
                    return layer_forward
                
                layer_fn = create_layer_forward(layer, self.norms[i], self.residuals[i], 
                                               self.graph, self.feature_dropout)
                x = checkpoint(layer_fn, x, use_reentrant=False)
            
            if self.log: print(f"After layer {i}: {x.shape}")
        
        return x


class ProgressiveDecoder(nn.Module):
    """
    Progressive Decoder that gradually expands from latent space through increasing hidden dimensions.
    Enhanced to reconstruct fine details with minimal smoothing.
    """
    def __init__(self, latent_dim: int, hidden_dims: list[int], out_dim: int,
                 graph: torch.Tensor, heads: int = 4, gat_dropout: float = 0.2, 
                 feature_dropout: float = 0.3, preserve_details: bool = True, 
                 use_residuals: bool = True, log: bool = False):
        """
        Args:
            latent_dim (int): Input latent dimension
            hidden_dims (list[int]): List of hidden dimensions in increasing order
                                   e.g., [64, 128, 256, 512] for progressive expansion
            out_dim (int): Final output dimension
            graph (torch.Tensor): Graph edge indices for GAT layers
            heads (int): Number of attention heads for GAT layers
            gat_dropout (float): Dropout rate for GAT layers
            feature_dropout (float): Dropout rate for feature layers
            preserve_details (bool): Use enhanced techniques to preserve fine-grained details
                                   - Uses DiffGroupNorm instead of LayerNorm
                                   - Adds intermediate layers for gradual expansion
                                   - Two-stage reconstruction for detail recovery
            use_residuals (bool): Enable residual connections where appropriate
            log (bool): Debug logging flag
        """
        super().__init__()
        self.latent_dim = latent_dim
        self.hidden_dims = hidden_dims
        self.out_dim = out_dim
        self.graph = graph
        self.heads = heads
        self.gat_dropout = gat_dropout
        self.feature_dropout = feature_dropout
        self.log = log
        self.preserve_details = preserve_details
        self.use_residuals = use_residuals

        # Build the progressive architecture
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.residuals = nn.ModuleList()  # Residual connections
        
        # Create dimensions list: [latent_dim] + hidden_dims + [out_dim]
        all_dims = [latent_dim] + hidden_dims + [out_dim]
        
        for i in range(len(all_dims) - 1):
            in_features = all_dims[i]
            out_features = all_dims[i + 1]
            
            if i == 0:
                # First layer: from latent space with enhanced expansion
                if preserve_details:
                    # Add intermediate expansion to better utilize latent information
                    intermediate_dim = max(latent_dim * 2, out_features)
                    self.layers.append(nn.Sequential(
                        nn.Linear(in_features, intermediate_dim),
                        nn.GELU(approximate='tanh'),
                        nn.Dropout(feature_dropout),
                        nn.Linear(intermediate_dim, out_features)
                    ))
                else:
                    self.layers.append(nn.Linear(in_features, out_features))
                # No residual for first decoder layer - clean expansion from latent
                self.residuals.append(None)
                
            elif i == len(all_dims) - 2:
                # Last layer: to output with detail preservation
                if preserve_details:
                    # Use two-stage output layer for finer reconstruction
                    self.layers.append(nn.Sequential(
                        nn.Linear(in_features, in_features),  # Same dimension bottleneck
                        nn.GELU(approximate='tanh'),
                        nn.Linear(in_features, out_features)
                    ))
                else:
                    self.layers.append(nn.Linear(in_features, out_features))
                
                # Residual connection for final reconstruction layer
                if use_residuals and preserve_details:
                    self.residuals.append(ResidualBlock(in_features, out_features, feature_dropout * 0.5))
                else:
                    self.residuals.append(None)
                    
            else:
                # Middle layers: GAT with enhanced reconstruction
                gat_out_per_head = out_features // heads
                if preserve_details:
                    # Enhanced GAT for reconstruction
                    self.layers.append(GATConv(in_features, gat_out_per_head,
                                             heads=heads, concat=True, dropout=gat_dropout,
                                             add_self_loops=True, bias=True, residual=use_residuals))
                else:
                    self.layers.append(GATConv(in_features, gat_out_per_head,
                                             heads=heads, concat=True, dropout=gat_dropout))
                
                # Residual connections for GAT layers
                if use_residuals:
                    self.residuals.append(ResidualBlock(in_features, out_features, gat_dropout))
                else:
                    self.residuals.append(None)
            
            # Add normalization for all but the last layer
            if i < len(all_dims) - 2:
                if preserve_details:
                    # Use DiffGroupNorm from PyG for better graph-aware reconstruction
                    num_groups = min(8, out_features // 4)
                    if num_groups > 0 and out_features % num_groups == 0:
                        self.norms.append(DiffGroupNorm(out_features, num_groups))
                    else:
                        self.norms.append(LayerNorm(out_features))
                else:
                    self.norms.append(LayerNorm(out_features))
            
            if self.log:
                layer_type = "Linear" if (i == 0 or i == len(all_dims) - 2) else "GAT"
                residual_info = "with residual" if self.residuals[i] is not None else "no residual"
                print(f"Decoder Layer {i}: {layer_type} {in_features} -> {out_features} ({residual_info})")

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        if self.log: print(f"Decoder input: {latent.shape}")
        
        x = latent
        for i, layer in enumerate(self.layers):
            x_input = x  # Store input for potential residual connection
            
            if i == 0:
                # First layer: from latent (no residual - clean expansion)
                x = layer(x)
                x = self.norms[i](x)
                x = F.dropout(x, p=self.feature_dropout, training=self.training)
                x = F.gelu(x, approximate='tanh')
                
            elif i == len(self.layers) - 1:
                # Last layer: to output (no activation for final reconstruction)
                x = layer(x)
                # Apply residual connection if enabled for final layer
                if self.residuals[i] is not None:
                    x = self.residuals[i](x_input, x)
                    
            else:
                # Middle GAT layers with checkpointing and residuals
                def create_layer_forward(gat_layer, norm_layer, residual_layer, edge_idx, feature_dropout):
                    def layer_forward(x_in):
                        x_input_inner = x_in
                        x_out = gat_layer(x_in, edge_idx)
                        x_out = norm_layer(x_out)
                        x_out = F.dropout(x_out, p=feature_dropout, training=self.training)
                        x_out = F.gelu(x_out, approximate='tanh')
                        
                        # Apply residual connection if available
                        if residual_layer is not None:
                            x_out = residual_layer(x_input_inner, x_out)
                            
                        return x_out
                    return layer_forward
                
                layer_fn = create_layer_forward(layer, self.norms[i], self.residuals[i], 
                                               self.graph, self.feature_dropout)
                x = checkpoint(layer_fn, x, use_reentrant=False)
            
            if self.log: print(f"After layer {i}: {x.shape}")
        
        return x


class ProgressiveMaskedGraphAutoencoder(nn.Module):
    """
    Progressive Graph Masked Autoencoder with masking functionality.
    Enhanced for minimal smoothing and detail preservation.
    """
    def __init__(self, in_dim: int, latent_dim: int = 2, out_dim: int = 3,
                 encoder_hidden_dims: list[int] = None, 
                 decoder_hidden_dims: list[int] = None,
                 graph: torch.Tensor = None,
                 heads: int = 4, gat_dropout: float = 0.2, feature_dropout: float = 0.3, 
                 latent_dropout: float = 0.1, latent_noise_std: float = 0.05,
                 preserve_details: bool = True, use_residuals: bool = True, 
                 dropout: float = 0.2, log: bool = False):
        """
        Args:
            in_dim (int): Input dimension
            latent_dim (int): Latent space dimension
            out_dim (int): Output dimension (should be 1 for masked reconstruction)
            encoder_hidden_dims (list[int]): Hidden dimensions for encoder
            decoder_hidden_dims (list[int]): Hidden dimensions for decoder
            graph (torch.Tensor): Graph edge indices
            heads (int): Number of attention heads
            gat_dropout (float): GAT dropout rate
            feature_dropout (float): Feature dropout rate
            latent_dropout (float): Latent dropout rate
            latent_noise_std (float): Latent noise standard deviation
            preserve_details (bool): Enable detail preservation techniques
            use_residuals (bool): Enable strategic residual connections
            dropout (float): General dropout rate (for compatibility)
            log (bool): Enable debug logging
        """

        super().__init__()
        
        # Set default progressive dimensions if not provided
        if encoder_hidden_dims is None:
            encoder_hidden_dims = [min(512, in_dim * 2), 256, 128, 64]
        if decoder_hidden_dims is None:
            decoder_hidden_dims = [64, 128, 256, min(512, out_dim * 8)]  # Scale up for single output
        
        self.in_dim = in_dim
        self.latent_dim = latent_dim
        self.out_dim = out_dim
        self.graph = graph
        self.dropout_rate = dropout
        self.heads = heads
        self.latent_dropout = latent_dropout
        self.latent_noise_std = latent_noise_std
        self.log = log
        self.preserve_details = preserve_details
        self.use_residuals = use_residuals

        # Masking functionality - learnable mask token
        # The mask token should match in_dim even though we only use mask_token[0] for masking
        self.mask_token = nn.Parameter(torch.randn(in_dim) * 0.1)

        # Ensure dimensions are compatible with heads
        encoder_hidden_dims = [max(d, heads) for d in encoder_hidden_dims]
        decoder_hidden_dims = [max(d, heads) for d in decoder_hidden_dims]
        
        self.encoder = ProgressiveEncoder(
            in_dim, encoder_hidden_dims, latent_dim, graph, heads, gat_dropout, 
            feature_dropout, latent_dropout, latent_noise_std, preserve_details, 
            use_residuals, log
        )
        self.decoder = ProgressiveDecoder(
            latent_dim, decoder_hidden_dims, out_dim, graph, heads, gat_dropout, 
            feature_dropout, preserve_details, use_residuals, log
        )
        
        if log:
            print(f"Progressive Masked GAE initialized:")
            print(f"  Input: {in_dim} -> Encoder: {encoder_hidden_dims} -> Latent: {latent_dim}")
            print(f"  Latent: {latent_dim} -> Decoder: {decoder_hidden_dims} -> Output: {out_dim}")
            print(f"  Mask token shape: {self.mask_token.shape}")
            print(f"  GAT dropout rate: {gat_dropout}")
            print(f"  Feature dropout rate: {feature_dropout}")
            print(f"  Latent dropout rate: {latent_dropout}")
            print(f"  Latent noise std: {latent_noise_std}")
            print(f"  Detail preservation: {preserve_details}")
            print(f"  Residual connections: {use_residuals}")

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, mask: torch.Tensor, 
                mask_orog: torch.Tensor = None, return_latent: bool = False):
        """
        Forward pass through the progressive masked autoencoder.
        
        Args:
            x (torch.Tensor): Input features [num_nodes, in_dim]
            edge_index (torch.Tensor): Graph edge indices [2, num_edges]
            mask (torch.Tensor): Boolean mask indicating which nodes to mask [num_nodes]
            mask_orog (torch.Tensor): Optional additional mask for orography [num_nodes]
            return_latent (bool): Whether to return latent representation
            
        Returns:
            torch.Tensor: Reconstructed values [num_nodes] (if out_dim=1)
            tuple: (reconstructed, latent) if return_latent=True
        """
        if self.log:
            print(f"Input x: {x.shape}, Memory: {x.element_size() * x.numel() / (1024**2):.2f} MB")
            print(f"Input edge_index: {edge_index.shape}, Memory: {edge_index.element_size() * edge_index.numel() / (1024**2):.2f} MB")
            print(f"Mask: {mask.shape}, sum: {mask.sum()}")
            if mask_orog is not None:
                print(f"Mask_orog: {mask_orog.shape}, sum: {mask_orog.sum()}")

        # Update the graph edge indices in encoder and decoder
        self.encoder.graph = edge_index
        self.decoder.graph = edge_index

        # Create the input tensor by cloning it
        x_masked = x.clone()

        # Apply mask token only to the 'value' feature (index 0)
        if mask_orog is not None:
            # If mask_orog is provided, combine it with the main mask
            combined_mask = mask | ~mask_orog
        else:
            combined_mask = mask
        
        x_masked[combined_mask, 0] = self.mask_token[0]

        if self.log:
            print(f"Combined mask sum: {combined_mask.sum()}")
            print(f"Mask token value: {self.mask_token[0].item():.6f}")

        # Encode to latent space
        latent = self.encoder(x_masked)
        
        if self.log: 
            print(f"Encoded latent: {latent.shape}, Memory: {latent.element_size() * latent.numel() / (1024**2):.2f} MB")

        # Decode from latent space
        reconstructed = self.decoder(latent)
        
        # If output dimension is 1, squeeze the last dimension
        if self.out_dim == 1:
            reconstructed = reconstructed.squeeze(-1)
        
        if self.log: 
            print(f"Reconstructed output: {reconstructed.shape}")

        if return_latent:
            return reconstructed, latent
        return reconstructed

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor, mask: torch.Tensor, 
               mask_orog: torch.Tensor = None) -> torch.Tensor:
        """
        Encode input to latent space with masking.
        
        Args:
            x (torch.Tensor): Input features [num_nodes, in_dim]
            edge_index (torch.Tensor): Graph edge indices [2, num_edges]
            mask (torch.Tensor): Boolean mask indicating which nodes to mask [num_nodes]
            mask_orog (torch.Tensor): Optional additional mask for orography [num_nodes]
            
        Returns:
            torch.Tensor: Latent representation [num_nodes, latent_dim]
        """
        # Update the graph edge indices
        self.encoder.graph = edge_index
        
        # Create the input tensor by cloning it
        x_masked = x.clone()

        # Apply mask token only to the 'value' feature (index 0)
        if mask_orog is not None:
            combined_mask = mask | ~mask_orog
        else:
            combined_mask = mask
        
        x_masked[combined_mask, 0] = self.mask_token[0]
        
        return self.encoder(x_masked)

    def decode(self, latent: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        Decode from latent space to output.
        
        Args:
            latent (torch.Tensor): Latent representation [num_nodes, latent_dim]
            edge_index (torch.Tensor): Graph edge indices [2, num_edges]
            
        Returns:
            torch.Tensor: Decoded output [num_nodes, out_dim] or [num_nodes] if out_dim=1
        """
        # Update the graph edge indices
        self.decoder.graph = edge_index
        
        reconstructed = self.decoder(latent)
        
        # If output dimension is 1, squeeze the last dimension
        if self.out_dim == 1:
            reconstructed = reconstructed.squeeze(-1)
            
        return reconstructed