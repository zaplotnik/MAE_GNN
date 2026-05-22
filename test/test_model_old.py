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