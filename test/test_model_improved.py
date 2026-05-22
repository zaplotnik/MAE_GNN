class UpgradedGraphAutoencoder_symmetric(nn.Module):
    def __init__(self, in_dim, hidden_dim, num_layers=3, dropout=0.2, heads=4, log=False):
        super().__init__()
        self.mask_token = nn.Parameter(torch.randn(in_dim)*0.1)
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

        # First GAT layer
        self.encoder_gat_layers.append(GATConv(hidden_dim * heads, hidden_dim, heads=heads, concat=True, dropout=dropout))
        if self.log: print(f"DEBUG: Encoder GATConv_0 input: {hidden_dim * heads}, output: {hidden_dim * heads}")
        self.encoder_norms.append(LayerNorm(hidden_dim * heads))

        # Hidden GAT layers (encoder)
        for i in range(num_layers - 1):
            self.encoder_gat_layers.append(GATConv(hidden_dim * heads, hidden_dim, heads=heads, concat=True, dropout=dropout))
            self.encoder_norms.append(LayerNorm(hidden_dim * heads))

        # Final encoder layer: compress to bottleneck
        self.encoder_final_gat = GATConv(hidden_dim * heads, hidden_dim, heads=1, concat=True, dropout=dropout)
        if self.log: print(f"DEBUG: Encoder Final GATConv output: {hidden_dim}")
        self.encoder_final_norm = LayerNorm(hidden_dim)

        # DECODER: Mirror the encoder structure
        self.decoder_initial_gat = GATConv(hidden_dim, hidden_dim, heads=heads, concat=True, dropout=dropout)
        if self.log: print(f"DEBUG: Decoder Initial GATConv output: {hidden_dim * heads}")
        self.decoder_initial_norm = LayerNorm(hidden_dim * heads)

        # Hidden GAT layers (decoder)
        self.decoder_gat_layers = nn.ModuleList()
        self.decoder_norms = nn.ModuleList()
        
        for i in range(num_layers - 1):
            self.decoder_gat_layers.append(GATConv(hidden_dim * heads, hidden_dim, heads=heads, concat=True, dropout=dropout))
            self.decoder_norms.append(LayerNorm(hidden_dim * heads))

        # Final decoder layer
        self.decoder_final_gat = GATConv(hidden_dim * heads, hidden_dim, heads=heads, concat=True, dropout=dropout)
        self.decoder_final_norm = LayerNorm(hidden_dim * heads)
        
        # Output projection
        self.output_projection = nn.Linear(hidden_dim * heads, 1)
        if self.log: print(f"DEBUG: output_projection maps from {hidden_dim * heads} to 1")

    def _gat_layer_forward(self, x, edge_index, gat_layer, norm_layer):
        """Reusable GAT layer forward function for checkpointing"""
        x = gat_layer(x, edge_index)
        x = norm_layer(x)
        return F.leaky_relu(x)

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

        # ENCODER FORWARD PASS
        x_encoded = self.input_projection(x_masked)
        if self.log: print(f"After input_projection: {x_encoded.shape}")
        
        # Encoder GAT layers with checkpointing
        for i, (gat, norm) in enumerate(zip(self.encoder_gat_layers, self.encoder_norms)):
            x_encoded = checkpoint(
                self._gat_layer_forward, 
                x_encoded, edge_index, gat, norm,
                use_reentrant=False
            )
            if self.log: print(f"After Encoder GAT layer {i}: {x_encoded.shape}")
            
        # Final encoder layer (bottleneck)
        x_bottleneck = checkpoint(
            self._gat_layer_forward,
            x_encoded, edge_index, self.encoder_final_gat, self.encoder_final_norm,
            use_reentrant=False
        )
        if self.log: print(f"Bottleneck: {x_bottleneck.shape}")

        # DECODER FORWARD PASS
        # Initial decoder layer
        x_decoded = checkpoint(
            self._gat_layer_forward,
            x_bottleneck, edge_index, self.decoder_initial_gat, self.decoder_initial_norm,
            use_reentrant=False
        )
        if self.log: print(f"After decoder initial: {x_decoded.shape}")

        # Decoder GAT layers with checkpointing
        for i, (gat, norm) in enumerate(zip(self.decoder_gat_layers, self.decoder_norms)):
            x_decoded = checkpoint(
                self._gat_layer_forward,
                x_decoded, edge_index, gat, norm,
                use_reentrant=False
            )
            if self.log: print(f"After Decoder GAT layer {i}: {x_decoded.shape}")

        # Final decoder layer
        x_decoded = checkpoint(
            self._gat_layer_forward,
            x_decoded, edge_index, self.decoder_final_gat, self.decoder_final_norm,
            use_reentrant=False
        )
        if self.log: print(f"After decoder final: {x_decoded.shape}")

        # Output projection
        reconstructed_value = self.output_projection(x_decoded).squeeze(-1)
        if self.log: print(f"Final output: {reconstructed_value.shape}")

        return reconstructed_value