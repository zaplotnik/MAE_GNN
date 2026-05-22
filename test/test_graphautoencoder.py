import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from torch_geometric.data import Data
from torch.utils.data import Dataset
from torch.nn import LayerNorm


class UpgradedGraphAutoencoder(nn.Module):
    def __init__(self, in_dim, hidden_dim, num_layers=3, dropout=0.2, heads=4, output_dim=1):
        super().__init__()
        self.mask_token = nn.Parameter(torch.randn(in_dim) * 0.1)
        self.dropout_rate = dropout
        self.heads = heads
        self.num_layers = num_layers

        # Optional projection if input dimension is different
        self.input_projection = nn.Linear(in_dim, hidden_dim * heads)

        # GAT Encoder layers
        self.gat_layers = nn.ModuleList()
        self.norms = nn.ModuleList()

        self.gat_layers.append(GATConv(hidden_dim * heads, hidden_dim, heads=heads, concat=True))
        self.norms.append(LayerNorm(hidden_dim * heads))

        for _ in range(num_layers - 1):
            self.gat_layers.append(GATConv(hidden_dim * heads, hidden_dim, heads=heads, concat=True))
            self.norms.append(LayerNorm(hidden_dim * heads))

        # Final GAT layer before decoding
        self.final_gat = GATConv(hidden_dim * heads, hidden_dim, heads=1, concat=True)
        self.final_norm = LayerNorm(hidden_dim)

        # Deep Decoder
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(hidden_dim // 2, output_dim)
        )

    def forward(self, x, edge_index, mask):
        x = x.clone()
        x[mask] = self.mask_token

        # Project input to match GAT input dimension
        x = self.input_projection(x)

        for gat, norm in zip(self.gat_layers, self.norms):
            x = gat(x, edge_index)
            x = norm(x)
            x = F.leaky_relu(x)
            x = F.dropout(x, p=self.dropout_rate, training=self.training)

        # Final GAT + normalization
        x = self.final_gat(x, edge_index)
        x = self.final_norm(x)
        x = F.elu(x)

        return self.decoder(x).squeeze(-1)  # squeeze for scalar output
