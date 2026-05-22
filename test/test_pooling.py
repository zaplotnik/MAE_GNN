# https://gemini.google.com/app/83049bd863b551f0

import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, TopKPooling
from torch_geometric.utils import to_dense_adj, dense_to_sparse, negative_sampling
from torch_geometric.data import Data

# Ensure reproducibility
torch.manual_seed(42)

class GraphAutoencoder(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, latent_channels, pool_ratio=0.5):
        super(GraphAutoencoder, self).__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.latent_channels = latent_channels
        self.pool_ratio = pool_ratio # Ratio of nodes to keep after pooling

        # --- Encoder ---
        # GCN layer to process initial node features
        self.conv1 = GCNConv(in_channels, hidden_channels)
        # Pooling layer to create a coarser graph
        # TopKPooling selects a subset of nodes based on learned scores
        self.pool1 = TopKPooling(hidden_channels, ratio=self.pool_ratio)
        # GCN layer to process features on the coarser graph
        self.conv2 = GCNConv(hidden_channels, latent_channels)

        # --- Decoder ---
        # The decoder will operate on the latent_channels from the coarser graph
        # and aim to reconstruct the original adjacency matrix.
        # For simplicity, we'll use a linear layer to map back to original feature
        # dimension if needed, or directly reconstruct adjacency from latent space.
        # Here, we'll reconstruct adjacency directly from the latent node embeddings.
        # The unpooling aspect is handled implicitly by reconstructing for all original nodes.

    def encode(self, x, edge_index, batch=None):
        # Apply first GCN layer
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=0.5, training=self.training)

        # Apply pooling layer
        # x: node features, edge_index: graph connectivity, edge_attr: edge features (optional), batch: batch vector (for batched graphs)
        # Returns: x (pooled features), edge_index (pooled connectivity), edge_attr (pooled edge features),
        #          batch (pooled batch vector), perm (permutation of original nodes), score (node scores for pooling)
        x, edge_index, edge_attr, batch, perm, score = self.pool1(x, edge_index, edge_attr=None, batch=batch)
        # Store permutation for potential unpooling/reconstruction
        self.perm = perm
        self.pooled_edge_index = edge_index # Store pooled edge index for decoder if needed

        # Apply second GCN layer on the pooled graph
        z = self.conv2(x, edge_index) # z are the latent representations on the coarser grid
        return z

    def decode(self, z, original_num_nodes):
        # The decoder's goal is to reconstruct the original adjacency matrix
        # from the coarser latent representations `z`.
        # Since `z` represents the pooled nodes, we need a way to "unpool" or
        # project these back to the original `original_num_nodes` space.
        # A simple approach for adjacency reconstruction is to calculate similarity
        # between all *original* node pairs.
        # This requires expanding `z` back to the original node count.
        # A common way is to use a learned upsampling or simply repeat the features
        # of the pooled nodes for the unpooled ones (e.g., nearest neighbor).
        # For simplicity in this example, we'll assume `z` (the coarser latent space)
        # can be used to infer relationships for the original graph,
        # often by mapping back or using a fixed unpooling.

        # A more robust unpooling would involve an inverse of TopKPooling,
        # which is not directly provided in PyG for TopKPooling's reconstruction.
        # For autoencoders, often the decoder reconstructs the full adjacency matrix
        # by taking the outer product of the *original* node embeddings (if available)
        # or by using the pooled embeddings to infer connections.

        # Here, we'll simulate reconstruction by taking the dot product of the
        # latent features (z) from the *pooled* graph, and then effectively
        # mapping them back to the original graph's size for adjacency reconstruction.
        # This is a simplification. A full unpooling layer would be more complex.

        # For link prediction/reconstruction, typically you want to reconstruct
        # the full adjacency matrix.
        # One way is to apply a linear layer to map pooled features back to original
        # node count, or directly compute similarity from `z` if `z` was expanded.

        # Let's assume for simplicity that `z` represents the latent space of the
        # *selected* nodes. To reconstruct the original adjacency, we need to
        # expand `z` to the original number of nodes.
        # This is the tricky part with TopKPooling as it discards nodes.
        # A common workaround for autoencoders is to use the original node features
        # and compute similarity, or to use a learned upsampling layer.

        # For this example, let's assume `z` is the latent representation of the
        # *remaining* nodes after pooling. We'll reconstruct the adjacency
        # based on these `z` features, and then expand it to the original size.
        # This is a conceptual simplification.
        # A more realistic decoder for TopKPooling might involve:
        # 1. An inverse of the pooling operation (e.g., using `perm` to place `z` back).
        # 2. Another GCN layer to propagate information on the unpooled graph.
        # 3. Finally, a similarity function for adjacency.

        # Let's use a simple dot product decoder for the *pooled* graph's adjacency
        # and then conceptually relate it back to the original graph.
        # This is a common way to reconstruct the graph from node embeddings.
        # The output of decode is typically the reconstructed adjacency.
        # We need to ensure the output dimension matches the original graph's adjacency.

        # If we want to reconstruct the original graph, we need to ensure `z`
        # can be mapped back to `original_num_nodes`.
        # A simple way for demonstration is to create a placeholder `z_expanded`
        # and fill it with the `z` values at their original positions.
        # This requires the `perm` from the pooling layer.

        z_expanded = torch.zeros((original_num_nodes, self.latent_channels), device=z.device)
        # Place the pooled node features back into their original positions
        # This is a basic form of unpooling where discarded nodes get zero features.
        # More sophisticated unpooling would involve learned upsampling.
        z_expanded[self.perm] = z

        # Reconstruct adjacency matrix using dot product
        # This will be a (original_num_nodes x original_num_nodes) matrix
        adj_reconstructed = torch.sigmoid(torch.matmul(z_expanded, z_expanded.transpose(0, 1)))
        return adj_reconstructed

    def forward(self, x, edge_index, batch=None, original_num_nodes=None):
        # Encode to get the coarser latent representations
        z_coarse = self.encode(x, edge_index, batch)
        # Decode to reconstruct the original graph (or a version of it)
        adj_reconstructed = self.decode(z_coarse, original_num_nodes if original_num_nodes is not None else x.size(0))
        return adj_reconstructed, z_coarse

# --- Training Setup ---
if __name__ == '__main__':
    # 1. Create a dummy graph for demonstration
    # Let's create a simple graph with 10 nodes and 5 features per node
    num_nodes = 10
    num_features = 5
    hidden_dim = 16
    latent_dim = 8
    pooling_ratio = 0.5 # Keep 50% of nodes after pooling (5 nodes in this case)

    # Node features (random)
    x = torch.randn(num_nodes, num_features)

    # Edge index (random connections)
    # Ensure some connectivity for the GNN to work
    edge_index = torch.tensor([
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1, 2, 3, 4],
        [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 2, 3, 4, 5, 6]
    ], dtype=torch.long)

    # Create a PyTorch Geometric Data object
    data = Data(x=x, edge_index=edge_index)

    # Instantiate the model
    model = GraphAutoencoder(num_features, hidden_dim, latent_dim, pooling_ratio)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    # Get the original adjacency matrix for reconstruction loss
    # Convert sparse edge_index to dense adjacency matrix
    original_adj = to_dense_adj(data.edge_index, max_num_nodes=num_nodes)[0]

    print(f"Original graph: {num_nodes} nodes, {data.edge_index.size(1)} edges")
    print(f"Expected pooled nodes: {int(num_nodes * pooling_ratio)}")

    # Training loop
    num_epochs = 100
    for epoch in range(num_epochs):
        model.train()
        optimizer.zero_grad()

        # Forward pass
        # Pass original_num_nodes to the forward method for decoder to know target size
        adj_reconstructed, z_coarse = model(data.x, data.edge_index, original_num_nodes=num_nodes)

        # Reconstruction Loss (Binary Cross-Entropy for adjacency)
        # Flatten the adjacency matrices for BCEWithLogitsLoss
        loss = F.binary_cross_entropy(adj_reconstructed.view(-1), original_adj.view(-1))

        loss.backward()
        optimizer.step()

        if (epoch + 1) % 10 == 0:
            print(f'Epoch {epoch+1}/{num_epochs}, Loss: {loss.item():.4f}')

    print("\nTraining complete.")

    # --- Evaluation (Example) ---
    model.eval()
    with torch.no_grad():
        adj_reconstructed, z_coarse = model(data.x, data.edge_index, original_num_nodes=num_nodes)

        print(f"\nShape of coarser latent space (z_coarse): {z_coarse.shape}")
        print(f"This means there are {z_coarse.shape[0]} 'super-nodes' each with {z_coarse.shape[1]} features.")

        # You can inspect the reconstructed adjacency matrix
        # print("\nOriginal Adjacency (first 5x5):\n", original_adj[:5, :5])
        # print("\nReconstructed Adjacency (first 5x5):\n", (adj_reconstructed > 0.5).float()[:5, :5]) # Threshold at 0.5 for binary reconstruction

        # Example of how you might use the coarser latent space (z_coarse)
        # e.g., for clustering super-nodes, or further processing.
        print("\nExample of first 3 super-node latent vectors:")
        print(z_coarse[:3])

        # You can also get the indices of the original nodes that were kept
        print(f"\nIndices of original nodes kept after pooling (perm): {model.perm.tolist()}")