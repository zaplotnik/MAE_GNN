import numpy as np
from collections import defaultdict
import random
import matplotlib.pyplot as plt
import torch
from sklearn.neighbors import BallTree


def deterministic_subsample_nodes(latitudes, target_count=300):
    # create a mapping from latitudes to row indices
    unique_lats = np.unique(latitudes)[::-1] # reverse order for descending latitude

    # Step 2: Create a mapping from latitude to row index
    lat_to_row = {lat: i for i, lat in enumerate(unique_lats)}

    # Step 3: Map each latitude to its row index
    row_indices = np.array([lat_to_row[lat] for lat in latitudes])
    
    # Group nodes by row
    node_indices_by_row = defaultdict(list)
    for idx, row in enumerate(row_indices):
        node_indices_by_row[row].append(idx)

    # Compute weights based on cosine(latitude)
    unique_rows = sorted(node_indices_by_row.keys())
    row_latitudes = [latitudes[node_indices_by_row[row][0]] for row in unique_rows]
    weights = np.abs(np.cos(np.radians(row_latitudes)))
    weights /= weights.sum()

    # Allocate samples to each row proportionally
    row_sample_counts = (weights * target_count).astype(int)

    # Ensure total is exactly target_count
    diff = target_count - row_sample_counts.sum()
    row_sample_counts[np.argsort(-weights)[:diff]] += 1  # assign remaining samples to most weighted rows

    # Pick evenly spaced nodes in each row
    selected_indices = []
    for row, count in zip(unique_rows, row_sample_counts):
        indices = node_indices_by_row[row]
        if len(indices) == 0 or count == 0:
            continue
        if count >= len(indices):
            selected_indices.extend(indices)
        else:
            step = len(indices) / count
            selected_indices.extend([indices[int(i * step)] for i in range(count)])

    return np.array(selected_indices)


def deterministic_subsample_nodes2(latitudes, target_count=300):
    # Step 1: Create mapping from latitude values to descending row indices
    unique_lats = np.unique(latitudes)[::-1]  # descending order (N to S)
    lat_to_row = {lat: i for i, lat in enumerate(unique_lats)}
    total_rows = len(unique_lats)

    # Step 2: Map each latitude to its row index
    row_indices = np.array([lat_to_row[lat] for lat in latitudes])

    # Step 3: Group node indices by row index
    node_indices_by_row = defaultdict(list)
    for idx, row in enumerate(row_indices):
        node_indices_by_row[row].append(idx)

    # Step 4: Compute weights based on cosine(latitude) for all rows
    row_latitudes = np.array(unique_lats)
    weights = np.abs(np.cos(np.radians(row_latitudes)))
    weights /= weights.sum()

    # Step 5: Allocate samples to each row proportionally
    row_sample_counts = (weights * target_count).astype(int)

    # Step 6: Ensure total is exactly target_count
    diff = target_count - row_sample_counts.sum()
    if diff > 0:
        row_sample_counts[np.argsort(-weights)[:diff]] += 1

    # Step 7: Sample nodes from each row without longitudinal bias
    selected_indices = []
    for row in range(total_rows):
        count = row_sample_counts[row]
        indices = node_indices_by_row[row]
        if len(indices) == 0 or count == 0:
            continue  # no nodes in this row
        if count >= len(indices):
            selected_indices.extend(indices)
        else:
            step = len(indices) / count
            chosen_idx = np.array([int((i + 0.5) * step) for i in range(count)])
            chosen_idx = np.clip(chosen_idx, 0, len(indices) - 1)
            selected_indices.extend([indices[i] for i in chosen_idx])

    return np.array(selected_indices)


def subsample_nodes(latitudes, target_count=9000):
    # Step 1: Create mapping from latitude values to descending row indices
    unique_lats = np.unique(latitudes)[::-1]  # descending order (N to S)
    lat_to_row = {lat: i for i, lat in enumerate(unique_lats)}
    total_rows = len(unique_lats)

    # Step 2: Map each latitude to its row index
    row_indices = np.array([lat_to_row[lat] for lat in latitudes])

    # 1. Group node indices by row
    node_indices_by_row = defaultdict(list)
    for idx, row in enumerate(row_indices):
        node_indices_by_row[row].append(idx)

    unique_rows = sorted(set(row_indices))
    row_latitudes = [np.mean(latitudes[np.array(node_indices_by_row[r])]) for r in unique_rows]

    # 2. Compute weight per row using cos(latitude) for area approximation
    row_weights = np.cos(np.radians(row_latitudes))
    normalized_weights = row_weights / np.sum(row_weights)

    # 3. Determine how many samples to draw per row
    row_sample_counts = (normalized_weights * target_count).astype(int)

    # 4. Sample nodes uniformly from each row
    sampled_indices = []
    for r, count in zip(unique_rows, row_sample_counts):
        indices = node_indices_by_row[r]
        if len(indices) == 0 or count == 0:
            continue
        if count >= len(indices):
            sampled = indices
        else:
            sampled = random.sample(indices, count)
        sampled_indices.extend(sampled)

    return sorted(sampled_indices)


def random_subsample_nodes(latitudes, target_count=300, seed=None):
    rng = np.random.default_rng(seed)
    
    unique_lats = np.unique(latitudes)[::-1]  # N to S
    lat_to_row = {lat: i for i, lat in enumerate(unique_lats)}
    total_rows = len(unique_lats)

    # Map each node to its latitude row index
    row_indices = np.array([lat_to_row[lat] for lat in latitudes])
    node_indices_by_row = defaultdict(list)
    for idx, row in enumerate(row_indices):
        node_indices_by_row[row].append(idx)

    # Cosine weights for latitude rows
    row_latitudes = np.array(unique_lats)
    weights = np.abs(np.cos(np.radians(row_latitudes)))
    weights /= weights.sum()

    # Sample count per row
    row_sample_counts = (weights * target_count).astype(int)
    print("Row sample counts:", row_sample_counts)
    diff = target_count - row_sample_counts.sum()
    if diff > 0:
        row_sample_counts[np.argsort(-weights)[:diff]] += 1

    # Randomly sample nodes per row
    selected_indices = []
    for row in range(total_rows):
        count = row_sample_counts[row]
        indices = node_indices_by_row[row]
        if len(indices) == 0 or count == 0:
            continue
        if count >= len(indices):
            selected_indices.extend(indices)
        else:
            selected_indices.extend(rng.choice(indices, size=count, replace=False))

    return np.array(selected_indices)


from scipy.spatial import cKDTree
def generate_fibonacci_sphere_points(n_points):
    """Generates roughly evenly spaced points on a sphere using the Fibonacci lattice."""
    i = np.arange(n_points)
    phi = np.arccos(1 - 2*(i + 0.5)/n_points)
    theta = np.pi * (1 + 5**0.5) * i

    lat = np.degrees(0.5 * np.pi - phi)
    lon = np.degrees(theta % (2 * np.pi) - np.pi)
    return lat, lon

def latlon_to_xyz(lat, lon):
    lat_rad = np.radians(lat)
    lon_rad = np.radians(lon)
    x = np.cos(lat_rad) * np.cos(lon_rad)
    y = np.cos(lat_rad) * np.sin(lon_rad)
    z = np.sin(lat_rad)
    return np.vstack([x, y, z]).T

def subsample_via_delaunay_proxy(grid_lats, grid_lons, num_target_nodes, seed=1):
    # Step 1: Generate spherical target points
    sample_lats, sample_lons = generate_fibonacci_sphere_points(num_target_nodes)
    sample_xyz = latlon_to_xyz(sample_lats, sample_lons)

    # Step 2: Convert your grid to xyz
    grid_xyz = latlon_to_xyz(grid_lats, grid_lons)

    # Step 3: Find closest grid point to each sampled point
    tree = cKDTree(grid_xyz)
    distances, indices = tree.query(sample_xyz, k=1)

    # Step 4: Remove duplicates
    unique_indices = np.unique(indices)

    return unique_indices


# -----------------------------
# Graph Construction
# -----------------------------
def latlon_to_radians(lat, lon):
    return np.radians(lat), np.radians(lon)

def build_edge_index(lat, lon, k=6):
    lat_rad, lon_rad = latlon_to_radians(lat, lon)
    coords_rad = np.vstack([lat_rad, lon_rad]).T
    tree = BallTree(coords_rad, metric='haversine')
    _, neighbors = tree.query(coords_rad, k=k + 1)
    edge_index = []
    for i in range(len(lat)):
        for j in neighbors[i][1:]:
            edge_index.append([i, j])
            edge_index.append([j, i])
    return torch.tensor(edge_index, dtype=torch.long).t().contiguous()


def build_multiscale_graph(lat, lon, k_fine=6, k_coarse=3, res_ratio=8, n_subgraphs=4):
    """
    Build a multiscale graph using BallTree for efficient nearest neighbor search.
    Parameters:
        lat: array of latitudes (shape N)
        lon: array of longitudes (shape N)
        k_fine: number of nearest neighbors for fine-scale graph
        k_coarse: number of nearest neighbors for coarse-scale graphs
        res_ratio: ratio in number of nodes between consecutive scales
        n_subgraphs: number of subgraphs to create
    Returns:
        edge_index_list: list of edge_index tensors, one per scale
    """
    lat = np.asarray(lat)
    lon = np.asarray(lon)

    N = len(lat)
    coords_rad = np.vstack(latlon_to_radians(lat, lon)).T
    tree = BallTree(coords_rad, metric='haversine')

    edge_index_list = []

    # Step 1: Fine-scale edges
    fine_edges = set()
    _, neighbors_fine = tree.query(coords_rad, k=k_fine + 1)
    for i in range(N):
        for j in neighbors_fine[i][1:]:
            fine_edges.add((i, j))
            fine_edges.add((j, i))
    edge_index_list.append(torch.tensor(list(fine_edges), dtype=torch.long).T)
    
    node_mapping_list = []

    # Step 2: Multi-scale coarse graphs
    # Start from full resolution
    current_indices = np.arange(len(lat))  # index into original grid
    lat_res = lat
    lon_res = lon

    for i in range(n_subgraphs):
        coarse_edges = set()

        # Subsample lat/lon with indices wrt current resolution
        sub_indices = subsample_via_delaunay_proxy(lat_res, lon_res, num_target_nodes=int(len(lat_res) / res_ratio))

        # Map coarse nodes back to original input space
        coarse_global_indices = current_indices[sub_indices]
        node_mapping_list.append(coarse_global_indices)

        # Coarse coords
        lat_sub, lon_sub = lat_res[sub_indices], lon_res[sub_indices]
        coords_rad = np.vstack(latlon_to_radians(lat_sub, lon_sub)).T

        # Build coarse graph via BallTree (in radians on sphere)
        tree = BallTree(coords_rad, metric='haversine')
        _, neighbors = tree.query(coords_rad, k=k_coarse + 1)

        for i, neighbor_idxs in enumerate(neighbors):
            src = coarse_global_indices[i]
            for j_idx in neighbor_idxs[1:]:
                tgt = coarse_global_indices[j_idx]
                coarse_edges.add((src, tgt))
                coarse_edges.add((tgt, src))

        edge_index = torch.tensor(list(coarse_edges), dtype=torch.long).T
        edge_index_list.append(edge_index)

        # Update for next coarser resolution
        lat_res = lat_sub
        lon_res = lon_sub
        current_indices = coarse_global_indices  # keep global alignment
        
    
    # Step 3: Convert to tensor
    edge_index = torch.cat(edge_index_list, dim=1)

    return edge_index 


def build_hierarchical_graphs(lat, lon, k_fine=6, k_coarse=3, res_ratio=8, n_subgraphs=4):
    """
    Build hierarchical graphs at multiple scales, returning separate graphs for each level.
    
    Parameters:
        lat: array of latitudes (shape N)
        lon: array of longitudes (shape N)
        k_fine: number of nearest neighbors for fine-scale graph
        k_coarse: number of nearest neighbors for coarse-scale graphs
        res_ratio: ratio in number of nodes between consecutive scales
        n_subgraphs: number of subgraphs to create
        
    Returns:
        graphs: list of dictionaries, each containing:
            - 'edge_index': edge connectivity tensor
            - 'node_indices': indices of nodes at this level (maps to original node space)
            - 'num_nodes': number of nodes at this level
            - 'level': scale level (0=finest, higher=coarser)
        node_mappings: list of arrays mapping from coarse level i to level i-1
    """
    lat = np.asarray(lat)
    lon = np.asarray(lon)
    N = len(lat)
    
    graphs = []
    node_mappings = []
    
    # Level 0: Fine-scale graph (full resolution)
    coords_rad = np.vstack(latlon_to_radians(lat, lon)).T
    tree = BallTree(coords_rad, metric='haversine')
    
    fine_edges = set()
    _, neighbors_fine = tree.query(coords_rad, k=k_fine + 1)
    for i in range(N):
        for j in neighbors_fine[i][1:]:
            fine_edges.add((i, j))
            fine_edges.add((j, i))
    
    graphs.append({
        'edge_index': torch.tensor(list(fine_edges), dtype=torch.long).T,
        'node_indices': np.arange(N),  # All original nodes
        'num_nodes': N,
        'level': 0
    })
    
    # Levels 1 to n_subgraphs: Coarse graphs
    current_indices = np.arange(N)  # Current level's indices in original space
    lat_res = lat
    lon_res = lon
    
    for level in range(1, n_subgraphs + 1):
        # Subsample current resolution
        sub_indices = subsample_via_delaunay_proxy(
            lat_res, lon_res, 
            num_target_nodes=int(len(lat_res) / res_ratio)
        )
        
        # Map to original coordinate space
        coarse_global_indices = current_indices[sub_indices]
        
        # Store mapping from current level to previous level
        node_mappings.append(sub_indices)  # Maps from coarse to previous level
        
        # Build coarse graph
        lat_sub, lon_sub = lat_res[sub_indices], lon_res[sub_indices]
        coords_rad = np.vstack(latlon_to_radians(lat_sub, lon_sub)).T
        
        tree = BallTree(coords_rad, metric='haversine')
        _, neighbors = tree.query(coords_rad, k=k_coarse + 1)
        
        # Build edges in local coarse space (0 to len(sub_indices)-1)
        coarse_edges = set()
        for i, neighbor_idxs in enumerate(neighbors):
            for j_idx in neighbor_idxs[1:]:
                coarse_edges.add((i, j_idx))
                coarse_edges.add((j_idx, i))
        
        graphs.append({
            'edge_index': torch.tensor(list(coarse_edges), dtype=torch.long).T,
            'node_indices': coarse_global_indices,  # Maps to original space
            'num_nodes': len(coarse_global_indices),
            'level': level
        })
        
        # Update for next iteration
        lat_res = lat_sub
        lon_res = lon_sub
        current_indices = coarse_global_indices
    
    return graphs, node_mappings


def create_pooling_matrices(graphs, node_mappings):
    """
    Create pooling matrices for transforming features between hierarchical levels.
    
    Parameters:
        graphs: list of graph dictionaries from build_hierarchical_graphs
        node_mappings: list of mappings from build_hierarchical_graphs
        
    Returns:
        pooling_matrices: list of sparse tensors for pooling from level i to i+1
        unpooling_matrices: list of sparse tensors for unpooling from level i+1 to i
    """
    pooling_matrices = []
    unpooling_matrices = []
    
    for i in range(len(node_mappings)):
        coarse_level = i + 1
        fine_level = i
        
        fine_nodes = graphs[fine_level]['num_nodes']
        coarse_nodes = graphs[coarse_level]['num_nodes']
        mapping = node_mappings[i]  # Maps coarse indices to fine indices
        
        # Create pooling matrix (coarse_nodes x fine_nodes)
        # Each row corresponds to a coarse node, has 1 at the fine node it represents
        pool_indices = torch.tensor([[j, mapping[j]] for j in range(len(mapping))], dtype=torch.long).T
        pool_values = torch.ones(len(mapping), dtype=torch.float)
        pooling_matrix = torch.sparse_coo_tensor(
            pool_indices, pool_values, (coarse_nodes, fine_nodes)
        )
        
        # Create unpooling matrix (fine_nodes x coarse_nodes) 
        # Transpose of pooling matrix
        unpool_indices = torch.tensor([[mapping[j], j] for j in range(len(mapping))], dtype=torch.long).T
        unpool_values = torch.ones(len(mapping), dtype=torch.float)
        unpooling_matrix = torch.sparse_coo_tensor(
            unpool_indices, unpool_values, (fine_nodes, coarse_nodes)
        )
        
        pooling_matrices.append(pooling_matrix)
        unpooling_matrices.append(unpooling_matrix)
    
    return pooling_matrices, unpooling_matrices


if __name__ == "__main__":
    grid_lats = np.load("data/grid_lats.npy")
    grid_lons = np.load("data/grid_lons.npy")
    subgrid_indices = subsample_via_delaunay_proxy(grid_lats, grid_lons, num_target_nodes=300)

    plt.figure(figsize=(10, 5))
    #plt.scatter(grid_lons, grid_lats, c='blue', s=1)
    plt.scatter(grid_lons[subgrid_indices], grid_lats[subgrid_indices], c='red', s=3, label='Subsampled Points')
    plt.title('Scatter plot of grid points')
    plt.xlabel('Longitude')
    plt.ylabel('Latitude')
    plt.grid()
    plt.savefig("scatter_plot.png", dpi=300)