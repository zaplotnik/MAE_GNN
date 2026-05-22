import numpy as np
from collections import defaultdict
import random
import matplotlib.pyplot as plt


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

def subsample_via_delaunay_proxy(grid_lats, grid_lons, num_target_nodes, seed=None):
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

if __name__ == "__main__":
    grid_lats = np.load("grid_lats.npy")
    grid_lons = np.load("grid_lons.npy")
    subgrid_indices = subsample_via_delaunay_proxy(grid_lats, grid_lons, num_target_nodes=300)

    plt.figure(figsize=(10, 5))
    #plt.scatter(grid_lons, grid_lats, c='blue', s=1)
    plt.scatter(grid_lons[subgrid_indices], grid_lats[subgrid_indices], c='red', s=3, label='Subsampled Points')
    plt.title('Scatter plot of grid points')
    plt.xlabel('Longitude')
    plt.ylabel('Latitude')
    plt.grid()
    plt.savefig("scatter_plot.png", dpi=300)