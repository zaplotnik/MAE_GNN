import torch
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
from sklearn.neighbors import BallTree
import subgraphs

def plot_graph(edge_index, lats, lons, sample_size=1000):
    """
    Plot a geographic graph using edge_index and node coordinates.
    Only plots a subset of nodes/edges for clarity (set by sample_size).
    """
    # Create graph
    G = nx.Graph()
    
    # Sample only some nodes to reduce clutter
    sampled_nodes = torch.randperm(len(lats))[:sample_size]
    node_set = set(sampled_nodes.tolist())

    # Add nodes with geographic positions
    for i in sampled_nodes:
        G.add_node(i.item(), pos=(lons[i], lats[i]))  # (x, y) = (lon, lat)

    # Add edges only if both nodes are in the sampled set
    for src, tgt in edge_index.t().tolist():
        if src in node_set and tgt in node_set:
            G.add_edge(src, tgt)

    pos = nx.get_node_attributes(G, 'pos')

    plt.figure(figsize=(12, 6))
    nx.draw(G, pos, node_size=10, edge_color='gray', alpha=0.4, width=0.5)
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.title("Graph on Sphere (subset)")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("graph_plot.png", dpi=300)


def plot_graph_in_region(edge_index, lats, lons, lat_min, lat_max, lon_min, lon_max):
    """
    Plot only nodes and edges in a specific lat-lon bounding box.
    """
    # Find nodes within the region
    region_mask = (lats >= lat_min) & (lats <= lat_max) & (lons >= lon_min) & (lons <= lon_max)
    region_nodes = np.where(region_mask)[0]
    region_set = set(region_nodes.tolist())

    # Build graph
    G = nx.Graph()
    for i in region_nodes:
        G.add_node(i.item(), pos=(lons[i], lats[i]))

    for src, tgt in edge_index.t().tolist():
        if src in region_set and tgt in region_set:
            G.add_edge(src, tgt)

    pos = nx.get_node_attributes(G, 'pos')

    plt.figure(figsize=(10, 6))
    nx.draw(G, pos, node_size=8, edge_color='steelblue', alpha=0.5, width=0.4)
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.title(f"Graph in region ({lat_min}° to {lat_max}°, {lon_min}° to {lon_max}°)")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("graph_plot.png", dpi=300)


def plot_local_neighborhoods(edge_index, lats, lons, selected_nodes):
    """
    Plot local neighborhoods of selected nodes in the graph.
    """
    G = nx.Graph()

    # Add all edges from edge_index to NetworkX graph
    for src, tgt in edge_index.t().tolist():
        G.add_edge(src, tgt)

    # Prepare subset graph containing each selected node and its neighbors
    sub_nodes = set()
    for node in selected_nodes:
        neighbors = list(G.neighbors(node))
        sub_nodes.update([node] + neighbors)

    subgraph = G.subgraph(sub_nodes)

    # Add position (lon, lat) to each node
    pos = {i: (lons[i], lats[i]) for i in subgraph.nodes}

    # Plotting
    plt.figure(figsize=(8, 6))
    nx.draw(subgraph, pos, node_color='skyblue', edge_color='gray',
            node_size=100)

    # Highlight selected nodes in red
    nx.draw_networkx_nodes(subgraph, pos, nodelist=selected_nodes,
                           node_color='red', node_size=200)

    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.title("Local neighborhoods of selected nodes")
    plt.grid(True)
    plt.savefig("local_neighborhoods.png", dpi=300)

def latlon_to_radians(lat, lon):
    return np.radians(lat), np.radians(lon)

def build_multiscale_graph_old(lat, lon, k_fine=6, k_coarse=3, resolutions=(8, 16, 32)):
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

    # Step 2: Multi-scale coarse graphs
    for stride in resolutions:
        coarse_edges = set()
        coarse_nodes = np.arange(0, N, stride)
        coords_coarse = coords_rad[coarse_nodes]
        tree_coarse = BallTree(coords_coarse, metric='haversine')
        _, neighbors_coarse = tree_coarse.query(coords_coarse, k=k_coarse + 1)

        for idx_in_coarse, i in enumerate(coarse_nodes):
            for j_idx in neighbors_coarse[idx_in_coarse][1:]:
                j = coarse_nodes[j_idx]
                coarse_edges.add((i, j))
                coarse_edges.add((j, i))

        edge_index_list.append(torch.tensor(list(coarse_edges), dtype=torch.long).T)

    return edge_index_list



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

    edge_index_list = []
    node_mapping_list = []

    # Start from full resolution
    current_indices = np.arange(len(lat))  # index into original grid
    lat_res = lat
    lon_res = lon

    for i in range(n_subgraphs):
        coarse_edges = set()

        # Subsample lat/lon with indices wrt current resolution
        sub_indices = subgraphs.subsample_via_delaunay_proxy(lat_res, lon_res, num_target_nodes=int(len(lat_res) / res_ratio))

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
        

    return edge_index_list #, node_mapping_list




import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

def plot_multiscale_graphs(lat, lon, edge_index_list, colors=None, linewidths=None, markersizes=None, title='Multiscale Graph'):
    """
    Plots multiscale graphs on a globe with continents.
    
    Parameters:
        lat: array of latitudes (shape N)
        lon: array of longitudes (shape N)
        edge_index_list: list of edge_index tensors, one per scale
        colors: list of matplotlib colors (same length as edge_index_list)
    """
    if colors is None:
        # Distinct colors for each scale
        colors = ['red', 'blue', 'green', 'orange', 'purple']

    fig = plt.figure(figsize=(12, 8))
    ax = plt.axes(projection=ccrs.Orthographic(0, 30))  # centered view
    ax.set_global()
    ax.coastlines()
    #ax.add_feature(cfeature.BORDERS, linestyle=':')
    ax.add_feature(cfeature.LAND, edgecolor='black')
    ax.gridlines()

    lat = np.asarray(lat)
    lon = np.asarray(lon)

    for i, edge_index in enumerate(edge_index_list):
        color = colors[i % len(colors)]
        linewidth = linewidths[i % len(linewidths)] if linewidths else 0.5
        edges = edge_index.numpy()

        k = 0
        for src, tgt in edges.T:
            if src < tgt:
                print(k)
                lat_src, lon_src = lat[src], lon[src]
                lat_tgt, lon_tgt = lat[tgt], lon[tgt]

                # Draw edge as great-circle arc
                ax.plot(
                    [lon_src, lon_tgt],
                    [lat_src, lat_tgt],
                    color=color,
                    linewidth=linewidth,
                    transform=ccrs.Geodetic(),
                    alpha=1
                )
                # Draw nodes
                ax.scatter(
                    lon_src, lat_src,
                    marker='o',
                    color=color,
                    s=markersizes[i % len(markersizes)] if markersizes else 3,
                    edgecolor='black',
                    transform=ccrs.PlateCarree(),
                    alpha=1
                )
                k += 1

    ax.set_title(title)
    plt.tight_layout()
    plt.savefig("multiscale_graphs_wishful.png", dpi=300)


if __name__ == "__main__":
    lats = np.load("grid_lats.npy")
    lons = np.load("grid_lons.npy")
    #edge_index = torch.load("edge_index.pt")
    # edge_index = build_edge_index(grid_lats, grid_lons, k=6)

    edge_index_list = build_multiscale_graph(lats, lons, k_fine=6, k_coarse=5, res_ratio=8, n_subgraphs=4)
    print("Edge index list shapes:")
    for i, edge_index in enumerate(edge_index_list[1:]):
        print(f"Scale {i}: {edge_index.shape}")
    #plot_graph(edge_index, lats, lons, sample_size=1000)
    
    #plot_graph_in_region(edge_index, lats, lons, lat_min=30, lat_max=50, lon_min=-10, lon_max=10)
    
    #degrees = torch.bincount(edge_index[0])
    #selected_nodes = torch.topk(degrees, k=1).indices.tolist()
    #plot_local_neighborhoods(edge_index, lats, lons, selected_nodes)

    plot_multiscale_graphs(lats, lons, edge_index_list, colors=['black','blue','green','red'],linewidths=[0.15,0.4,0.8,1.6], markersizes=[0.4,1.2,2.4,4.8], title='was about time')

