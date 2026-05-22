import numpy as np
import torch
import xarray as xr
from sklearn.neighbors import BallTree

def latlon_to_radians(lat, lon):
    return np.radians(lat), np.radians(lon)

def build_graph_from_coords(lat, lon, k=6):
    lat_rad, lon_rad = latlon_to_radians(lat, lon)
    coords_rad = np.vstack([lat_rad, lon_rad]).T
    tree = BallTree(coords_rad, metric='haversine')
    _, neighbors = tree.query(coords_rad, k=k + 1)

    edges = set()
    for i in range(len(lat)):
        for j in neighbors[i][1:]:
            edges.add((i, j))
            edges.add((j, i))

    edge_index = torch.tensor(list(edges), dtype=torch.long).T.contiguous()
    return edge_index

# Load ERA5 N80 data
ds = xr.open_dataset("your_era5_file.nc")
lat = np.sort(ds.latitude.values)
lon = np.sort(ds.longitude.values)
lat_grid, lon_grid = np.meshgrid(lat, lon, indexing='ij')

strides = {
    "N80": 1,
    "N40": 2,
    "N20": 4,
    "N10": 8,
    "N5": 16
}

multiscale_graphs = {}
for name, stride in strides.items():
    lat_sub = lat_grid[::stride, ::stride].flatten()
    lon_sub = lon_grid[::stride, ::stride].flatten()
    edge_index = build_graph_from_coords(lat_sub, lon_sub, k=6)
    multiscale_graphs[name] = {
        "lat": lat_sub,
        "lon": lon_sub,
        "edge_index": edge_index
    }