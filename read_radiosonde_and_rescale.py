"""
Map radiosonde station observations onto the ERA5 N80 grid, then standardise
per-level using stats derived from a reanalysis's interpolated data (computed
by `interpolate_and_rescale.py`).

This merges what used to be `read_radiosonde_data_general.py` + the an_values
half of `rescale.py`: the station values never get saved in a
globally-standardised form and re-loaded for rescaling — the per-level stats
(already saved by `interpolate_and_rescale.py`) are applied directly to the
physical station values in memory, and the final file saved here is already
the per-level-rescaled, training-ready array that mae_vscaled_script.py
expects.

Dependency
----------
Requires `interpolate_and_rescale.py` to have already been run for whichever
reanalysis `associated_reanalysis` below resolves to for this `reanalysis`,
so that inputs/mean_vwind_3d_{that_reanalysis}.npy and
inputs/std_vwind_3d_{that_reanalysis}.npy already exist.
"""

#%%
import pandas as pd
import numpy as np
from scipy.spatial import cKDTree
from datetime import datetime
from dateutil.relativedelta import relativedelta

inputs = "inputs_vscaled_3d2" #"inputs"
reanalysis = "CESM2"
filename = "climate_model_observations_CESM2_meridional_wind_monthly_1979_2024.txt"

compute_mask = True

# Which reanalysis's per-level stats to use for a given output file. Absent
# keys default to the reanalysis using its own stats.
associated_reanalysis = {
    "ERA5_an_values.npy": "ERA5",
    "ERA6_an_values.npy": "ERA5",  # assuming ERA6 uses ERA5 stats
    "JRA3Q_an_values.npy": "JRA3Q",
    "MERRA2_an_values.npy": "MERRA2",
    "JRA55_an_values.npy": "JRA55",
    "NOAA_20CRv3_an_values.npy": "NOAA_20CRv3",
    "CESM2_an_values.npy": "CESM2",
}

def latlon_to_xyz(lat, lon):
    """Convert lat/lon to 3D Cartesian coordinates on a unit sphere."""
    lat_rad = np.radians(lat)
    lon_rad = np.radians(lon)

    x = np.cos(lat_rad) * np.cos(lon_rad)
    y = np.cos(lat_rad) * np.sin(lon_rad)
    z = np.sin(lat_rad)

    return np.column_stack((x, y, z))

def find_closest_fast(station_lats, station_lons, grid_lats, grid_lons):
    """Function to find the closest grid point for each station using KD-Tree.
    This is a faster alternative to the brute-force method."""

    # Convert both station and grid points to Cartesian coordinates
    station_xyz = latlon_to_xyz(station_lats, station_lons)
    grid_xyz = latlon_to_xyz(grid_lats, grid_lons)

    # Build KD-Tree from grid points
    tree = cKDTree(grid_xyz)

    # Query nearest neighbor for each station
    distances, indices = tree.query(station_xyz, k=1)

    return indices

from scipy.spatial import distance_matrix
from scipy.optimize import linear_sum_assignment


def find_unique_grid_mapping(station_lats, station_lons, grid_lats, grid_lons):
    """
    Assign each station to a unique grid point (1-to-1 match) using optimal assignment.

    Returns:
    - assigned_grid_indices: array of unique grid indices for each station
    - grid_coords: lat/lon of assigned grid points
    - inverse_mapping: dict from grid index to station index (1-to-1)
    """
    assert len(grid_lats) >= len(station_lats), "Need at least as many grid points as stations"

    station_xyz = latlon_to_xyz(station_lats, station_lons)
    grid_xyz = latlon_to_xyz(grid_lats, grid_lons)

    # Compute full distance matrix (station x grid)
    dist_matrix = distance_matrix(station_xyz, grid_xyz)

    # Solve assignment problem: each station gets a unique grid point
    row_ind, col_ind = linear_sum_assignment(dist_matrix)

    #assigned_grid_indices = col_ind
    #grid_coords = np.column_stack((grid_lats[assigned_grid_indices], grid_lons[assigned_grid_indices]))

    # Inverse mapping
    #inverse_mapping = {grid_idx: station_idx for station_idx, grid_idx in enumerate(col_ind)}

    # return assigned_grid_indices, grid_coords, inverse_mapping
    return col_ind#, inverse_mapping


#%%
# read full radiosonde data
file = pd.read_fwf(f'./{inputs}/{filename}')
station_np = np.asarray(file)
# Convert longitudes from [-180, 180] to [0, 360]
station_np[:,5] = np.where(station_np[:,5] < 0, station_np[:,5] + 360, station_np[:,5])

station_levels = station_np[:, 3].astype(float)


#%%
# load some ERA5 data
grid_lats = np.load(f"{inputs}/grid_lats.npy")
grid_lons = np.load(f"{inputs}/grid_lons.npy")
grid_levels = np.load(f"{inputs}/grid_levels.npy")

# compute intersection of levels
common_levels = np.intersect1d(grid_levels, station_levels)[::-1]
n_levels = len(common_levels)

# prepare data
start_year = 1979
end_year = 2024
N = (end_year - start_year + 1) * 12 * 2   # years * months * 00/12

start = datetime(start_year, 1, 1)
end = datetime(end_year, 12, 1)

dates             = np.zeros((N,n_levels,3), dtype=int)
reanalysis_an_values = np.zeros((N,n_levels,len(grid_lats)), dtype=np.float32)
masks             = np.zeros((N,n_levels,len(grid_lats)), dtype=bool)
current = start
ti = 0
print(dates.shape)
while current <= end:

    print(current.strftime("%Y-%m"))

    for time in [0,12]:

        for k,level in enumerate(common_levels):

            filtered = station_np[
                (station_np[:, 0] == current.year) &
                (station_np[:, 1] == current.month) &
                (station_np[:, 2] == time) &
                (station_np[:, 3] == level)
            ]
            #print(k,level, len(filtered))
            station_lats = filtered[:, 4].astype(float)
            station_lons = filtered[:, 5].astype(float)

            #closest_grid_indices = find_closest_fast(station_lats, station_lons, grid_lats, grid_lons)
            #unique_indices, counts = np.unique(closest_grid_indices, return_counts=True)
            unique_indices = find_unique_grid_mapping(station_lats, station_lons, grid_lats, grid_lons)

            # mask all indices except unique_indices - these are observed/unmasked (mask = 1, unmasked = 0)
            # separate mask is needed for each time instance and level
            if compute_mask:
                mask = np.ones(len(grid_lats), dtype=bool)
                mask[unique_indices] = 0
                masks[ti,k] = mask


            dates[ti,k] = np.array([current.year, current.month, time])

            reanalysis_an_values[ti,k,unique_indices] = filtered[:, 8].astype(float)

        ti += 1

    current += relativedelta(months=1)

if compute_mask:
    masks2 = masks.reshape(-1, masks.shape[-1])
    del(masks)

reanalysis_an_values2 = reanalysis_an_values.reshape(-1, reanalysis_an_values.shape[-1])
del(reanalysis_an_values)

#%%
# Per-level rescale (formerly rescale.py), applied directly to the physical
# station values using the reanalysis's (or borrowed) per-level stats.
stats_reanalysis = associated_reanalysis.get(f"{reanalysis}_an_values.npy", reanalysis)
mean_vwind_3d = np.load(f"{inputs}/mean_vwind_3d_{stats_reanalysis}.npy")
std_vwind_3d = np.load(f"{inputs}/std_vwind_3d_{stats_reanalysis}.npy")

for lev in range(n_levels):
    reanalysis_an_values2[lev::n_levels,:] = (reanalysis_an_values2[lev::n_levels,:] - mean_vwind_3d[lev,:]) / std_vwind_3d[lev,:]

#%%
# save the results
np.save(f"{inputs}/{reanalysis}_an_values.npy",reanalysis_an_values2)
if compute_mask:
    np.save(f"{inputs}/masks.npy",masks2)
    # np.save(f"{inputs}/masks_{reanalysis}.npy",masks2)
