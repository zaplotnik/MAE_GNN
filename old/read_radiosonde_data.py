#%%
import pandas as pd
import numpy as np
from scipy.spatial import cKDTree
from datetime import datetime
from dateutil.relativedelta import relativedelta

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
file = pd.read_fwf('/shared/mari/zaplotnikz/masked_ae/observations_departures_increments_ERA5_meridional_wind_monthly_1979_2022.txt')
station_np = np.asarray(file)
# Convert longitudes from [-180, 180] to [0, 360]
station_np[:,5] = np.where(station_np[:,5] < 0, station_np[:,5] + 360, station_np[:,5])
# Implement fix for winds larger than 10 m/s
criterion = (station_np[:, 7] >= 10) & ((station_np[:, 7] - station_np[:, 10]) > 15)
station_np[:, 7] = np.where(criterion, -station_np[:, 7], station_np[:, 7])
station_levels = station_np[:, 3].astype(float)

#%%
# load some ERA5 data
grid_lats = np.load("grid_lats.npy")
grid_lons = np.load("grid_lons.npy")
grid_levels = np.load("grid_levels.npy")

# compute intersection of levels
common_levels = np.intersect1d(grid_levels, station_levels)[::-1]

# prepare data
start_year = 1979
end_year = 2022
N = (end_year - start_year + 1) * 12 * 2   # years * months * 00/12 

start = datetime(start_year, 1, 1)
end = datetime(end_year, 12, 1)

dates             = np.zeros((N,len(common_levels),3), dtype=int)
masks             = np.zeros((N,len(common_levels),len(grid_lats)), dtype=bool)
era5_an_values = np.zeros((N,len(common_levels),len(grid_lats)), dtype=np.float32)
era5_fg_values = np.zeros((N,len(common_levels),len(grid_lats)), dtype=np.float32)
radiosonde_values = np.zeros((N,len(common_levels),len(grid_lats)), dtype=np.float32)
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
            mask = np.ones(len(grid_lats), dtype=bool)
            mask[unique_indices] = 0

            dates[ti,k] = np.array([current.year, current.month, time])
            masks[ti,k] = mask
            radiosonde_values[ti,k,unique_indices] = filtered[:, 7].astype(float)  # vwind values
            era5_an_values[ti,k,unique_indices] = filtered[:, 10].astype(float)
            era5_fg_values[ti,k,unique_indices] = filtered[:, 8].astype(float)

        ti += 1

    current += relativedelta(months=1)


masks2 = masks.reshape(-1, masks.shape[-1])
del(masks)

radiosonde_values2 = radiosonde_values.reshape(-1, radiosonde_values.shape[-1])
del(radiosonde_values)

era5_an_values2 = era5_an_values.reshape(-1, era5_an_values.shape[-1])
del(era5_an_values)
era5_fg_values2 = era5_fg_values.reshape(-1, era5_fg_values.shape[-1])
del(era5_fg_values)

mean_vwind = np.load("mean_vwind.npy")
std_vwind = np.load("std_vwind.npy")
radiosonde_values2 = (radiosonde_values2 - mean_vwind)/std_vwind
era5_an_values2 = (era5_an_values2 - mean_vwind)/std_vwind
era5_fg_values2 = (era5_fg_values2 - mean_vwind)/std_vwind

#%%
np.save("masks.npy",masks2)
np.save("radiosonde_values.npy",radiosonde_values2)
np.save("era5_an_values.npy",era5_an_values2)
np.save("era5_fg_values.npy",era5_fg_values2)
np.save("dates_radiosonde.npy",dates)