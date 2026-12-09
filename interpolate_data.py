"""
Interpolate reanalysis meridional wind from a regular lat/lon grid to the ERA5
N80 reduced Gaussian grid, then standardise using ERA5 statistics.

Input
-----
inputs/meridional_wind_{reanalysis}_analysis_1979_2024_monthly_means.npy
    Array of shape (n_times, n_levels, n_lats, n_lons) in physical units (m/s).
inputs/{reanalysis}_latitudes.npy, inputs/{reanalysis}_longitudes.npy
    1-D coordinate arrays for the source regular grid.
inputs/grid_lats.npy, inputs/grid_lons.npy
    Lat/lon coordinates of the 35718 N80 Gaussian grid points (target grid).
inputs/mean_vwind.npy, inputs/std_vwind.npy
    ERA5-derived per-node mean and std used for standardisation, shape (1, n_nodes).

Output
------
inputs/{reanalysis}_values_N80.npy
    Standardised wind values, shape (n_times * n_levels, n_nodes), dtype float32.
    Row ordering interleaves levels within each time step:
    [t0_lev0, t0_lev1, ..., t0_levN, t1_lev0, ...].
inputs/masks_{reanalysis}_orog.npy  (MERRA2 only)
    Boolean mask (True = valid) that flags grid points where the standardised
    value is below 50, filtering out spurious sub-orography fill values.

Notes
-----
Longitude wrapping: the first longitude column is appended at 360° so that
RegularGridInterpolator can handle query points near the antimeridian without
extrapolating out of bounds.
"""

#%%
import numpy as np
from scipy.interpolate import RegularGridInterpolator

#%%

reanalysis = "CESM2"#"MERRA2"
inputs = "inputs_vscaled_3d2" #"inputs"

data = np.load(f"{inputs}/meridional_wind_{reanalysis}_1979_2024_monthly_means.npy")
# Wrap longitude: duplicate the first column at lon+360 to close the periodic boundary
data = np.concatenate((data,data[:,:,:,0:1]),axis=-1)

#%%
data_grid_lats = np.load(f"{inputs}/{reanalysis}_latitudes.npy")
data_grid_lons = np.load(f"{inputs}/{reanalysis}_longitudes.npy")
data_grid_lons = np.concatenate((data_grid_lons,data_grid_lons[0:1]+360.))

# %%
# Target: ERA5 N80 reduced Gaussian grid (35718 unstructured nodes)
grid_lats_N80 = np.load(f"{inputs}/grid_lats.npy")
grid_lons_N80 = np.load(f"{inputs}/grid_lons.npy")

# ERA5 standardisation statistics, shape (1, n_nodes)
mean_v_wind = np.load(f"{inputs}/mean_vwind.npy")
std_v_wind = np.load(f"{inputs}/std_vwind.npy")

#%%
# Interpolate each (time, level) slice from the regular source grid to N80 nodes
data_values = np.zeros((data.shape[0]*data.shape[1], len(grid_lats_N80)),dtype=np.float32)

i = 0
for t in range(data.shape[0]):
    print(t)
    for lev in range(data.shape[1]):
        interp = RegularGridInterpolator((data_grid_lats, data_grid_lons), data[t, lev, :, :])
        points = np.array([grid_lats_N80, grid_lons_N80]).T
        data_values[i, :] = interp(points)
        i += 1

data_values = (data_values - mean_v_wind) / std_v_wind

# %%
np.save(f"{inputs}/{reanalysis}_values_N80.npy", data_values)


# %% MERRA2 assigns large fill values to grid points below orography; mask them out before training
if reanalysis == "MERRA2" or reanalysis == "CESM2":
    filter_orog = (data_values<50)
    np.save(f"{inputs}/masks_{reanalysis}_orog.npy",filter_orog)
