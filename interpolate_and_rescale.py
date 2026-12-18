"""
Interpolate reanalysis meridional wind from a regular lat/lon grid to the ERA5
N80 reduced Gaussian grid, then standardise per-level using stats derived from
the reanalysis's own interpolated data (or borrowed from another reanalysis).

This merges what used to be `interpolate_data.py` + the values_N80 half of
`rescale.py`: the interpolated data never gets saved in a globally-standardised
form and re-loaded for rescaling — the per-level stats are computed directly
from the physical interpolated values in memory, and the final file saved here
is already the per-level-rescaled, training-ready array that mae_vscaled_script.py
expects.

Input
-----
inputs/meridional_wind_{reanalysis}_analysis_1979_2024_monthly_means.npy
    Array of shape (n_times, n_levels, n_lats, n_lons) in physical units (m/s).
inputs/{reanalysis}_latitudes.npy, inputs/{reanalysis}_longitudes.npy
    1-D coordinate arrays for the source regular grid.
inputs/grid_lats.npy, inputs/grid_lons.npy
    Lat/lon coordinates of the 35718 N80 Gaussian grid points (target grid).
inputs/mean_vwind.npy, inputs/std_vwind.npy
    ERA5-derived per-node global mean and std, shape (1, n_nodes). Only used
    here to threshold the MERRA2/CESM2 orography mask, matching the original
    interpolate_data.py behaviour.
inputs/mean_vwind_3d_{other}.npy, inputs/std_vwind_3d_{other}.npy
    Only needed if `reanalysis` borrows another reanalysis's per-level stats
    via `associated_reanalysis` below (must already exist on disk, i.e. this
    script must have already been run for `{other}`).

Output
------
inputs/{reanalysis}_values_N80.npy
    Per-level standardised wind values, shape (n_times * n_levels, n_nodes),
    dtype float32. Row ordering interleaves levels within each time step:
    [t0_lev0, t0_lev1, ..., t0_levN, t1_lev0, ...].
inputs/mean_vwind_3d_{reanalysis}.npy, inputs/std_vwind_3d_{reanalysis}.npy
    Per-level (n_levels, n_nodes) mean/std, saved only when `reanalysis` uses
    its own stats (i.e. is not borrowing another reanalysis's stats).
inputs/masks_{reanalysis}_orog.npy  (MERRA2/CESM2 only)
    Boolean mask (True = valid) that flags grid points where the globally
    standardised value is below 50, filtering out spurious sub-orography
    fill values.

Dependency
----------
If `reanalysis` is set up to borrow another reanalysis's stats (see
`associated_reanalysis`), that other reanalysis must already have had this
script run for it, so its mean_vwind_3d_*/std_vwind_3d_* files exist.
"""

#%%
import numpy as np
from scipy.interpolate import RegularGridInterpolator

#%%

reanalysis = "CESM2"#"MERRA2"
inputs = "inputs_vscaled_3d2" #"inputs"
epsilon = 0.1

# Which reanalysis's per-level stats to use for a given output file. Absent
# keys default to the reanalysis using its own (freshly computed) stats.
associated_reanalysis = {
    "ERA5_values_N80.npy": "ERA5",
    "JRA3Q_values_N80.npy": "JRA3Q",
    "MERRA2_values_N80.npy": "MERRA2",
    "JRA55_values_N80.npy": "JRA55",
    "NOAA_20CRv3_values_N80.npy": "NOAA_20CRv3",
    "CESM2_values_N80.npy": "CESM2",
}

data = np.load(f"{inputs}/meridional_wind_{reanalysis}_1979_2024_monthly_means.npy")
# Wrap longitude: duplicate the first column at lon+360 to close the periodic boundary
data = np.concatenate((data,data[:,:,:,0:1]),axis=-1)
n_levels = data.shape[1]

#%%
data_grid_lats = np.load(f"{inputs}/{reanalysis}_latitudes.npy")
data_grid_lons = np.load(f"{inputs}/{reanalysis}_longitudes.npy")
data_grid_lons = np.concatenate((data_grid_lons,data_grid_lons[0:1]+360.))

# %%
# Target: ERA5 N80 reduced Gaussian grid (35718 unstructured nodes)
grid_lats_N80 = np.load(f"{inputs}/grid_lats.npy")
grid_lons_N80 = np.load(f"{inputs}/grid_lons.npy")

#%%
# Interpolate each (time, level) slice from the regular source grid to N80 nodes
data_values = np.zeros((data.shape[0]*n_levels, len(grid_lats_N80)),dtype=np.float32)

i = 0
for t in range(data.shape[0]):
    print(t)
    for lev in range(n_levels):
        interp = RegularGridInterpolator((data_grid_lats, data_grid_lons), data[t, lev, :, :])
        points = np.array([grid_lats_N80, grid_lons_N80]).T
        data_values[i, :] = interp(points)
        i += 1

# %% MERRA2/CESM2 assign large fill values to grid points below orography; mask them
# out before training. Threshold is on the globally (not per-level) standardised scale.
if reanalysis == "MERRA2" or reanalysis == "CESM2":
    mean_v_wind = np.load(f"{inputs}/mean_vwind.npy")
    std_v_wind = np.load(f"{inputs}/std_vwind.npy")
    data_values_global_std = (data_values - mean_v_wind) / std_v_wind
    filter_orog = (data_values_global_std < 50)
    np.save(f"{inputs}/masks_{reanalysis}_orog.npy",filter_orog)

#%%
# Per-level stats and rescale (formerly rescale.py), computed directly from the
# physical interpolated values rather than round-tripping through a saved,
# globally-standardised file.
stats_reanalysis = associated_reanalysis.get(f"{reanalysis}_values_N80.npy", reanalysis)

if stats_reanalysis == reanalysis:
    n_nodes = data_values.shape[1]
    mean_vwind_3d = np.zeros((n_levels,n_nodes))
    std_vwind_3d = np.zeros((n_levels,n_nodes))

    data_values_filtered = data_values.copy()
    data_values_filtered[data_values_filtered > 10**3] = np.nan  # remove fill values

    for lev in range(n_levels):
        mean_vwind_3d[lev,:] = np.nanmean(data_values_filtered[lev::n_levels,:],axis=0)
        std_vwind_3d[lev,:] = np.maximum(np.nanstd(data_values_filtered[lev::n_levels,:],axis=0), epsilon)
        print(f"level {lev}: mean {np.nanmean(mean_vwind_3d[lev,:]):.4f}, std {np.nanmean(std_vwind_3d[lev,:]):.4f}, min std {np.nanmin(std_vwind_3d[lev,:]):.4f}")

    np.save(f"{inputs}/mean_vwind_3d_{reanalysis}.npy", mean_vwind_3d)
    np.save(f"{inputs}/std_vwind_3d_{reanalysis}.npy", std_vwind_3d)
else:
    mean_vwind_3d = np.load(f"{inputs}/mean_vwind_3d_{stats_reanalysis}.npy")
    std_vwind_3d = np.load(f"{inputs}/std_vwind_3d_{stats_reanalysis}.npy")

#%%
data_rescaled = np.zeros_like(data_values)
for lev in range(n_levels):
    data_rescaled[lev::n_levels,:] = (data_values[lev::n_levels,:] - mean_vwind_3d[lev,:]) / std_vwind_3d[lev,:]

np.save(f"{inputs}/{reanalysis}_values_N80.npy", data_rescaled)
