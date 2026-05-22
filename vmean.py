#%%
import numpy as np

# Load your data
from pathlib import Path
BASE_PATH = Path("/shared/mari/zaplotnikz/masked_ae")
INPUTS = BASE_PATH / "inputs_vscaled_3d2"
OUTPUTS = BASE_PATH / "outputs"/"ERA5_v54"
REANALYSIS = "ERA5"
RECONSTRUCT = "ERA5"

# loa data
  # Shape: (14352, 35718)
Lin = False

if Lin:
    data= np.load(INPUTS / f"{REANALYSIS}_values_N80.npy")
    add="input"
else:
    data = np.load(OUTPUTS / f"{RECONSTRUCT}_vwind_reconstructed_basedon_{REANALYSIS}_mapping.npy")
    add = "output"

mean_vwind = np.load(INPUTS / f"mean_vwind_3d_{REANALYSIS}.npy")
std_vwind = np.load(INPUTS / f"std_vwind_3d_{REANALYSIS}.npy")
grid_lats = np.load(INPUTS / "grid_lats.npy")  # Shape: (35718,)
grid_levels = np.load(INPUTS / "grid_levels.npy")  # Shape: (13,)

# Constants
LEVELS = 13
SAMPLES_PER_MONTH = 2  # 00Z and 12Z
YEARS = 46  # 1979-2024

# destandardise inputs
if Lin:
    for i in range(LEVELS):
        data[i::LEVELS,:] = data[i::LEVELS,:] * std_vwind[i,:] + mean_vwind[i,:]

# Define latitude bounds
lat_min = 6.0
lat_max = 31.0

# Find grid points within the latitude band
lat_mask = (grid_lats >= lat_min) & (grid_lats <= lat_max)
n_points_in_band = np.sum(lat_mask)

print(f"Reconstruction {RECONSTRUCT} from {REANALYSIS}")
print(f"Number of grid points between {lat_min}°N and {lat_max}°N: {n_points_in_band}")

# Initialize array to store mean meridional wind for each level
mean_wind_per_level = np.zeros(LEVELS)

# Loop through each vertical level
for level_idx in range(LEVELS):
    if Lin:
        print(data.shape)
        # Extract all time instances for this level
        # Level pattern repeats every LEVELS rows
        level_data_indices = np.arange(level_idx, data.shape[0], LEVELS)
        
        # Extract data for this level (all times)
        level_data = data[level_data_indices, :]  # Shape: (n_times, 35718)

        # Apply latitude mask and compute mean
        level_data_in_band = level_data[:, lat_mask]  # Shape: (n_times, n_points_in_band)
        
        # Compute mean over all times and all grid points in the band
        mean_wind_per_level[level_idx] = np.mean(level_data_in_band)
    else:
        print(data.shape)
        mean_wind_per_level[level_idx] = data[:,level_idx,lat_mask].mean()
    print(f"Level {grid_levels[level_idx]:.0f} hPa: Mean meridional wind = {mean_wind_per_level[level_idx]:.4f}")

# Save results
if Lin:
    np.save(OUTPUTS / f'mean_meridional_wind_per_level_{REANALYSIS}{add}.npy', mean_wind_per_level)
else:
    np.save(OUTPUTS / f'mean_meridional_wind_per_level_{RECONSTRUCT}from{REANALYSIS}{add}.npy', mean_wind_per_level)

# Compute stream function using vertical integration
# Integrate from top to bottom (accumulate from low pressure to high pressure)


# grid_levels = np.concatenate(([1013.25],grid_levels, [0]))
# mean_wind_per_level = np.concatenate(([mean_wind_per_level[0]],mean_wind_per_level,[0])) 
stream_function = np.zeros(len(grid_levels))
# Integrate from top of atmosphere downward
for i in range(len(grid_levels) - 1, 0, -1):
    dp = grid_levels[i-1] - grid_levels[i]  # pressure difference (positive)
    v_avg = (mean_wind_per_level[i] + mean_wind_per_level[i-1]) / 2  # average wind between levels

    # Accumulate stream function
    stream_function[i-1] = stream_function[i] + v_avg * dp
    print(f"Level {grid_levels[i-1]:.0f} hPa: Stream function = {stream_function[i-1]:.4f}")

if Lin:
    np.save(OUTPUTS / f'stream_function_{REANALYSIS}{add}.npy', stream_function)
else:
    np.save(OUTPUTS / f'stream_function_{RECONSTRUCT}from{REANALYSIS}{add}.npy', stream_function)


#%% compute rather 2d lat-pressure array

all_lats = np.unique(grid_lats)

if Lin:
    vwind_2d = np.zeros((data.shape[0]//LEVELS, LEVELS, len(all_lats)))  # Shape: (n_times, LEVELS, 35718)
else:
    vwind_2d = data.reshape((data.shape[0], LEVELS, len(all_lats)))  # Shape: (n_times, LEVELS, 35718)

for level_idx in range(LEVELS):
    if Lin:
        # Extract all time instances for this level
        # Level pattern repeats every LEVELS rows
        level_data_indices = np.arange(level_idx, data.shape[0], LEVELS)
        
        # Extract data for this level (all times)
        level_data = data[level_data_indices, :]  # Shape: (n_times, 35718)
        
        for lat_idx, lat in enumerate(all_lats):
            lat_mask_2d = (grid_lats == lat)
            if np.sum(lat_mask_2d) == 0:
                continue
            vwind_2d[:, level_idx, lat_idx] = np.mean(level_data[:, lat_mask_2d], axis=1)
        
    else:
        for lat_idx, lat in enumerate(all_lats):
            lat_mask_2d = (grid_lats == lat)
            if np.sum(lat_mask_2d) == 0:
                continue
            vwind_2d[:, level_idx, lat_idx] = np.mean(data[:, level_idx, lat_mask_2d], axis=1)

# %%
stream_in = np.load(OUTPUTS / f"stream_function_{REANALYSIS}input.npy")
stream_out = np.load(OUTPUTS / f"stream_function_{RECONSTRUCT}from{REANALYSIS}output.npy")
stream_rad = np.load(OUTPUTS / f"stream_function_radiosondefrom{REANALYSIS}output.npy")
import matplotlib.pyplot as plt
plt.plot(stream_in,grid_levels,label=f"{REANALYSIS} input")
plt.plot(stream_out,grid_levels,label=f"{RECONSTRUCT}from{REANALYSIS} output")
plt.plot(stream_rad,grid_levels,label=f"radiosonde from{REANALYSIS} output")
plt.gca().invert_yaxis()
plt.legend()
# %%
v_in = np.load(OUTPUTS / f"mean_meridional_wind_per_level_{REANALYSIS}input.npy")
v_out = np.load(OUTPUTS / f"mean_meridional_wind_per_level_{RECONSTRUCT}from{REANALYSIS}output.npy")
v_rad = np.load(OUTPUTS / f"mean_meridional_wind_per_level_radiosondefrom{REANALYSIS}output.npy")
import matplotlib.pyplot as plt
plt.plot(v_in,grid_levels,label=f"{REANALYSIS} input")
plt.plot(v_out,grid_levels,label=f"{RECONSTRUCT}from{REANALYSIS} output")
plt.plot(v_rad,grid_levels,label=f"radiosonde from{REANALYSIS} output")
plt.gca().invert_yaxis()
plt.legend()
# %%
plt.figure(figsize=(10, 6))
mean_vwind_2d = np.mean(vwind_2d, axis=0)  # average over time
plt.contourf(all_lats, grid_levels, mean_vwind_2d, levels=20, cmap='RdBu_r')
plt.colorbar(label='Meridional wind (m/s)')
plt.gca().invert_yaxis()
plt.xlabel('Latitude')
plt.ylabel('Pressure (hPa)')
plt.title('Time-mean meridional wind')
plt.contourf()
# %%
