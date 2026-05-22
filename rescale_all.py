# All reanalyses are pooled together first, and a single global mean/std is computed 
# from that combined dataset. Every dataset — regardless of which reanalysis it came 
# from — is then normalized by these shared statistics. Inter-reanalysis biases are 
# preserved in the normalized values.
# It asks: how unusual is this value relative to the multi-reanalysis ensemble climate?

#%%
rescale = "3d4"
epsilon = 0.1

import numpy as np
from pathlib import Path
BASE_PATH = Path("/shared/mari/zaplotnikz/masked_ae")
INPUTS_VSCALED = BASE_PATH / f"inputs_vscaled_{rescale}" 
INPUTS = BASE_PATH / "inputs" 

mean_vwind = np.load(INPUTS / "mean_vwind.npy")
std_vwind = np.load(INPUTS / "std_vwind.npy")

n_levels = 13
n_nodes = mean_vwind.shape[1]
mean_vwind_3d = np.zeros((n_levels,n_nodes))
std_vwind_3d = np.zeros((n_levels,n_nodes))


#%% compute first the mean and std for each reanalysis
# Create a dictionary mapping reanalysis names to their non-zero data periods in terms of array indices

associated_years = {
    "ERA5": [1979,2024],
    "JRA55": [1979,2023],
    "MERRA2": [1980,2024],
    "NOAA_20CRv3": [1979,2015],
    "JRA3Q": [1979,2024]
}
inst_per_year = 2*12*13  # 2 times per day, 12 months, 13 levels
# List to store values from all reanalyses
all_values = []

for reanalysis, years in associated_years.items():
    start_idx = (years[0] - 1979) * inst_per_year
    end_idx = (years[1] - 1979 + 1) * inst_per_year
    start_idx = max(0, start_idx)
    end_idx = min(14352, end_idx)

    print(reanalysis, start_idx, end_idx)
    values_N80 = np.load(INPUTS / f"{reanalysis}_values_N80.npy") * std_vwind + mean_vwind
    values_N80[values_N80 > 10**3] = np.nan  # remove fill values (e.g. MERA2)
    values_N80 = values_N80[start_idx:end_idx, :]
    
    all_values.append(values_N80)

# Concatenate all values along the time dimension (axis 0)
concatenated_values_N80 = np.concatenate(all_values, axis=0)
print(concatenated_values_N80.shape)

mean_vwind_3d = np.zeros((n_levels,n_nodes))
std_vwind_3d = np.zeros((n_levels,n_nodes))
for i in range(n_levels):
    mean_vwind_3d[i,:] = np.nanmean(concatenated_values_N80[i::n_levels,:],axis=0)
    std_vwind_3d[i,:] = np.maximum(np.nanstd(concatenated_values_N80[i::n_levels,:],axis=0), epsilon)
    print(f"level {i}: mean {np.nanmean(mean_vwind_3d[i,:]):.4f}, std {np.nanmean(std_vwind_3d[i,:]):.4f}, std min {np.nanmin(std_vwind_3d[i,:]):.4f}")

np.save(INPUTS_VSCALED / f"mean_vwind_3d.npy", mean_vwind_3d)
np.save(INPUTS_VSCALED / f"std_vwind_3d.npy", std_vwind_3d)

# data_to_rescale = ["ERA5_values_N80.npy"]
data_to_rescale = ["ERA5_an_values.npy", "ERA5_fg_values.npy","ERA5_values_N80.npy",\
                   "ERA6_an_values.npy", "JRA3Q_an_values.npy", "JRA3Q_values_N80.npy",\
                    "MERRA2_an_values.npy", "MERRA2_values_N80.npy",\
                    "JRA55_an_values.npy", "JRA55_values_N80.npy",\
                    "NOAA_20CRv3_an_values.npy", "NOAA_20CRv3_values_N80.npy","radiosonde_values.npy"]

for file in data_to_rescale:
    print(file)
    data = np.load(INPUTS / file) * std_vwind + mean_vwind
    data_rescaled = np.zeros_like(data)
    
    for i in range(n_levels):
        data_rescaled[i::n_levels,:] = (data[i::n_levels,:] - mean_vwind_3d[i,:]) / std_vwind_3d[i,:]
    np.save(INPUTS_VSCALED / file, data_rescaled)