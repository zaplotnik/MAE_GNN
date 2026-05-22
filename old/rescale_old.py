#%%
rescale = "3d"  # "3d" or "1d" or "3d_mod"
epsilon = 0.5

import numpy as np
from pathlib import Path
BASE_PATH = Path("/shared/mari/zaplotnikz/masked_ae")
INPUTS_VSCALED = BASE_PATH / f"inputs_vscaled_{rescale}" 
INPUTS = BASE_PATH / "inputs" 

mean_vwind = np.load(INPUTS / "mean_vwind.npy")
std_vwind = np.load(INPUTS / "std_vwind.npy")

n_levels = 13

if rescale == "1d":
    mean_vwind_1d = np.zeros(n_levels)
    std_vwind_1d = np.zeros(n_levels)
elif rescale == "3d" or rescale == "3d_mod":
    n_nodes = mean_vwind.shape[1]
    mean_vwind_3d = np.zeros((n_levels,n_nodes))
    std_vwind_3d = np.zeros((n_levels,n_nodes))


#%% compute first the mean and std for each level
ERA5_values_N80 = np.load(INPUTS / "ERA5_values_N80.npy") * std_vwind + mean_vwind
for i in range(n_levels):
    if rescale == "1d":
        mean_vwind_1d[i] = np.mean(ERA5_values_N80[i::n_levels,:])
        std_vwind_1d[i] = np.std(ERA5_values_N80[i::n_levels,:])
        print(f"level {i}: mean {mean_vwind_1d[i]:.4f}, std {std_vwind_1d[i]:.4f}")
    elif rescale == "3d":
        mean_vwind_3d[i,:] = np.mean(ERA5_values_N80[i::n_levels,:],axis=0)
        std_vwind_3d[i,:] = np.std(ERA5_values_N80[i::n_levels,:],axis=0)
        print(f"level {i}: mean {mean_vwind_3d[i,:].mean():.4f}, std {std_vwind_3d[i,:].mean():.4f}")
    elif rescale == "3d_mod":
        mean_vwind_3d[i,:] = np.mean(ERA5_values_N80[i::n_levels,:],axis=0)
        std_vwind_3d[i,:] = np.maximum(np.std(ERA5_values_N80[i::n_levels,:],axis=0), epsilon)
        print(f"level {i}: mean {mean_vwind_3d[i,:].mean():.4f}, std {std_vwind_3d[i,:].mean():.4f}, std {std_vwind_3d[i,:].min():.4f}")

if rescale == "1d":
    np.save(INPUTS_VSCALED / "mean_vwind_1d.npy", mean_vwind_1d)
    np.save(INPUTS_VSCALED / "std_vwind_1d.npy", std_vwind_1d)
elif rescale == "3d" or rescale == "3d_mod":
    np.save(INPUTS_VSCALED / "mean_vwind_3d.npy", mean_vwind_3d)
    np.save(INPUTS_VSCALED / "std_vwind_3d.npy", std_vwind_3d)   
    

#%% rescale all data
import numpy as np
if rescale == "1d":
    mean_vwind_1d = np.load(INPUTS_VSCALED / "mean_vwind_1d.npy")
    std_vwind_1d = np.load(INPUTS_VSCALED / "std_vwind_1d.npy")
elif rescale == "3d" or rescale == "3d_mod":
    mean_vwind_3d = np.load(INPUTS_VSCALED / "mean_vwind_3d.npy")
    std_vwind_3d = np.load(INPUTS_VSCALED / "std_vwind_3d.npy")

data_to_rescale = ["JRA55_values_N80.npy"]
# data_to_rescale = ["ERA5_an_values.npy", "ERA5_fg_values.npy","ERA5_values_N80.npy",\
#                    "ERA6_an_values.npy", "JRA3Q_an_values.npy", "JRA3Q_values_N80.npy",\
#                     "MERRA2_an_values.npy", "MERRA2_values_N80.npy",\
#                     "JRA55_an_values.npy", "JRA55_values_N80.npy",\
#                     "NOAA_20CRv3_an_values.npy", "NOAA_20CRv3_values_N80.npy","radiosonde_values.npy"]

for file in data_to_rescale:
    print(file)
    data = np.load(INPUTS / file) * std_vwind + mean_vwind
    data_rescaled = np.zeros_like(data)
    if rescale == "1d":
        for i in range(n_levels):
            data_rescaled[i::n_levels,:] = (data[i::n_levels,:] - mean_vwind_1d[i]) / std_vwind_1d[i]
    elif rescale == "3d" or rescale == "3d_mod":
        for i in range(n_levels):
            mean_vwind_3d[i,:] = np.mean(data[i::n_levels,:],axis=0)
            std_vwind_3d[i,:] = np.std(data[i::n_levels,:],axis=0)
            data_rescaled[i::n_levels,:] = (data[i::n_levels,:] - mean_vwind_3d[i,:]) / std_vwind_3d[i,:]
    np.save(INPUTS_VSCALED / file, data_rescaled)