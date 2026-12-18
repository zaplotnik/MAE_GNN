# Each dataset is normalized using statistics computed from its own reanalysis. 
# A JRA55 file gets normalized by JRA55's mean/std; a MERRA2 file by MERRA2's mean/std.
# This means each reanalysis is centered on its own climatology, so inter-reanalysis 
# biases (systematic differences in the mean state) are removed before the data 
# enters the model.
# It asks: how unusual is this value relative to that reanalysis's own climate?

#%%
rescale = "3d2"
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
reanalyses = ["CESM2"]
# reanalyses = ["ERA5","JRA55", "MERRA2", "NOAA_20CRv3", "JRA3Q"]
# reanalyses = ["ERA5"]
for reanalysis in reanalyses:
    print(reanalysis)
    values_N80 = np.load(INPUTS / f"{reanalysis}_values_N80.npy") * std_vwind + mean_vwind
    values_N80[values_N80 > 10**3] = np.nan  # remove fill values
    for i in range(n_levels):
        mean_vwind_3d[i,:] = np.nanmean(values_N80[i::n_levels,:],axis=0)
        std_vwind_3d[i,:] = np.maximum(np.nanstd(values_N80[i::n_levels,:],axis=0), epsilon)
        print(f"level {i}: mean {np.nanmean(mean_vwind_3d[i,:]):.4f}, std {np.nanmean(std_vwind_3d[i,:]):.4f}, minstd {np.nanmin(std_vwind_3d[i,:]):.4f}")

    np.save(INPUTS_VSCALED / f"mean_vwind_3d_{reanalysis}.npy", mean_vwind_3d)
    np.save(INPUTS_VSCALED / f"std_vwind_3d_{reanalysis}.npy", std_vwind_3d)

#%%
# data_to_rescale = ["radiosonde_values.npy"]
# data_to_rescale = ["ERA5_an_values.npy", "ERA5_fg_values.npy","ERA5_values_N80.npy","radiosonde_values.npy"]
data_to_rescale = ["CESM2_an_values.npy", "CESM2_values_N80.npy"]
# data_to_rescale = ["ERA6_an_values.npy", "JRA3Q_an_values.npy", "JRA3Q_values_N80.npy",\
#                     "MERRA2_an_values.npy", "MERRA2_values_N80.npy",\
#                     "JRA55_an_values.npy", "JRA55_values_N80.npy",\
#                     "NOAA_20CRv3_an_values.npy", "NOAA_20CRv3_values_N80.npy"]
# data_to_rescale = ["ERA5_an_values.npy", "ERA5_fg_values.npy","ERA5_values_N80.npy",\
#                    "ERA6_an_values.npy", "JRA3Q_an_values.npy", "JRA3Q_values_N80.npy",\
#                     "MERRA2_an_values.npy", "MERRA2_values_N80.npy",\
#                     "JRA55_an_values.npy", "JRA55_values_N80.npy",\
#                     "NOAA_20CRv3_an_values.npy", "NOAA_20CRv3_values_N80.npy","radiosonde_values.npy"]
                    # "radiosonde_values_ERA5.npy",\
                    #     "radiosonde_values_JRA3Q.npy","radiosonde_values_MERRA2.npy","radiosonde_values_JRA55.npy",\
                    #     "radiosonde_values_NOAA_20CRv3.npy"]
associated_reanalysis = {
    "ERA5_an_values.npy": "ERA5",
    "ERA5_fg_values.npy": "ERA5",
    "ERA5_values_N80.npy": "ERA5",
    "ERA6_an_values.npy": "ERA5",  # assuming ERA6 uses ERA5 stats
    "JRA3Q_an_values.npy": "JRA3Q",
    "JRA3Q_values_N80.npy": "JRA3Q",
    "MERRA2_an_values.npy": "MERRA2",
    "MERRA2_values_N80.npy": "MERRA2",
    "JRA55_an_values.npy": "JRA55",
    "JRA55_values_N80.npy": "JRA55",
    "NOAA_20CRv3_an_values.npy": "NOAA_20CRv3",
    "NOAA_20CRv3_values_N80.npy": "NOAA_20CRv3",
    "radiosonde_values.npy": "ERA5",  # default reanalysis for radiosonde
    "CESM2_an_values.npy": "CESM2",
    "CESM2_values_N80.npy": "CESM2"
}

for file in data_to_rescale:
    print(file)
    data = np.load(INPUTS / file) * std_vwind + mean_vwind
    data_rescaled = np.zeros_like(data)
    reanalysis = associated_reanalysis[file]
    mean_vwind_3d = np.load(INPUTS_VSCALED / f"mean_vwind_3d_{reanalysis}.npy")
    std_vwind_3d = np.load(INPUTS_VSCALED / f"std_vwind_3d_{reanalysis}.npy")
    for i in range(n_levels):
        data_rescaled[i::n_levels,:] = (data[i::n_levels,:] - mean_vwind_3d[i,:]) / std_vwind_3d[i,:]
    np.save(INPUTS_VSCALED / file, data_rescaled)
# %%
