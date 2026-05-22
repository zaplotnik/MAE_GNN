
#%%import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
import pandas as pd
import os
print(os.getcwd())

# load ERA5 data
ds = xr.load_dataset("/shared/mari/zaplotnikz/masked_ae/data/data.grib", engine="cfgrib")
grid_lats = ds.latitude.values
grid_lons = ds.longitude.values
grid_levels = ds.isobaricInhPa.values
vwind = ds["v"].values
vwind2 = vwind.reshape(-1, vwind.shape[-1])
del(vwind)
print("File read successfully.")

# Perform standardization for all levels together
mean_vwind = vwind2.mean(axis=0, keepdims=True)
std_vwind = vwind2.std(axis=0, keepdims=True)

values =  (vwind2 - mean_vwind) / std_vwind
del(vwind2)
print("Standardization done.")


#%% save fields
np.save("values.npy",values)
np.save("grid_lats.npy",grid_lats)
np.save("grid_lons.npy",grid_lons)
np.save("grid_levels.npy",grid_levels)
np.save("mean_vwind.npy",mean_vwind)
np.save("std_vwind.npy",std_vwind)
np.save("dates_era5.npy",ds.time)
