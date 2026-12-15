#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import time
from time import ctime
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors
import matplotlib.cm as cm
import cartopy
import cartopy.crs as ccrs
from scipy import stats
import pandas as pd
from netCDF4 import Dataset as NetCDFFile
import pymannkendall as mk
import gc
import sys

t1 = time.time()

print("Start of reading, computation and plotting data: "+ctime())

variable = "meridional_wind"
distribution = False
land_sea_mask = False
#reanalysis_mapping = sys.argv[1]
#version = sys.argv[2]
reanalysis_mapping = "ERA5" # "JRA3Q", "JRA55", "MERRA2", "NOAA_20CRv3"
version = "XX"

source = "/PATH/TO/SOURCE/"
inputs = "PATH/TO/INPUTS"           # relative to source
outputs = "PATH/TO/OUTPUTS"         # relative to source

# Load your data
grid_lats = np.load("additional_files/grid_lats.npy")  # Shape: (35718,)
grid_lons = np.load("additional_files/grid_lons.npy")  # Shape: (35718,)
grid_levels = np.load("additional_files/grid_levels.npy")  # Shape: (13,)

print(grid_lats)
print(grid_lons)
print(grid_levels)

grid_lons_0 = np.where(grid_lons >= 180, grid_lons-360, grid_lons)
print(grid_lons_0)
grid_levels_mod = grid_levels[::-1]
print(grid_levels_mod)

# Shape: (14352, 35718)
data_ai_orig_ERA5 = np.load("ERA5_analysis_increments_values_N80.npy")
data_fg_orig_ERA5 = np.load("ERA5_background_values_N80.npy")
data_an_orig_ERA5 = np.load("ERA5_values_N80.npy")
#data_an_orig_ERA5 = np.load("ERA5_analysis_values_N80.npy")
#data_an_orig_JRA3Q_mod = np.load("JRA3Q_values_N80.npy")
data_an_orig_JRA3Q = np.load("JRA3Q_analysis_values_N80.npy")
#data_an_orig_JRA55_mod = np.load("JRA55_values_N80.npy")
data_an_orig_JRA55 = np.load("JRA55_analysis_values_N80.npy")
#data_an_orig_MERRA2_mod = np.load("MERRA2_values_N80.npy")
data_an_orig_MERRA2 = np.load("MERRA2_analysis_values_N80.npy")
#data_an_orig_NOAA_mod = np.load("NOAA_20CRv3_values_N80.npy")
data_an_orig_NOAA = np.load("NOAA_20CRv3_analysis_values_N80.npy")

# Shape: (1104, 13, 35718)
data_an_recon_ERA5 = np.load(source+outputs+"/"+reanalysis_mapping+"_v"+version+"/ERA5_vwind_reconstructed_basedon_"+reanalysis_mapping+"_mapping.npy")
data_fg_recon_ERA5 = np.load(source+outputs+"/"+reanalysis_mapping+"_v"+version+"/ERA5_fg_vwind_reconstructed_basedon_"+reanalysis_mapping+"_mapping.npy")
data_fgdep_recon_ERA5 = np.load(source+outputs+"/"+reanalysis_mapping+"_v"+version+"/ERA5_fgdep_vwind_reconstructed_basedon_"+reanalysis_mapping+"_mapping.npy")
data_ai_recon_ERA5 = np.load(source+outputs+"/"+reanalysis_mapping+"_v"+version+"/ERA5_ai_vwind_reconstructed_basedon_"+reanalysis_mapping+"_mapping.npy")
data_an_recon_JRA3Q = np.load(source+outputs+"/"+reanalysis_mapping+"_v"+version+"/JRA3Q_vwind_reconstructed_basedon_"+reanalysis_mapping+"_mapping.npy")
data_an_recon_JRA55 = np.load(source+outputs+"/"+reanalysis_mapping+"_v"+version+"/JRA55_vwind_reconstructed_basedon_"+reanalysis_mapping+"_mapping.npy")
data_an_recon_MERRA2 = np.load(source+outputs+"/"+reanalysis_mapping+"_v"+version+"/MERRA2_vwind_reconstructed_basedon_"+reanalysis_mapping+"_mapping.npy")
data_an_recon_NOAA = np.load(source+outputs+"/"+reanalysis_mapping+"_v"+version+"/NOAA_20CRv3_vwind_reconstructed_basedon_"+reanalysis_mapping+"_mapping.npy")
data_an_recon_radiosondes = np.load(source+outputs+"/"+reanalysis_mapping+"_v"+version+"/radiosonde_vwind_reconstructed_basedon_"+reanalysis_mapping+"_mapping.npy")

mean_vwind_ERA5 = np.load("additional_files/mean_vwind_3d_ERA5.npy")
mean_vwind_JRA3Q = np.load("additional_files/mean_vwind_3d_JRA3Q.npy")
mean_vwind_JRA55 = np.load("additional_files/mean_vwind_3d_JRA55.npy")
mean_vwind_MERRA2 = np.load("additional_files/mean_vwind_3d_MERRA2.npy")
mean_vwind_NOAA = np.load("additional_files/mean_vwind_3d_NOAA_20CRv3.npy")
std_vwind_ERA5 = np.load("additional_files/std_vwind_3d_ERA5.npy")
std_vwind_JRA3Q = np.load("additional_files/std_vwind_3d_JRA3Q.npy")
std_vwind_JRA55 = np.load("additional_files/std_vwind_3d_JRA55.npy")
std_vwind_MERRA2 = np.load("additional_files/std_vwind_3d_MERRA2.npy")
std_vwind_NOAA = np.load("additional_files/std_vwind_3d_NOAA_20CRv3.npy")

# Specify the directory name
directory_name = reanalysis_mapping+"_trained_v"+version

# Create the directory
if not os.path.exists(directory_name):
    try:
        os.mkdir(directory_name)
        print(f"Directory '{directory_name}' created successfully.")
    except PermissionError:
        print(f"Permission denied: Unable to create '{directory_name}'.")
        raise
    except Exception as e:
        print(f"An error occurred: {e}")
        raise
else:
    print(f"Directory '{directory_name}' already exists.")

years = [1979+i for i in range(46)]
num_months = 12
samples_per_month = 2
levels = len(grid_levels)

# destandardise inputs
for i in range(levels):
    data_ai_orig_ERA5[i::levels, :] = data_ai_orig_ERA5[i::levels, :]# * std_vwind_ERA5[i, :] + mean_vwind_ERA5[i, :]
    data_fg_orig_ERA5[i::levels, :] = data_fg_orig_ERA5[i::levels, :]# * std_vwind_ERA5[i, :] + mean_vwind_ERA5[i, :]
    data_an_orig_ERA5[i::levels, :] = data_an_orig_ERA5[i::levels, :] * std_vwind_ERA5[i, :] + mean_vwind_ERA5[i, :]
    data_an_orig_JRA3Q[i::levels, :] = data_an_orig_JRA3Q[i::levels, :] * std_vwind_JRA3Q[i, :] + mean_vwind_JRA3Q[i, :]
    data_an_orig_JRA55[i::levels, :] = data_an_orig_JRA55[i::levels, :] * std_vwind_JRA55[i, :] + mean_vwind_JRA55[i, :]
    data_an_orig_MERRA2[i::levels, :] = data_an_orig_MERRA2[i::levels, :] * std_vwind_MERRA2[i, :] + mean_vwind_MERRA2[i, :]
    data_an_orig_NOAA[i::levels, :] = data_an_orig_NOAA[i::levels, :] * std_vwind_NOAA[i, :] + mean_vwind_NOAA[i, :]

mer_wind_ai_orig_ERA5 = np.zeros((len(years), num_months, samples_per_month, len(grid_levels), len(grid_lats)), dtype=np.float32)
mer_wind_fg_orig_ERA5 = np.zeros((len(years), num_months, samples_per_month, len(grid_levels), len(grid_lats)), dtype=np.float32)
mer_wind_an_orig_ERA5 = np.zeros((len(years), num_months, samples_per_month, len(grid_levels), len(grid_lats)), dtype=np.float32)
mer_wind_an_orig_JRA3Q = np.zeros((len(years), num_months, samples_per_month, len(grid_levels), len(grid_lats)), dtype=np.float32)
mer_wind_an_orig_JRA55 = np.zeros((len(years), num_months, samples_per_month, len(grid_levels), len(grid_lats)), dtype=np.float32)
mer_wind_an_orig_MERRA2 = np.zeros((len(years), num_months, samples_per_month, len(grid_levels), len(grid_lats)), dtype=np.float32)
mer_wind_an_orig_NOAA = np.zeros((len(years), num_months, samples_per_month, len(grid_levels), len(grid_lats)), dtype=np.float32)

for n in range(len(data_an_orig_ERA5)):
    mer_wind_ai_orig_ERA5[int(n/(num_months*samples_per_month*levels)), int(int(n/(2*levels)) % num_months), int(int(n/levels) % 2), int(n % levels), :] = data_ai_orig_ERA5[n, :]
    mer_wind_fg_orig_ERA5[int(n/(num_months*samples_per_month*levels)), int(int(n/(2*levels)) % num_months), int(int(n/levels) % 2), int(n % levels), :] = data_fg_orig_ERA5[n, :]
    mer_wind_an_orig_ERA5[int(n/(num_months*samples_per_month*levels)), int(int(n/(2*levels)) % num_months), int(int(n/levels) % 2), int(n % levels), :] = data_an_orig_ERA5[n, :]
    mer_wind_an_orig_JRA3Q[int(n/(num_months*samples_per_month*levels)), int(int(n/(2*levels)) % num_months), int(int(n/levels) % 2), int(n % levels), :] = data_an_orig_JRA3Q[n, :]
    mer_wind_an_orig_JRA55[int(n/(num_months*samples_per_month*levels)), int(int(n/(2*levels)) % num_months), int(int(n/levels) % 2), int(n % levels), :] = data_an_orig_JRA55[n, :]
    mer_wind_an_orig_MERRA2[int(n/(num_months*samples_per_month*levels)), int(int(n/(2*levels)) % num_months), int(int(n/levels) % 2), int(n % levels), :] = data_an_orig_MERRA2[n, :]
    mer_wind_an_orig_NOAA[int(n/(num_months*samples_per_month*levels)), int(int(n/(2*levels)) % num_months), int(int(n/levels) % 2), int(n % levels), :] = data_an_orig_NOAA[n, :]

    mer_wind_an_merra2 = np.where(data_an_orig_MERRA2[n, :] > 100., np.nan, mer_wind_an_orig_MERRA2[int(n/(num_months*samples_per_month*levels)), int(int(n/(2*levels)) % num_months), int(int(n/levels) % 2), int(n % levels), :])

    mer_wind_an_orig_MERRA2[int(n/(num_months*samples_per_month*levels)), int(int(n/(2*levels)) % num_months), int(int(n/levels) % 2), int(n % levels), :] = mer_wind_an_merra2[:]

mer_wind_an_recon_ERA5 = np.zeros((len(years), num_months, samples_per_month, len(grid_levels), len(grid_lats)), dtype=np.float32)
mer_wind_fg_recon_ERA5 = np.zeros((len(years), num_months, samples_per_month, len(grid_levels), len(grid_lats)), dtype=np.float32)
mer_wind_fgdep_recon_ERA5 = np.zeros((len(years), num_months, samples_per_month, len(grid_levels), len(grid_lats)), dtype=np.float32)
mer_wind_ai_recon_ERA5 = np.zeros((len(years), num_months, samples_per_month, len(grid_levels), len(grid_lats)), dtype=np.float32)
mer_wind_an_recon_JRA3Q = np.zeros((len(years), num_months, samples_per_month, len(grid_levels), len(grid_lats)), dtype=np.float32)
mer_wind_an_recon_JRA55 = np.zeros((len(years), num_months, samples_per_month, len(grid_levels), len(grid_lats)), dtype=np.float32)
mer_wind_an_recon_MERRA2 = np.zeros((len(years), num_months, samples_per_month, len(grid_levels), len(grid_lats)), dtype=np.float32)
mer_wind_an_recon_NOAA = np.zeros((len(years), num_months, samples_per_month, len(grid_levels), len(grid_lats)), dtype=np.float32)
mer_wind_an_recon_radiosondes = np.zeros((len(years), num_months, samples_per_month, len(grid_levels), len(grid_lats)), dtype=np.float32)

for n in range(len(data_an_recon_ERA5)):
    for k in range(len(grid_levels)):
        mer_wind_an_recon_ERA5[int(n/(num_months*samples_per_month)), int(int(n/2) % num_months), int(n % 2), k, :] = data_an_recon_ERA5[n, k, :]
        mer_wind_fg_recon_ERA5[int(n/(num_months*samples_per_month)), int(int(n/2) % num_months), int(n % 2), k, :] = data_fg_recon_ERA5[n, k, :]
        mer_wind_fgdep_recon_ERA5[int(n/(num_months*samples_per_month)), int(int(n/2) % num_months), int(n % 2), k, :] = data_fgdep_recon_ERA5[n, k, :]
        mer_wind_ai_recon_ERA5[int(n/(num_months*samples_per_month)), int(int(n/2) % num_months), int(n % 2), k, :] = data_ai_recon_ERA5[n, k, :]
        mer_wind_an_recon_JRA3Q[int(n/(num_months*samples_per_month)), int(int(n/2) % num_months), int(n % 2), k, :] = data_an_recon_JRA3Q[n, k, :]
        mer_wind_an_recon_JRA55[int(n/(num_months*samples_per_month)), int(int(n/2) % num_months), int(n % 2), k, :] = data_an_recon_JRA55[n, k, :]
        mer_wind_an_recon_MERRA2[int(n/(num_months*samples_per_month)), int(int(n/2) % num_months), int(n % 2), k, :] = data_an_recon_MERRA2[n, k, :]
        mer_wind_an_recon_NOAA[int(n/(num_months*samples_per_month)), int(int(n/2) % num_months), int(n % 2), k, :] = data_an_recon_NOAA[n, k, :]
        mer_wind_an_recon_radiosondes[int(n/(num_months*samples_per_month)), int(int(n/2) % num_months), int(n % 2), k, :] = data_an_recon_radiosondes[n, k, :]

        mer_wind_an_merra2 = np.where(data_an_orig_MERRA2[n*levels+k, :] > 100., np.nan, mer_wind_an_recon_MERRA2[int(n/(num_months*samples_per_month)), int(int(n/2) % num_months), int(n % 2), k, :])

        mer_wind_an_recon_MERRA2[int(n/(num_months*samples_per_month)), int(int(n/2) % num_months), int(n % 2), k, :] = mer_wind_an_merra2[:]
        if reanalysis_mapping == "MERRA2" or reanalysis_mapping == "CESM2":
            mer_wind_an_era5 = np.where(data_an_orig_MERRA2[n*levels+k, :] > 100., np.nan, mer_wind_an_recon_ERA5[int(n/(num_months*samples_per_month)), int(int(n/2) % num_months), int(n % 2), k, :])
            mer_wind_fg_era5 = np.where(data_an_orig_MERRA2[n*levels+k, :] > 100., np.nan, mer_wind_fg_recon_ERA5[int(n/(num_months*samples_per_month)), int(int(n/2) % num_months), int(n % 2), k, :])
            mer_wind_fgdep_era5 = np.where(data_an_orig_MERRA2[n*levels+k, :] > 100., np.nan, mer_wind_fgdep_recon_ERA5[int(n/(num_months*samples_per_month)), int(int(n/2) % num_months), int(n % 2), k, :])
            mer_wind_ai_era5 = np.where(data_an_orig_MERRA2[n*levels+k, :] > 100., np.nan, mer_wind_ai_recon_ERA5[int(n/(num_months*samples_per_month)), int(int(n/2) % num_months), int(n % 2), k, :])
            mer_wind_an_jra3q = np.where(data_an_orig_MERRA2[n*levels+k, :] > 100., np.nan, mer_wind_an_recon_JRA3Q[int(n/(num_months*samples_per_month)), int(int(n/2) % num_months), int(n % 2), k, :])
            mer_wind_an_jra55 = np.where(data_an_orig_MERRA2[n*levels+k, :] > 100., np.nan, mer_wind_an_recon_JRA55[int(n/(num_months*samples_per_month)), int(int(n/2) % num_months), int(n % 2), k, :])
            mer_wind_an_noaa = np.where(data_an_orig_MERRA2[n*levels+k, :] > 100., np.nan, mer_wind_an_recon_NOAA[int(n/(num_months*samples_per_month)), int(int(n/2) % num_months), int(n % 2), k, :])
            mer_wind_an_radiosondes = np.where(data_an_orig_MERRA2[n*levels+k, :] > 100., np.nan, mer_wind_an_recon_radiosondes[int(n/(num_months*samples_per_month)), int(int(n/2) % num_months), int(n % 2), k, :])
            
            mer_wind_an_recon_ERA5[int(n/(num_months*samples_per_month)), int(int(n/2) % num_months), int(n % 2), k, :] = mer_wind_an_era5[:]
            mer_wind_fg_recon_ERA5[int(n/(num_months*samples_per_month)), int(int(n/2) % num_months), int(n % 2), k, :] = mer_wind_fg_era5[:]
            mer_wind_fgdep_recon_ERA5[int(n/(num_months*samples_per_month)), int(int(n/2) % num_months), int(n % 2), k, :] = mer_wind_fgdep_era5[:]
            mer_wind_ai_recon_ERA5[int(n/(num_months*samples_per_month)), int(int(n/2) % num_months), int(n % 2), k, :] = mer_wind_ai_era5[:]
            mer_wind_an_recon_JRA3Q[int(n/(num_months*samples_per_month)), int(int(n/2) % num_months), int(n % 2), k, :] = mer_wind_an_jra3q[:]
            mer_wind_an_recon_JRA55[int(n/(num_months*samples_per_month)), int(int(n/2) % num_months), int(n % 2), k, :] = mer_wind_an_jra55[:]
            mer_wind_an_recon_NOAA[int(n/(num_months*samples_per_month)), int(int(n/2) % num_months), int(n % 2), k, :] = mer_wind_an_noaa[:]
            mer_wind_an_recon_radiosondes[int(n/(num_months*samples_per_month)), int(int(n/2) % num_months), int(n % 2), k, :] = mer_wind_an_radiosondes[:]

del data_an_orig_ERA5, data_an_orig_JRA3Q, data_an_orig_JRA55, data_an_orig_MERRA2, data_an_orig_NOAA
del data_an_recon_ERA5, data_fg_recon_ERA5, data_fgdep_recon_ERA5, data_ai_recon_ERA5, data_an_recon_JRA3Q, data_an_recon_JRA55, data_an_recon_MERRA2, data_an_recon_NOAA, data_an_recon_radiosondes
gc.collect()

meridional_wind_ERA5_ai_1980_2024_original = np.nanmean(mer_wind_ai_orig_ERA5[1:, :, :, :, :], axis=(1, 2))
meridional_wind_ERA5_fg_1980_2024_original = np.nanmean(mer_wind_fg_orig_ERA5[1:, :, :, :, :], axis=(1, 2))
meridional_wind_ERA5_an_1980_2024_original = np.nanmean(mer_wind_an_orig_ERA5[1:, :, :, :, :], axis=(1, 2))
meridional_wind_JRA3Q_an_1980_2024_original = np.nanmean(mer_wind_an_orig_JRA3Q[1:, :, :, :, :], axis=(1, 2))
meridional_wind_JRA55_an_1980_2023_original = np.nanmean(mer_wind_an_orig_JRA55[1:-1, :, :, :, :], axis=(1, 2))
meridional_wind_MERRA2_an_1980_2024_original = np.nanmean(mer_wind_an_orig_MERRA2[1:, :, :, :, :], axis=(1, 2))
meridional_wind_NOAA_an_1980_2015_original = np.nanmean(mer_wind_an_orig_NOAA[1:-9, :, :, :, :], axis=(1, 2))

meridional_wind_ERA5_an_1980_2024_reconstructed = np.nanmean(mer_wind_an_recon_ERA5[1:, :, :, :, :], axis=(1, 2))
meridional_wind_ERA5_fg_1980_2024_reconstructed = np.nanmean(mer_wind_fg_recon_ERA5[1:, :, :, :, :], axis=(1, 2))
meridional_wind_ERA5_fgdep_1980_2024_reconstructed = np.nanmean(mer_wind_fgdep_recon_ERA5[1:, :, :, :, :], axis=(1, 2))
meridional_wind_ERA5_ai_1980_2024_reconstructed = np.nanmean(mer_wind_ai_recon_ERA5[1:, :, :, :, :], axis=(1, 2))
meridional_wind_JRA3Q_an_1980_2024_reconstructed = np.nanmean(mer_wind_an_recon_JRA3Q[1:, :, :, :, :], axis=(1, 2))
meridional_wind_JRA55_an_1980_2023_reconstructed = np.nanmean(mer_wind_an_recon_JRA55[1:-1, :, :, :, :], axis=(1, 2))
meridional_wind_MERRA2_an_1980_2024_reconstructed = np.nanmean(mer_wind_an_recon_MERRA2[1:, :, :, :, :], axis=(1, 2))
meridional_wind_NOAA_an_1980_2015_reconstructed = np.nanmean(mer_wind_an_recon_NOAA[1:-9, :, :, :, :], axis=(1, 2))
meridional_wind_radiosondes_1980_2024_reconstructed = np.nanmean(mer_wind_an_recon_radiosondes[1:, :, :, :, :], axis=(1, 2))

del mer_wind_an_orig_ERA5, mer_wind_an_orig_JRA3Q, mer_wind_an_orig_JRA55, mer_wind_an_orig_MERRA2, mer_wind_an_orig_NOAA
del mer_wind_an_recon_ERA5, mer_wind_fg_recon_ERA5, mer_wind_fgdep_recon_ERA5, mer_wind_ai_recon_ERA5, mer_wind_an_recon_JRA3Q, mer_wind_an_recon_JRA55, mer_wind_an_recon_MERRA2, mer_wind_an_recon_NOAA, mer_wind_an_recon_radiosondes
gc.collect()

matplotlib.rcParams.update({"font.size": 16})
fig_size_1 = (6 * 3 * 0.85, 4 * 1.5 * 0.85)     # one column of figures
fig_size_2 = (6 * 1.5 * 0.85, 4 * 1.5 * 0.85)   # two columns of figures
fig_size_3 = (6 * 0.85, 4 * 1.5 * 0.85)         # three columns of figures
fig_size_4 = (6 * 2 * 0.85, 4 * 1.5 * 0.85)     # two thirds of page width

print("Start of computation and plotting of meridional wind trends at some locations: "+ctime())

subdirectory_name = directory_name+"/meridional_wind_trends"

import shutil

# Create the directory
if os.path.exists(subdirectory_name):
    shutil.rmtree(subdirectory_name)
    print(f"Directory '{subdirectory_name}' deleted successfully.")
if not os.path.exists(subdirectory_name):
    try:
        os.mkdir(subdirectory_name)
        print(f"Directory '{subdirectory_name}' created successfully.")
    except PermissionError:
        print(f"Permission denied: Unable to create '{subdirectory_name}'.")
        raise
    except Exception as e:
        print(f"An error occurred: {e}")
        raise
else:
    print(f"Directory '{subdirectory_name}' already exists.")

grid_points_indexes = np.load("meridional_wind_1980_2024_nearest_N80_grid_points_indexes.npy")
station_names = np.load("meridional_wind_1980_2024_nearest_N80_grid_station_names.npy", allow_pickle=True)
station_ids = np.load("meridional_wind_1980_2024_nearest_N80_grid_station_ids.npy", allow_pickle=True)

mer_wind_ERA5_an_trends_reconstructed = np.zeros((len(grid_points_indexes), len(grid_levels), 3), dtype=np.float32)
mer_wind_JRA3Q_an_trends_reconstructed = np.zeros((len(grid_points_indexes), len(grid_levels), 3), dtype=np.float32)
mer_wind_JRA55_an_trends_reconstructed = np.zeros((len(grid_points_indexes), len(grid_levels), 3), dtype=np.float32)
mer_wind_MERRA2_an_trends_reconstructed = np.zeros((len(grid_points_indexes), len(grid_levels), 3), dtype=np.float32)
mer_wind_NOAA_an_trends_reconstructed = np.zeros((len(grid_points_indexes), len(grid_levels), 3), dtype=np.float32)
mer_wind_radiosondes_trends_reconstructed = np.zeros((len(grid_points_indexes), len(grid_levels), 3), dtype=np.float32)
mer_wind_radiosondes_2015_trends_reconstructed = np.zeros((len(grid_points_indexes), len(grid_levels), 3), dtype=np.float32)

for i in range(len(grid_points_indexes)):
    for k in range(len(grid_levels)):
        meridional_wind_ERA5_an_1980_2024_reconstructed_station = meridional_wind_ERA5_an_1980_2024_reconstructed[:, k, int(grid_points_indexes[i])]
        meridional_wind_JRA3Q_an_1980_2024_reconstructed_station = meridional_wind_JRA3Q_an_1980_2024_reconstructed[:, k, int(grid_points_indexes[i])]
        meridional_wind_JRA55_an_1980_2023_reconstructed_station = meridional_wind_JRA55_an_1980_2023_reconstructed[:, k, int(grid_points_indexes[i])]
        meridional_wind_MERRA2_an_1980_2024_reconstructed_station = meridional_wind_MERRA2_an_1980_2024_reconstructed[:, k, int(grid_points_indexes[i])]
        meridional_wind_NOAA_an_1980_2015_reconstructed_station = meridional_wind_NOAA_an_1980_2015_reconstructed[:, k, int(grid_points_indexes[i])]
        meridional_wind_radiosondes_1980_2024_reconstructed_station = meridional_wind_radiosondes_1980_2024_reconstructed[:, k, int(grid_points_indexes[i])]
        meridional_wind_radiosondes_1980_2015_reconstructed_station = meridional_wind_radiosondes_1980_2024_reconstructed[:36, k, int(grid_points_indexes[i])]

        slope, intercept, r_value, p_value, standard_error = stats.linregress(years[1:], meridional_wind_ERA5_an_1980_2024_reconstructed_station)
        residuals = meridional_wind_ERA5_an_1980_2024_reconstructed_station - (intercept + slope * np.asarray(years[1:]))
        r1 = max(np.nan_to_num(np.corrcoef(residuals[:-1], residuals[1:])[0, 1]), 0.0)
        n_t = len(residuals)
        n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
        mer_wind_ERA5_an_trends_reconstructed[i, k, 0] = slope
        mer_wind_ERA5_an_trends_reconstructed[i, k, 1] = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
        mer_wind_ERA5_an_trends_reconstructed[i, k, 2] = n_eff

        slope, intercept, r_value, p_value, standard_error = stats.linregress(years[1:], meridional_wind_JRA3Q_an_1980_2024_reconstructed_station)
        residuals = meridional_wind_JRA3Q_an_1980_2024_reconstructed_station - (intercept + slope * np.asarray(years[1:]))
        r1 = max(np.nan_to_num(np.corrcoef(residuals[:-1], residuals[1:])[0, 1]), 0.0)
        n_t = len(residuals)
        n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
        mer_wind_JRA3Q_an_trends_reconstructed[i, k, 0] = slope
        mer_wind_JRA3Q_an_trends_reconstructed[i, k, 1] = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
        mer_wind_JRA3Q_an_trends_reconstructed[i, k, 2] = n_eff

        slope, intercept, r_value, p_value, standard_error = stats.linregress(years[1:-1], meridional_wind_JRA55_an_1980_2023_reconstructed_station)
        residuals = meridional_wind_JRA55_an_1980_2023_reconstructed_station - (intercept + slope * np.asarray(years[1:-1]))
        r1 = max(np.nan_to_num(np.corrcoef(residuals[:-1], residuals[1:])[0, 1]), 0.0)
        n_t = len(residuals)
        n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
        mer_wind_JRA55_an_trends_reconstructed[i, k, 0] = slope
        mer_wind_JRA55_an_trends_reconstructed[i, k, 1] = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
        mer_wind_JRA55_an_trends_reconstructed[i, k, 2] = n_eff

        slope, intercept, r_value, p_value, standard_error = stats.linregress(years[1:], meridional_wind_MERRA2_an_1980_2024_reconstructed_station)
        residuals = meridional_wind_MERRA2_an_1980_2024_reconstructed_station - (intercept + slope * np.asarray(years[1:]))
        r1 = max(np.nan_to_num(np.corrcoef(residuals[:-1], residuals[1:])[0, 1]), 0.0)
        n_t = len(residuals)
        n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
        mer_wind_MERRA2_an_trends_reconstructed[i, k, 0] = slope
        mer_wind_MERRA2_an_trends_reconstructed[i, k, 1] = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
        mer_wind_MERRA2_an_trends_reconstructed[i, k, 2] = n_eff

        slope, intercept, r_value, p_value, standard_error = stats.linregress(years[1:-9], meridional_wind_NOAA_an_1980_2015_reconstructed_station)
        residuals = meridional_wind_NOAA_an_1980_2015_reconstructed_station - (intercept + slope * np.asarray(years[1:-9]))
        r1 = max(np.nan_to_num(np.corrcoef(residuals[:-1], residuals[1:])[0, 1]), 0.0)
        n_t = len(residuals)
        n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
        mer_wind_NOAA_an_trends_reconstructed[i, k, 0] = slope
        mer_wind_NOAA_an_trends_reconstructed[i, k, 1] = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
        mer_wind_NOAA_an_trends_reconstructed[i, k, 2] = n_eff

        slope, intercept, r_value, p_value, standard_error = stats.linregress(years[1:], meridional_wind_radiosondes_1980_2024_reconstructed_station)
        residuals = meridional_wind_radiosondes_1980_2024_reconstructed_station - (intercept + slope * np.asarray(years[1:]))
        r1 = max(np.nan_to_num(np.corrcoef(residuals[:-1], residuals[1:])[0, 1]), 0.0)
        n_t = len(residuals)
        n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
        mer_wind_radiosondes_trends_reconstructed[i, k, 0] = slope
        mer_wind_radiosondes_trends_reconstructed[i, k, 1] = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
        mer_wind_radiosondes_trends_reconstructed[i, k, 2] = n_eff

        slope, intercept, r_value, p_value, standard_error = stats.linregress(years[1:-9], meridional_wind_radiosondes_1980_2015_reconstructed_station)
        residuals = meridional_wind_radiosondes_1980_2015_reconstructed_station - (intercept + slope * np.asarray(years[1:-9]))
        r1 = max(np.nan_to_num(np.corrcoef(residuals[:-1], residuals[1:])[0, 1]), 0.0)
        n_t = len(residuals)
        n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
        mer_wind_radiosondes_2015_trends_reconstructed[i, k, 0] = slope
        mer_wind_radiosondes_2015_trends_reconstructed[i, k, 1] = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
        mer_wind_radiosondes_2015_trends_reconstructed[i, k, 2] = n_eff

        data_type = ["obs.", "ERA5", "JRA-3Q", r"$^*$JRA-55", "MERRA-2", "obs.", "NOAA"]# 20CRv3"]

        X = np.arange(len(data_type))
        print(X)
        width = 0.4

        fig = plt.figure(figsize=fig_size_3)
        ax = fig.add_subplot(1,1,1)
        ax.bar(X[0], mer_wind_radiosondes_trends_reconstructed[i, k, 0], width, yerr=stats.t.ppf(0.975, mer_wind_radiosondes_trends_reconstructed[i, k, 2] - 2)*mer_wind_radiosondes_trends_reconstructed[i, k, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C1', edgecolor='black')
        ax.bar(X[1], mer_wind_ERA5_an_trends_reconstructed[i, k, 0], width, yerr=stats.t.ppf(0.975, mer_wind_ERA5_an_trends_reconstructed[i, k, 2] - 2)*mer_wind_ERA5_an_trends_reconstructed[i, k, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C0', edgecolor='black')
        ax.bar(X[2], mer_wind_JRA3Q_an_trends_reconstructed[i, k, 0], width, yerr=stats.t.ppf(0.975, mer_wind_JRA3Q_an_trends_reconstructed[i, k, 2] - 2)*mer_wind_JRA3Q_an_trends_reconstructed[i, k, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C3', edgecolor='black')
        ax.bar(X[3], mer_wind_JRA55_an_trends_reconstructed[i, k, 0], width, yerr=stats.t.ppf(0.975, mer_wind_JRA55_an_trends_reconstructed[i, k, 2] - 2)*mer_wind_JRA55_an_trends_reconstructed[i, k, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C5', edgecolor='black')
        ax.bar(X[4], mer_wind_MERRA2_an_trends_reconstructed[i, k, 0], width, yerr=stats.t.ppf(0.975, mer_wind_MERRA2_an_trends_reconstructed[i, k, 2] - 2)*mer_wind_MERRA2_an_trends_reconstructed[i, k, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C6', edgecolor='black')
        ax.bar(X[5], mer_wind_radiosondes_2015_trends_reconstructed[i, k, 0], width, yerr=stats.t.ppf(0.975, mer_wind_radiosondes_2015_trends_reconstructed[i, k, 2] - 2)*mer_wind_radiosondes_2015_trends_reconstructed[i, k, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C1', edgecolor='black')
        ax.bar(X[6], mer_wind_NOAA_an_trends_reconstructed[i, k, 0], width, yerr=stats.t.ppf(0.975, mer_wind_NOAA_an_trends_reconstructed[i, k, 2] - 2)*mer_wind_NOAA_an_trends_reconstructed[i, k, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C2', edgecolor='black')
        ax.axhline(c="k")
        ax.axvline(x=0.5*(X[4]+X[5]), c="k", lw=2, ls='--')
        axis_x = "Year"
        axis_y = "Trend of meridional wind [m/s/year]"
        title = r"$\frac{dv}{dt}$, "+str(int(grid_levels[k]))+" hPa,\n"+str(station_names[i])
        ax.set_xlabel(axis_x)
        ax.set_ylabel(axis_y)
        ax.set_xlim([-0.5, 6.5])
        ax.set_ylim([-0.06, 0.04])
        ax.set_xticks(np.linspace(0, 6, 7))
        ax.set_xticklabels(data_type, ha='center')
        ax.set_yticks(np.linspace(-0.06, 0.04, 6))
        ax.set_yticks(np.linspace(-0.06, 0.04, 11), minor=True)
        ax.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
        ax.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.2)
        ax.set_title(title, y=1.02)
        plt.tight_layout()
        fig.savefig(subdirectory_name+"/meridional_wind_analysis_observations_trend_1980_2024_reconstructed_"+str(station_ids[i])+"_"+str(int(grid_levels[k]))+"hPa.pdf", dpi=300)

np.save(directory_name+"/meridional_wind_ERA5_analysis_trend_1980_2024_reconstructed_stations_nearest_N80_grid_point_"+reanalysis_mapping+"_v"+version+".npy", mer_wind_ERA5_an_trends_reconstructed)
np.save(directory_name+"/meridional_wind_JRA3Q_analysis_trend_1980_2024_reconstructed_stations_nearest_N80_grid_point_"+reanalysis_mapping+"_v"+version+".npy", mer_wind_JRA3Q_an_trends_reconstructed)
np.save(directory_name+"/meridional_wind_JRA55_analysis_trend_1980_2023_reconstructed_stations_nearest_N80_grid_point_"+reanalysis_mapping+"_v"+version+".npy", mer_wind_JRA55_an_trends_reconstructed)
np.save(directory_name+"/meridional_wind_MERRA2_analysis_trend_1980_2024_reconstructed_stations_nearest_N80_grid_point_"+reanalysis_mapping+"_v"+version+".npy", mer_wind_MERRA2_an_trends_reconstructed)
np.save(directory_name+"/meridional_wind_NOAA_20CRv3_analysis_trend_1980_2015_reconstructed_stations_nearest_N80_grid_point_"+reanalysis_mapping+"_v"+version+".npy", mer_wind_NOAA_an_trends_reconstructed)
np.save(directory_name+"/meridional_wind_radiosondes_trend_1980_2024_reconstructed_stations_nearest_N80_grid_point_"+reanalysis_mapping+"_v"+version+".npy", mer_wind_radiosondes_trends_reconstructed)
np.save(directory_name+"/meridional_wind_radiosondes_trend_1980_2015_reconstructed_stations_nearest_N80_grid_point_"+reanalysis_mapping+"_v"+version+".npy", mer_wind_radiosondes_2015_trends_reconstructed)

print("End of computation and plotting of meridional wind trends at some locations: "+ctime())

lat_1980_2024_upper = np.load("meridional_wind_location_latitude_radiosonde_observations_1980_2024_200hPa_300hPa.npy")
lon_1980_2024_upper = np.load("meridional_wind_location_longitude_radiosonde_observations_1980_2024_200hPa_300hPa.npy")
lat_1980_2024_lower = np.load("meridional_wind_location_latitude_radiosonde_observations_1980_2024_700hPa_850hPa.npy")
lon_1980_2024_lower = np.load("meridional_wind_location_longitude_radiosonde_observations_1980_2024_700hPa_850hPa.npy")

meridional_wind_ERA5_upper_1980_2024 = np.mean(meridional_wind_ERA5_an_1980_2024_original[:, 6:9, :], axis=(0, 1))
meridional_wind_ERA5_lower_1980_2024 = np.mean(meridional_wind_ERA5_an_1980_2024_original[:, 2:4, :], axis=(0, 1))

meridional_wind_an_ERA5_1980_2024_averaged_upper = np.nanmean(meridional_wind_ERA5_an_1980_2024_reconstructed[:, 6:9, :], axis=(0, 1))
meridional_wind_obs_ERA5_1980_2024_averaged_upper = np.nanmean(meridional_wind_radiosondes_1980_2024_reconstructed[:, 6:9, :], axis=(0, 1))
meridional_wind_an_ERA5_1980_2024_averaged_lower = np.nanmean(meridional_wind_ERA5_an_1980_2024_reconstructed[:, 2:4, :], axis=(0, 1))
meridional_wind_obs_ERA5_1980_2024_averaged_lower = np.nanmean(meridional_wind_radiosondes_1980_2024_reconstructed[:, 2:4, :], axis=(0, 1))

meridional_wind_ERA5_1980_2024_averaged_200hPa = np.nanmean(meridional_wind_ERA5_an_1980_2024_original[:, 8, :], axis=0)
meridional_wind_ERA5_1980_2024_averaged_1000hPa = np.nanmean(meridional_wind_ERA5_an_1980_2024_original[:, 0, :], axis=0)

meridional_wind_an_ERA5_1980_2024_averaged_200hPa = np.nanmean(meridional_wind_ERA5_an_1980_2024_reconstructed[:, 8, :], axis=0)
meridional_wind_an_ERA5_1980_2024_averaged_1000hPa = np.nanmean(meridional_wind_ERA5_an_1980_2024_reconstructed[:, 0, :], axis=0)

meridional_wind_ERA5_1980_2024_averaged_200hPa_diff = meridional_wind_an_ERA5_1980_2024_averaged_200hPa - meridional_wind_ERA5_1980_2024_averaged_200hPa
meridional_wind_ERA5_1980_2024_averaged_1000hPa_diff = meridional_wind_an_ERA5_1980_2024_averaged_1000hPa - meridional_wind_ERA5_1980_2024_averaged_1000hPa

meridional_wind_ERA5_1980_2024 = meridional_wind_ERA5_an_1980_2024_original[:, :, :]
meridional_wind_an_ERA5_1980_2024 = meridional_wind_ERA5_an_1980_2024_reconstructed[:, :, :]
meridional_wind_obs_ERA5_1980_2024 = meridional_wind_radiosondes_1980_2024_reconstructed[:, :, :]

ERA5_analysis = np.zeros((len(meridional_wind_ERA5_1980_2024), len(meridional_wind_ERA5_1980_2024[0]), len(grid_lats)), dtype=np.float32)
ERA5_analysis_difference = np.zeros((len(meridional_wind_an_ERA5_1980_2024), len(meridional_wind_an_ERA5_1980_2024[0]), len(grid_lats)), dtype=np.float32)
ERA5_observations_difference = np.zeros((len(meridional_wind_obs_ERA5_1980_2024), len(meridional_wind_obs_ERA5_1980_2024[0]), len(grid_lats)), dtype=np.float32)
ERA5_analysis_reconstructed = np.zeros((len(meridional_wind_an_ERA5_1980_2024), len(meridional_wind_an_ERA5_1980_2024[0]), len(grid_lats)), dtype=np.float32)

for m in range(len(ERA5_analysis_difference)):
    for k in range(len(ERA5_analysis_difference[0])):
        ERA5_analysis[m, k, :] = np.absolute(meridional_wind_ERA5_1980_2024[m, k, :])
        ERA5_analysis_difference[m, k, :] = np.absolute(meridional_wind_an_ERA5_1980_2024[m, k, :] - meridional_wind_ERA5_1980_2024[m, k, :])
        ERA5_observations_difference[m, k, :] = np.absolute(meridional_wind_obs_ERA5_1980_2024[m, k, :] - meridional_wind_ERA5_1980_2024[m, k, :])
        ERA5_analysis_reconstructed[m, k, :] = np.absolute(meridional_wind_an_ERA5_1980_2024[m, k, :])

# Define longitude bounds
lon_min = 0.
lon_max = 360.

# Find grid points within the longitude band
lon_mask = (grid_lons >= lon_min) & (grid_lons <= lon_max)

ERA5_analysis_modified = np.zeros((len(ERA5_analysis), len(ERA5_analysis[0]), len(grid_lats)), dtype=np.float32)
ERA5_analysis_difference_modified = np.zeros((len(ERA5_analysis_difference), len(ERA5_analysis_difference[0]), len(grid_lats)), dtype=np.float32)
ERA5_observations_difference_modified = np.zeros((len(ERA5_observations_difference), len(ERA5_observations_difference[0]), len(grid_lats)), dtype=np.float32)
ERA5_analysis_reconstructed_modified = np.zeros((len(ERA5_analysis_reconstructed), len(ERA5_analysis_reconstructed[0]), len(grid_lats)), dtype=np.float32)

angle_constant = np.pi/180.

for i in range(len(grid_lats)):
    ERA5_analysis_modified[:, :, i] = ERA5_analysis[:, :, i]*np.cos(angle_constant*grid_lats[i])
    ERA5_analysis_difference_modified[:, :, i] = ERA5_analysis_difference[:, :, i]*np.cos(angle_constant*grid_lats[i])
    ERA5_observations_difference_modified[:, :, i] = ERA5_observations_difference[:, :, i]*np.cos(angle_constant*grid_lats[i])
    ERA5_analysis_reconstructed_modified[:, :, i] = ERA5_analysis_reconstructed[:, :, i]*np.cos(angle_constant*grid_lats[i])

# Define latitude bounds
global_min = -90.
global_max = 90.

NHC_min = 6.
NHC_max = 31.

SHC_min = -32.
SHC_max = 6.

# Find grid points within the latitude band
global_mask = (grid_lats >= global_min) & (grid_lats <= global_max)
NHC_mask = (grid_lats >= NHC_min) & (grid_lats <= NHC_max)
SHC_mask = (grid_lats >= SHC_min) & (grid_lats <= SHC_max)
num_points_in_band = np.sum(NHC_mask)

print(f"Number of grid points between {NHC_min}°N and {NHC_max}°N: {num_points_in_band}")
    
ERA5_analysis_modified_global = np.nansum(ERA5_analysis_modified[:, :, global_mask], axis=2)/np.nansum(np.cos(angle_constant*grid_lats[global_mask]))
ERA5_analysis_difference_modified_global = np.nansum(ERA5_analysis_difference_modified[:, :, global_mask], axis=2)/np.nansum(np.cos(angle_constant*grid_lats[global_mask]))
ERA5_observations_difference_modified_global = np.nansum(ERA5_observations_difference_modified[:, :, global_mask], axis=2)/np.nansum(np.cos(angle_constant*grid_lats[global_mask]))
ERA5_analysis_reconstructed_modified_global = np.nansum(ERA5_analysis_reconstructed_modified[:, :, global_mask], axis=2)/np.nansum(np.cos(angle_constant*grid_lats[global_mask]))

ERA5_analysis_modified_NHC = np.nansum(ERA5_analysis_modified[:, :, NHC_mask], axis=2)/np.nansum(np.cos(angle_constant*grid_lats[NHC_mask]))
ERA5_analysis_difference_modified_NHC = np.nansum(ERA5_analysis_difference_modified[:, :, NHC_mask], axis=2)/np.nansum(np.cos(angle_constant*grid_lats[NHC_mask]))
ERA5_observations_difference_modified_NHC = np.nansum(ERA5_observations_difference_modified[:, :, NHC_mask], axis=2)/np.nansum(np.cos(angle_constant*grid_lats[NHC_mask]))
ERA5_analysis_reconstructed_modified_NHC = np.nansum(ERA5_analysis_reconstructed_modified[:, :, NHC_mask], axis=2)/np.nansum(np.cos(angle_constant*grid_lats[NHC_mask]))

ERA5_analysis_modified_SHC = np.nansum(ERA5_analysis_modified[:, :, SHC_mask], axis=2)/np.nansum(np.cos(angle_constant*grid_lats[SHC_mask]))
ERA5_analysis_difference_modified_SHC = np.nansum(ERA5_analysis_difference_modified[:, :, SHC_mask], axis=2)/np.nansum(np.cos(angle_constant*grid_lats[SHC_mask]))
ERA5_observations_difference_modified_SHC = np.nansum(ERA5_observations_difference_modified[:, :, SHC_mask], axis=2)/np.nansum(np.cos(angle_constant*grid_lats[SHC_mask]))

pressure_levels = [1000, 925, 850, 700, 500, 400, 300, 250, 200, 150, 100, 70, 50, 30, 20, 10, 7, 5, 3, 2, 1]
latitude = [(-90.+k) for k in range(181)]

meridional_wind_values = np.load("meridional_wind_ERA5_number_of_values_time_series_1979_2024_global_observation_space.npy")
meridional_wind_values_sum = np.nansum(meridional_wind_values[:, :, :], axis=0)

cmap_one_way = cm.get_cmap('Blues')

plt.figure(figsize=fig_size_4)
sub_plot = plt.subplot()
_min = np.nanmin(meridional_wind_values_sum)
_max = np.nanmax(meridional_wind_values_sum)
print(_min, _max)
plt_range = [0, 200, 600, 1200, 2000, 3000, 4200, 5600, 7200, 9000, 11000, 13200, 15600, 18200]
plt_ticks = plt_range
norm = matplotlib.colors.BoundaryNorm(plt_range, cmap_one_way.N)
X, Y = np.meshgrid(latitude, pressure_levels)
plt.gca().set_facecolor('black')  
plot = plt.pcolormesh(X, Y, meridional_wind_values_sum, cmap=cmap_one_way, norm=norm, alpha=0.99)
for k in range(len(pressure_levels)):
    if k < (len(pressure_levels) - 1):
        plt.axhline(y=0.5*(pressure_levels[k]+pressure_levels[k+1]), color='black', linestyle='-', linewidth=0.5)
    else:
        plt.axhline(y=0.5*pressure_levels[k], color='black', linestyle='-', linewidth=0.5)
for i in range(len(latitude) - 1):
    plt.axvline(x=0.5*(latitude[i]+latitude[i+1]), color='black', linestyle='-', linewidth=0.5)
cbar = plt.colorbar(plot, ticks=plt_ticks, extend='max', spacing='uniform', fraction=0.05, pad=0.03)
axis_x = u"Latitude ["r"$\degree$]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(-50, 50)
sub_plot.set_ylim(1000, 0)
sub_plot.set_xticks(np.linspace(-45, 45, 7))
sub_plot.set_xticks(np.linspace(-50, 50, 21), minor=True)
sub_plot.set_yticks(np.linspace(1000, 0, 11))
sub_plot.set_yticks(np.linspace(1000, 0, 21), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_number_of_values_1979_2024_zonally_averaged_observation_space_without_caption.pdf", dpi=300)
title = "Number of radiosonde observations of meridional wind"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_number_of_values_1979_2024_zonally_averaged_observation_space.pdf", dpi=300)

cmap_two_way = cm.get_cmap('BrBG')

plt.figure(figsize=fig_size_4)
sub_plot = plt.axes(projection=ccrs.PlateCarree())
sub_plot.set_global()
sub_plot.coastlines(linewidth=0.5)
_min = np.nanmin(meridional_wind_ERA5_upper_1980_2024)
_max = np.nanmax(meridional_wind_ERA5_upper_1980_2024)
print(_min, _max)
plt_range = [-7.5, -5., -3., -1.5, -0.5, 0.5, 1.5, 3., 5., 7.5]
plt_ticks = plt_range
plot = plt.tricontourf(grid_lons_0, grid_lats, meridional_wind_ERA5_upper_1980_2024, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range)
cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.12, shrink=0.85)
cbar.set_label("[m/s]")
plt.plot(lon_1980_2024_upper, lat_1980_2024_upper, "o", color='black', markersize=2, transform=ccrs.PlateCarree())
axis_x = u"Longitude ["r"$\degree$]"
axis_y = u"Latitude ["r"$\degree$]"
title = "Annual-mean meridional wind at 200-300 hPa, ERA5"
sub_plot.axhspan(6., 31., alpha=0.25, color='darkgrey')
sub_plot.axhline(y=6., linewidth=2, linestyle='--', color='fuchsia')
sub_plot.axhline(y=31., linewidth=2, linestyle='--', color='fuchsia')
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xticks(np.linspace(-180, 180, 7), crs=ccrs.PlateCarree())
sub_plot.set_xticks(np.linspace(-180, 180, 13), minor=True, crs=ccrs.PlateCarree())
sub_plot.set_yticks(np.linspace(-90, 90, 7), crs=ccrs.PlateCarree())
sub_plot.set_yticks(np.linspace(-90, 90, 13), minor=True, crs=ccrs.PlateCarree())
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.xaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.set_label_position('right')
sub_plot.yaxis.tick_right()
plt.savefig(directory_name+"/meridional_wind_ERA5_200hPa_300hPa_stations_observations_1980_2024_cartopy_mod.pdf", dpi=300)
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_200hPa_300hPa_stations_observations_1980_2024_cartopy.pdf", dpi=300)

west_mask = (grid_lons_0 > -179) & (grid_lons_0 <= 0)
east_mask = (grid_lons_0 >= 0) & (grid_lons_0 < 179)

lon_west, lat_west, data_west = grid_lons_0[west_mask], grid_lats[west_mask], meridional_wind_ERA5_upper_1980_2024[west_mask]
lon_east, lat_east, data_east = grid_lons_0[east_mask], grid_lats[east_mask], meridional_wind_ERA5_upper_1980_2024[east_mask]

west_polar_mask = (np.abs(lat_west) < 88.)
lat_west_polar = lat_west[west_polar_mask]
lon_west_polar = lon_west[west_polar_mask]
data_west = data_west[west_polar_mask]

east_polar_mask = (np.abs(lat_east) < 88.)
lat_east_polar = lat_east[east_polar_mask]
lon_east_polar = lon_east[east_polar_mask]
data_east = data_east[east_polar_mask]

plt.figure(figsize=fig_size_3)
sub_plot = plt.axes(projection=ccrs.Robinson())
sub_plot.set_global()
sub_plot.coastlines(linewidth=0.5)
gl = sub_plot.gridlines(color='grey', alpha=0.5, linewidth=0.5, draw_labels=True)
_min = np.nanmin(meridional_wind_ERA5_upper_1980_2024)
_max = np.nanmax(meridional_wind_ERA5_upper_1980_2024)
print(_min, _max)
plt_range = [-7.5, -5., -3., -1.5, -0.5, 0.5, 1.5, 3., 5., 7.5]
plt_ticks = plt_range
plot_1 = plt.tricontourf(lon_west_polar, lat_west_polar, data_west, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range, transform=ccrs.PlateCarree())
plot_2 = plt.tricontourf(lon_east_polar, lat_east_polar, data_east, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range, transform=ccrs.PlateCarree())
plt.plot(lon_1980_2024_upper, lat_1980_2024_upper, "o", color='black', markersize=1, transform=ccrs.PlateCarree())
title = r"$[v]_{200-300}$"u",\nERA5 original"
gl.top_labels = False
gl.bottom_labels = False
gl.right_labels = False
gl.left_labels = False
plt.savefig(directory_name+"/meridional_wind_ERA5_200hPa_300hPa_1980_2024_cartopy_mod.pdf", dpi=300)
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_200hPa_300hPa_1980_2024_cartopy.pdf", dpi=300)

plt.figure(figsize=(8, 4))
plt_range = [-7.5, -5., -3., -1.5, -0.5, 0.5, 1.5, 3., 5., 7.5]
plt_ticks = plt_range
cbar = plt.colorbar(plot_1, ticks=plt_ticks, spacing='uniform', orientation='horizontal')
cbar.set_label("[m/s]")
label_size = matplotlib.rcParams['axes.labelsize'] # Could be a number or string like 'medium'
plt.axis('off')
plt.tight_layout()
plt.savefig(directory_name+"/colorbar.pdf", dpi=300)

lon_west, lat_west, data_west = grid_lons_0[west_mask], grid_lats[west_mask], meridional_wind_an_ERA5_1980_2024_averaged_upper[west_mask]
lon_east, lat_east, data_east = grid_lons_0[east_mask], grid_lats[east_mask], meridional_wind_an_ERA5_1980_2024_averaged_upper[east_mask]

data_west = data_west[west_polar_mask]
data_east = data_east[east_polar_mask]

plt.figure(figsize=fig_size_3)
sub_plot = plt.axes(projection=ccrs.Robinson())
sub_plot.set_global()
sub_plot.coastlines(linewidth=0.5)
gl = sub_plot.gridlines(color='grey', alpha=0.5, linewidth=0.5, draw_labels=True)
_min = np.nanmin(meridional_wind_an_ERA5_1980_2024_averaged_upper)
_max = np.nanmax(meridional_wind_an_ERA5_1980_2024_averaged_upper)
print(_min, _max)
plt_range = [-7.5, -5., -3., -1.5, -0.5, 0.5, 1.5, 3., 5., 7.5]
plt_ticks = plt_range
plot_1 = plt.tricontourf(lon_west_polar, lat_west_polar, data_west, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range, transform=ccrs.PlateCarree())
plot_2 = plt.tricontourf(lon_east_polar, lat_east_polar, data_east, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range, transform=ccrs.PlateCarree())
plt.plot(lon_1980_2024_upper, lat_1980_2024_upper, "o", color='black', markersize=1, transform=ccrs.PlateCarree())
title = r"$[v]_{200-300}$"u",\nERA5 reconstruction"
gl.top_labels = False
gl.bottom_labels = False
gl.right_labels = False
gl.left_labels = False
plt.savefig(directory_name+"/meridional_wind_ERA5_200hPa_300hPa_1980_2024_analysis_reconstructed_cartopy_mod.pdf", dpi=300)
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_200hPa_300hPa_1980_2024_analysis_reconstructed_cartopy.pdf", dpi=300)

lon_west, lat_west, data_west = grid_lons_0[west_mask], grid_lats[west_mask], meridional_wind_obs_ERA5_1980_2024_averaged_upper[west_mask]
lon_east, lat_east, data_east = grid_lons_0[east_mask], grid_lats[east_mask], meridional_wind_obs_ERA5_1980_2024_averaged_upper[east_mask]

data_west = data_west[west_polar_mask]
data_east = data_east[east_polar_mask]

plt.figure(figsize=fig_size_3)
sub_plot = plt.axes(projection=ccrs.Robinson())
sub_plot.set_global()
sub_plot.coastlines(linewidth=0.5)
gl = sub_plot.gridlines(color='grey', alpha=0.5, linewidth=0.5, draw_labels=True)
_min = np.nanmin(meridional_wind_obs_ERA5_1980_2024_averaged_upper)
_max = np.nanmax(meridional_wind_obs_ERA5_1980_2024_averaged_upper)
print(_min, _max)
plt_range = [-7.5, -5., -3., -1.5, -0.5, 0.5, 1.5, 3., 5., 7.5]
plt_ticks = plt_range
plot_1 = plt.tricontourf(lon_west_polar, lat_west_polar, data_west, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range, transform=ccrs.PlateCarree())
plot_2 = plt.tricontourf(lon_east_polar, lat_east_polar, data_east, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range, transform=ccrs.PlateCarree())
plt.plot(lon_1980_2024_upper, lat_1980_2024_upper, "o", color='black', markersize=1, transform=ccrs.PlateCarree())
title = r"$[v]_{200-300}$"u", reconstruction\nfrom observations"
gl.top_labels = False
gl.bottom_labels = False
gl.right_labels = False
gl.left_labels = False
plt.savefig(directory_name+"/meridional_wind_ERA5_200hPa_300hPa_1980_2024_observations_reconstructed_cartopy_mod.pdf", dpi=300)
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_200hPa_300hPa_1980_2024_observations_reconstructed_cartopy.pdf", dpi=300)

lon_west, lat_west, data_west = grid_lons_0[west_mask], grid_lats[west_mask], meridional_wind_ERA5_1980_2024_averaged_200hPa[west_mask]
lon_east, lat_east, data_east = grid_lons_0[east_mask], grid_lats[east_mask], meridional_wind_ERA5_1980_2024_averaged_200hPa[east_mask]

data_west = data_west[west_polar_mask]
data_east = data_east[east_polar_mask]

plt.figure(figsize=fig_size_2)
sub_plot = plt.axes(projection=ccrs.Robinson())
sub_plot.set_global()
sub_plot.coastlines(linewidth=0.5)
gl = sub_plot.gridlines(color='grey', alpha=0.5, linewidth=0.5, draw_labels=True)
_min = np.nanmin(meridional_wind_ERA5_1980_2024_averaged_200hPa)
_max = np.nanmax(meridional_wind_ERA5_1980_2024_averaged_200hPa)
print(_min, _max)
plt_range = [-7.5, -5., -3., -1.5, -0.5, 0.5, 1.5, 3., 5., 7.5]
plt_ticks = plt_range
plot_1 = plt.tricontourf(lon_west_polar, lat_west_polar, data_west, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range, transform=ccrs.PlateCarree())
plot_2 = plt.tricontourf(lon_east_polar, lat_east_polar, data_east, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range, transform=ccrs.PlateCarree())
cbar = plt.colorbar(plot_1, ticks=plt_ticks, spacing='uniform', orientation='horizontal', fraction=0.1, pad=0.075, shrink=0.8)
cbar.set_label("[m/s]")
plt.plot(lon_1980_2024_upper, lat_1980_2024_upper, "o", color='black', markersize=1, transform=ccrs.PlateCarree())
title = r"$[v]_{200}$"u",\nERA5 original"
gl.top_labels = False
gl.bottom_labels = False
gl.right_labels = False
gl.left_labels = False
plt.savefig(directory_name+"/meridional_wind_ERA5_200hPa_1980_2024_analysis_original_cartopy_"+reanalysis_mapping+"_v"+version+"_mod.pdf", dpi=300)
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_200hPa_1980_2024_analysis_original_cartopy_"+reanalysis_mapping+"_v"+version+".pdf", dpi=300)

lon_west, lat_west, data_west = grid_lons_0[west_mask], grid_lats[west_mask], meridional_wind_an_ERA5_1980_2024_averaged_200hPa[west_mask]
lon_east, lat_east, data_east = grid_lons_0[east_mask], grid_lats[east_mask], meridional_wind_an_ERA5_1980_2024_averaged_200hPa[east_mask]

data_west = data_west[west_polar_mask]
data_east = data_east[east_polar_mask]

plt.figure(figsize=fig_size_2)
sub_plot = plt.axes(projection=ccrs.Robinson())
sub_plot.set_global()
sub_plot.coastlines(linewidth=0.5)
gl = sub_plot.gridlines(color='grey', alpha=0.5, linewidth=0.5, draw_labels=True)
_min = np.nanmin(meridional_wind_an_ERA5_1980_2024_averaged_200hPa)
_max = np.nanmax(meridional_wind_an_ERA5_1980_2024_averaged_200hPa)
print(_min, _max)
plt_range = [-7.5, -5., -3., -1.5, -0.5, 0.5, 1.5, 3., 5., 7.5]
plt_ticks = plt_range
plot_1 = plt.tricontourf(lon_west_polar, lat_west_polar, data_west, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range, transform=ccrs.PlateCarree())
plot_2 = plt.tricontourf(lon_east_polar, lat_east_polar, data_east, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range, transform=ccrs.PlateCarree())
cbar = plt.colorbar(plot_1, ticks=plt_ticks, spacing='uniform', orientation='horizontal', fraction=0.1, pad=0.075, shrink=0.8)
cbar.set_label("[m/s]")
plt.plot(lon_1980_2024_upper, lat_1980_2024_upper, "o", color='black', markersize=1, transform=ccrs.PlateCarree())
title = r"$[v]_{200}$"u",\nERA5 reconstruction"
gl.top_labels = False
gl.bottom_labels = False
gl.right_labels = False
gl.left_labels = False
plt.savefig(directory_name+"/meridional_wind_ERA5_200hPa_1980_2024_analysis_reconstructed_cartopy_"+reanalysis_mapping+"_v"+version+"_mod.pdf", dpi=300)
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_200hPa_1980_2024_analysis_reconstructed_cartopy_"+reanalysis_mapping+"_v"+version+".pdf", dpi=300)

lon_west, lat_west, data_west = grid_lons_0[west_mask], grid_lats[west_mask], meridional_wind_ERA5_1980_2024_averaged_200hPa_diff[west_mask]
lon_east, lat_east, data_east = grid_lons_0[east_mask], grid_lats[east_mask], meridional_wind_ERA5_1980_2024_averaged_200hPa_diff[east_mask]

data_west = data_west[west_polar_mask]
data_east = data_east[east_polar_mask]

plt.figure(figsize=fig_size_2)
sub_plot = plt.axes(projection=ccrs.Robinson())
sub_plot.set_global()
sub_plot.coastlines(linewidth=0.5)
gl = sub_plot.gridlines(color='grey', alpha=0.5, linewidth=0.5, draw_labels=True)
_min = np.nanmin(meridional_wind_ERA5_1980_2024_averaged_200hPa_diff)
_max = np.nanmax(meridional_wind_ERA5_1980_2024_averaged_200hPa_diff)
print("min/max for differences at 200 hPa: ", _min, _max)
plt_range = [-1.5, -1., -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1., 1.5]
plt_ticks = plt_range
plot_1 = plt.tricontourf(lon_west_polar, lat_west_polar, data_west, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range, transform=ccrs.PlateCarree())
plot_2 = plt.tricontourf(lon_east_polar, lat_east_polar, data_east, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range, transform=ccrs.PlateCarree())
cbar = plt.colorbar(plot_1, ticks=plt_ticks, spacing='uniform', orientation='horizontal', fraction=0.1, pad=0.075, shrink=0.8)
cbar.set_label("[m/s]")
plt.plot(lon_1980_2024_upper, lat_1980_2024_upper, "o", color='black', markersize=1, transform=ccrs.PlateCarree())
title = r"$\delta[v]_{200}$"u",\nreconstruction - original"
gl.top_labels = False
gl.bottom_labels = False
gl.right_labels = False
gl.left_labels = False
plt.savefig(directory_name+"/meridional_wind_ERA5_200hPa_1980_2024_analysis_reconstructed_difference_cartopy_"+reanalysis_mapping+"_v"+version+"_mod.pdf", dpi=300)
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_200hPa_1980_2024_analysis_reconstructed_difference_cartopy_"+reanalysis_mapping+"_v"+version+".pdf", dpi=300)

plt.figure(figsize=(8, 4))
plt_range = [-1.5, -1., -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1., 1.5]
plt_ticks = plt_range
cbar = plt.colorbar(plot_1, ticks=plt_ticks, spacing='uniform', orientation='horizontal')
cbar.set_label("[m/s]")
label_size = matplotlib.rcParams['axes.labelsize'] # Could be a number or string like 'medium'
plt.axis('off')
plt.tight_layout()
plt.savefig(directory_name+"/colorbar_diff.pdf", dpi=300)

plt.figure(figsize=fig_size_4)
sub_plot = plt.axes(projection=ccrs.PlateCarree())
sub_plot.set_global()
sub_plot.coastlines(linewidth=0.5)
_min = np.nanmin(meridional_wind_ERA5_lower_1980_2024)
_max = np.nanmax(meridional_wind_ERA5_lower_1980_2024)
print(_min, _max)
plt_range = [-7.5, -5., -3., -1.5, -0.5, 0.5, 1.5, 3., 5., 7.5]
plt_ticks = plt_range
plot = plt.tricontourf(grid_lons_0, grid_lats, meridional_wind_ERA5_lower_1980_2024, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range)
cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.12, shrink=0.85)
cbar.set_label("[m/s]")
plt.plot(lon_1980_2024_lower, lat_1980_2024_lower, "o", color='black', markersize=2, transform=ccrs.PlateCarree())
axis_x = u"Longitude ["r"$\degree$]"
axis_y = u"Latitude ["r"$\degree$]"
title = "Annual-mean meridional wind at 700-850 hPa, ERA5"
sub_plot.axhspan(6., 31., alpha=0.25, color='darkgrey')
sub_plot.axhline(y=6., linewidth=2, linestyle='--', color='fuchsia')
sub_plot.axhline(y=31., linewidth=2, linestyle='--', color='fuchsia')
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xticks(np.linspace(-180, 180, 7), crs=ccrs.PlateCarree())
sub_plot.set_xticks(np.linspace(-180, 180, 13), minor=True, crs=ccrs.PlateCarree())
sub_plot.set_yticks(np.linspace(-90, 90, 7), crs=ccrs.PlateCarree())
sub_plot.set_yticks(np.linspace(-90, 90, 13), minor=True, crs=ccrs.PlateCarree())
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.xaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.set_label_position('right')
sub_plot.yaxis.tick_right()
plt.savefig(directory_name+"/meridional_wind_ERA5_700hPa_850hPa_stations_observations_1980_2024_cartopy_mod.pdf", dpi=300)
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_700hPa_850hPa_stations_observations_1980_2024_cartopy.pdf", dpi=300)

lon_west, lat_west, data_west = grid_lons_0[west_mask], grid_lats[west_mask], meridional_wind_ERA5_lower_1980_2024[west_mask]
lon_east, lat_east, data_east = grid_lons_0[east_mask], grid_lats[east_mask], meridional_wind_ERA5_lower_1980_2024[east_mask]

data_west = data_west[west_polar_mask]
data_east = data_east[east_polar_mask]

plt.figure(figsize=fig_size_3)
sub_plot = plt.axes(projection=ccrs.Robinson())
sub_plot.set_global()
sub_plot.coastlines(linewidth=0.5)
gl = sub_plot.gridlines(color='grey', alpha=0.5, linewidth=0.5, draw_labels=True)
_min = np.nanmin(meridional_wind_ERA5_lower_1980_2024)
_max = np.nanmax(meridional_wind_ERA5_lower_1980_2024)
print(_min, _max)
plt_range = [-7.5, -5., -3., -1.5, -0.5, 0.5, 1.5, 3., 5., 7.5]
plt_ticks = plt_range
plot_1 = plt.tricontourf(lon_west_polar, lat_west_polar, data_west, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range, transform=ccrs.PlateCarree())
plot_2 = plt.tricontourf(lon_east_polar, lat_east_polar, data_east, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range, transform=ccrs.PlateCarree())
plt.plot(lon_1980_2024_lower, lat_1980_2024_lower, "o", color='black', markersize=1, transform=ccrs.PlateCarree())
title = r"$[v]_{700-850}$"u",\nERA5 original"
gl.top_labels = False
gl.bottom_labels = False
gl.right_labels = False
gl.left_labels = False
plt.savefig(directory_name+"/meridional_wind_ERA5_700hPa_850hPa_1980_2024_cartopy_mod.pdf", dpi=300)
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_700hPa_850hPa_1980_2024_cartopy.pdf", dpi=300)

if reanalysis_mapping == "MERRA2" or reanalysis_mapping == "CESM2":
    meridional_wind_an_ERA5_1980_2024_averaged_lower_mod = np.nan_to_num(meridional_wind_an_ERA5_1980_2024_averaged_lower)
else:
    meridional_wind_an_ERA5_1980_2024_averaged_lower_mod = meridional_wind_an_ERA5_1980_2024_averaged_lower

lon_west, lat_west, data_west = grid_lons_0[west_mask], grid_lats[west_mask], meridional_wind_an_ERA5_1980_2024_averaged_lower_mod[west_mask]
lon_east, lat_east, data_east = grid_lons_0[east_mask], grid_lats[east_mask], meridional_wind_an_ERA5_1980_2024_averaged_lower_mod[east_mask]

data_west = data_west[west_polar_mask]
data_east = data_east[east_polar_mask]

plt.figure(figsize=fig_size_3)
sub_plot = plt.axes(projection=ccrs.Robinson())
sub_plot.set_global()
sub_plot.coastlines(linewidth=0.5)
gl = sub_plot.gridlines(color='grey', alpha=0.5, linewidth=0.5, draw_labels=True)
_min = np.nanmin(meridional_wind_an_ERA5_1980_2024_averaged_lower_mod)
_max = np.nanmax(meridional_wind_an_ERA5_1980_2024_averaged_lower_mod)
print(_min, _max)
plt_range = [-7.5, -5., -3., -1.5, -0.5, 0.5, 1.5, 3., 5., 7.5]
plt_ticks = plt_range
plot_1 = plt.tricontourf(lon_west_polar, lat_west_polar, data_west, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range, transform=ccrs.PlateCarree())
plot_2 = plt.tricontourf(lon_east_polar, lat_east_polar, data_east, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range, transform=ccrs.PlateCarree())
plt.plot(lon_1980_2024_lower, lat_1980_2024_lower, "o", color='black', markersize=1, transform=ccrs.PlateCarree())
title = r"$[v]_{700-850}$"u",\nERA5 reconstruction"
gl.top_labels = False
gl.bottom_labels = False
gl.right_labels = False
gl.left_labels = False
plt.savefig(directory_name+"/meridional_wind_ERA5_700hPa_850hPa_1980_2024_analysis_reconstructed_cartopy_mod.pdf", dpi=300)
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_700hPa_850hPa_1980_2024_analysis_reconstructed_cartopy.pdf", dpi=300)

if reanalysis_mapping == "MERRA2" or reanalysis_mapping == "CESM2":
    meridional_wind_obs_ERA5_1980_2024_averaged_lower_mod = np.nan_to_num(meridional_wind_obs_ERA5_1980_2024_averaged_lower)
else:
    meridional_wind_obs_ERA5_1980_2024_averaged_lower_mod = meridional_wind_obs_ERA5_1980_2024_averaged_lower

lon_west, lat_west, data_west = grid_lons_0[west_mask], grid_lats[west_mask], meridional_wind_obs_ERA5_1980_2024_averaged_lower_mod[west_mask]
lon_east, lat_east, data_east = grid_lons_0[east_mask], grid_lats[east_mask], meridional_wind_obs_ERA5_1980_2024_averaged_lower_mod[east_mask]

data_west = data_west[west_polar_mask]
data_east = data_east[east_polar_mask]

plt.figure(figsize=fig_size_3)
sub_plot = plt.axes(projection=ccrs.Robinson())
sub_plot.set_global()
sub_plot.coastlines(linewidth=0.5)
gl = sub_plot.gridlines(color='grey', alpha=0.5, linewidth=0.5, draw_labels=True)
_min = np.nanmin(meridional_wind_obs_ERA5_1980_2024_averaged_lower_mod)
_max = np.nanmax(meridional_wind_obs_ERA5_1980_2024_averaged_lower_mod)
print(_min, _max)
plt_range = [-7.5, -5., -3., -1.5, -0.5, 0.5, 1.5, 3., 5., 7.5]
plt_ticks = plt_range
plot_1 = plt.tricontourf(lon_west_polar, lat_west_polar, data_west, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range, transform=ccrs.PlateCarree())
plot_2 = plt.tricontourf(lon_east_polar, lat_east_polar, data_east, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range, transform=ccrs.PlateCarree())
plt.plot(lon_1980_2024_lower, lat_1980_2024_lower, "o", color='black', markersize=1, transform=ccrs.PlateCarree())
title = r"$[v]_{700-850}$"u", reconstruction\nfrom observations"
gl.top_labels = False
gl.bottom_labels = False
gl.right_labels = False
gl.left_labels = False
plt.savefig(directory_name+"/meridional_wind_ERA5_700hPa_850hPa_1980_2024_observations_reconstructed_cartopy_mod.pdf", dpi=300)
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_700hPa_850hPa_1980_2024_observations_reconstructed_cartopy.pdf", dpi=300)

if reanalysis_mapping == "MERRA2" or reanalysis_mapping == "CESM2":
    meridional_wind_ERA5_1980_2024_averaged_1000hPa_mod = np.nan_to_num(meridional_wind_ERA5_1980_2024_averaged_1000hPa)
else:
    meridional_wind_ERA5_1980_2024_averaged_1000hPa_mod = meridional_wind_ERA5_1980_2024_averaged_1000hPa

lon_west, lat_west, data_west = grid_lons_0[west_mask], grid_lats[west_mask], meridional_wind_ERA5_1980_2024_averaged_1000hPa_mod[west_mask]
lon_east, lat_east, data_east = grid_lons_0[east_mask], grid_lats[east_mask], meridional_wind_ERA5_1980_2024_averaged_1000hPa_mod[east_mask]

data_west = data_west[west_polar_mask]
data_east = data_east[east_polar_mask]

plt.figure(figsize=fig_size_2)
sub_plot = plt.axes(projection=ccrs.Robinson())
sub_plot.set_global()
sub_plot.coastlines(linewidth=0.5)
gl = sub_plot.gridlines(color='grey', alpha=0.5, linewidth=0.5, draw_labels=True)
_min = np.nanmin(meridional_wind_ERA5_1980_2024_averaged_1000hPa_mod)
_max = np.nanmax(meridional_wind_ERA5_1980_2024_averaged_1000hPa_mod)
print(_min, _max)
plt_range = [-7.5, -5., -3., -1.5, -0.5, 0.5, 1.5, 3., 5., 7.5]
plt_ticks = plt_range
plot_1 = plt.tricontourf(lon_west_polar, lat_west_polar, data_west, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range, transform=ccrs.PlateCarree())
plot_2 = plt.tricontourf(lon_east_polar, lat_east_polar, data_east, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range, transform=ccrs.PlateCarree())
cbar = plt.colorbar(plot_1, ticks=plt_ticks, spacing='uniform', orientation='horizontal', fraction=0.1, pad=0.075, shrink=0.8)
cbar.set_label("[m/s]")
plt.plot(lon_1980_2024_lower, lat_1980_2024_lower, "o", color='black', markersize=1, transform=ccrs.PlateCarree())
title = r"$[v]_{1000}$"u",\nERA5 original"
gl.top_labels = False
gl.bottom_labels = False
gl.right_labels = False
gl.left_labels = False
plt.savefig(directory_name+"/meridional_wind_ERA5_1000hPa_1980_2024_analysis_original_cartopy_"+reanalysis_mapping+"_v"+version+"_mod.pdf", dpi=300)
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_1000hPa_1980_2024_analysis_original_cartopy_"+reanalysis_mapping+"_v"+version+".pdf", dpi=300)

if reanalysis_mapping == "MERRA2" or reanalysis_mapping == "CESM2":
    meridional_wind_an_ERA5_1980_2024_averaged_1000hPa_mod = np.nan_to_num(meridional_wind_an_ERA5_1980_2024_averaged_1000hPa)
else:
    meridional_wind_an_ERA5_1980_2024_averaged_1000hPa_mod = meridional_wind_an_ERA5_1980_2024_averaged_1000hPa

lon_west, lat_west, data_west = grid_lons_0[west_mask], grid_lats[west_mask], meridional_wind_an_ERA5_1980_2024_averaged_1000hPa_mod[west_mask]
lon_east, lat_east, data_east = grid_lons_0[east_mask], grid_lats[east_mask], meridional_wind_an_ERA5_1980_2024_averaged_1000hPa_mod[east_mask]

data_west = data_west[west_polar_mask]
data_east = data_east[east_polar_mask]

plt.figure(figsize=fig_size_2)
sub_plot = plt.axes(projection=ccrs.Robinson())
sub_plot.set_global()
sub_plot.coastlines(linewidth=0.5)
gl = sub_plot.gridlines(color='grey', alpha=0.5, linewidth=0.5, draw_labels=True)
_min = np.nanmin(meridional_wind_an_ERA5_1980_2024_averaged_1000hPa_mod)
_max = np.nanmax(meridional_wind_an_ERA5_1980_2024_averaged_1000hPa_mod)
print(_min, _max)
plt_range = [-7.5, -5., -3., -1.5, -0.5, 0.5, 1.5, 3., 5., 7.5]
plt_ticks = plt_range
plot_1 = plt.tricontourf(lon_west_polar, lat_west_polar, data_west, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range, transform=ccrs.PlateCarree())
plot_2 = plt.tricontourf(lon_east_polar, lat_east_polar, data_east, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range, transform=ccrs.PlateCarree())
cbar = plt.colorbar(plot_1, ticks=plt_ticks, spacing='uniform', orientation='horizontal', fraction=0.1, pad=0.075, shrink=0.8)
cbar.set_label("[m/s]")
plt.plot(lon_1980_2024_lower, lat_1980_2024_lower, "o", color='black', markersize=1, transform=ccrs.PlateCarree())
title = r"$[v]_{1000}$"u",\nERA5 reconstruction"
gl.top_labels = False
gl.bottom_labels = False
gl.right_labels = False
gl.left_labels = False
plt.savefig(directory_name+"/meridional_wind_ERA5_1000hPa_1980_2024_analysis_reconstructed_cartopy_"+reanalysis_mapping+"_v"+version+"_mod.pdf", dpi=300)
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_1000hPa_1980_2024_analysis_reconstructed_cartopy_"+reanalysis_mapping+"_v"+version+".pdf", dpi=300)

if reanalysis_mapping == "MERRA2" or reanalysis_mapping == "CESM2":
    meridional_wind_ERA5_1980_2024_averaged_1000hPa_diff_mod = np.nan_to_num(meridional_wind_ERA5_1980_2024_averaged_1000hPa_diff)
else:
    meridional_wind_ERA5_1980_2024_averaged_1000hPa_diff_mod = meridional_wind_ERA5_1980_2024_averaged_1000hPa_diff

lon_west, lat_west, data_west = grid_lons_0[west_mask], grid_lats[west_mask], meridional_wind_ERA5_1980_2024_averaged_1000hPa_diff_mod[west_mask]
lon_east, lat_east, data_east = grid_lons_0[east_mask], grid_lats[east_mask], meridional_wind_ERA5_1980_2024_averaged_1000hPa_diff_mod[east_mask]

data_west = data_west[west_polar_mask]
data_east = data_east[east_polar_mask]

plt.figure(figsize=fig_size_2)
sub_plot = plt.axes(projection=ccrs.Robinson())
sub_plot.set_global()
sub_plot.coastlines(linewidth=0.5)
gl = sub_plot.gridlines(color='grey', alpha=0.5, linewidth=0.5, draw_labels=True)
_min = np.nanmin(meridional_wind_ERA5_1980_2024_averaged_1000hPa_diff_mod)
_max = np.nanmax(meridional_wind_ERA5_1980_2024_averaged_1000hPa_diff_mod)
print("min/max for differences at 1000 hPa: ", _min, _max)
plt_range = [-1.5, -1., -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1., 1.5]
plt_ticks = plt_range
plot_1 = plt.tricontourf(lon_west_polar, lat_west_polar, data_west, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range, transform=ccrs.PlateCarree())
plot_2 = plt.tricontourf(lon_east_polar, lat_east_polar, data_east, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range, transform=ccrs.PlateCarree())
cbar = plt.colorbar(plot_1, ticks=plt_ticks, spacing='uniform', orientation='horizontal', fraction=0.1, pad=0.075, shrink=0.8)
cbar.set_label("[m/s]")
plt.plot(lon_1980_2024_lower, lat_1980_2024_lower, "o", color='black', markersize=1, transform=ccrs.PlateCarree())
title = r"$\delta[v]_{1000}$"u",\nreconstruction - original"
gl.top_labels = False
gl.bottom_labels = False
gl.right_labels = False
gl.left_labels = False
plt.savefig(directory_name+"/meridional_wind_ERA5_1000hPa_1980_2024_analysis_reconstructed_difference_cartopy_"+reanalysis_mapping+"_v"+version+"_mod.pdf", dpi=300)
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_1000hPa_1980_2024_analysis_reconstructed_difference_cartopy_"+reanalysis_mapping+"_v"+version+".pdf", dpi=300)

ERA5_analysis_upper_difference = 100.*(meridional_wind_an_ERA5_1980_2024_averaged_upper[:]/meridional_wind_ERA5_upper_1980_2024[:] - 1.)
ERA5_observations_upper_difference = 100.*(meridional_wind_obs_ERA5_1980_2024_averaged_upper[:]/meridional_wind_ERA5_upper_1980_2024[:] - 1.)
ERA5_analysis_lower_difference = 100.*(meridional_wind_an_ERA5_1980_2024_averaged_lower[:]/meridional_wind_ERA5_lower_1980_2024[:] - 1.)
ERA5_observations_lower_difference = 100.*(meridional_wind_obs_ERA5_1980_2024_averaged_lower[:]/meridional_wind_ERA5_lower_1980_2024[:] - 1.)
print(ERA5_analysis_upper_difference)

lon_west, lat_west, data_west = grid_lons_0[west_mask], grid_lats[west_mask], ERA5_analysis_upper_difference[west_mask]
lon_east, lat_east, data_east = grid_lons_0[east_mask], grid_lats[east_mask], ERA5_analysis_upper_difference[east_mask]

data_west = data_west[west_polar_mask]
data_east = data_east[east_polar_mask]

plt.figure(figsize=fig_size_2)
sub_plot = plt.axes(projection=ccrs.Robinson())
sub_plot.set_global()
sub_plot.coastlines(linewidth=0.5)
gl = sub_plot.gridlines(color='grey', alpha=0.5, linewidth=0.5, draw_labels=True)
_min = np.nanmin(ERA5_analysis_upper_difference)
_max = np.nanmax(ERA5_analysis_upper_difference)
print(_min, _max)
plt_range = [-150., -100., -60., -30., -10., 10., 30., 60., 100., 150.]
plt_ticks = plt_range
plot_1 = plt.tricontourf(lon_west_polar, lat_west_polar, data_west, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range, transform=ccrs.PlateCarree())
plot_2 = plt.tricontourf(lon_east_polar, lat_east_polar, data_east, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range, transform=ccrs.PlateCarree())
plt.plot(lon_1980_2024_upper, lat_1980_2024_upper, "o", color='black', markersize=1, transform=ccrs.PlateCarree())
title = "Relative difference in "r"$[v]_{200-300}$"u"\nbetween ERA5 reconstruction and ERA5 original"
gl.top_labels = False
gl.bottom_labels = False
gl.right_labels = False
gl.left_labels = False
plt.savefig(directory_name+"/meridional_wind_ERA5_200hPa_300hPa_1980_2024_analysis_reconstructed_difference_cartopy_mod.pdf", dpi=300)
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_200hPa_300hPa_1980_2024_analysis_reconstructed_difference_cartopy.pdf", dpi=300)

plt.figure(figsize=(8, 4))
plt_range = [-150., -100., -60., -30., -10., 10., 30., 60., 100., 150.]
plt_ticks = plt_range
cbar = plt.colorbar(plot_1, ticks=plt_ticks, spacing='uniform', orientation='horizontal')
cbar.set_label("[%]")
label_size = matplotlib.rcParams['axes.labelsize'] # Could be a number or string like 'medium'
plt.axis('off')
plt.tight_layout()
plt.savefig(directory_name+"/colorbar_mod.pdf", dpi=300)

lon_west, lat_west, data_west = grid_lons_0[west_mask], grid_lats[west_mask], ERA5_observations_upper_difference[west_mask]
lon_east, lat_east, data_east = grid_lons_0[east_mask], grid_lats[east_mask], ERA5_observations_upper_difference[east_mask]

data_west = data_west[west_polar_mask]
data_east = data_east[east_polar_mask]

plt.figure(figsize=fig_size_2)
sub_plot = plt.axes(projection=ccrs.Robinson())
sub_plot.set_global()
sub_plot.coastlines(linewidth=0.5)
gl = sub_plot.gridlines(color='grey', alpha=0.5, linewidth=0.5, draw_labels=True)
_min = np.nanmin(ERA5_observations_upper_difference)
_max = np.nanmax(ERA5_observations_upper_difference)
print(_min, _max)
plt_range = [-150., -100., -60., -30., -10., 10., 30., 60., 100., 150.]
plt_ticks = plt_range
plot_1 = plt.tricontourf(lon_west_polar, lat_west_polar, data_west, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range, transform=ccrs.PlateCarree())
plot_2 = plt.tricontourf(lon_east_polar, lat_east_polar, data_east, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range, transform=ccrs.PlateCarree())
plt.plot(lon_1980_2024_upper, lat_1980_2024_upper, "o", color='black', markersize=1, transform=ccrs.PlateCarree())
title = "Relative difference in "r"$[v]_{200-300}$"u"\nbetween reconstruction from obs. and ERA5 original"
gl.top_labels = False
gl.bottom_labels = False
gl.right_labels = False
gl.left_labels = False
plt.savefig(directory_name+"/meridional_wind_ERA5_200hPa_300hPa_1980_2024_observations_reconstructed_difference_cartopy_mod.pdf", dpi=300)
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_200hPa_300hPa_1980_2024_observations_reconstructed_difference_cartopy.pdf", dpi=300)

if reanalysis_mapping == "MERRA2" or reanalysis_mapping == "CESM2":
    ERA5_analysis_lower_difference_mod = np.nan_to_num(ERA5_analysis_lower_difference)
else:
    ERA5_analysis_lower_difference_mod = ERA5_analysis_lower_difference

lon_west, lat_west, data_west = grid_lons_0[west_mask], grid_lats[west_mask], ERA5_analysis_lower_difference_mod[west_mask]
lon_east, lat_east, data_east = grid_lons_0[east_mask], grid_lats[east_mask], ERA5_analysis_lower_difference_mod[east_mask]

data_west = data_west[west_polar_mask]
data_east = data_east[east_polar_mask]

plt.figure(figsize=fig_size_2)
sub_plot = plt.axes(projection=ccrs.Robinson())
sub_plot.set_global()
sub_plot.coastlines(linewidth=0.5)
gl = sub_plot.gridlines(color='grey', alpha=0.5, linewidth=0.5, draw_labels=True)
_min = np.nanmin(ERA5_analysis_lower_difference_mod)
_max = np.nanmax(ERA5_analysis_lower_difference_mod)
print(_min, _max)
plt_range = [-150., -100., -60., -30., -10., 10., 30., 60., 100., 150.]
plt_ticks = plt_range
plot_1 = plt.tricontourf(lon_west_polar, lat_west_polar, data_west, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range, transform=ccrs.PlateCarree())
plot_2 = plt.tricontourf(lon_east_polar, lat_east_polar, data_east, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range, transform=ccrs.PlateCarree())
plt.plot(lon_1980_2024_lower, lat_1980_2024_lower, "o", color='black', markersize=1, transform=ccrs.PlateCarree())
title = "Relative difference in "r"$[v]_{700-850}$"u"\nbetween ERA5 reconstruction and ERA5 original"
gl.top_labels = False
gl.bottom_labels = False
gl.right_labels = False
gl.left_labels = False
plt.savefig(directory_name+"/meridional_wind_ERA5_700hPa_850hPa_1980_2024_analysis_reconstructed_difference_cartopy_mod.pdf", dpi=300)
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_700hPa_850hPa_1980_2024_analysis_reconstructed_difference_cartopy.pdf", dpi=300)

if reanalysis_mapping == "MERRA2" or reanalysis_mapping == "CESM2":
    ERA5_observations_lower_difference_mod = np.nan_to_num(ERA5_observations_lower_difference)
else:
    ERA5_observations_lower_difference_mod = ERA5_observations_lower_difference

lon_west, lat_west, data_west = grid_lons_0[west_mask], grid_lats[west_mask], ERA5_observations_lower_difference_mod[west_mask]
lon_east, lat_east, data_east = grid_lons_0[east_mask], grid_lats[east_mask], ERA5_observations_lower_difference_mod[east_mask]

data_west = data_west[west_polar_mask]
data_east = data_east[east_polar_mask]

plt.figure(figsize=fig_size_2)
sub_plot = plt.axes(projection=ccrs.Robinson())
sub_plot.set_global()
sub_plot.coastlines(linewidth=0.5)
gl = sub_plot.gridlines(color='grey', alpha=0.5, linewidth=0.5, draw_labels=True)
_min = np.nanmin(ERA5_observations_lower_difference_mod)
_max = np.nanmax(ERA5_observations_lower_difference_mod)
print(_min, _max)
plt_range = [-150., -100., -60., -30., -10., 10., 30., 60., 100., 150.]
plt_ticks = plt_range
plot_1 = plt.tricontourf(lon_west_polar, lat_west_polar, data_west, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range, transform=ccrs.PlateCarree())
plot_2 = plt.tricontourf(lon_east_polar, lat_east_polar, data_east, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range, transform=ccrs.PlateCarree())
plt.plot(lon_1980_2024_lower, lat_1980_2024_lower, "o", color='black', markersize=1, transform=ccrs.PlateCarree())
title = "Relative difference in "r"$[v]_{700-850}$"u"\nbetween reconstruction from obs. and ERA5 original"
gl.top_labels = False
gl.bottom_labels = False
gl.right_labels = False
gl.left_labels = False
plt.savefig(directory_name+"/meridional_wind_ERA5_700hPa_850hPa_1980_2024_observations_reconstructed_difference_cartopy_mod.pdf", dpi=300)
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_700hPa_850hPa_1980_2024_observations_reconstructed_difference_cartopy.pdf", dpi=300)

cmap_one_way = cm.get_cmap('Greens')

ERA5_analysis_difference_upper = np.mean(ERA5_analysis_difference[:, 6:9, :], axis=(0, 1))
ERA5_observations_difference_upper = np.mean(ERA5_observations_difference[:, 6:9, :], axis=(0, 1))
ERA5_analysis_difference_lower = np.mean(ERA5_analysis_difference[:, 2:4, :], axis=(0, 1))
ERA5_observations_difference_lower = np.mean(ERA5_observations_difference[:, 2:4, :], axis=(0, 1))
print(ERA5_analysis_upper_difference)

lon_west, lat_west, data_west = grid_lons_0[west_mask], grid_lats[west_mask], ERA5_analysis_difference_upper[west_mask]
lon_east, lat_east, data_east = grid_lons_0[east_mask], grid_lats[east_mask], ERA5_analysis_difference_upper[east_mask]

data_west = data_west[west_polar_mask]
data_east = data_east[east_polar_mask]

plt.figure(figsize=fig_size_2)
sub_plot = plt.axes(projection=ccrs.Robinson())
sub_plot.set_global()
sub_plot.coastlines(linewidth=0.5)
gl = sub_plot.gridlines(color='grey', alpha=0.5, linewidth=0.5, draw_labels=True)
_min = np.nanmin(ERA5_analysis_difference_upper)
_max = np.nanmax(ERA5_analysis_difference_upper)
print(_min, _max)
plt_range = [0., 0.1, 0.2, 0.4, 0.6, 0.9, 1.2, 1.6, 2., 2.5, 3.]
plt_ticks = plt_range
plot_1 = plt.tricontourf(lon_west_polar, lat_west_polar, data_west, plt_range, cmap=cmap_one_way, extend='max', levels=plt_range, transform=ccrs.PlateCarree())
plot_2 = plt.tricontourf(lon_east_polar, lat_east_polar, data_east, plt_range, cmap=cmap_one_way, extend='max', levels=plt_range, transform=ccrs.PlateCarree())
plt.plot(lon_1980_2024_upper, lat_1980_2024_upper, "o", color='black', markersize=1, transform=ccrs.PlateCarree())
title = "Absolute difference in "r"$[v]_{200-300}$"u"\nbetween ERA5 reconstruction and ERA5 original"
gl.top_labels = False
gl.bottom_labels = False
gl.right_labels = False
gl.left_labels = False
plt.savefig(directory_name+"/meridional_wind_ERA5_200hPa_300hPa_1980_2024_analysis_reconstructed_absolute_difference_cartopy_mod.pdf", dpi=300)
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_200hPa_300hPa_1980_2024_analysis_reconstructed_absolute_difference_cartopy.pdf", dpi=300)

plt.figure(figsize=(8, 4))
plt_range = [0., 0.1, 0.2, 0.4, 0.6, 0.9, 1.2, 1.6, 2., 2.5, 3.]
plt_ticks = plt_range
cbar = plt.colorbar(plot_1, ticks=plt_ticks, spacing='uniform', orientation='horizontal')#, extend='max')
cbar.set_label("[m/s]")
label_size = matplotlib.rcParams['axes.labelsize'] # Could be a number or string like 'medium'
plt.axis('off')
plt.tight_layout()
plt.savefig(directory_name+"/colorbar_mod2.pdf", dpi=300)

lon_west, lat_west, data_west = grid_lons_0[west_mask], grid_lats[west_mask], ERA5_observations_difference_upper[west_mask]
lon_east, lat_east, data_east = grid_lons_0[east_mask], grid_lats[east_mask], ERA5_observations_difference_upper[east_mask]

data_west = data_west[west_polar_mask]
data_east = data_east[east_polar_mask]

plt.figure(figsize=fig_size_2)
sub_plot = plt.axes(projection=ccrs.Robinson())
sub_plot.set_global()
sub_plot.coastlines(linewidth=0.5)
gl = sub_plot.gridlines(color='grey', alpha=0.5, linewidth=0.5, draw_labels=True)
_min = np.nanmin(ERA5_observations_difference_upper)
_max = np.nanmax(ERA5_observations_difference_upper)
print(_min, _max)
plt_range = [0., 0.1, 0.2, 0.4, 0.6, 0.9, 1.2, 1.6, 2., 2.5, 3.]
plt_ticks = plt_range
plot_1 = plt.tricontourf(lon_west_polar, lat_west_polar, data_west, plt_range, cmap=cmap_one_way, extend='max', levels=plt_range, transform=ccrs.PlateCarree())
plot_2 = plt.tricontourf(lon_east_polar, lat_east_polar, data_east, plt_range, cmap=cmap_one_way, extend='max', levels=plt_range, transform=ccrs.PlateCarree())
plt.plot(lon_1980_2024_upper, lat_1980_2024_upper, "o", color='black', markersize=1, transform=ccrs.PlateCarree())
title = "Absolute difference in "r"$[v]_{200-300}$"u"\nbetween reconstruction from obs. and ERA5 original"
gl.top_labels = False
gl.bottom_labels = False
gl.right_labels = False
gl.left_labels = False
plt.savefig(directory_name+"/meridional_wind_ERA5_200hPa_300hPa_1980_2024_observations_reconstructed_absolute_difference_cartopy_mod.pdf", dpi=300)
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_200hPa_300hPa_1980_2024_observations_reconstructed_absolute_difference_cartopy.pdf", dpi=300)

if reanalysis_mapping == "MERRA2" or reanalysis_mapping == "CESM2":
    ERA5_analysis_difference_lower_mod = np.nan_to_num(ERA5_analysis_difference_lower)
else:
    ERA5_analysis_difference_lower_mod = ERA5_analysis_difference_lower

lon_west, lat_west, data_west = grid_lons_0[west_mask], grid_lats[west_mask], ERA5_analysis_difference_lower_mod[west_mask]
lon_east, lat_east, data_east = grid_lons_0[east_mask], grid_lats[east_mask], ERA5_analysis_difference_lower_mod[east_mask]

data_west = data_west[west_polar_mask]
data_east = data_east[east_polar_mask]

plt.figure(figsize=fig_size_2)
sub_plot = plt.axes(projection=ccrs.Robinson())
sub_plot.set_global()
sub_plot.coastlines(linewidth=0.5)
gl = sub_plot.gridlines(color='grey', alpha=0.5, linewidth=0.5, draw_labels=True)
_min = np.nanmin(ERA5_analysis_difference_lower_mod)
_max = np.nanmax(ERA5_analysis_difference_lower_mod)
print(_min, _max)
plt_range = [0., 0.1, 0.2, 0.4, 0.6, 0.9, 1.2, 1.6, 2., 2.5, 3.]
plt_ticks = plt_range
plot_1 = plt.tricontourf(lon_west_polar, lat_west_polar, data_west, plt_range, cmap=cmap_one_way, extend='max', levels=plt_range, transform=ccrs.PlateCarree())
plot_2 = plt.tricontourf(lon_east_polar, lat_east_polar, data_east, plt_range, cmap=cmap_one_way, extend='max', levels=plt_range, transform=ccrs.PlateCarree())
plt.plot(lon_1980_2024_lower, lat_1980_2024_lower, "o", color='black', markersize=1, transform=ccrs.PlateCarree())
title = "Absolute difference in "r"$[v]_{700-850}$"u"\nbetween ERA5 reconstruction and ERA5 original"
gl.top_labels = False
gl.bottom_labels = False
gl.right_labels = False
gl.left_labels = False
plt.savefig(directory_name+"/meridional_wind_ERA5_700hPa_850hPa_1980_2024_analysis_reconstructed_absolute_difference_cartopy_mod.pdf", dpi=300)
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_700hPa_850hPa_1980_2024_analysis_reconstructed_absolute_difference_cartopy.pdf", dpi=300)

if reanalysis_mapping == "MERRA2" or reanalysis_mapping == "CESM2":
    ERA5_observations_difference_lower_mod = np.nan_to_num(ERA5_observations_difference_lower)
else:
    ERA5_observations_difference_lower_mod = ERA5_observations_difference_lower

lon_west, lat_west, data_west = grid_lons_0[west_mask], grid_lats[west_mask], ERA5_observations_difference_lower_mod[west_mask]
lon_east, lat_east, data_east = grid_lons_0[east_mask], grid_lats[east_mask], ERA5_observations_difference_lower_mod[east_mask]

data_west = data_west[west_polar_mask]
data_east = data_east[east_polar_mask]

plt.figure(figsize=fig_size_2)
sub_plot = plt.axes(projection=ccrs.Robinson())
sub_plot.set_global()
sub_plot.coastlines(linewidth=0.5)
gl = sub_plot.gridlines(color='grey', alpha=0.5, linewidth=0.5, draw_labels=True)
_min = np.nanmin(ERA5_observations_difference_lower_mod)
_max = np.nanmax(ERA5_observations_difference_lower_mod)
print(_min, _max)
plt_range = [0., 0.1, 0.2, 0.4, 0.6, 0.9, 1.2, 1.6, 2., 2.5, 3.]
plt_ticks = plt_range
plot_1 = plt.tricontourf(lon_west_polar, lat_west_polar, data_west, plt_range, cmap=cmap_one_way, extend='max', levels=plt_range, transform=ccrs.PlateCarree())
plot_2 = plt.tricontourf(lon_east_polar, lat_east_polar, data_east, plt_range, cmap=cmap_one_way, extend='max', levels=plt_range, transform=ccrs.PlateCarree())
plt.plot(lon_1980_2024_lower, lat_1980_2024_lower, "o", color='black', markersize=1, transform=ccrs.PlateCarree())
title = "Absolute difference in "r"$[v]_{700-850}$"u"\nbetween reconstruction from obs. and ERA5 original"
gl.top_labels = False
gl.bottom_labels = False
gl.right_labels = False
gl.left_labels = False
plt.savefig(directory_name+"/meridional_wind_ERA5_700hPa_850hPa_1980_2024_observations_reconstructed_absolute_difference_cartopy_mod.pdf", dpi=300)
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_700hPa_850hPa_1980_2024_observations_reconstructed_absolute_difference_cartopy.pdf", dpi=300)

years = [1980+i for i in range(45)]

for k in range(len(grid_levels)):
    relative_difference_an_global = ERA5_analysis_difference_modified_global[:, k]/ERA5_analysis_modified_global[:, k]
    relative_difference_obs_global = ERA5_observations_difference_modified_global[:, k]/ERA5_analysis_modified_global[:, k]
    relative_difference_an_NHC = ERA5_analysis_difference_modified_NHC[:, k]/ERA5_analysis_modified_NHC[:, k]
    relative_difference_obs_NHC = ERA5_observations_difference_modified_NHC[:, k]/ERA5_analysis_modified_NHC[:, k]
    relative_difference_an_SHC = ERA5_analysis_difference_modified_SHC[:, k]/ERA5_analysis_modified_SHC[:, k]
    relative_difference_obs_SHC = ERA5_observations_difference_modified_SHC[:, k]/ERA5_analysis_modified_SHC[:, k]

    print(k, int(grid_levels[k]))
    if grid_levels[k] == 925.:
        slope, intercept, r_value, p_value, standard_error = stats.linregress(years[12:], relative_difference_an_global[12:])
        print(slope, standard_error)
        slope, intercept, r_value, p_value, standard_error = stats.linregress(years[12:], relative_difference_obs_global[12:])
        print(slope, standard_error)
        slope, intercept, r_value, p_value, standard_error = stats.linregress(years[12:], relative_difference_an_NHC[12:])
        print(slope, standard_error)
        slope, intercept, r_value, p_value, standard_error = stats.linregress(years[12:], relative_difference_obs_NHC[12:])
        print(slope, standard_error)
        slope, intercept, r_value, p_value, standard_error = stats.linregress(years[12:], relative_difference_an_SHC[12:])
        print(slope, standard_error)
        slope, intercept, r_value, p_value, standard_error = stats.linregress(years[12:], relative_difference_obs_SHC[12:])
        print(slope, standard_error)
    else:
        slope, intercept, r_value, p_value, standard_error = stats.linregress(years, relative_difference_an_global)
        print(slope, standard_error)
        slope, intercept, r_value, p_value, standard_error = stats.linregress(years, relative_difference_obs_global)
        print(slope, standard_error)
        slope, intercept, r_value, p_value, standard_error = stats.linregress(years, relative_difference_an_NHC)
        print(slope, standard_error)
        slope, intercept, r_value, p_value, standard_error = stats.linregress(years, relative_difference_obs_NHC)
        print(slope, standard_error)
        slope, intercept, r_value, p_value, standard_error = stats.linregress(years, relative_difference_an_SHC)
        print(slope, standard_error)
        slope, intercept, r_value, p_value, standard_error = stats.linregress(years, relative_difference_obs_SHC)
        print(slope, standard_error)

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = np.nanmin(ERA5_analysis_difference_modified_global[:, :]/ERA5_analysis_modified_global[:, :])
_max = np.nanmax(ERA5_analysis_difference_modified_global[:, :]/ERA5_analysis_modified_global[:, :])
print(_min, _max)
for k in range(len(grid_levels)):
    if grid_levels[k] >= 700.:
        if grid_levels[k] == 925.:
            plt.plot(years[12:], ERA5_analysis_difference_modified_global[12:, k]/ERA5_analysis_modified_global[12:, k], color='C9', linestyle='--', linewidth=1.5, marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.15*k, label=str(int(grid_levels[k]))+' hPa')
        else:
            plt.plot(years, ERA5_analysis_difference_modified_global[:, k]/ERA5_analysis_modified_global[:, k], color='C9', linestyle='--', linewidth=1.5, marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.15*k, label=str(int(grid_levels[k]))+' hPa')
    elif grid_levels[k] <= 250. and grid_levels[k] >= 100.:
        plt.plot(years, ERA5_analysis_difference_modified_global[:, k]/ERA5_analysis_modified_global[:, k], color='C5', linestyle='-', linewidth=1., marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.15*(k-7), label=str(int(grid_levels[k]))+' hPa')
    elif grid_levels[k] <= 70.:
        plt.plot(years, ERA5_analysis_difference_modified_global[:, k]/ERA5_analysis_modified_global[:, k], color='C7', linestyle='-.', linewidth=1.75, marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.25*(k-11), label=str(int(grid_levels[k]))+' hPa')
    else:
        plt.plot(years, ERA5_analysis_difference_modified_global[:, k]/ERA5_analysis_modified_global[:, k], color='C4', linestyle=':', linewidth=2., marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.15*(k-4), label=str(int(grid_levels[k]))+' hPa')
sub_plot.axvline(c='k', zorder=-1)
sub_plot.legend(ncol=4, loc="upper left", fontsize=11)
axis_x = "Year"
axis_y = "Relative absolute difference"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(1979, 2025)
sub_plot.set_ylim(0., 2.)
sub_plot.set_xticks(np.linspace(1980, 2020, 5))
sub_plot.set_xticks(np.linspace(1980, 2024, 45), minor=True)
sub_plot.set_yticks(np.linspace(0., 2., 6))
sub_plot.set_yticks(np.linspace(0., 2., 21), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
title = "Relative absolute difference in "r"$v$"u" between\nERA5 reconstruction and ERA5 original, global"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_1980_2024_analysis_difference_global.pdf", dpi=300)

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = np.nanmin(ERA5_observations_difference_modified_global[:, :]/ERA5_analysis_modified_global[:, :])
_max = np.nanmax(ERA5_observations_difference_modified_global[:, :]/ERA5_analysis_modified_global[:, :])
print(_min, _max)
for k in range(len(grid_levels)):
    if grid_levels[k] >= 700.:
        if grid_levels[k] == 925.:
            plt.plot(years[12:], ERA5_observations_difference_modified_global[12:, k]/ERA5_analysis_modified_global[12:, k], color='C9', linestyle='--', linewidth=1.5, marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.15*k, label=str(int(grid_levels[k]))+' hPa')
        else:
            plt.plot(years, ERA5_observations_difference_modified_global[:, k]/ERA5_analysis_modified_global[:, k], color='C9', linestyle='--', linewidth=1.5, marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.15*k, label=str(int(grid_levels[k]))+' hPa')
    elif grid_levels[k] <= 250. and grid_levels[k] >= 100.:
        plt.plot(years, ERA5_observations_difference_modified_global[:, k]/ERA5_analysis_modified_global[:, k], color='C5', linestyle='-', linewidth=1., marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.15*(k-7), label=str(int(grid_levels[k]))+' hPa')
    elif grid_levels[k] <= 70.:
        plt.plot(years, ERA5_observations_difference_modified_global[:, k]/ERA5_analysis_modified_global[:, k], color='C7', linestyle='-.', linewidth=1.75, marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.25*(k-11), label=str(int(grid_levels[k]))+' hPa')
    else:
        plt.plot(years, ERA5_observations_difference_modified_global[:, k]/ERA5_analysis_modified_global[:, k], color='C4', linestyle=':', linewidth=2., marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.15*(k-4), label=str(int(grid_levels[k]))+' hPa')
sub_plot.axvline(c='k', zorder=-1)
sub_plot.legend(ncol=4, loc="upper left", fontsize=11)
axis_x = "Year"
axis_y = "Relative absolute difference"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(1979, 2025)
sub_plot.set_ylim(0., 2.)
sub_plot.set_xticks(np.linspace(1980, 2020, 5))
sub_plot.set_xticks(np.linspace(1980, 2024, 45), minor=True)
sub_plot.set_yticks(np.linspace(0., 2., 6))
sub_plot.set_yticks(np.linspace(0., 2., 21), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
title = "Relative absolute difference in "r"$v$"u" between\nreconstruction from obs. and ERA5 original, global"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_1980_2024_observations_difference_global.pdf", dpi=300)

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = np.nanmin(ERA5_analysis_difference_modified_NHC[:, :]/ERA5_analysis_modified_NHC[:, :])
_max = np.nanmax(ERA5_analysis_difference_modified_NHC[:, :]/ERA5_analysis_modified_NHC[:, :])
print(_min, _max)
for k in range(len(grid_levels)):
    if grid_levels[k] >= 700.:
        if grid_levels[k] == 925.:
            plt.plot(years[12:], ERA5_analysis_difference_modified_NHC[12:, k]/ERA5_analysis_modified_NHC[12:, k], color='C9', linestyle='--', linewidth=1.5, marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.15*k, label=str(int(grid_levels[k]))+' hPa')
        else:
            plt.plot(years, ERA5_analysis_difference_modified_NHC[:, k]/ERA5_analysis_modified_NHC[:, k], color='C9', linestyle='--', linewidth=1.5, marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.15*k, label=str(int(grid_levels[k]))+' hPa')
    elif grid_levels[k] <= 250. and grid_levels[k] >= 100.:
        plt.plot(years, ERA5_analysis_difference_modified_NHC[:, k]/ERA5_analysis_modified_NHC[:, k], color='C5', linestyle='-', linewidth=1., marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.15*(k-7), label=str(int(grid_levels[k]))+' hPa')
    elif grid_levels[k] <= 70.:
        plt.plot(years, ERA5_analysis_difference_modified_NHC[:, k]/ERA5_analysis_modified_NHC[:, k], color='C7', linestyle='-.', linewidth=1.75, marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.25*(k-11), label=str(int(grid_levels[k]))+' hPa')
    else:
        plt.plot(years, ERA5_analysis_difference_modified_NHC[:, k]/ERA5_analysis_modified_NHC[:, k], color='C4', linestyle=':', linewidth=2., marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.15*(k-4), label=str(int(grid_levels[k]))+' hPa')
sub_plot.axvline(c='k', zorder=-1)
sub_plot.legend(ncol=4, loc="upper left", fontsize=11)
axis_x = "Year"
axis_y = "Relative absolute difference"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(1979, 2025)
sub_plot.set_ylim(0., 2.)
sub_plot.set_xticks(np.linspace(1980, 2020, 5))
sub_plot.set_xticks(np.linspace(1980, 2024, 45), minor=True)
sub_plot.set_yticks(np.linspace(0., 2., 6))
sub_plot.set_yticks(np.linspace(0., 2., 21), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
title = "Relative absolute difference in "r"$v$"u" between\nERA5 reconstruction and ERA5 original, NHC"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_1980_2024_analysis_difference_NHC.pdf", dpi=300)

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = np.nanmin(ERA5_observations_difference_modified_NHC[:, :]/ERA5_analysis_modified_NHC[:, :])
_max = np.nanmax(ERA5_observations_difference_modified_NHC[:, :]/ERA5_analysis_modified_NHC[:, :])
print(_min, _max)
for k in range(len(grid_levels)):
    if grid_levels[k] >= 700.:
        if grid_levels[k] == 925.:
            plt.plot(years[12:], ERA5_observations_difference_modified_NHC[12:, k]/ERA5_analysis_modified_NHC[12:, k], color='C9', linestyle='--', linewidth=1.5, marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.15*k, label=str(int(grid_levels[k]))+' hPa')
        else:
            plt.plot(years, ERA5_observations_difference_modified_NHC[:, k]/ERA5_analysis_modified_NHC[:, k], color='C9', linestyle='--', linewidth=1.5, marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.15*k, label=str(int(grid_levels[k]))+' hPa')
    elif grid_levels[k] <= 250. and grid_levels[k] >= 100.:
        plt.plot(years, ERA5_observations_difference_modified_NHC[:, k]/ERA5_analysis_modified_NHC[:, k], color='C5', linestyle='-', linewidth=1., marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.15*(k-7), label=str(int(grid_levels[k]))+' hPa')
    elif grid_levels[k] <= 70.:
        plt.plot(years, ERA5_observations_difference_modified_NHC[:, k]/ERA5_analysis_modified_NHC[:, k], color='C7', linestyle='-.', linewidth=1.75, marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.25*(k-11), label=str(int(grid_levels[k]))+' hPa')
    else:
        plt.plot(years, ERA5_observations_difference_modified_NHC[:, k]/ERA5_analysis_modified_NHC[:, k], color='C4', linestyle=':', linewidth=2., marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.15*(k-4), label=str(int(grid_levels[k]))+' hPa')
sub_plot.axvline(c='k', zorder=-1)
sub_plot.legend(ncol=4, loc="upper left", fontsize=11)
axis_x = "Year"
axis_y = "Relative absolute difference"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(1979, 2025)
sub_plot.set_ylim(0., 2.)
sub_plot.set_xticks(np.linspace(1980, 2020, 5))
sub_plot.set_xticks(np.linspace(1980, 2024, 45), minor=True)
sub_plot.set_yticks(np.linspace(0., 2., 6))
sub_plot.set_yticks(np.linspace(0., 2., 21), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
title = "Relative absolute difference in "r"$v$"u" between\nreconstruction from obs. and ERA5 original, NHC"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_1980_2024_observations_difference_NHC.pdf", dpi=300)

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = np.nanmin(ERA5_analysis_difference_modified_SHC[:, :]/ERA5_analysis_modified_SHC[:, :])
_max = np.nanmax(ERA5_analysis_difference_modified_SHC[:, :]/ERA5_analysis_modified_SHC[:, :])
print(_min, _max)
for k in range(len(grid_levels)):
    if grid_levels[k] >= 700.:
        if grid_levels[k] == 925.:
            plt.plot(years[12:], ERA5_analysis_difference_modified_SHC[12:, k]/ERA5_analysis_modified_SHC[12:, k], color='C9', linestyle='--', linewidth=1.5, marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.15*k, label=str(int(grid_levels[k]))+' hPa')
        else:
            plt.plot(years, ERA5_analysis_difference_modified_SHC[:, k]/ERA5_analysis_modified_SHC[:, k], color='C9', linestyle='--', linewidth=1.5, marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.15*k, label=str(int(grid_levels[k]))+' hPa')
    elif grid_levels[k] <= 250. and grid_levels[k] >= 100.:
        plt.plot(years, ERA5_analysis_difference_modified_SHC[:, k]/ERA5_analysis_modified_SHC[:, k], color='C5', linestyle='-', linewidth=1., marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.15*(k-7), label=str(int(grid_levels[k]))+' hPa')
    elif grid_levels[k] <= 70.:
        plt.plot(years, ERA5_analysis_difference_modified_SHC[:, k]/ERA5_analysis_modified_SHC[:, k], color='C7', linestyle='-.', linewidth=1.75, marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.25*(k-11), label=str(int(grid_levels[k]))+' hPa')
    else:
        plt.plot(years, ERA5_analysis_difference_modified_SHC[:, k]/ERA5_analysis_modified_SHC[:, k], color='C4', linestyle=':', linewidth=2., marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.15*(k-4), label=str(int(grid_levels[k]))+' hPa')
sub_plot.axvline(c='k', zorder=-1)
sub_plot.legend(ncol=4, loc="upper left", fontsize=11)
axis_x = "Year"
axis_y = "Relative absolute difference"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(1979, 2025)
sub_plot.set_ylim(0., 2.)
sub_plot.set_xticks(np.linspace(1980, 2020, 5))
sub_plot.set_xticks(np.linspace(1980, 2024, 45), minor=True)
sub_plot.set_yticks(np.linspace(0., 2., 6))
sub_plot.set_yticks(np.linspace(0., 2., 21), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
title = "Relative absolute difference in "r"$v$"u" between\nERA5 reconstruction and ERA5 original, SHC"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_1980_2024_analysis_difference_SHC.pdf", dpi=300)

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = np.nanmin(ERA5_observations_difference_modified_SHC[:, :]/ERA5_analysis_modified_SHC[:, :])
_max = np.nanmax(ERA5_observations_difference_modified_SHC[:, :]/ERA5_analysis_modified_SHC[:, :])
print(_min, _max)
for k in range(len(grid_levels)):
    if grid_levels[k] >= 700.:
        if grid_levels[k] == 925.:
            plt.plot(years[12:], ERA5_observations_difference_modified_SHC[12:, k]/ERA5_analysis_modified_SHC[12:, k], color='C9', linestyle='--', linewidth=1.5, marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.15*k, label=str(int(grid_levels[k]))+' hPa')
        else:
            plt.plot(years, ERA5_observations_difference_modified_SHC[:, k]/ERA5_analysis_modified_SHC[:, k], color='C9', linestyle='--', linewidth=1.5, marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.15*k, label=str(int(grid_levels[k]))+' hPa')
    elif grid_levels[k] <= 250. and grid_levels[k] >= 100.:
        plt.plot(years, ERA5_observations_difference_modified_SHC[:, k]/ERA5_analysis_modified_SHC[:, k], color='C5', linestyle='-', linewidth=1., marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.15*(k-7), label=str(int(grid_levels[k]))+' hPa')
    elif grid_levels[k] <= 70.:
        plt.plot(years, ERA5_observations_difference_modified_SHC[:, k]/ERA5_analysis_modified_SHC[:, k], color='C7', linestyle='-.', linewidth=1.75, marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.25*(k-11), label=str(int(grid_levels[k]))+' hPa')
    else:
        plt.plot(years, ERA5_observations_difference_modified_SHC[:, k]/ERA5_analysis_modified_SHC[:, k], color='C4', linestyle=':', linewidth=2., marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.15*(k-4), label=str(int(grid_levels[k]))+' hPa')
sub_plot.axvline(c='k', zorder=-1)
sub_plot.legend(ncol=4, loc="upper left", fontsize=11)
axis_x = "Year"
axis_y = "Relative absolute difference"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(1979, 2025)
sub_plot.set_ylim(0., 2.)
sub_plot.set_xticks(np.linspace(1980, 2020, 5))
sub_plot.set_xticks(np.linspace(1980, 2024, 45), minor=True)
sub_plot.set_yticks(np.linspace(0., 2., 6))
sub_plot.set_yticks(np.linspace(0., 2., 21), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
title = "Relative absolute difference in "r"$v$"u" between\nreconstruction from obs. and ERA5 original, SHC"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_1980_2024_observations_difference_SHC.pdf", dpi=300)

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = np.nanmin(ERA5_analysis_difference_modified_global[:, :-1]/ERA5_analysis_modified_global[:, :-1])
_max = np.nanmax(ERA5_analysis_difference_modified_global[:, :-1]/ERA5_analysis_modified_global[:, :-1])
print(_min, _max)
for k in range(len(grid_levels[:-1])):
    if grid_levels[k] >= 700.:
        if grid_levels[k] == 925.:
            plt.plot(years[12:], ERA5_analysis_difference_modified_global[12:, k]/ERA5_analysis_modified_global[12:, k], color='C9', linestyle='--', linewidth=1.5, marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.15*k, label=str(int(grid_levels[k]))+' hPa')
        else:
            plt.plot(years, ERA5_analysis_difference_modified_global[:, k]/ERA5_analysis_modified_global[:, k], color='C9', linestyle='--', linewidth=1.5, marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.15*k, label=str(int(grid_levels[k]))+' hPa')
    elif grid_levels[k] <= 250. and grid_levels[k] >= 100.:
        plt.plot(years, ERA5_analysis_difference_modified_global[:, k]/ERA5_analysis_modified_global[:, k], color='C5', linestyle='-', linewidth=1., marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.15*(k-7), label=str(int(grid_levels[k]))+' hPa')
    elif grid_levels[k] <= 70.:
        plt.plot(years, ERA5_analysis_difference_modified_global[:, k]/ERA5_analysis_modified_global[:, k], color='C7', linestyle='-.', linewidth=1.75, marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.25*(k-11), label=str(int(grid_levels[k]))+' hPa')
    else:
        plt.plot(years, ERA5_analysis_difference_modified_global[:, k]/ERA5_analysis_modified_global[:, k], color='C4', linestyle=':', linewidth=2., marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.15*(k-4), label=str(int(grid_levels[k]))+' hPa')
sub_plot.axvline(c='k', zorder=-1)
sub_plot.legend(ncol=4, loc="upper left", fontsize=11)
axis_x = "Year"
axis_y = "Relative absolute difference"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(1979, 2025)
sub_plot.set_ylim(0.2, 1.2)
sub_plot.set_xticks(np.linspace(1980, 2020, 5))
sub_plot.set_xticks(np.linspace(1980, 2024, 45), minor=True)
sub_plot.set_yticks(np.linspace(0.2, 1.2, 6))
sub_plot.set_yticks(np.linspace(0.2, 1.2, 21), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
title = "Relative absolute difference in "r"$v$"u" between\nERA5 reconstruction and ERA5 original, global"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_1980_2024_analysis_difference_global_mod.pdf", dpi=300)

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = np.nanmin(ERA5_observations_difference_modified_global[:, :-1]/ERA5_analysis_modified_global[:, :-1])
_max = np.nanmax(ERA5_observations_difference_modified_global[:, :-1]/ERA5_analysis_modified_global[:, :-1])
print(_min, _max)
for k in range(len(grid_levels[:-1])):
    if grid_levels[k] >= 700.:
        if grid_levels[k] == 925.:
            plt.plot(years[12:], ERA5_observations_difference_modified_global[12:, k]/ERA5_analysis_modified_global[12:, k], color='C9', linestyle='--', linewidth=1.5, marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.15*k, label=str(int(grid_levels[k]))+' hPa')
        else:
            plt.plot(years, ERA5_observations_difference_modified_global[:, k]/ERA5_analysis_modified_global[:, k], color='C9', linestyle='--', linewidth=1.5, marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.15*k, label=str(int(grid_levels[k]))+' hPa')
    elif grid_levels[k] <= 250. and grid_levels[k] >= 100.:
        plt.plot(years, ERA5_observations_difference_modified_global[:, k]/ERA5_analysis_modified_global[:, k], color='C5', linestyle='-', linewidth=1., marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.15*(k-7), label=str(int(grid_levels[k]))+' hPa')
    elif grid_levels[k] <= 70.:
        plt.plot(years, ERA5_observations_difference_modified_global[:, k]/ERA5_analysis_modified_global[:, k], color='C7', linestyle='-.', linewidth=1.75, marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.25*(k-11), label=str(int(grid_levels[k]))+' hPa')
    else:
        plt.plot(years, ERA5_observations_difference_modified_global[:, k]/ERA5_analysis_modified_global[:, k], color='C4', linestyle=':', linewidth=2., marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.15*(k-4), label=str(int(grid_levels[k]))+' hPa')
sub_plot.axvline(c='k', zorder=-1)
sub_plot.legend(ncol=4, loc="upper left", fontsize=11)
axis_x = "Year"
axis_y = "Relative absolute difference"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(1979, 2025)
sub_plot.set_ylim(0.2, 1.2)
sub_plot.set_xticks(np.linspace(1980, 2020, 5))
sub_plot.set_xticks(np.linspace(1980, 2024, 45), minor=True)
sub_plot.set_yticks(np.linspace(0.2, 1.2, 6))
sub_plot.set_yticks(np.linspace(0.2, 1.2, 21), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
title = "Relative absolute difference in "r"$v$"u" between\nreconstruction from obs. and ERA5 original, global"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_1980_2024_observations_difference_global_mod.pdf", dpi=300)

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = np.nanmin(ERA5_analysis_difference_modified_NHC[:, :-1]/ERA5_analysis_modified_NHC[:, :-1])
_max = np.nanmax(ERA5_analysis_difference_modified_NHC[:, :-1]/ERA5_analysis_modified_NHC[:, :-1])
print(_min, _max)
for k in range(len(grid_levels[:-1])):
    if grid_levels[k] >= 700.:
        if grid_levels[k] == 925.:
            plt.plot(years[12:], ERA5_analysis_difference_modified_NHC[12:, k]/ERA5_analysis_modified_NHC[12:, k], color='C9', linestyle='--', linewidth=1.5, marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.15*k, label=str(int(grid_levels[k]))+' hPa')
        else:
            plt.plot(years, ERA5_analysis_difference_modified_NHC[:, k]/ERA5_analysis_modified_NHC[:, k], color='C9', linestyle='--', linewidth=1.5, marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.15*k, label=str(int(grid_levels[k]))+' hPa')
    elif grid_levels[k] <= 250. and grid_levels[k] >= 100.:
        plt.plot(years, ERA5_analysis_difference_modified_NHC[:, k]/ERA5_analysis_modified_NHC[:, k], color='C5', linestyle='-', linewidth=1., marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.15*(k-7), label=str(int(grid_levels[k]))+' hPa')
    elif grid_levels[k] <= 70.:
        plt.plot(years, ERA5_analysis_difference_modified_NHC[:, k]/ERA5_analysis_modified_NHC[:, k], color='C7', linestyle='-.', linewidth=1.75, marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.25*(k-11), label=str(int(grid_levels[k]))+' hPa')
    else:
        plt.plot(years, ERA5_analysis_difference_modified_NHC[:, k]/ERA5_analysis_modified_NHC[:, k], color='C4', linestyle=':', linewidth=2., marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.15*(k-4), label=str(int(grid_levels[k]))+' hPa')
sub_plot.axvline(c='k', zorder=-1)
sub_plot.legend(ncol=4, loc="upper left", fontsize=11)
axis_x = "Year"
axis_y = "Relative absolute difference"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(1979, 2025)
sub_plot.set_ylim(0.2, 1.2)
sub_plot.set_xticks(np.linspace(1980, 2020, 5))
sub_plot.set_xticks(np.linspace(1980, 2024, 45), minor=True)
sub_plot.set_yticks(np.linspace(0.2, 1.2, 6))
sub_plot.set_yticks(np.linspace(0.2, 1.2, 21), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
title = "Relative absolute difference in "r"$v$"u" between\nERA5 reconstruction and ERA5 original, NHC"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_1980_2024_analysis_difference_NHC_mod.pdf", dpi=300)

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = np.nanmin(ERA5_observations_difference_modified_NHC[:, :-1]/ERA5_analysis_modified_NHC[:, :-1])
_max = np.nanmax(ERA5_observations_difference_modified_NHC[:, :-1]/ERA5_analysis_modified_NHC[:, :-1])
print(_min, _max)
for k in range(len(grid_levels[:-1])):
    if grid_levels[k] >= 700.:
        if grid_levels[k] == 925.:
            plt.plot(years[12:], ERA5_observations_difference_modified_NHC[12:, k]/ERA5_analysis_modified_NHC[12:, k], color='C9', linestyle='--', linewidth=1.5, marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.15*k, label=str(int(grid_levels[k]))+' hPa')
        else:
            plt.plot(years, ERA5_observations_difference_modified_NHC[:, k]/ERA5_analysis_modified_NHC[:, k], color='C9', linestyle='--', linewidth=1.5, marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.15*k, label=str(int(grid_levels[k]))+' hPa')
    elif grid_levels[k] <= 250. and grid_levels[k] >= 100.:
        plt.plot(years, ERA5_observations_difference_modified_NHC[:, k]/ERA5_analysis_modified_NHC[:, k], color='C5', linestyle='-', linewidth=1., marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.15*(k-7), label=str(int(grid_levels[k]))+' hPa')
    elif grid_levels[k] <= 70.:
        plt.plot(years, ERA5_observations_difference_modified_NHC[:, k]/ERA5_analysis_modified_NHC[:, k], color='C7', linestyle='-.', linewidth=1.75, marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.25*(k-11), label=str(int(grid_levels[k]))+' hPa')
    else:
        plt.plot(years, ERA5_observations_difference_modified_NHC[:, k]/ERA5_analysis_modified_NHC[:, k], color='C4', linestyle=':', linewidth=2., marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.15*(k-4), label=str(int(grid_levels[k]))+' hPa')
sub_plot.axvline(c='k', zorder=-1)
sub_plot.legend(ncol=4, loc="upper left", fontsize=11)
axis_x = "Year"
axis_y = "Relative absolute difference"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(1979, 2025)
sub_plot.set_ylim(0.2, 1.2)
sub_plot.set_xticks(np.linspace(1980, 2020, 5))
sub_plot.set_xticks(np.linspace(1980, 2024, 45), minor=True)
sub_plot.set_yticks(np.linspace(0.2, 1.2, 6))
sub_plot.set_yticks(np.linspace(0.2, 1.2, 21), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
title = "Relative absolute difference in "r"$v$"u" between\nreconstruction from obs. and ERA5 original, NHC"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_1980_2024_observations_difference_NHC_mod.pdf", dpi=300)

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = np.nanmin(ERA5_analysis_difference_modified_SHC[:, :-1]/ERA5_analysis_modified_SHC[:, :-1])
_max = np.nanmax(ERA5_analysis_difference_modified_SHC[:, :-1]/ERA5_analysis_modified_SHC[:, :-1])
print(_min, _max)
for k in range(len(grid_levels[:-1])):
    if grid_levels[k] >= 700.:
        if grid_levels[k] == 925.:
            plt.plot(years[12:], ERA5_analysis_difference_modified_SHC[12:, k]/ERA5_analysis_modified_SHC[12:, k], color='C9', linestyle='--', linewidth=1.5, marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.15*k, label=str(int(grid_levels[k]))+' hPa')
        else:
            plt.plot(years, ERA5_analysis_difference_modified_SHC[:, k]/ERA5_analysis_modified_SHC[:, k], color='C9', linestyle='--', linewidth=1.5, marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.15*k, label=str(int(grid_levels[k]))+' hPa')
    elif grid_levels[k] <= 250. and grid_levels[k] >= 100.:
        plt.plot(years, ERA5_analysis_difference_modified_SHC[:, k]/ERA5_analysis_modified_SHC[:, k], color='C5', linestyle='-', linewidth=1., marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.15*(k-7), label=str(int(grid_levels[k]))+' hPa')
    elif grid_levels[k] <= 70.:
        plt.plot(years, ERA5_analysis_difference_modified_SHC[:, k]/ERA5_analysis_modified_SHC[:, k], color='C7', linestyle='-.', linewidth=1.75, marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.25*(k-11), label=str(int(grid_levels[k]))+' hPa')
    else:
        plt.plot(years, ERA5_analysis_difference_modified_SHC[:, k]/ERA5_analysis_modified_SHC[:, k], color='C4', linestyle=':', linewidth=2., marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.15*(k-4), label=str(int(grid_levels[k]))+' hPa')
sub_plot.axvline(c='k', zorder=-1)
sub_plot.legend(ncol=4, loc="upper left", fontsize=11)
axis_x = "Year"
axis_y = "Relative absolute difference"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(1979, 2025)
sub_plot.set_ylim(0.2, 1.2)
sub_plot.set_xticks(np.linspace(1980, 2020, 5))
sub_plot.set_xticks(np.linspace(1980, 2024, 45), minor=True)
sub_plot.set_yticks(np.linspace(0.2, 1.2, 6))
sub_plot.set_yticks(np.linspace(0.2, 1.2, 21), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
title = "Relative absolute difference in "r"$v$"u" between\nERA5 reconstruction and ERA5 original, SHC"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_1980_2024_analysis_difference_SHC_mod.pdf", dpi=300)

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = np.nanmin(ERA5_observations_difference_modified_SHC[:, :-1]/ERA5_analysis_modified_SHC[:, :-1])
_max = np.nanmax(ERA5_observations_difference_modified_SHC[:, :-1]/ERA5_analysis_modified_SHC[:, :-1])
print(_min, _max)
for k in range(len(grid_levels[:-1])):
    if grid_levels[k] >= 700.:
        if grid_levels[k] == 925.:
            plt.plot(years[12:], ERA5_observations_difference_modified_SHC[12:, k]/ERA5_analysis_modified_SHC[12:, k], color='C9', linestyle='--', linewidth=1.5, marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.15*k, label=str(int(grid_levels[k]))+' hPa')
        else:
            plt.plot(years, ERA5_observations_difference_modified_SHC[:, k]/ERA5_analysis_modified_SHC[:, k], color='C9', linestyle='--', linewidth=1.5, marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.15*k, label=str(int(grid_levels[k]))+' hPa')
    elif grid_levels[k] <= 250. and grid_levels[k] >= 100.:
        plt.plot(years, ERA5_observations_difference_modified_SHC[:, k]/ERA5_analysis_modified_SHC[:, k], color='C5', linestyle='-', linewidth=1., marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.15*(k-7), label=str(int(grid_levels[k]))+' hPa')
    elif grid_levels[k] <= 70.:
        plt.plot(years, ERA5_observations_difference_modified_SHC[:, k]/ERA5_analysis_modified_SHC[:, k], color='C7', linestyle='-.', linewidth=1.75, marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.25*(k-11), label=str(int(grid_levels[k]))+' hPa')
    else:
        plt.plot(years, ERA5_observations_difference_modified_SHC[:, k]/ERA5_analysis_modified_SHC[:, k], color='C4', linestyle=':', linewidth=2., marker='o', markersize=3, clip_on=False, zorder=10, alpha=1.-0.15*(k-4), label=str(int(grid_levels[k]))+' hPa')
sub_plot.axvline(c='k', zorder=-1)
sub_plot.legend(ncol=4, loc="upper left", fontsize=11)
axis_x = "Year"
axis_y = "Relative absolute difference"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(1979, 2025)
sub_plot.set_ylim(0.2, 1.2)
sub_plot.set_xticks(np.linspace(1980, 2020, 5))
sub_plot.set_xticks(np.linspace(1980, 2024, 45), minor=True)
sub_plot.set_yticks(np.linspace(0.2, 1.2, 6))
sub_plot.set_yticks(np.linspace(0.2, 1.2, 21), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
title = "Relative absolute difference in "r"$v$"u" between\nreconstruction from obs. and ERA5 original, SHC"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_1980_2024_observations_difference_SHC_mod.pdf", dpi=300)

if distribution == True:
    all_levels_00 = np.load("meridional_wind_observations_pressure_levels_00z_1980_2024.npy")
    all_levels_12 = np.load("meridional_wind_observations_pressure_levels_12z_1980_2024.npy")

    bin_edges = [1., 2., 3., 5., 7., 10., 20., 30., 50., 70., 100., 150., 200., 250., 300., 400., 500., 700., 850., 925., 1000., 9999., 11000.]

    counts, bins = np.histogram(all_levels_00, bins=bin_edges, range=[1., 11000.], density=False)
    print(counts.sum(), np.sum(counts*np.diff(bins)))
    print(counts)
    print(bins)

    bin_labels = [str(int(bin_edges[-2-i])) for i in range(len(bin_edges[:-1]))]
    bin_values = [k for k in range(len(bin_edges[:-1]))]
    print(bin_labels)
    print(bin_values)

    plt.figure(figsize=fig_size_4)
    sub_plot = plt.subplot()
    _min = np.nanmin(counts)
    _max = np.nanmax(counts)
    plt.barh(bin_values, counts[::-1], height=1., align='edge', color='darkgrey', linewidth=1., edgecolor='grey', alpha=0.8)
    sub_plot.axvline(c='k')
    axis_x = u"Number of observations"
    axis_y = u"Pressure [hPa]"
    sub_plot.set_xlabel(axis_x)
    sub_plot.set_ylabel(axis_y)
    if variable == "water_vapour":
        sub_plot.set_xlim([0., 550000.])
    elif variable == "meridional_wind":
        sub_plot.set_xlim([0., 450000.])
    sub_plot.set_ylim([1., 22.])
    if variable == "water_vapour":
        sub_plot.set_xticks(np.linspace(0., 550000., 11))
    elif variable == "meridional_wind":
        sub_plot.set_xticks(np.linspace(0., 450000., 10))
    sub_plot.set_yticks(np.linspace(1.5, 21.5, 21))
    sub_plot.set_yticklabels(bin_labels[1:], fontsize=12)
    sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.xaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.2)
    sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.ticklabel_format(style='sci', axis='x', scilimits=(0,0))
    plt.savefig(directory_name+"/meridional_wind_observations_distribution_pressure_levels_00z_mod.pdf", dpi=300)
    title = u"00 UTC"
    sub_plot.set_title(title, y=1.02)
    plt.tight_layout()
    plt.savefig(directory_name+"/meridional_wind_observations_distribution_pressure_levels_00z.pdf", dpi=300)
        
    counts, bins = np.histogram(all_levels_12, bins=bin_edges, range=[1., 11000.], density=False)
    print(counts.sum(), np.sum(counts*np.diff(bins)))
    print(counts)
    print(bins)

    bin_labels = [str(int(bin_edges[-2-i])) for i in range(len(bin_edges[:-1]))]
    bin_values = [k for k in range(len(bin_edges[:-1]))]
    print(bin_values)

    plt.figure(figsize=fig_size_4)
    sub_plot = plt.subplot()
    _min = np.nanmin(counts)
    _max = np.nanmax(counts)
    plt.barh(bin_values, counts[::-1], height=1., align='edge', color='darkgrey', linewidth=1., edgecolor='grey', alpha=0.8)
    sub_plot.axvline(c='k')
    axis_x = u"Number of observations"
    axis_y = u"Pressure [hPa]"
    sub_plot.set_xlabel(axis_x)
    sub_plot.set_ylabel(axis_y)
    if variable == "water_vapour":
        sub_plot.set_xlim([0., 550000.])
    elif variable == "meridional_wind":
        sub_plot.set_xlim([0., 450000.])
    sub_plot.set_ylim([1., 22.])
    if variable == "water_vapour":
        sub_plot.set_xticks(np.linspace(0., 550000., 11))
    elif variable == "meridional_wind":
        sub_plot.set_xticks(np.linspace(0., 450000., 10))
    sub_plot.set_yticks(np.linspace(1.5, 21.5, 21))
    sub_plot.set_yticklabels(bin_labels[1:], fontsize=12)
    sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.xaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.2)
    sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.ticklabel_format(style='sci', axis='x', scilimits=(0,0))
    plt.savefig(directory_name+"/meridional_wind_observations_distribution_pressure_levels_12z_mod.pdf", dpi=300)
    title = u"12 UTC"
    sub_plot.set_title(title, y=1.02)
    plt.tight_layout()
    plt.savefig(directory_name+"/meridional_wind_observations_distribution_pressure_levels_12z.pdf", dpi=300)

    data = "observations_departures_increments_ERA5_meridional_wind_monthly_1979_2024.txt"

    df = pd.read_fwf(data)
    print(df)

    NHC_min = 6.
    NHC_max = 31.

    number_of_obs_years = np.zeros(45, dtype=np.float32)
    number_of_obs_months = np.zeros(12, dtype=np.float32)
    number_of_obs_levels = np.zeros(21, dtype=np.float32)
    number_of_obs_years_months = np.zeros((45, 12), dtype=np.float32)
    number_of_obs_years_levels = np.zeros((45, 21), dtype=np.float32)
    number_of_obs_years_months_levels = np.zeros((45, 12, 21), dtype=np.float32)

    number_of_obs_years_NHC = np.zeros(45, dtype=np.float32)
    number_of_obs_months_NHC = np.zeros(12, dtype=np.float32)

    for year in range(1980, 2025):
        filtered_df = df[(df['YEAR'] == year)]
        df_mod = filtered_df.reset_index(drop=True)
        print(df_mod)
        if len(df_mod['YEAR']):
            number_of_obs_years[(year-1980)] = int(len(df_mod['YEAR']))
        filtered_df = df[(df['YEAR'] == year) & (df['LATITUDE'] >= NHC_min) & (df['LATITUDE'] <= NHC_max)]
        df_mod = filtered_df.reset_index(drop=True)
        print(df_mod)
        if len(df_mod['YEAR']):
            number_of_obs_years_NHC[(year-1980)] = int(len(df_mod['YEAR']))
        for k in range(len(pressure_levels)):
            filtered_df = df[(df['YEAR'] == year) & (df['PRESSURE_LEVEL_[hPa]'] == pressure_levels[k])]
            df_mod = filtered_df.reset_index(drop=True)
            if len(df_mod['YEAR']):
                number_of_obs_years_levels[(year-1980), k] = int(len(df_mod['YEAR']))
        for month in range(1, 13):
            filtered_df = df[(df['YEAR'] == year) & (df['MONTH'] == month)]
            df_mod = filtered_df.reset_index(drop=True)
            print(df_mod)
            if len(df_mod['YEAR']):
                number_of_obs_years_months[(year-1980), month-1] = int(len(df_mod['YEAR']))
            print(number_of_obs_years_months[(year-1980), month-1])
            for k in range(len(pressure_levels)):
                filtered_df = df[(df['YEAR'] == year) & (df['MONTH'] == month) & (df['PRESSURE_LEVEL_[hPa]'] == pressure_levels[k])]
                df_mod = filtered_df.reset_index(drop=True)
                if len(df_mod['YEAR']):
                    number_of_obs_years_months_levels[(year-1980), month-1, k] = int(len(df_mod['YEAR']))

    for month in range(1, 13):
        filtered_df = df[(df['YEAR'] >= 1980) & (df['YEAR'] <= 2024) & (df['MONTH'] == month)]
        df_mod = filtered_df.reset_index(drop=True)
        print(df_mod)
        if len(df_mod['YEAR']):
            number_of_obs_months[month-1] = int(len(df_mod['YEAR']))
        print(number_of_obs_months[month-1])
        filtered_df = df[(df['YEAR'] >= 1980) & (df['YEAR'] <= 2024) & (df['MONTH'] == month) & (df['LATITUDE'] >= NHC_min) & (df['LATITUDE'] <= NHC_max)]
        df_mod = filtered_df.reset_index(drop=True)
        print(df_mod)
        if len(df_mod['YEAR']):
            number_of_obs_months_NHC[month-1] = int(len(df_mod['YEAR']))
        
    for k in range(len(pressure_levels)):
        filtered_df = df[(df['YEAR'] >= 1980) & (df['YEAR'] <= 2024) & (df['PRESSURE_LEVEL_[hPa]'] == pressure_levels[k])]
        df_mod = filtered_df.reset_index(drop=True)
        if len(df_mod['YEAR']):
            number_of_obs_levels[k] = int(len(df_mod['YEAR']))
        print(number_of_obs_levels[k])

    print(number_of_obs_years)
    print(number_of_obs_months)
    print(number_of_obs_levels)
    print(number_of_obs_years_months)
    print(number_of_obs_years_levels)
    print(number_of_obs_years_months_levels)

    bin_edges = [k for k in range(45)]

    bin_labels = [str(1980+int(bin_edges[5*i])) for i in range(int(len(bin_edges)/5))]
    bin_values = [k for k in range(len(bin_edges))]
    print(bin_labels)
    print(bin_values)

    plt.figure(figsize=fig_size_4)
    sub_plot = plt.subplot()
    _min = np.nanmin(number_of_obs_years)
    _max = np.nanmax(number_of_obs_years)
    plt.bar(bin_values, number_of_obs_years, width=0.8, align='center', color='darkgrey', linewidth=1., edgecolor='grey', alpha=0.8)
    sub_plot.axhline(c='k')
    axis_x = u"Year"
    axis_y = u"Number of observations"
    sub_plot.set_xlabel(axis_x)
    sub_plot.set_ylabel(axis_y)
    sub_plot.set_xlim([-0.5, 44.5])
    sub_plot.set_ylim([0., 250000.])
    sub_plot.set_xticks(np.linspace(0., 40., 9))
    sub_plot.set_xticks(np.linspace(0., 44., 45), minor=True)
    sub_plot.set_xticklabels(bin_labels)
    sub_plot.set_yticks(np.linspace(0., 250000., 6))
    sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.2)
    plt.savefig(directory_name+"/meridional_wind_observations_distribution_years_mod.pdf", dpi=300)
    title = u"Distribution of meridional wind observations over years"
    sub_plot.set_title(title, y=1.02)
    plt.tight_layout()
    plt.savefig(directory_name+"/meridional_wind_observations_distribution_years.pdf", dpi=300)

    plt.figure(figsize=fig_size_4)
    sub_plot = plt.subplot()
    _min = np.nanmin(number_of_obs_years_NHC)
    _max = np.nanmax(number_of_obs_years_NHC)
    plt.bar(bin_values, number_of_obs_years_NHC, width=0.8, align='center', color='darkgrey', linewidth=1., edgecolor='grey', alpha=0.8)
    sub_plot.axhline(c='k')
    axis_x = u"Year"
    axis_y = u"Number of observations"
    sub_plot.set_xlabel(axis_x)
    sub_plot.set_ylabel(axis_y)
    sub_plot.set_xlim([-0.5, 44.5])
    sub_plot.set_ylim([0., 60000.])
    sub_plot.set_xticks(np.linspace(0., 40., 9))
    sub_plot.set_xticks(np.linspace(0., 44., 45), minor=True)
    sub_plot.set_xticklabels(bin_labels)
    sub_plot.set_yticks(np.linspace(0., 60000., 7))
    sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.2)
    plt.savefig(directory_name+"/meridional_wind_observations_distribution_years_NHC_mod.pdf", dpi=300)
    title = u"Distribution of meridional wind observations over years, NHC"
    sub_plot.set_title(title, y=1.02)
    plt.tight_layout()
    plt.savefig(directory_name+"/meridional_wind_observations_distribution_years_NHC.pdf", dpi=300)

    bin_edges = [k for k in range(1, 13)]

    months = ['JAN', 'FEB', 'MAR', 'APR', 'MAY', 'JUN', 'JUL', 'AUG', 'SEP', 'OCT', 'NOV', 'DEC']

    bin_labels = [str(months[i]) for i in range(len(months))]
    bin_values = [k for k in range(len(bin_edges))]
    print(bin_labels)
    print(bin_values)

    plt.figure(figsize=fig_size_4)
    sub_plot = plt.subplot()
    _min = np.nanmin(number_of_obs_months)
    _max = np.nanmax(number_of_obs_months)
    plt.bar(bin_values, number_of_obs_months, width=0.8, align='center', color='darkgrey', linewidth=2., edgecolor='grey', alpha=0.8)
    sub_plot.axhline(c='k')
    axis_x = u"Month"
    axis_y = u"Number of observations"
    sub_plot.set_xlabel(axis_x)
    sub_plot.set_ylabel(axis_y)
    sub_plot.set_xlim([-0.5, 11.5])
    sub_plot.set_ylim([0., 900000.])
    sub_plot.set_xticks(np.linspace(0., 11., 12))
    sub_plot.set_xticklabels(bin_labels)
    sub_plot.set_yticks(np.linspace(0., 900000., 7))
    sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.2)
    plt.savefig(directory_name+"/meridional_wind_observations_distribution_months_mod.pdf", dpi=300)
    title = u"Distribution of meridional wind observations over months"
    sub_plot.set_title(title, y=1.02)
    plt.tight_layout()
    plt.savefig(directory_name+"/meridional_wind_observations_distribution_months.pdf", dpi=300)

    plt.figure(figsize=fig_size_4)
    sub_plot = plt.subplot()
    _min = np.nanmin(number_of_obs_months_NHC)
    _max = np.nanmax(number_of_obs_months_NHC)
    plt.bar(bin_values, number_of_obs_months_NHC, width=0.8, align='center', color='darkgrey', linewidth=2., edgecolor='grey', alpha=0.8)
    sub_plot.axhline(c='k')
    axis_x = u"Month"
    axis_y = u"Number of observations"
    sub_plot.set_xlabel(axis_x)
    sub_plot.set_ylabel(axis_y)
    sub_plot.set_xlim([-0.5, 11.5])
    sub_plot.set_ylim([0., 175000.])
    sub_plot.set_xticks(np.linspace(0., 11., 12))
    sub_plot.set_xticklabels(bin_labels)
    sub_plot.set_yticks(np.linspace(0., 175000., 8))
    sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.2)
    plt.savefig(directory_name+"/meridional_wind_observations_distribution_months_NHC_mod.pdf", dpi=300)
    title = u"Distribution of meridional wind observations over months, NHC"
    sub_plot.set_title(title, y=1.02)
    plt.tight_layout()
    plt.savefig(directory_name+"/meridional_wind_observations_distribution_months_NHC.pdf", dpi=300)

    bin_edges = [k for k in range(len(pressure_levels))]

    bin_labels = [str(pressure_levels[i]) for i in range(len(pressure_levels))]
    bin_values = [k for k in range(len(bin_edges))]
    print(bin_labels)
    print(bin_values)

    plt.figure(figsize=fig_size_4)
    sub_plot = plt.subplot()
    _min = np.nanmin(number_of_obs_levels)
    _max = np.nanmax(number_of_obs_levels)
    plt.bar(bin_values, number_of_obs_levels, width=0.8, align='center', color='darkgrey', linewidth=2., edgecolor='grey', alpha=0.8)
    sub_plot.axhline(c='k')
    axis_x = u"Pressure [hPa]"
    axis_y = u"Number of observations"
    sub_plot.set_xlabel(axis_x)
    sub_plot.set_ylabel(axis_y)
    sub_plot.set_xlim([-0.5, 20.5])
    sub_plot.set_ylim([0., 900000.])
    sub_plot.set_xticks(np.linspace(0., 20., 21))
    sub_plot.set_xticklabels(bin_labels)
    sub_plot.set_yticks(np.linspace(0., 900000., 11))
    sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.2)
    plt.savefig(directory_name+"/meridional_wind_observations_distribution_levels_mod.pdf", dpi=300)
    title = u"Distribution of meridional wind observations over pressure levels"
    sub_plot.set_title(title, y=1.02)
    plt.tight_layout()
    plt.savefig(directory_name+"/meridional_wind_observations_distribution_levels.pdf", dpi=300)

    print(number_of_obs_years_months.flatten())

    bin_edges = [k for k in range(45*12)]

    number_of_obs_years_months_flattened = number_of_obs_years_months[:, :].flatten()

    bin_labels = [str(1980+int(bin_edges[5*i])) for i in range(int(len(bin_edges)/(12*5)))]
    bin_values = [k for k in range(len(bin_edges))]
    print(bin_labels)
    print(bin_values)

    plt.figure(figsize=fig_size_4)
    sub_plot = plt.subplot()
    _min = np.nanmin(number_of_obs_years_months_flattened)
    _max = np.nanmax(number_of_obs_years_months_flattened)
    plt.bar(bin_values, number_of_obs_years_months_flattened, width=0.75, align='edge', color='darkgrey', linewidth=0.25, edgecolor='grey', alpha=0.8)
    sub_plot.axhline(c='k')
    axis_x = u"Year"
    axis_y = u"Number of observations"
    sub_plot.set_xlabel(axis_x)
    sub_plot.set_ylabel(axis_y)
    sub_plot.set_xlim([0., 540.])
    sub_plot.set_ylim([0., 22000.])
    sub_plot.set_xticks(np.linspace(0., 480., 9))
    sub_plot.set_xticks(np.linspace(0., 528., 45), minor=True)
    sub_plot.set_xticklabels(bin_labels)
    sub_plot.set_yticks(np.linspace(0., 22000., 12))
    sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.2)
    plt.savefig(directory_name+"/meridional_wind_observations_distribution_years_months_mod.pdf", dpi=300)
    title = u"Distribution of meridional wind observations over years and months"
    sub_plot.set_title(title, y=1.02)
    plt.tight_layout()
    plt.savefig(directory_name+"/meridional_wind_observations_distribution_years_months.pdf", dpi=300)

    bin_edges = [k for k in range(45)]

    bin_labels = [str(1980+int(bin_edges[5*i])) for i in range(int(len(bin_edges)/5))]
    bin_values = [k for k in range(len(bin_edges))]
    print(bin_labels)
    print(bin_values)

    plt.figure(figsize=fig_size_4)
    sub_plot = plt.subplot()
    _min = np.nanmin(number_of_obs_years_months)
    _max = np.nanmax(number_of_obs_years_months)
    for m in range(len(months)):
        if m > 0:
            bar_height = np.sum(number_of_obs_years_months[:, :m], axis=1).tolist()
            plt.bar(bin_values, number_of_obs_years_months[:, m], bottom=bar_height, width=0.8, align='center', color='C'+str(m % 10), linewidth=1., edgecolor='grey', alpha=0.8-0.2*int(m/10), label=str(months[m]))
        else:
            plt.bar(bin_values, number_of_obs_years_months[:, m], width=0.8, align='center', color='C'+str(m % 10), linewidth=1., edgecolor='grey', alpha=0.8-0.2*int(m/10), label=str(months[m]))
    sub_plot.axhline(c='k')
    sub_plot.legend(bbox_to_anchor=(1., 0.5), loc="center left")
    axis_x = u"Year"
    axis_y = u"Number of observations"
    sub_plot.set_xlabel(axis_x)
    sub_plot.set_ylabel(axis_y)
    sub_plot.set_xlim([-0.5, 44.5])
    sub_plot.set_ylim([0., 250000.])
    sub_plot.set_xticks(np.linspace(0., 40., 9))
    sub_plot.set_xticks(np.linspace(0., 44., 45), minor=True)
    sub_plot.set_xticklabels(bin_labels)
    sub_plot.set_yticks(np.linspace(0., 250000., 11))
    sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.2)
    plt.savefig(directory_name+"/meridional_wind_observations_distribution_years_months_stacked_mod.pdf", dpi=300)
    title = u"Distribution of meridional wind observations over years and months"
    sub_plot.set_title(title, y=1.02)
    plt.tight_layout()
    plt.savefig(directory_name+"/meridional_wind_observations_distribution_years_months_stacked.pdf", dpi=300)

    print(number_of_obs_years_levels.flatten())

    bin_edges = [k for k in range(45*21)]

    number_of_obs_years_levels_flattened = number_of_obs_years_levels[:, :].flatten()

    bin_labels = [str(1980+int(bin_edges[5*i])) for i in range(int(len(bin_edges)/(21*5)))]
    bin_values = [k for k in range(len(bin_edges))]
    print(bin_labels)
    print(bin_values)

    plt.figure(figsize=fig_size_4)
    sub_plot = plt.subplot()
    _min = np.nanmin(number_of_obs_years_levels_flattened)
    _max = np.nanmax(number_of_obs_years_levels_flattened)
    plt.bar(bin_values, number_of_obs_years_levels_flattened, width=0.75, align='edge', color='darkgrey', linewidth=0.25, edgecolor='grey', alpha=0.8)
    sub_plot.axhline(c='k')
    axis_x = u"Year"
    axis_y = u"Number of observations"
    sub_plot.set_xlabel(axis_x)
    sub_plot.set_ylabel(axis_y)
    sub_plot.set_xlim([0., 945.])
    sub_plot.set_ylim([0., 24000.])
    sub_plot.set_xticks(np.linspace(0., 840., 9))
    sub_plot.set_xticks(np.linspace(0., 924., 45), minor=True)
    sub_plot.set_xticklabels(bin_labels)
    sub_plot.set_yticks(np.linspace(0., 24000., 13))
    sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.2)
    plt.savefig(directory_name+"/meridional_wind_observations_distribution_years_levels_mod.pdf", dpi=300)
    title = u"Distribution of meridional wind observations over years and pressure levels"
    sub_plot.set_title(title, y=1.02)
    plt.tight_layout()
    plt.savefig(directory_name+"/meridional_wind_observations_distribution_years_levels.pdf", dpi=300)

    bin_edges = [k for k in range(45)]

    bin_labels = [str(1980+int(bin_edges[5*i])) for i in range(int(len(bin_edges)/5))]
    bin_values = [k for k in range(len(bin_edges))]
    print(bin_labels)
    print(bin_values)

    plt.figure(figsize=fig_size_4)
    sub_plot = plt.subplot()
    _min = np.nanmin(number_of_obs_years_levels)
    _max = np.nanmax(number_of_obs_years_levels)
    for k in range(len(pressure_levels)):
        if k > 0:
            bar_height = np.sum(number_of_obs_years_levels[:, :k], axis=1).tolist()
            plt.bar(bin_values, number_of_obs_years_levels[:, k], bottom=bar_height, width=0.8, align='center', color='C'+str(k % 10), linewidth=1., edgecolor='grey', alpha=0.8-0.2*int(k/10), label=str(pressure_levels[k])+' hPa')
        else:
            plt.bar(bin_values, number_of_obs_years_levels[:, k], width=0.8, align='center', color='C'+str(k % 10), linewidth=1., edgecolor='grey', alpha=0.8-0.2*int(k/10), label=str(pressure_levels[k])+' hPa')
    sub_plot.axhline(c='k')
    sub_plot.legend(bbox_to_anchor=(1., 0.5), loc="center left", fontsize=9, handlelength=1.5, handletextpad=0.2)
    axis_x = u"Year"
    axis_y = u"Number of observations"
    sub_plot.set_xlabel(axis_x)
    sub_plot.set_ylabel(axis_y)
    sub_plot.set_xlim([-0.5, 44.5])
    sub_plot.set_ylim([0., 250000.])
    sub_plot.set_xticks(np.linspace(0., 40., 9))
    sub_plot.set_xticks(np.linspace(0., 44., 45), minor=True)
    sub_plot.set_xticklabels(bin_labels)
    sub_plot.set_yticks(np.linspace(0., 250000., 6))
    sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.2)
    plt.savefig(directory_name+"/meridional_wind_observations_distribution_years_levels_stacked_mod.pdf", dpi=300)
    title = u"Distribution of meridional wind observations\nover years and pressure levels"
    sub_plot.set_title(title, y=1.02)
    plt.tight_layout()
    plt.savefig(directory_name+"/meridional_wind_observations_distribution_years_levels_stacked.pdf", dpi=300)

    print(number_of_obs_years_months_levels.flatten())

    bin_edges = [k for k in range(45*12*21)]

    number_of_obs_years_months_levels_flattened = number_of_obs_years_months_levels[:, :, :].flatten()

    bin_labels = [str(1980+int(bin_edges[5*i])) for i in range(int(len(bin_edges)/(12*21*5)))]
    bin_values = [k for k in range(len(bin_edges))]
    print(bin_labels)
    print(bin_values)

    plt.figure(figsize=fig_size_4)
    sub_plot = plt.subplot()
    _min = np.nanmin(number_of_obs_years_months_levels_flattened)
    _max = np.nanmax(number_of_obs_years_months_levels_flattened)
    plt.bar(bin_values, number_of_obs_years_months_levels_flattened, width=0.75, align='edge', color='darkgrey', linewidth=0.25, edgecolor='grey', alpha=0.8)
    sub_plot.axhline(c='k')
    axis_x = u"Year"
    axis_y = u"Number of observations"
    sub_plot.set_xlabel(axis_x)
    sub_plot.set_ylabel(axis_y)
    sub_plot.set_xlim([0., 11340.])
    sub_plot.set_ylim([0., 2000.])
    sub_plot.set_xticks(np.linspace(0., 10080., 9))
    sub_plot.set_xticks(np.linspace(0., 11088., 45), minor=True)
    sub_plot.set_xticklabels(bin_labels)
    sub_plot.set_yticks(np.linspace(0., 2000., 11))
    sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.2)
    plt.savefig(directory_name+"/meridional_wind_observations_distribution_years_months_levels_mod.pdf", dpi=300)
    title = u"Distribution of meridional wind observations over years, months and pressure levels"
    sub_plot.set_title(title, y=1.02)
    plt.savefig(directory_name+"/meridional_wind_observations_distribution_years_months_levels.pdf", dpi=300)

    all_latitudes_upper_1980_2024_00 = np.load("meridional_wind_observations_latitudes_00z_1980_2024_200hPa_300hPa.npy")
    all_longitudes_upper_1980_2024_00 = np.load("meridional_wind_observations_longitudes_00z_1980_2024_200hPa_300hPa.npy")
    all_latitudes_lower_1980_2024_00 = np.load("meridional_wind_observations_latitudes_00z_1980_2024_700hPa_850hPa.npy")
    all_longitudes_lower_1980_2024_00 = np.load("meridional_wind_observations_longitudes_00z_1980_2024_700hPa_850hPa.npy")
    all_latitudes_upper_1980_2024_12 = np.load("meridional_wind_observations_latitudes_12z_1980_2024_200hPa_300hPa.npy")
    all_longitudes_upper_1980_2024_12 = np.load("meridional_wind_observations_longitudes_12z_1980_2024_200hPa_300hPa.npy")
    all_latitudes_lower_1980_2024_12 = np.load("meridional_wind_observations_latitudes_12z_1980_2024_700hPa_850hPa.npy")
    all_longitudes_lower_1980_2024_12 = np.load("meridional_wind_observations_longitudes_12z_1980_2024_700hPa_850hPa.npy")

    all_latitudes_upper_1980_2024_00_NHC = np.load("meridional_wind_observations_latitudes_00z_1980_2024_200hPa_300hPa_NHC.npy")
    all_longitudes_upper_1980_2024_00_NHC = np.load("meridional_wind_observations_longitudes_00z_1980_2024_200hPa_300hPa_NHC.npy")
    all_latitudes_lower_1980_2024_00_NHC = np.load("meridional_wind_observations_latitudes_00z_1980_2024_700hPa_850hPa_NHC.npy")
    all_longitudes_lower_1980_2024_00_NHC = np.load("meridional_wind_observations_longitudes_00z_1980_2024_700hPa_850hPa_NHC.npy")
    all_latitudes_upper_1980_2024_12_NHC = np.load("meridional_wind_observations_latitudes_12z_1980_2024_200hPa_300hPa_NHC.npy")
    all_longitudes_upper_1980_2024_12_NHC = np.load("meridional_wind_observations_longitudes_12z_1980_2024_200hPa_300hPa_NHC.npy")
    all_latitudes_lower_1980_2024_12_NHC = np.load("meridional_wind_observations_latitudes_12z_1980_2024_700hPa_850hPa_NHC.npy")
    all_longitudes_lower_1980_2024_12_NHC = np.load("meridional_wind_observations_longitudes_12z_1980_2024_700hPa_850hPa_NHC.npy")

    all_latitudes_upper_1980_2024 = np.concatenate((all_latitudes_upper_1980_2024_00, all_latitudes_upper_1980_2024_12), axis=None)
    all_longitudes_upper_1980_2024 = np.concatenate((all_longitudes_upper_1980_2024_00, all_longitudes_upper_1980_2024_12), axis=None)
    all_latitudes_lower_1980_2024 = np.concatenate((all_latitudes_lower_1980_2024_00, all_latitudes_lower_1980_2024_12), axis=None)
    all_longitudes_lower_1980_2024 = np.concatenate((all_longitudes_lower_1980_2024_00, all_longitudes_lower_1980_2024_12), axis=None)

    all_latitudes_upper_1980_2024_NHC = np.concatenate((all_latitudes_upper_1980_2024_00_NHC, all_latitudes_upper_1980_2024_12_NHC), axis=None)
    all_longitudes_upper_1980_2024_NHC = np.concatenate((all_longitudes_upper_1980_2024_00_NHC, all_longitudes_upper_1980_2024_12_NHC), axis=None)
    all_latitudes_lower_1980_2024_NHC = np.concatenate((all_latitudes_lower_1980_2024_00_NHC, all_latitudes_lower_1980_2024_12_NHC), axis=None)
    all_longitudes_lower_1980_2024_NHC = np.concatenate((all_longitudes_lower_1980_2024_00_NHC, all_longitudes_lower_1980_2024_12_NHC), axis=None)

    bin_edges_lat = [-90., -75., -60., -45., -30., -15., 0., 15., 30., 45., 60., 75., 90.]
    bin_edges_lon = [-180., -150., -120., -90., -60., -30., 0., 30., 60., 90., 120., 150., 180.]

    counts_lat, bins_lat = np.histogram(all_latitudes_upper_1980_2024, bins=bin_edges_lat, range=[-90., 90.], density=False)
    print(counts_lat.sum(), np.sum(counts_lat*np.diff(bins_lat)))
    print(counts_lat)
    print(bins_lat)

    counts_lon, bins_lon = np.histogram(all_longitudes_upper_1980_2024, bins=bin_edges_lon, range=[-180., 180.], density=False)
    print(counts_lon.sum(), np.sum(counts_lon*np.diff(bins_lon)))
    print(counts_lon)
    print(bins_lon)

    counts_lat_NHC, bins_lat_NHC = np.histogram(all_latitudes_upper_1980_2024_NHC, bins=bin_edges_lat, range=[-90., 90.], density=False)
    print(counts_lat_NHC.sum(), np.sum(counts_lat_NHC*np.diff(bins_lat_NHC)))
    print(counts_lat_NHC)
    print(bins_lat_NHC)

    counts_lon_NHC, bins_lon_NHC = np.histogram(all_longitudes_upper_1980_2024_NHC, bins=bin_edges_lon, range=[-180., 180.], density=False)
    print(counts_lon_NHC.sum(), np.sum(counts_lon_NHC*np.diff(bins_lon_NHC)))
    print(counts_lon_NHC)
    print(bins_lon_NHC)

    bin_labels_lat = [int(bin_edges_lat[i]) for i in range(len(bin_edges_lat))]
    bin_values_lat = [k for k in range(len(bin_edges_lat[:-1]))]
    bin_values_lat_NHC = [k for k in range(len(bin_edges_lat[:-1]))]
    print(bin_values_lat)

    bin_labels_lon = [int(bin_edges_lon[i]) for i in range(len(bin_edges_lon))]
    bin_values_lon = [k for k in range(len(bin_edges_lon[:-1]))]
    bin_values_lon_NHC = [k for k in range(len(bin_edges_lon[:-1]))]
    print(bin_values_lon)

    plt.figure(figsize=(4 * 1.5 * 0.85, 6 * 0.85))
    sub_plot = plt.subplot()
    _min = np.nanmin(counts_lat)
    _max = np.nanmax(counts_lat)
    plt.bar(bin_values_lat, counts_lat, width=1., align='edge', color='darkgrey', linewidth=1., edgecolor='grey', alpha=0.8)
    plt.bar(bin_values_lat_NHC, counts_lat_NHC, width=1., align='edge', color='fuchsia', linewidth=1., edgecolor='fuchsia')
    sub_plot.axhline(c='k')
    axis_y = u"Number of observations"
    sub_plot.set_ylabel(axis_y, rotation=270, labelpad=28)
    sub_plot.set_xlim([0., 12.])
    if variable == "water_vapour":
        sub_plot.set_ylim([0., 500000.])
    elif variable == "meridional_wind":
        sub_plot.set_ylim([0., 600000.])
    sub_plot.set_xticks(np.linspace(0., 12., 13))
    sub_plot.set_xticklabels([])
    if variable == "water_vapour":
        sub_plot.set_yticks(np.linspace(0., 500000., 11))
    elif variable == "meridional_wind":
        sub_plot.set_yticks(np.linspace(0., 600000., 7))
    sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.2)
    sub_plot.ticklabel_format(style='sci', axis='y', scilimits=(0,0))
    sub_plot.yaxis.get_offset_text().set_rotation(270)
    sub_plot.tick_params(labelrotation=270)#labelsize=26, labelrotation=270)
    plt.tight_layout()
    if variable == "water_vapour":
        plt.savefig(directory_name+"/specific_humidity_observations_distribution_latitudes_1980_2024_200hPa_300hPa_modified.pdf", dpi=300)
    else:
        plt.savefig(directory_name+"/"+variable+"_observations_distribution_latitudes_1980_2024_200hPa_300hPa_modified.pdf", dpi=300)
    if variable == "water_vapour":
        title = u"Distribution of specific humidity observations on latitude, 1980-2024, 200-300 hPa"
    elif variable == "meridional_wind":
        title = u"Distribution of meridional wind observations on latitude, 1980-2024, 200-300 hPa"
    sub_plot.set_title(title, y=1.02)
    plt.tight_layout()
    if variable == "water_vapour":
        plt.savefig(directory_name+"/specific_humidity_observations_distribution_latitudes_1980_2024_200hPa_300hPa_alternate.pdf", dpi=300)
    else:
        plt.savefig(directory_name+"/"+variable+"_observations_distribution_latitudes_1980_2024_200hPa_300hPa_alternate.pdf", dpi=300)

    plt.figure(figsize=fig_size_4)
    sub_plot = plt.subplot()
    _min = np.nanmin(counts_lon)
    _max = np.nanmax(counts_lon)
    plt.bar(bin_values_lon, counts_lon, width=1., align='edge', color='darkgrey', linewidth=1., edgecolor='grey', alpha=0.8)
    plt.bar(bin_values_lon_NHC, counts_lon_NHC, width=1., align='edge', color='fuchsia', linewidth=1., edgecolor='fuchsia')
    sub_plot.axhline(c='k')
    axis_y = u"Number of observations"
    sub_plot.set_ylabel(axis_y)
    sub_plot.set_xlim([0., 12.])
    if variable == "water_vapour":
        sub_plot.set_ylim([0., 500000.])
    elif variable == "meridional_wind":
        sub_plot.set_ylim([0., 500000.])
    sub_plot.set_xticks(np.linspace(0., 12., 13))
    sub_plot.set_xticklabels([])
    if variable == "water_vapour":
        sub_plot.set_yticks(np.linspace(0., 500000., 11))
    elif variable == "meridional_wind":
        sub_plot.set_yticks(np.linspace(0., 500000., 6))
    sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.2)
    sub_plot.ticklabel_format(style='sci', axis='y', scilimits=(0,0))
    sub_plot.yaxis.get_offset_text().set_fontsize(13)
    plt.tight_layout()
    if variable == "water_vapour":
        plt.savefig(directory_name+"/specific_humidity_observations_distribution_longitudes_1980_2024_200hPa_300hPa_mod.pdf", dpi=300)
    else:
        plt.savefig(directory_name+"/"+variable+"_observations_distribution_longitudes_1980_2024_200hPa_300hPa_mod.pdf", dpi=300)
    if variable == "water_vapour":
        title = u"Distribution of specific humidity observations on longitude, 1980-2024, 200-300 hPa"
    elif variable == "meridional_wind":
        title = u"Distribution of meridional wind observations on longitude, 1980-2024, 200-300 hPa"
    sub_plot.set_title(title, y=1.02)
    plt.tight_layout()
    if variable == "water_vapour":
        plt.savefig(directory_name+"/specific_humidity_observations_distribution_longitudes_1980_2024_200hPa_300hPa.pdf", dpi=300)
    else:
        plt.savefig(directory_name+"/"+variable+"_observations_distribution_longitudes_1980_2024_200hPa_300hPa.pdf", dpi=300)

    counts_lat, bins_lat = np.histogram(all_latitudes_lower_1980_2024, bins=bin_edges_lat, range=[-90., 90.], density=False)
    print(counts_lat.sum(), np.sum(counts_lat*np.diff(bins_lat)))
    print(counts_lat)
    print(bins_lat)

    counts_lon, bins_lon = np.histogram(all_longitudes_lower_1980_2024, bins=bin_edges_lon, range=[-180., 180.], density=False)
    print(counts_lon.sum(), np.sum(counts_lon*np.diff(bins_lon)))
    print(counts_lon)
    print(bins_lon)

    counts_lat_NHC, bins_lat_NHC = np.histogram(all_latitudes_lower_1980_2024_NHC, bins=bin_edges_lat, range=[-90., 90.], density=False)
    print(counts_lat_NHC.sum(), np.sum(counts_lat_NHC*np.diff(bins_lat_NHC)))
    print(counts_lat_NHC)
    print(bins_lat_NHC)

    counts_lon_NHC, bins_lon_NHC = np.histogram(all_longitudes_lower_1980_2024_NHC, bins=bin_edges_lon, range=[-180., 180.], density=False)
    print(counts_lon_NHC.sum(), np.sum(counts_lon_NHC*np.diff(bins_lon_NHC)))
    print(counts_lon_NHC)
    print(bins_lon_NHC)

    bin_labels_lat = [int(bin_edges_lat[i]) for i in range(len(bin_edges_lat))]
    bin_values_lat = [k for k in range(len(bin_edges_lat[:-1]))]
    bin_values_lat_NHC = [k for k in range(len(bin_edges_lat[:-1]))]
    print(bin_values_lat)

    bin_labels_lon = [int(bin_edges_lon[i]) for i in range(len(bin_edges_lon))]
    bin_values_lon = [k for k in range(len(bin_edges_lon[:-1]))]
    bin_values_lon_NHC = [k for k in range(len(bin_edges_lon[:-1]))]
    print(bin_values_lon)

    plt.figure(figsize=(4 * 1.5 * 0.85, 6 * 0.85))
    sub_plot = plt.subplot()
    _min = np.nanmin(counts_lat)
    _max = np.nanmax(counts_lat)
    plt.bar(bin_values_lat, counts_lat, width=1., align='edge', color='darkgrey', linewidth=1., edgecolor='grey', alpha=0.8)
    plt.bar(bin_values_lat_NHC, counts_lat_NHC, width=1., align='edge', color='fuchsia', linewidth=1., edgecolor='fuchsia')
    sub_plot.axhline(c='k')
    axis_y = u"Number of observations"
    sub_plot.set_ylabel(axis_y, rotation=270, labelpad=28)
    sub_plot.set_xlim([0., 12.])
    if variable == "water_vapour":
        sub_plot.set_ylim([0., 500000.])
    elif variable == "meridional_wind":
        sub_plot.set_ylim([0., 600000.])
    sub_plot.set_xticks(np.linspace(0., 12., 13))
    sub_plot.set_xticklabels([])
    if variable == "water_vapour":
        sub_plot.set_yticks(np.linspace(0., 500000., 11))
    elif variable == "meridional_wind":
        sub_plot.set_yticks(np.linspace(0., 600000., 7))
    sub_plot.xaxis.grid(which='major', color='grey', linestyle='--', linewidth=0.5)
    sub_plot.yaxis.grid(which='major', color='grey', linestyle='--', linewidth=0.5)
    sub_plot.yaxis.grid(which='minor', color='grey', linestyle='--', linewidth=0.2)
    sub_plot.ticklabel_format(style='sci', axis='y', scilimits=(0,0))
    sub_plot.yaxis.get_offset_text().set_rotation(270)
    sub_plot.tick_params(labelrotation=270)#labelsize=26, labelrotation=270)
    plt.tight_layout()
    if variable == "water_vapour":
        plt.savefig(directory_name+"/specific_humidity_observations_distribution_latitudes_1980_2024_700hPa_850hPa_modified.pdf", dpi=300)
    else:
        plt.savefig(directory_name+"/"+variable+"_observations_distribution_latitudes_1980_2024_700hPa_850hPa_modified.pdf", dpi=300)
    if variable == "water_vapour":
        title = u"Distribution of specific humidity observations on latitude, 1980-2024, 700-850 hPa"
    elif variable == "meridional_wind":
        title = u"Distribution of meridional wind observations on latitude, 1980-2024, 700-850 hPa"
    sub_plot.set_title(title, y=1.02)
    plt.tight_layout()
    if variable == "water_vapour":
        plt.savefig(directory_name+"/specific_humidity_observations_distribution_latitudes_1980_2024_700hPa_850hPa_alternate.pdf", dpi=300)
    else:
        plt.savefig(directory_name+"/"+variable+"_observations_distribution_latitudes_1980_2024_700hPa_850hPa_alternate.pdf", dpi=300)

    plt.figure(figsize=fig_size_4)
    sub_plot = plt.subplot()
    _min = np.nanmin(counts_lon)
    _max = np.nanmax(counts_lon)
    plt.bar(bin_values_lon, counts_lon, width=1., align='edge', color='darkgrey', linewidth=1., edgecolor='grey', alpha=0.8)
    plt.bar(bin_values_lon_NHC, counts_lon_NHC, width=1., align='edge', color='fuchsia', linewidth=1., edgecolor='fuchsia')
    sub_plot.axhline(c='k')
    axis_y = u"Number of observations"
    sub_plot.set_ylabel(axis_y)
    sub_plot.set_xlim([0., 12.])
    if variable == "water_vapour":
        sub_plot.set_ylim([0., 500000.])
    elif variable == "meridional_wind":
        sub_plot.set_ylim([0., 500000.])
    sub_plot.set_xticks(np.linspace(0., 12., 13))
    sub_plot.set_xticklabels([])
    if variable == "water_vapour":
        sub_plot.set_yticks(np.linspace(0., 500000., 11))
    elif variable == "meridional_wind":
        sub_plot.set_yticks(np.linspace(0., 500000., 6))
    sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.2)
    sub_plot.ticklabel_format(style='sci', axis='y', scilimits=(0,0))
    sub_plot.yaxis.get_offset_text().set_fontsize(13)
    plt.tight_layout()
    if variable == "water_vapour":
        plt.savefig(directory_name+"/specific_humidity_observations_distribution_longitudes_1980_2024_700hPa_850hPa_mod.pdf", dpi=300)
    else:
        plt.savefig(directory_name+"/"+variable+"_observations_distribution_longitudes_1980_2024_700hPa_850hPa_mod.pdf", dpi=300)
    if variable == "water_vapour":
        title = u"Distribution of specific humidity observations on longitude, 1980-2024, 700-850 hPa"
    elif variable == "meridional_wind":
        title = u"Distribution of meridional wind observations on longitude, 1980-2024, 700-850 hPa"
    sub_plot.set_title(title, y=1.02)
    plt.tight_layout()
    if variable == "water_vapour":
        plt.savefig(directory_name+"/specific_humidity_observations_distribution_longitudes_1980_2024_700hPa_850hPa.pdf", dpi=300)
    else:
        plt.savefig(directory_name+"/"+variable+"_observations_distribution_longitudes_1980_2024_700hPa_850hPa.pdf", dpi=300)

unique_lats = np.unique(grid_lats)

meridional_wind_ERA5_ai_1980_2024_original_averaged = np.zeros((len(meridional_wind_ERA5_ai_1980_2024_original[0]), len(unique_lats)), dtype=np.float32)
meridional_wind_ERA5_an_1980_2024_original_averaged = np.zeros((len(meridional_wind_ERA5_an_1980_2024_original[0]), len(unique_lats)), dtype=np.float32)
meridional_wind_JRA3Q_an_1980_2024_original_averaged = np.zeros((len(meridional_wind_JRA3Q_an_1980_2024_original[0]), len(unique_lats)), dtype=np.float32)
meridional_wind_JRA55_an_1980_2023_original_averaged = np.zeros((len(meridional_wind_JRA55_an_1980_2023_original[0]), len(unique_lats)), dtype=np.float32)
meridional_wind_MERRA2_an_1980_2024_original_averaged = np.zeros((len(meridional_wind_MERRA2_an_1980_2024_original[0]), len(unique_lats)), dtype=np.float32)
meridional_wind_NOAA_an_1980_2015_original_averaged = np.zeros((len(meridional_wind_NOAA_an_1980_2015_original[0]), len(unique_lats)), dtype=np.float32)

meridional_wind_ERA5_an_1980_2024_reconstructed_averaged = np.zeros((len(meridional_wind_ERA5_an_1980_2024_reconstructed[0]), len(unique_lats)), dtype=np.float32)
meridional_wind_ERA5_fg_1980_2024_reconstructed_averaged = np.zeros((len(meridional_wind_ERA5_fg_1980_2024_reconstructed[0]), len(unique_lats)), dtype=np.float32)
meridional_wind_ERA5_fgdep_1980_2024_reconstructed_averaged = np.zeros((len(meridional_wind_ERA5_fgdep_1980_2024_reconstructed[0]), len(unique_lats)), dtype=np.float32)
meridional_wind_ERA5_ai_1980_2024_reconstructed_averaged = np.zeros((len(meridional_wind_ERA5_ai_1980_2024_reconstructed[0]), len(unique_lats)), dtype=np.float32)
meridional_wind_JRA3Q_an_1980_2024_reconstructed_averaged = np.zeros((len(meridional_wind_JRA3Q_an_1980_2024_reconstructed[0]), len(unique_lats)), dtype=np.float32)
meridional_wind_JRA55_an_1980_2023_reconstructed_averaged = np.zeros((len(meridional_wind_JRA55_an_1980_2023_reconstructed[0]), len(unique_lats)), dtype=np.float32)
meridional_wind_MERRA2_an_1980_2024_reconstructed_averaged = np.zeros((len(meridional_wind_MERRA2_an_1980_2024_reconstructed[0]), len(unique_lats)), dtype=np.float32)
meridional_wind_NOAA_an_1980_2015_reconstructed_averaged = np.zeros((len(meridional_wind_NOAA_an_1980_2015_reconstructed[0]), len(unique_lats)), dtype=np.float32)
meridional_wind_radiosondes_1980_2024_reconstructed_averaged = np.zeros((len(meridional_wind_radiosondes_1980_2024_reconstructed[0]), len(unique_lats)), dtype=np.float32)

for lat_index, lat in enumerate(unique_lats):
    lat_mask_2d = (grid_lats == lat)
    if np.sum(lat_mask_2d) == 0:
        continue
    meridional_wind_ERA5_ai_1980_2024_original_averaged[:, lat_index] = np.nanmean(meridional_wind_ERA5_ai_1980_2024_original[:, :, lat_mask_2d], axis=(0, 2))
    meridional_wind_ERA5_an_1980_2024_original_averaged[:, lat_index] = np.nanmean(meridional_wind_ERA5_an_1980_2024_original[:, :, lat_mask_2d], axis=(0, 2))
    meridional_wind_JRA3Q_an_1980_2024_original_averaged[:, lat_index] = np.nanmean(meridional_wind_JRA3Q_an_1980_2024_original[:, :, lat_mask_2d], axis=(0, 2))
    meridional_wind_JRA55_an_1980_2023_original_averaged[:, lat_index] = np.nanmean(meridional_wind_JRA55_an_1980_2023_original[:, :, lat_mask_2d], axis=(0, 2))
    meridional_wind_MERRA2_an_1980_2024_original_averaged[:, lat_index] = np.nanmean(meridional_wind_MERRA2_an_1980_2024_original[:, :, lat_mask_2d], axis=(0, 2))
    meridional_wind_NOAA_an_1980_2015_original_averaged[:, lat_index] = np.nanmean(meridional_wind_NOAA_an_1980_2015_original[:, :, lat_mask_2d], axis=(0, 2))
    
    meridional_wind_ERA5_an_1980_2024_reconstructed_averaged[:, lat_index] = np.nanmean(meridional_wind_ERA5_an_1980_2024_reconstructed[:, :, lat_mask_2d], axis=(0, 2))
    meridional_wind_ERA5_fg_1980_2024_reconstructed_averaged[:, lat_index] = np.nanmean(meridional_wind_ERA5_fg_1980_2024_reconstructed[:, :, lat_mask_2d], axis=(0, 2))
    meridional_wind_ERA5_fgdep_1980_2024_reconstructed_averaged[:, lat_index] = np.nanmean(meridional_wind_ERA5_fgdep_1980_2024_reconstructed[:, :, lat_mask_2d], axis=(0, 2))
    meridional_wind_ERA5_ai_1980_2024_reconstructed_averaged[:, lat_index] = np.nanmean(meridional_wind_ERA5_ai_1980_2024_reconstructed[:, :, lat_mask_2d], axis=(0, 2))
    meridional_wind_JRA3Q_an_1980_2024_reconstructed_averaged[:, lat_index] = np.nanmean(meridional_wind_JRA3Q_an_1980_2024_reconstructed[:, :, lat_mask_2d], axis=(0, 2))
    meridional_wind_JRA55_an_1980_2023_reconstructed_averaged[:, lat_index] = np.nanmean(meridional_wind_JRA55_an_1980_2023_reconstructed[:, :, lat_mask_2d], axis=(0, 2))
    meridional_wind_MERRA2_an_1980_2024_reconstructed_averaged[:, lat_index] = np.nanmean(meridional_wind_MERRA2_an_1980_2024_reconstructed[:, :, lat_mask_2d], axis=(0, 2))
    meridional_wind_NOAA_an_1980_2015_reconstructed_averaged[:, lat_index] = np.nanmean(meridional_wind_NOAA_an_1980_2015_reconstructed[:, :, lat_mask_2d], axis=(0, 2))
    meridional_wind_radiosondes_1980_2024_reconstructed_averaged[:, lat_index] = np.nanmean(meridional_wind_radiosondes_1980_2024_reconstructed[:, :, lat_mask_2d], axis=(0, 2))

brown_color = '#b87c2a'
green_color = '#2e8f87'

cmap_two_way = cm.get_cmap('BrBG')
lw_1 = 1.
lw_2 = 1.5
lw_3 = 2.

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = np.nanmin(meridional_wind_ERA5_an_1980_2024_original_averaged)
_max = np.nanmax(meridional_wind_ERA5_an_1980_2024_original_averaged)
print(_min, _max)
plt_range = [-1.2, -0.8, -0.4, 0.4, 0.8, 1.2]
plt_ticks = plt_range
plt.contour(unique_lats, grid_levels, meridional_wind_ERA5_an_1980_2024_original_averaged, levels=[i for i in plt_range if i < 0], colors=brown_color, linestyles='-', linewidths=lw_1)
plt.contour(unique_lats, grid_levels, meridional_wind_ERA5_an_1980_2024_original_averaged, levels=[i for i in plt_range if i > 0], colors=green_color, linestyles='-', linewidths=lw_1)
plt.contour(unique_lats, grid_levels, meridional_wind_ERA5_an_1980_2024_reconstructed_averaged, levels=[i for i in plt_range if i < 0], colors=brown_color, linestyles='--', linewidths=lw_2)
plt.contour(unique_lats, grid_levels, meridional_wind_ERA5_an_1980_2024_reconstructed_averaged, levels=[i for i in plt_range if i > 0], colors=green_color, linestyles='--', linewidths=lw_2)
plt.contour(unique_lats, grid_levels, meridional_wind_radiosondes_1980_2024_reconstructed_averaged, levels=[i for i in plt_range if i < 0], colors=brown_color, linestyles=':', linewidths=lw_3)
plt.contour(unique_lats, grid_levels, meridional_wind_radiosondes_1980_2024_reconstructed_averaged, levels=[i for i in plt_range if i > 0], colors=green_color, linestyles=':', linewidths=lw_3)
plt.plot([1], [1], 'k-', linewidth=lw_1, label='ERA5 original')
plt.plot([1], [1], 'k--', linewidth=lw_2, label=u'MAE reconstruction\nfrom ERA5')
plt.plot([1], [1], 'k:', linewidth=lw_3, label=u'MAE reconstruction\nfrom observations')
sub_plot.legend(loc="center right")
axis_x = "Latitude ["r"$\degree$]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(-50, 50)
sub_plot.set_ylim(1000, 50)
sub_plot.set_xticks(np.linspace(-45, 45, 7))
sub_plot.set_xticks(np.linspace(-50, 50, 21), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.savefig(directory_name+"/meridional_wind_analysis_reconstructions_1980_2024_zonally_averaged_mod_without_caption.pdf", dpi=300)
title = "Zonally averaged meridional wind"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_analysis_reconstructions_1980_2024_zonally_averaged_mod.pdf", dpi=300)

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = np.nanmin(meridional_wind_ERA5_an_1980_2024_original_averaged)
_max = np.nanmax(meridional_wind_ERA5_an_1980_2024_original_averaged)
print(_min, _max)
plt_range = [-1.2, -0.8, -0.4, 0.4, 0.8, 1.2]
plt_ticks = plt_range
plt.contour(unique_lats, grid_levels, meridional_wind_ERA5_an_1980_2024_original_averaged, levels=plt_range, colors='C7', linewidths=2)
plt.contour(unique_lats, grid_levels, meridional_wind_ERA5_an_1980_2024_reconstructed_averaged, levels=plt_range, colors='C0', linewidths=2)
plt.contour(unique_lats, grid_levels, meridional_wind_radiosondes_1980_2024_reconstructed_averaged, levels=plt_range, colors='C1', linewidths=2)
plt.plot([1], [1], color='C7', linewidth=2, label='ERA5 original')
plt.plot([1], [1], color='C0', linewidth=2, label=u'MAE reconstruction\nfrom ERA5')
plt.plot([1], [1], color='C1', linewidth=2, label=u'MAE reconstruction\nfrom observations')
sub_plot.legend(loc="center right")
axis_x = "Latitude ["r"$\degree$]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(-50, 50)
sub_plot.set_ylim(1000, 50)
sub_plot.set_xticks(np.linspace(-45, 45, 7))
sub_plot.set_xticks(np.linspace(-50, 50, 21), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.savefig(directory_name+"/meridional_wind_analysis_reconstructions_1980_2024_zonally_averaged_mod_without_caption_v2.pdf", dpi=300)
title = "Zonally averaged meridional wind"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_analysis_reconstructions_1980_2024_zonally_averaged_mod_v2.pdf", dpi=300)

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = np.nanmin(meridional_wind_ERA5_an_1980_2024_original_averaged)
_max = np.nanmax(meridional_wind_ERA5_an_1980_2024_original_averaged)
print(_min, _max)
plt_range = [-0.2, -0.15, -0.1, -0.05, 0.05, 0.1, 0.15, 0.2]
plt_ticks = plt_range
plt.contour(unique_lats, grid_levels, meridional_wind_ERA5_ai_1980_2024_original_averaged, levels=[i for i in plt_range if i < 0], colors=brown_color, linestyles='-', linewidths=lw_1)
plt.contour(unique_lats, grid_levels, meridional_wind_ERA5_ai_1980_2024_original_averaged, levels=[i for i in plt_range if i > 0], colors=green_color, linestyles='-', linewidths=lw_1)
plt.contour(unique_lats, grid_levels, meridional_wind_ERA5_ai_1980_2024_reconstructed_averaged, levels=[i for i in plt_range if i < 0], colors=brown_color, linestyles='--', linewidths=lw_2)
plt.contour(unique_lats, grid_levels, meridional_wind_ERA5_ai_1980_2024_reconstructed_averaged, levels=[i for i in plt_range if i > 0], colors=green_color, linestyles='--', linewidths=lw_2)
plt.plot([1], [1], 'k-', linewidth=lw_1, label='ERA5 original')
plt.plot([1], [1], 'k--', linewidth=lw_2, label=u'MAE reconstruction\nfrom ERA5')
sub_plot.legend(loc="center right")
axis_x = "Latitude ["r"$\degree$]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(-50, 50)
sub_plot.set_ylim(1000, 50)
sub_plot.set_xticks(np.linspace(-45, 45, 7))
sub_plot.set_xticks(np.linspace(-50, 50, 21), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.savefig(directory_name+"/meridional_wind_ERA5_analysis_increments_1980_2024_zonally_averaged_original_space_reconstruction_mod_without_caption.pdf", dpi=300)
title = "Zonally averaged meridional wind analysis increments"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_analysis_increments_1980_2024_zonally_averaged_original_space_reconstruction_mod.pdf", dpi=300)

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = np.nanmin(meridional_wind_ERA5_ai_1980_2024_reconstructed_averaged)
_max = np.nanmax(meridional_wind_ERA5_ai_1980_2024_reconstructed_averaged)
print(_min, _max)
plt_range = [-0.25, -0.2, -0.15, -0.1, -0.05, 0.05, 0.1, 0.15, 0.2, 0.25]
plt_ticks = plt_range
plt.contour(unique_lats, grid_levels, meridional_wind_ERA5_ai_1980_2024_original_averaged, levels=plt_range, colors='C7', linewidths=2)
plt.contour(unique_lats, grid_levels, meridional_wind_ERA5_ai_1980_2024_reconstructed_averaged, levels=plt_range, colors='C0', linewidths=2)
plt.plot([1], [1], color='C7', linewidth=2, label='ERA5 original')
plt.plot([1], [1], color='C0', linewidth=2, label=u'MAE reconstruction\nfrom ERA5')
plt.legend(loc="center right")
axis_x = "Latitude ["r"$\degree$]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(-50, 50)
sub_plot.set_ylim(1000, 50)
sub_plot.set_xticks(np.linspace(-45, 45, 7))
sub_plot.set_xticks(np.linspace(-50, 50, 21), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.savefig(directory_name+"/meridional_wind_ERA5_analysis_increments_1980_2024_zonally_averaged_original_space_reconstruction_mod_without_caption_v2.pdf", dpi=300)
title = "Zonally averaged meridional wind analysis increments"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_analysis_increments_1980_2024_zonally_averaged_original_space_reconstruction_mod_v2.pdf", dpi=300)

cmap_two_way = cm.get_cmap('BrBG')

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = np.nanmin(meridional_wind_ERA5_ai_1980_2024_original_averaged)
_max = np.nanmax(meridional_wind_ERA5_ai_1980_2024_original_averaged)
print(_min, _max)
plt_range = [-0.2, -0.175, -0.15, -0.125, -0.1, -0.075, -0.05, -0.025, 0.025, 0.05, 0.075, 0.1, 0.125, 0.15, 0.175, 0.2]
plt_ticks = [-0.2, -0.15, -0.1, -0.05, 0.05, 0.1, 0.15, 0.2]
plot = plt.contourf(unique_lats, grid_levels, meridional_wind_ERA5_ai_1980_2024_original_averaged, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range)
cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.03)
cbar.set_label("[m/s]")
axis_x = "Latitude ["r"$\degree$]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(-50, 50)
sub_plot.set_ylim(1000, 50)
sub_plot.set_xticks(np.linspace(-45, 45, 7))
sub_plot.set_xticks(np.linspace(-50, 50, 21), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.savefig(directory_name+"/meridional_wind_ERA5_analysis_increments_1980_2024_zonally_averaged_original_space_mod_without_caption.pdf", dpi=300)
title = r"$[v^{inc}]$, ERA5 original"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_analysis_increments_1980_2024_zonally_averaged_original_space_mod.pdf", dpi=300)

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = np.nanmin(meridional_wind_ERA5_ai_1980_2024_reconstructed_averaged)
_max = np.nanmax(meridional_wind_ERA5_ai_1980_2024_reconstructed_averaged)
print(_min, _max)
plt_range = [-0.2, -0.175, -0.15, -0.125, -0.1, -0.075, -0.05, -0.025, 0.025, 0.05, 0.075, 0.1, 0.125, 0.15, 0.175, 0.2]
plt_ticks = [-0.2, -0.15, -0.1, -0.05, 0.05, 0.1, 0.15, 0.2]
plot = plt.contourf(unique_lats, grid_levels, meridional_wind_ERA5_ai_1980_2024_reconstructed_averaged, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range)
cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.03)
cbar.set_label("[m/s]")
axis_x = "Latitude ["r"$\degree$]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(-50, 50)
sub_plot.set_ylim(1000, 50)
sub_plot.set_xticks(np.linspace(-45, 45, 7))
sub_plot.set_xticks(np.linspace(-50, 50, 21), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.savefig(directory_name+"/meridional_wind_ERA5_analysis_increments_1980_2024_observation_space_reconstructed_without_caption.pdf", dpi=300)
title = r"$[v^{inc}]$"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_analysis_increments_1980_2024_observation_space_reconstructed.pdf", dpi=300)

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = np.nanmin(meridional_wind_ERA5_fgdep_1980_2024_reconstructed_averaged)
_max = np.nanmax(meridional_wind_ERA5_fgdep_1980_2024_reconstructed_averaged)
print(_min, _max)
print(_min, _max)
plt_range = [-0.2, -0.175, -0.15, -0.125, -0.1, -0.075, -0.05, -0.025, 0.025, 0.05, 0.075, 0.1, 0.125, 0.15, 0.175, 0.2]
plt_ticks = [-0.2, -0.15, -0.1, -0.05, 0.05, 0.1, 0.15, 0.2]
plot = plt.contourf(unique_lats, grid_levels, meridional_wind_ERA5_fgdep_1980_2024_reconstructed_averaged, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range)
cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.03)
cbar.set_label("[m/s]")
axis_x = "Latitude ["r"$\degree$]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(-50, 50)
sub_plot.set_ylim(1000, 50)
sub_plot.set_xticks(np.linspace(-45, 45, 7))
sub_plot.set_xticks(np.linspace(-50, 50, 21), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.savefig(directory_name+"/meridional_wind_ERA5_background_departures_1980_2024_observation_space_reconstructed_without_caption.pdf", dpi=300)
title = "Meridional wind background departures"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_background_departures_1980_2024_observation_space_reconstructed.pdf", dpi=300)

if land_sea_mask == True:
    data_landmask = NetCDFFile("era5_N80_land_sea_mask.nc", "r")
    landmask = data_landmask.variables['lsm'][:,:]
    _lons_ = data_landmask.variables['longitude'][:]              # longitude from 0° to 359°
    _lats_ = data_landmask.variables['latitude'][:]               # latitude from 90° to -90°

    print(_lons_)
    print(_lats_)
    print(landmask)
    print(len(landmask), len(landmask[0]))

    data_landmask.close()

    land_mask = landmask[0]

    sea_mask = np.zeros(len(grid_lats), dtype=np.float64)
    mask_ones = np.ones(len(grid_lats), dtype=np.float64)
    mask = mask_ones - land_mask
    sea_mask[:] = mask
    print(sea_mask)

    mask_index = 0
    land_mask_index = 0
    sea_mask_index = 0
    sea_land_mask_index = 0

    for i in range(len(land_mask)):
        if land_mask[i] == 1. and sea_mask[i] == 0.:
            land_mask_index = land_mask_index + 1
        if sea_mask[i] == 1. and land_mask[i] == 0.:
            sea_mask_index = sea_mask_index + 1
        if land_mask[i] != 0. and land_mask[i] != 1. and sea_mask[i] != 0. and sea_mask[i] != 1.:
            sea_land_mask_index = sea_land_mask_index + 1
        if land_mask[i] == sea_mask[i]:
            mask_index = mask_index + 1
            print("Same value of mask at location: ", grid_lats[i], grid_lons[i])
    if mask_index == 0:
        print("Sea and land masks are correct.")
    print(land_mask_index, sea_mask_index, sea_land_mask_index, len(grid_lats))

    meridional_wind_ERA5_an_1980_2024_original_land = np.zeros((len(meridional_wind_ERA5_an_1980_2024_original), len(meridional_wind_ERA5_an_1980_2024_original[0]), len(grid_lats)), dtype=np.float32)
    meridional_wind_ERA5_an_1980_2024_original_ocean = np.zeros((len(meridional_wind_ERA5_an_1980_2024_original), len(meridional_wind_ERA5_an_1980_2024_original[0]), len(grid_lats)), dtype=np.float32)

    for m in range(len(years)):
        for k in range(len(grid_levels)):
            meridional_wind_ERA5_an_1980_2024_original_land[m, k, :] = land_mask[:]*meridional_wind_ERA5_an_1980_2024_original[m, k, :]
            meridional_wind_ERA5_an_1980_2024_original_ocean[m, k, :] = sea_mask[:]*meridional_wind_ERA5_an_1980_2024_original[m, k, :]

    meridional_wind_ERA5_an_1980_2024_original_land_averaged = np.zeros((len(meridional_wind_ERA5_an_1980_2024_original_land), len(meridional_wind_ERA5_an_1980_2024_original_land[0]), len(unique_lats)), dtype=np.float32)
    meridional_wind_ERA5_an_1980_2024_original_ocean_averaged = np.zeros((len(meridional_wind_ERA5_an_1980_2024_original_ocean), len(meridional_wind_ERA5_an_1980_2024_original_ocean[0]), len(unique_lats)), dtype=np.float32)

    for m in range(len(years)):
        for k in range(len(grid_levels)):
            for lat_index, lat in enumerate(unique_lats):
                print(m+1980, grid_levels[k], lat_index, lat)
                meridional_wind_ERA5_an_1980_2024_original_land_mod = np.array([meridional_wind_ERA5_an_1980_2024_original_land[m, k, i] for i in range(len(grid_lats)) if grid_lats[i] == lat and meridional_wind_ERA5_an_1980_2024_original_land[m, k, i] != 0.])
                meridional_wind_ERA5_an_1980_2024_original_ocean_mod = np.array([meridional_wind_ERA5_an_1980_2024_original_ocean[m, k, i] for i in range(len(grid_lats)) if grid_lats[i] == lat and meridional_wind_ERA5_an_1980_2024_original_ocean[m, k, i] != 0.])
                if len(meridional_wind_ERA5_an_1980_2024_original_land_mod) != 0:
                    meridional_wind_ERA5_an_1980_2024_original_land_averaged[m, k, lat_index] = np.sum(meridional_wind_ERA5_an_1980_2024_original_land_mod)/len(meridional_wind_ERA5_an_1980_2024_original_land_mod)
                if len(meridional_wind_ERA5_an_1980_2024_original_ocean_mod) != 0:
                    meridional_wind_ERA5_an_1980_2024_original_ocean_averaged[m, k, lat_index] = np.sum(meridional_wind_ERA5_an_1980_2024_original_ocean_mod)/len(meridional_wind_ERA5_an_1980_2024_original_ocean_mod)

    meridional_wind_ERA5_an_1980_2024_original_land_averaged = np.nanmean(meridional_wind_ERA5_an_1980_2024_original_land_averaged[:, :, :], axis=0)
    meridional_wind_ERA5_an_1980_2024_original_ocean_averaged = np.nanmean(meridional_wind_ERA5_an_1980_2024_original_ocean_averaged[:, :, :], axis=0)

    plt.figure(figsize=fig_size_2)
    sub_plot = plt.subplot()
    _min = np.nanmin(meridional_wind_ERA5_an_1980_2024_original_land_averaged)
    _max = np.nanmax(meridional_wind_ERA5_an_1980_2024_original_land_averaged)
    print(_min, _max)
    plt_range = [-2.4, -2., -1.6, -1.2, -0.8, -0.4, 0.4, 0.8, 1.2, 1.6, 2., 2.4]
    plt_ticks = plt_range
    plot = plt.contourf(unique_lats, grid_levels, meridional_wind_ERA5_an_1980_2024_original_land_averaged, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range)
    cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.03)
    cbar.set_label("[m/s]")
    axis_x = u"Latitude ["r"$\degree$]"
    axis_y = "Pressure [hPa]"
    sub_plot.set_xlabel(axis_x)
    sub_plot.set_ylabel(axis_y)
    sub_plot.set_xlim(-50, 50)
    sub_plot.set_ylim(1000, 50)
    sub_plot.set_xticks(np.linspace(-45, 45, 7))
    sub_plot.set_xticks(np.linspace(-50, 50, 21), minor=True)
    sub_plot.set_yticks(np.linspace(1000, 100, 10))
    sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
    sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    plt.savefig(directory_name+"/meridional_wind_ERA5_analysis_1980_2024_zonally_averaged_land_original_space_without_caption.pdf", dpi=300)
    title = r"$[v]$, ERA5 original, land"
    sub_plot.set_title(title, y=1.02)
    plt.tight_layout()
    plt.savefig(directory_name+"/meridional_wind_ERA5_analysis_1980_2024_zonally_averaged_land_original_space.pdf", dpi=300)

    plt.figure(figsize=fig_size_2)
    sub_plot = plt.subplot()
    _min = np.nanmin(meridional_wind_ERA5_an_1980_2024_original_ocean_averaged)
    _max = np.nanmax(meridional_wind_ERA5_an_1980_2024_original_ocean_averaged)
    print(_min, _max)
    plt_range = [-2.4, -2., -1.6, -1.2, -0.8, -0.4, 0.4, 0.8, 1.2, 1.6, 2., 2.4]
    plt_ticks = plt_range
    plot = plt.contourf(unique_lats, grid_levels, meridional_wind_ERA5_an_1980_2024_original_ocean_averaged, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range)
    cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.03)
    cbar.set_label("[m/s]")
    axis_x = u"Latitude ["r"$\degree$]"
    axis_y = "Pressure [hPa]"
    sub_plot.set_xlabel(axis_x)
    sub_plot.set_ylabel(axis_y)
    sub_plot.set_xlim(-50, 50)
    sub_plot.set_ylim(1000, 50)
    sub_plot.set_xticks(np.linspace(-45, 45, 7))
    sub_plot.set_xticks(np.linspace(-50, 50, 21), minor=True)
    sub_plot.set_yticks(np.linspace(1000, 100, 10))
    sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
    sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    plt.savefig(directory_name+"/meridional_wind_ERA5_analysis_1980_2024_zonally_averaged_ocean_original_space_without_caption.pdf", dpi=300)
    title = r"$[v]$, ERA5 original, ocean"
    sub_plot.set_title(title, y=1.02)
    plt.tight_layout()
    plt.savefig(directory_name+"/meridional_wind_ERA5_analysis_1980_2024_zonally_averaged_ocean_original_space.pdf", dpi=300)

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = np.nanmin(meridional_wind_ERA5_an_1980_2024_reconstructed_averaged)
_max = np.nanmax(meridional_wind_ERA5_an_1980_2024_reconstructed_averaged)
print(_min, _max)
plt_range = [-1.2, -1., -0.8, -0.6, -0.4, -0.2, 0.2, 0.4, 0.6, 0.8, 1., 1.2]
plt_ticks = [-1.2, -0.8, -0.4, 0.4, 0.8, 1.2]
plot = plt.contourf(unique_lats, grid_levels, meridional_wind_ERA5_an_1980_2024_reconstructed_averaged, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range)
cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.03)
cbar.set_label("[m/s]")
axis_x = "Latitude ["r"$\degree$]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(-50, 50)
sub_plot.set_ylim(1000, 50)
sub_plot.set_xticks(np.linspace(-45, 45, 7))
sub_plot.set_xticks(np.linspace(-50, 50, 21), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.savefig(directory_name+"/meridional_wind_ERA5_analysis_1980_2024_reconstructed_without_caption.pdf", dpi=300)
title = r"$[v]$, ERA5, MAE reconstruction"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_analysis_1980_2024_reconstructed.pdf", dpi=300)

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = np.nanmin(meridional_wind_JRA3Q_an_1980_2024_reconstructed_averaged)
_max = np.nanmax(meridional_wind_JRA3Q_an_1980_2024_reconstructed_averaged)
print(_min, _max)
plt_range = [-1.2, -1., -0.8, -0.6, -0.4, -0.2, 0.2, 0.4, 0.6, 0.8, 1., 1.2]
plt_ticks = [-1.2, -0.8, -0.4, 0.4, 0.8, 1.2]
plot = plt.contourf(unique_lats, grid_levels, meridional_wind_JRA3Q_an_1980_2024_reconstructed_averaged, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range)
cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.03)
cbar.set_label("[m/s]")
axis_x = "Latitude ["r"$\degree$]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(-50, 50)
sub_plot.set_ylim(1000, 50)
sub_plot.set_xticks(np.linspace(-45, 45, 7))
sub_plot.set_xticks(np.linspace(-50, 50, 21), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.savefig(directory_name+"/meridional_wind_JRA3Q_analysis_1980_2024_reconstructed_without_caption.pdf", dpi=300)
title = r"$[v]$, JRA-3Q, MAE reconstruction"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_JRA3Q_analysis_1980_2024_reconstructed.pdf", dpi=300)

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = np.nanmin(meridional_wind_JRA55_an_1980_2023_reconstructed_averaged)
_max = np.nanmax(meridional_wind_JRA55_an_1980_2023_reconstructed_averaged)
print(_min, _max)
plt_range = [-1.2, -1., -0.8, -0.6, -0.4, -0.2, 0.2, 0.4, 0.6, 0.8, 1., 1.2]
plt_ticks = [-1.2, -0.8, -0.4, 0.4, 0.8, 1.2]
plot = plt.contourf(unique_lats, grid_levels, meridional_wind_JRA55_an_1980_2023_reconstructed_averaged, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range)
cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.03)
cbar.set_label("[m/s]")
axis_x = "Latitude ["r"$\degree$]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(-50, 50)
sub_plot.set_ylim(1000, 50)
sub_plot.set_xticks(np.linspace(-45, 45, 7))
sub_plot.set_xticks(np.linspace(-50, 50, 21), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.savefig(directory_name+"/meridional_wind_JRA55_analysis_1980_2023_reconstructed_without_caption.pdf", dpi=300)
title = r"$[v]$, JRA-55, MAE reconstruction"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_JRA55_analysis_1980_2023_reconstructed.pdf", dpi=300)

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = np.nanmin(meridional_wind_MERRA2_an_1980_2024_reconstructed_averaged)
_max = np.nanmax(meridional_wind_MERRA2_an_1980_2024_reconstructed_averaged)
print(_min, _max)
plt_range = [-1.2, -1., -0.8, -0.6, -0.4, -0.2, 0.2, 0.4, 0.6, 0.8, 1., 1.2]
plt_ticks = [-1.2, -0.8, -0.4, 0.4, 0.8, 1.2]
plot = plt.contourf(unique_lats, grid_levels, meridional_wind_MERRA2_an_1980_2024_reconstructed_averaged, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range)
cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.03)
cbar.set_label("[m/s]")
axis_x = "Latitude ["r"$\degree$]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(-50, 50)
sub_plot.set_ylim(1000, 50)
sub_plot.set_xticks(np.linspace(-45, 45, 7))
sub_plot.set_xticks(np.linspace(-50, 50, 21), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.savefig(directory_name+"/meridional_wind_MERRA2_analysis_1980_2024_reconstructed_without_caption.pdf", dpi=300)
title = r"$[v]$, MERRA-2, MAE reconstruction"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_MERRA2_analysis_1980_2024_reconstructed.pdf", dpi=300)

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = np.nanmin(meridional_wind_NOAA_an_1980_2015_reconstructed_averaged)
_max = np.nanmax(meridional_wind_NOAA_an_1980_2015_reconstructed_averaged)
print(_min, _max)
plt_range = [-1.2, -1., -0.8, -0.6, -0.4, -0.2, 0.2, 0.4, 0.6, 0.8, 1., 1.2]
plt_ticks = [-1.2, -0.8, -0.4, 0.4, 0.8, 1.2]
plot = plt.contourf(unique_lats, grid_levels, meridional_wind_NOAA_an_1980_2015_reconstructed_averaged, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range)
cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.03)
cbar.set_label("[m/s]")
axis_x = "Latitude ["r"$\degree$]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(-50, 50)
sub_plot.set_ylim(1000, 50)
sub_plot.set_xticks(np.linspace(-45, 45, 7))
sub_plot.set_xticks(np.linspace(-50, 50, 21), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.savefig(directory_name+"/meridional_wind_NOAA_analysis_1980_2015_reconstructed_without_caption.pdf", dpi=300)
title = r"$[v]$, NOAA 20CRv3, MAE reconstruction"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_NOAA_analysis_1980_2015_reconstructed.pdf", dpi=300)

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = np.nanmin(meridional_wind_ERA5_an_1980_2024_original_averaged)
_max = np.nanmax(meridional_wind_ERA5_an_1980_2024_original_averaged)
print(_min, _max)
plt_range = [-1.2, -1., -0.8, -0.6, -0.4, -0.2, 0.2, 0.4, 0.6, 0.8, 1., 1.2]
plt_ticks = [-1.2, -0.8, -0.4, 0.4, 0.8, 1.2]
plot = plt.contourf(unique_lats, grid_levels, meridional_wind_ERA5_an_1980_2024_original_averaged, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range)
cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.03)
cbar.set_label("[m/s]")
axis_x = "Latitude ["r"$\degree$]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(-50, 50)
sub_plot.set_ylim(1000, 50)
sub_plot.set_xticks(np.linspace(-45, 45, 7))
sub_plot.set_xticks(np.linspace(-50, 50, 21), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.savefig(directory_name+"/meridional_wind_ERA5_analysis_1980_2024_original_space_without_caption.pdf", dpi=300)
title = r"$[v]$, ERA5 original"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_analysis_1980_2024_original_space.pdf", dpi=300)

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = np.nanmin(meridional_wind_JRA3Q_an_1980_2024_original_averaged)
_max = np.nanmax(meridional_wind_JRA3Q_an_1980_2024_original_averaged)
print(_min, _max)
plt_range = [-1.2, -1., -0.8, -0.6, -0.4, -0.2, 0.2, 0.4, 0.6, 0.8, 1., 1.2]
plt_ticks = [-1.2, -0.8, -0.4, 0.4, 0.8, 1.2]
plot = plt.contourf(unique_lats, grid_levels, meridional_wind_JRA3Q_an_1980_2024_original_averaged, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range)
cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.03)
cbar.set_label("[m/s]")
axis_x = "Latitude ["r"$\degree$]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(-50, 50)
sub_plot.set_ylim(1000, 50)
sub_plot.set_xticks(np.linspace(-45, 45, 7))
sub_plot.set_xticks(np.linspace(-50, 50, 21), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.savefig(directory_name+"/meridional_wind_JRA3Q_analysis_1980_2024_original_space_without_caption.pdf", dpi=300)
title = r"$[v]$, JRA-3Q original"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_JRA3Q_analysis_1980_2024_original_space.pdf", dpi=300)

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = np.nanmin(meridional_wind_JRA55_an_1980_2023_original_averaged)
_max = np.nanmax(meridional_wind_JRA55_an_1980_2023_original_averaged)
print(_min, _max)
plt_range = [-1.2, -1., -0.8, -0.6, -0.4, -0.2, 0.2, 0.4, 0.6, 0.8, 1., 1.2]
plt_ticks = [-1.2, -0.8, -0.4, 0.4, 0.8, 1.2]
plot = plt.contourf(unique_lats, grid_levels, meridional_wind_JRA55_an_1980_2023_original_averaged, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range)
cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.03)
cbar.set_label("[m/s]")
axis_x = "Latitude ["r"$\degree$]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(-50, 50)
sub_plot.set_ylim(1000, 50)
sub_plot.set_xticks(np.linspace(-45, 45, 7))
sub_plot.set_xticks(np.linspace(-50, 50, 21), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.savefig(directory_name+"/meridional_wind_JRA55_analysis_1980_2023_original_space_without_caption.pdf", dpi=300)
title = r"$[v]$, JRA-55 original"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_JRA55_analysis_1980_2023_original_space.pdf", dpi=300)

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = np.nanmin(meridional_wind_MERRA2_an_1980_2024_original_averaged)
_max = np.nanmax(meridional_wind_MERRA2_an_1980_2024_original_averaged)
print(_min, _max)
plt_range = [-1.2, -1., -0.8, -0.6, -0.4, -0.2, 0.2, 0.4, 0.6, 0.8, 1., 1.2]
plt_ticks = [-1.2, -0.8, -0.4, 0.4, 0.8, 1.2]
plot = plt.contourf(unique_lats, grid_levels, meridional_wind_MERRA2_an_1980_2024_original_averaged, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range)
cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.03)
cbar.set_label("[m/s]")
axis_x = "Latitude ["r"$\degree$]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(-50, 50)
sub_plot.set_ylim(1000, 50)
sub_plot.set_xticks(np.linspace(-45, 45, 7))
sub_plot.set_xticks(np.linspace(-50, 50, 21), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.savefig(directory_name+"/meridional_wind_MERRA2_analysis_1980_2024_original_space_without_caption.pdf", dpi=300)
title = r"$[v]$, MERRA-2 original"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_MERRA2_analysis_1980_2024_original_space.pdf", dpi=300)

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = np.nanmin(meridional_wind_NOAA_an_1980_2015_original_averaged)
_max = np.nanmax(meridional_wind_NOAA_an_1980_2015_original_averaged)
print(_min, _max)
plt_range = [-1.2, -1., -0.8, -0.6, -0.4, -0.2, 0.2, 0.4, 0.6, 0.8, 1., 1.2]
plt_ticks = [-1.2, -0.8, -0.4, 0.4, 0.8, 1.2]
plot = plt.contourf(unique_lats, grid_levels, meridional_wind_NOAA_an_1980_2015_original_averaged, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range)
cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.03)
cbar.set_label("[m/s]")
axis_x = "Latitude ["r"$\degree$]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(-50, 50)
sub_plot.set_ylim(1000, 50)
sub_plot.set_xticks(np.linspace(-45, 45, 7))
sub_plot.set_xticks(np.linspace(-50, 50, 21), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.savefig(directory_name+"/meridional_wind_NOAA_analysis_1980_2015_original_space_without_caption.pdf", dpi=300)
title = r"$[v]$, NOAA 20CRv3 original"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_NOAA_analysis_1980_2015_original_space.pdf", dpi=300)

meridional_wind_ERA5_ai_1980_2024_original_NHC_averaged = np.zeros(len(meridional_wind_ERA5_ai_1980_2024_original[0]), dtype=np.float32)
meridional_wind_ERA5_fg_1980_2024_original_NHC_averaged = np.zeros(len(meridional_wind_ERA5_fg_1980_2024_original[0]), dtype=np.float32)
meridional_wind_ERA5_an_1980_2024_original_NHC_averaged = np.zeros(len(meridional_wind_ERA5_an_1980_2024_original[0]), dtype=np.float32)
meridional_wind_JRA3Q_an_1980_2024_original_NHC_averaged = np.zeros(len(meridional_wind_JRA3Q_an_1980_2024_original[0]), dtype=np.float32)
meridional_wind_JRA55_an_1980_2023_original_NHC_averaged = np.zeros(len(meridional_wind_JRA55_an_1980_2023_original[0]), dtype=np.float32)
meridional_wind_MERRA2_an_1980_2024_original_NHC_averaged = np.zeros(len(meridional_wind_MERRA2_an_1980_2024_original[0]), dtype=np.float32)
meridional_wind_NOAA_an_1980_2015_original_NHC_averaged = np.zeros(len(meridional_wind_NOAA_an_1980_2015_original[0]), dtype=np.float32)

meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged = np.zeros(len(meridional_wind_ERA5_an_1980_2024_reconstructed[0]), dtype=np.float32)
meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged = np.zeros(len(meridional_wind_ERA5_fg_1980_2024_reconstructed[0]), dtype=np.float32)
meridional_wind_ERA5_fgdep_1980_2024_reconstructed_NHC_averaged = np.zeros(len(meridional_wind_ERA5_fgdep_1980_2024_reconstructed[0]), dtype=np.float32)
meridional_wind_ERA5_ai_1980_2024_reconstructed_NHC_averaged = np.zeros(len(meridional_wind_ERA5_ai_1980_2024_reconstructed[0]), dtype=np.float32)
meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged = np.zeros(len(meridional_wind_JRA3Q_an_1980_2024_reconstructed[0]), dtype=np.float32)
meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged = np.zeros(len(meridional_wind_JRA55_an_1980_2023_reconstructed[0]), dtype=np.float32)
meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged = np.zeros(len(meridional_wind_MERRA2_an_1980_2024_reconstructed[0]), dtype=np.float32)
meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged = np.zeros(len(meridional_wind_NOAA_an_1980_2015_reconstructed[0]), dtype=np.float32)
meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged = np.zeros(len(meridional_wind_radiosondes_1980_2024_reconstructed[0]), dtype=np.float32)
meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged = np.zeros(len(meridional_wind_radiosondes_1980_2024_reconstructed[0]), dtype=np.float32)

meridional_wind_ERA5_ai_1980_2024_original_NHC_averaged[:] = np.nanmean(meridional_wind_ERA5_ai_1980_2024_original[:, :, NHC_mask], axis=(0, 2))
meridional_wind_ERA5_fg_1980_2024_original_NHC_averaged[:] = np.nanmean(meridional_wind_ERA5_fg_1980_2024_original[:, :, NHC_mask], axis=(0, 2))
meridional_wind_ERA5_an_1980_2024_original_NHC_averaged[:] = np.nanmean(meridional_wind_ERA5_an_1980_2024_original[:, :, NHC_mask], axis=(0, 2))
meridional_wind_JRA3Q_an_1980_2024_original_NHC_averaged[:] = np.nanmean(meridional_wind_JRA3Q_an_1980_2024_original[:, :, NHC_mask], axis=(0, 2))
meridional_wind_JRA55_an_1980_2023_original_NHC_averaged[:] = np.nanmean(meridional_wind_JRA55_an_1980_2023_original[:, :, NHC_mask], axis=(0, 2))
meridional_wind_MERRA2_an_1980_2024_original_NHC_averaged[:] = np.nanmean(meridional_wind_MERRA2_an_1980_2024_original[:, :, NHC_mask], axis=(0, 2))
meridional_wind_NOAA_an_1980_2015_original_NHC_averaged[:] = np.nanmean(meridional_wind_NOAA_an_1980_2015_original[:, :, NHC_mask], axis=(0, 2))
    
meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged[:] = np.nanmean(meridional_wind_ERA5_an_1980_2024_reconstructed[:, :, NHC_mask], axis=(0, 2))
meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged[:] = np.nanmean(meridional_wind_ERA5_fg_1980_2024_reconstructed[:, :, NHC_mask], axis=(0, 2))
meridional_wind_ERA5_fgdep_1980_2024_reconstructed_NHC_averaged[:] = np.nanmean(meridional_wind_ERA5_fgdep_1980_2024_reconstructed[:, :, NHC_mask], axis=(0, 2))
meridional_wind_ERA5_ai_1980_2024_reconstructed_NHC_averaged[:] = np.nanmean(meridional_wind_ERA5_ai_1980_2024_reconstructed[:, :, NHC_mask], axis=(0, 2))
meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged[:] = np.nanmean(meridional_wind_JRA3Q_an_1980_2024_reconstructed[:, :, NHC_mask], axis=(0, 2))
meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged[:] = np.nanmean(meridional_wind_JRA55_an_1980_2023_reconstructed[:, :, NHC_mask], axis=(0, 2))
meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged[:] = np.nanmean(meridional_wind_MERRA2_an_1980_2024_reconstructed[:, :, NHC_mask], axis=(0, 2))
meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged[:] = np.nanmean(meridional_wind_NOAA_an_1980_2015_reconstructed[:, :, NHC_mask], axis=(0, 2))
meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged[:] = np.nanmean(meridional_wind_radiosondes_1980_2024_reconstructed[:, :, NHC_mask], axis=(0, 2))
meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged[:] = np.nanmean(meridional_wind_radiosondes_1980_2024_reconstructed[:36, :, NHC_mask], axis=(0, 2))

meridional_wind_ERA5_an_1980_2024_NHC_zonally = np.load("meridional_wind_ERA5_analysis_1980_2024_NHC_fixed.npy")
meridional_wind_ERA5_an_1980_2024_NHC_zonally_binning = np.load("meridional_wind_ERA5_analysis_1980_2024_NHC_modified_fixed.npy")
meridional_wind_ERA5_an_1980_2024_NHC_Voronoi = np.load("meridional_wind_ERA5_analysis_1980_2024_NHC_Voronoi.npy")
meridional_wind_JRA3Q_an_1980_2024_NHC_Voronoi = np.load("meridional_wind_JRA3Q_analysis_1980_2024_NHC_Voronoi.npy")
meridional_wind_JRA55_an_1980_2023_NHC_Voronoi = np.load("meridional_wind_JRA55_analysis_1980_2023_NHC_Voronoi.npy")
meridional_wind_MERRA2_an_1980_2024_NHC_Voronoi = np.load("meridional_wind_MERRA2_analysis_1980_2024_NHC_Voronoi.npy")
meridional_wind_NOAA_an_1980_2015_NHC_Voronoi = np.load("meridional_wind_NOAA_20CRv3_analysis_1980_2015_NHC_Voronoi.npy")
meridional_wind_radiosondes_1980_2024_NHC_Voronoi = np.load("meridional_wind_radiosondes_1980_2024_NHC_Voronoi.npy")

meridional_wind_ERA5_an_1980_2024_NHC_zonally_averaged = np.nanmean(meridional_wind_ERA5_an_1980_2024_NHC_zonally[:, :], axis=1)
meridional_wind_ERA5_an_1980_2024_NHC_zonally_binning_averaged = np.nanmean(meridional_wind_ERA5_an_1980_2024_NHC_zonally_binning[:, :], axis=1)
meridional_wind_ERA5_an_1980_2024_NHC_Voronoi_averaged = np.nanmean(meridional_wind_ERA5_an_1980_2024_NHC_Voronoi[:, :], axis=1)
meridional_wind_JRA3Q_an_1980_2024_NHC_Voronoi_averaged = np.nanmean(meridional_wind_JRA3Q_an_1980_2024_NHC_Voronoi[:, :], axis=1)
meridional_wind_JRA55_an_1980_2023_NHC_Voronoi_averaged = np.nanmean(meridional_wind_JRA55_an_1980_2023_NHC_Voronoi[:, :], axis=1)
meridional_wind_MERRA2_an_1980_2024_NHC_Voronoi_averaged = np.nanmean(meridional_wind_MERRA2_an_1980_2024_NHC_Voronoi[:, :], axis=1)
meridional_wind_NOAA_an_1980_2015_NHC_Voronoi_averaged = np.nanmean(meridional_wind_NOAA_an_1980_2015_NHC_Voronoi[:, :], axis=1)
meridional_wind_radiosondes_1980_2024_NHC_Voronoi_averaged = np.nanmean(meridional_wind_radiosondes_1980_2024_NHC_Voronoi[:, :], axis=1)

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = min(np.nanmin(meridional_wind_ERA5_an_1980_2024_original_NHC_averaged), np.nanmin(meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged), np.nanmin(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged))
_max = max(np.nanmax(meridional_wind_ERA5_an_1980_2024_original_NHC_averaged), np.nanmax(meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged), np.nanmax(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged))
print(_min, _max)
plt.plot(meridional_wind_NOAA_an_1980_2015_original_NHC_averaged, grid_levels, color='C2', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='NOAA')
plt.plot(meridional_wind_MERRA2_an_1980_2024_original_NHC_averaged, grid_levels, color='C6', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='MERRA-2')
plt.plot(meridional_wind_JRA55_an_1980_2023_original_NHC_averaged, grid_levels, color='C5', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='JRA-55')
plt.plot(meridional_wind_JRA3Q_an_1980_2024_original_NHC_averaged, grid_levels, color='C3', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='JRA-3Q')
plt.plot(meridional_wind_ERA5_an_1980_2024_original_NHC_averaged, grid_levels, color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='ERA5')
sub_plot.axvline(c='k', zorder=-1)
sub_plot.legend(loc="upper left")
axis_x = "Meridional wind [m/s]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(-1.4, 0.8)
sub_plot.set_ylim(1000, 50)
sub_plot.set_xticks(np.linspace(-1.2, 0.8, 6))
sub_plot.set_xticks(np.linspace(-1.4, 0.8, 23), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
title = r"NHC-averaged $[v]$"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_analysis_1980_2024_NHC_original_space.pdf", dpi=300)

data_file = open(directory_name+"/meridional_wind_background_analysis_observations_1980_2024_NHC_reconstructed_original_space_"+reanalysis_mapping+"_v"+version+".txt", "w+")
data_file.write("{0:32}{1:32}{2:32}{3:16}\n".format("X_[V_NHC_ERA5_ORIG]", "X_[V_NHC_ERA5_RECON]", "X_[V_NHC_OBS_RECON]", "Y_[LEVEL]"))
for j in range(len(grid_levels)):
    data_file.write("{:<32.8f}".format(meridional_wind_ERA5_an_1980_2024_original_NHC_averaged[j]))
    data_file.write("{:<32.8f}".format(meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged[j]))
    data_file.write("{:<32.8f}".format(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged[j]))
    data_file.write("{:<16}\n".format(grid_levels[j]))
data_file.close()

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = min(np.nanmin(meridional_wind_ERA5_an_1980_2024_original_NHC_averaged), np.nanmin(meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged), np.nanmin(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged))
_max = max(np.nanmax(meridional_wind_ERA5_an_1980_2024_original_NHC_averaged), np.nanmax(meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged), np.nanmax(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged))
print(_min, _max)
plt.plot(meridional_wind_ERA5_an_1980_2024_original_NHC_averaged, grid_levels, color='C7', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='ERA5 original')
plt.plot(meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged, grid_levels, color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label=u'MAE reconstruction\nfrom ERA5')
plt.plot(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged, grid_levels, color='C1', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label=u'MAE reconstruction\nfrom observations')
sub_plot.axvline(c='k', zorder=-1)
sub_plot.legend(loc="best", framealpha=0.95)
axis_x = "Meridional wind [m/s]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(-1.4, 0.8)
sub_plot.set_ylim(1000, 50)
sub_plot.set_xticks(np.linspace(-1.2, 0.8, 6))
sub_plot.set_xticks(np.linspace(-1.4, 0.8, 23), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
title = r"NHC-averaged $[v]$"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_background_analysis_observations_1980_2024_NHC_reconstructed_original_space_"+reanalysis_mapping+"_v"+version+".pdf", dpi=300)

plt.figure(figsize=fig_size_3)
sub_plot = plt.subplot()
_min = min(np.nanmin(meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged), np.nanmin(meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged), np.nanmin(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged))
_max = max(np.nanmax(meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged), np.nanmax(meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged), np.nanmax(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged))
print(_min, _max)
plt.plot(meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged, grid_levels, color='C8', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='ERA5 bg.')
plt.plot(meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged, grid_levels, color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='ERA5 an.')
plt.plot(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged, grid_levels, color='C1', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='obs.')
sub_plot.axvline(c='k', zorder=-1)
sub_plot.legend(loc="upper left", framealpha=0.8)
axis_x = "Meridional wind [m/s]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(-1.4, 0.8)
sub_plot.set_ylim(1000, 50)
sub_plot.set_xticks(np.linspace(-1.2, 0.8, 6))
sub_plot.set_xticks(np.linspace(-1.4, 0.8, 23), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
title = u"NHC-averaged "r"$[v]$"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_background_analysis_observations_1980_2024_NHC_reconstructed_mod.pdf", dpi=300)
title = u"Meridional wind from background, analysis and observations, ERA5, 1980-2024, NHC"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_background_analysis_observations_1980_2024_NHC_reconstructed.pdf", dpi=300)

plt.figure(figsize=fig_size_3)
sub_plot = plt.subplot()
_min = min(np.nanmin(meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged), np.nanmin(meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged), np.nanmin(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged))
_max = max(np.nanmax(meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged), np.nanmax(meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged), np.nanmax(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged))
print(_min, _max)
plt.plot(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged-meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged, grid_levels, color='C8', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='bg. dep.')
plt.plot(meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged-meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged, grid_levels, color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='an. inc.')
sub_plot.axvline(c='k', zorder=-1)
sub_plot.legend(loc="lower right", framealpha=0.8)
axis_x = "Meridional wind [m/s]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(-0.16, 0.16)
sub_plot.set_ylim(1000, 50)
sub_plot.set_xticks(np.linspace(-0.1, 0.1, 3))
sub_plot.set_xticks(np.linspace(-0.16, 0.16, 17), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
title = r"NHC-averaged $[v]$"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_background_analysis_observations_difference_1980_2024_NHC_reconstructed.pdf", dpi=300)

plt.figure(figsize=fig_size_3)
sub_plot = plt.subplot()
_min = min(np.nanmin(meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged), np.nanmin(meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged), np.nanmin(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged))
_max = max(np.nanmax(meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged), np.nanmax(meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged), np.nanmax(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged))
print(_min, _max)
plt.plot(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged-meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged, grid_levels, color='C8', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='bg. dep.')
plt.plot(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged-meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged, grid_levels, color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='an. dep.')
sub_plot.axvline(c='k', zorder=-1)
sub_plot.legend(loc="upper left", framealpha=0.8)
axis_x = "Meridional wind [m/s]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(-0.16, 0.16)
sub_plot.set_ylim(1000, 50)
sub_plot.set_xticks(np.linspace(-0.1, 0.1, 3))
sub_plot.set_xticks(np.linspace(-0.16, 0.16, 17), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
title = r"NHC-averaged $[v]$"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_background_analysis_observations_difference_1980_2024_NHC_reconstructed_modified.pdf", dpi=300)

plt.figure(figsize=fig_size_3)
sub_plot = plt.subplot()
_min = min(np.nanmin(meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged), np.nanmin(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged), np.nanmin(meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged), np.nanmin(meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged), np.nanmax(meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged))
_max = max(np.nanmax(meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged), np.nanmax(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged), np.nanmax(meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged), np.nanmax(meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged), np.nanmax(meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged))
print(_min, _max)
plt.plot(meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged, grid_levels, color='C6', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='MERRA-2')
plt.plot(meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged, grid_levels, color='C5', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='JRA-55')
plt.plot(meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged, grid_levels, color='C3', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='JRA-3Q')
plt.plot(meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged, grid_levels, color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='ERA5')
plt.plot(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged, grid_levels, color='C1', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='obs.')
sub_plot.axvline(c='k', zorder=-1)
sub_plot.legend(loc="upper left")
axis_x = "Meridional wind [m/s]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(-1.4, 0.8)
sub_plot.set_ylim(1000, 50)
sub_plot.set_xticks(np.linspace(-1.2, 0.8, 6))
sub_plot.set_xticks(np.linspace(-1.4, 0.8, 23), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
title = r"$[v]$ for 1980-2024"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_background_analysis_observations_1980_2024_NHC_reconstructed.pdf", dpi=300)

plt.figure(figsize=fig_size_3)
sub_plot = plt.subplot()
_min = min(np.nanmin(meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged), np.nanmin(meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged))
_max = max(np.nanmax(meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged), np.nanmax(meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged))
print(_min, _max)
plt.plot(meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged, grid_levels, color='C2', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='NOAA')
plt.plot(meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged, grid_levels, color='C1', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='obs.')
sub_plot.axvline(c='k', zorder=-1)
sub_plot.legend(loc="upper left")
axis_x = "Meridional wind [m/s]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(-1.4, 0.8)
sub_plot.set_ylim(1000, 50)
sub_plot.set_xticks(np.linspace(-1.2, 0.8, 6))
sub_plot.set_xticks(np.linspace(-1.4, 0.8, 23), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
title = r"$[v]$ for 1980-2015"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_analysis_observations_1980_2015_NHC_reconstructed.pdf", dpi=300)

np.save(directory_name+"/meridional_wind_ERA5_analysis_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+version+".npy", np.nanmean(meridional_wind_ERA5_an_1980_2024_reconstructed[:, :, NHC_mask], axis=2))
np.save(directory_name+"/meridional_wind_ERA5_background_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+version+".npy", np.nanmean(meridional_wind_ERA5_fg_1980_2024_reconstructed[:, :, NHC_mask], axis=2))
np.save(directory_name+"/meridional_wind_JRA3Q_analysis_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+version+".npy", np.nanmean(meridional_wind_JRA3Q_an_1980_2024_reconstructed[:, :, NHC_mask], axis=2))
np.save(directory_name+"/meridional_wind_JRA55_analysis_1980_2023_NHC_reconstructed_"+reanalysis_mapping+"_v"+version+".npy", np.nanmean(meridional_wind_JRA55_an_1980_2023_reconstructed[:, :, NHC_mask], axis=2))
np.save(directory_name+"/meridional_wind_MERRA2_analysis_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+version+".npy", np.nanmean(meridional_wind_MERRA2_an_1980_2024_reconstructed[:, :, NHC_mask], axis=2))
np.save(directory_name+"/meridional_wind_NOAA_20CRv3_analysis_1980_2015_NHC_reconstructed_"+reanalysis_mapping+"_v"+version+".npy", np.nanmean(meridional_wind_NOAA_an_1980_2015_reconstructed[:, :, NHC_mask], axis=2))
np.save(directory_name+"/meridional_wind_radiosondes_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+version+".npy", np.nanmean(meridional_wind_radiosondes_1980_2024_reconstructed[:, :, NHC_mask], axis=2))

np.save(directory_name+"/meridional_wind_ERA5_analysis_1980_2024_NHC_reconstructed_averaged_"+reanalysis_mapping+"_v"+version+".npy", meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged)
np.save(directory_name+"/meridional_wind_ERA5_background_1980_2024_NHC_reconstructed_averaged_"+reanalysis_mapping+"_v"+version+".npy", meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged)
np.save(directory_name+"/meridional_wind_JRA3Q_analysis_1980_2024_NHC_reconstructed_averaged_"+reanalysis_mapping+"_v"+version+".npy", meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged)
np.save(directory_name+"/meridional_wind_JRA55_analysis_1980_2023_NHC_reconstructed_averaged_"+reanalysis_mapping+"_v"+version+".npy", meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged)
np.save(directory_name+"/meridional_wind_MERRA2_analysis_1980_2024_NHC_reconstructed_averaged_"+reanalysis_mapping+"_v"+version+".npy", meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged)
np.save(directory_name+"/meridional_wind_NOAA_20CRv3_analysis_1980_2015_NHC_reconstructed_averaged_"+reanalysis_mapping+"_v"+version+".npy", meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged)
np.save(directory_name+"/meridional_wind_radiosondes_1980_2024_NHC_reconstructed_averaged_"+reanalysis_mapping+"_v"+version+".npy", meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged)
np.save(directory_name+"/meridional_wind_radiosondes_1980_2015_NHC_reconstructed_averaged_"+reanalysis_mapping+"_v"+version+".npy", meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged)

plt.figure(figsize=fig_size_4)
sub_plot = plt.subplot()
_min = min(np.nanmin(meridional_wind_ERA5_an_1980_2024_original_NHC_averaged), np.nanmin(meridional_wind_ERA5_an_1980_2024_NHC_zonally_averaged), np.nanmin(meridional_wind_ERA5_an_1980_2024_NHC_zonally_binning_averaged), np.nanmin(meridional_wind_ERA5_an_1980_2024_NHC_Voronoi_averaged), np.nanmin(meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged))
_max = max(np.nanmax(meridional_wind_ERA5_an_1980_2024_original_NHC_averaged), np.nanmax(meridional_wind_ERA5_an_1980_2024_NHC_zonally_averaged), np.nanmax(meridional_wind_ERA5_an_1980_2024_NHC_zonally_binning_averaged), np.nanmax(meridional_wind_ERA5_an_1980_2024_NHC_Voronoi_averaged), np.nanmax(meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged))
print(_min, _max)
plt.plot(meridional_wind_ERA5_an_1980_2024_original_NHC_averaged, grid_levels, color='C3', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='ERA5 original')
plt.plot(meridional_wind_ERA5_an_1980_2024_NHC_zonally_averaged, grid_levels, color='C0', linestyle='--', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='ERA5 observational space')
plt.plot(meridional_wind_ERA5_an_1980_2024_NHC_zonally_binning_averaged, grid_levels, color='C0', linestyle=':', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label=u'ERA5 observational space\n- binning')
plt.plot(meridional_wind_ERA5_an_1980_2024_NHC_Voronoi_averaged, grid_levels, color='C0', linestyle='-.', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label=u'ERA5 observational space\n- Voronoi')
plt.plot(meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged, grid_levels, color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label=u'MAE reconstruction\nfrom ERA5')
sub_plot.axhline(c='k')
sub_plot.axvline(c='k')
sub_plot.legend(loc="best")
axis_x = u"Meridional wind [m/s]"
axis_y = u"Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(-1.6, 1.6)
sub_plot.set_ylim(1000, 50)
sub_plot.set_xticks(np.linspace(-1.6, 1.6, 9))
sub_plot.set_xticks(np.linspace(-1.6, 1.6, 17), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_background_analysis_observations_1980_2024_NHC_Voronoi_original_space_mod2.pdf", dpi=300)
title = u"Meridional wind from background, analysis and observations, 1980-2024, NHC"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()

meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend = np.zeros((3, len(grid_levels)), dtype=np.float32)
meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend = np.zeros((3, len(grid_levels)), dtype=np.float32)
meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged_trend = np.zeros((3, len(grid_levels)), dtype=np.float32)
meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged_trend = np.zeros((3, len(grid_levels)), dtype=np.float32)
meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged_trend = np.zeros((3, len(grid_levels)), dtype=np.float32)
meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged_trend = np.zeros((3, len(grid_levels)), dtype=np.float32)
meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend = np.zeros((3, len(grid_levels)), dtype=np.float32)
meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged_trend = np.zeros((3, len(grid_levels)), dtype=np.float32)

years = [1980+i for i in range(45)]
years_mod = np.array(years)
years_mod2 = years_mod[:-1]
years_mod3 = years_mod[:36]

for k in range(len(grid_levels)):
    forecasts = np.array(np.nanmean(meridional_wind_ERA5_fg_1980_2024_reconstructed[:, k, NHC_mask], axis=1))
    finiteYmask = np.isfinite(forecasts)
    slope, intercept, r_value, p_value, standard_error = stats.linregress(years_mod[finiteYmask], forecasts[finiteYmask])
    residuals = forecasts[finiteYmask] - (intercept + slope * years_mod[finiteYmask])
    r1 = max(np.nan_to_num(np.corrcoef(residuals[:-1], residuals[1:])[0, 1]), 0.0)
    n_t = len(residuals)
    n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
    meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend[0, k] = slope
    meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend[1, k] = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
    meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend[2, k] = n_eff

    analyses = np.array(np.nanmean(meridional_wind_ERA5_an_1980_2024_reconstructed[:, k, NHC_mask], axis=1))
    finiteYmask = np.isfinite(analyses)
    slope, intercept, r_value, p_value, standard_error = stats.linregress(years_mod[finiteYmask], analyses[finiteYmask])
    residuals = analyses[finiteYmask] - (intercept + slope * years_mod[finiteYmask])
    r1 = max(np.nan_to_num(np.corrcoef(residuals[:-1], residuals[1:])[0, 1]), 0.0)
    n_t = len(residuals)
    n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
    meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend[0, k] = slope
    meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend[1, k] = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
    meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend[2, k] = n_eff

    observations = np.array(np.nanmean(meridional_wind_radiosondes_1980_2024_reconstructed[:, k, NHC_mask], axis=1))
    finiteYmask = np.isfinite(observations)
    slope, intercept, r_value, p_value, standard_error = stats.linregress(years_mod[finiteYmask], observations[finiteYmask])
    residuals = observations[finiteYmask] - (intercept + slope * years_mod[finiteYmask])
    r1 = max(np.nan_to_num(np.corrcoef(residuals[:-1], residuals[1:])[0, 1]), 0.0)
    n_t = len(residuals)
    n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
    meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend[0, k] = slope
    meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend[1, k] = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
    meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend[2, k] = n_eff

    analyses = np.array(np.nanmean(meridional_wind_JRA3Q_an_1980_2024_reconstructed[:, k, NHC_mask], axis=1))
    finiteYmask = np.isfinite(analyses)
    slope, intercept, r_value, p_value, standard_error = stats.linregress(years_mod[finiteYmask], analyses[finiteYmask])
    residuals = analyses[finiteYmask] - (intercept + slope * years_mod[finiteYmask])
    r1 = max(np.nan_to_num(np.corrcoef(residuals[:-1], residuals[1:])[0, 1]), 0.0)
    n_t = len(residuals)
    n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
    meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged_trend[0, k] = slope
    meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged_trend[1, k] = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
    meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged_trend[2, k] = n_eff

    analyses = np.array(np.nanmean(meridional_wind_JRA55_an_1980_2023_reconstructed[:, k, NHC_mask], axis=1))
    finiteYmask = np.isfinite(analyses)
    slope, intercept, r_value, p_value, standard_error = stats.linregress(years_mod2[finiteYmask], analyses[finiteYmask])
    residuals = analyses[finiteYmask] - (intercept + slope * years_mod2[finiteYmask])
    r1 = max(np.nan_to_num(np.corrcoef(residuals[:-1], residuals[1:])[0, 1]), 0.0)
    n_t = len(residuals)
    n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
    meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged_trend[0, k] = slope
    meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged_trend[1, k] = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
    meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged_trend[2, k] = n_eff

    analyses = np.array(np.nanmean(meridional_wind_MERRA2_an_1980_2024_reconstructed[:, k, NHC_mask], axis=1))
    finiteYmask = np.isfinite(analyses)
    slope, intercept, r_value, p_value, standard_error = stats.linregress(years_mod[finiteYmask], analyses[finiteYmask])
    residuals = analyses[finiteYmask] - (intercept + slope * years_mod[finiteYmask])
    r1 = max(np.nan_to_num(np.corrcoef(residuals[:-1], residuals[1:])[0, 1]), 0.0)
    n_t = len(residuals)
    n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
    meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged_trend[0, k] = slope
    meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged_trend[1, k] = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
    meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged_trend[2, k] = n_eff

    analyses = np.array(np.nanmean(meridional_wind_NOAA_an_1980_2015_reconstructed[:, k, NHC_mask], axis=1))
    finiteYmask = np.isfinite(analyses)
    slope, intercept, r_value, p_value, standard_error = stats.linregress(years_mod3[finiteYmask], analyses[finiteYmask])
    residuals = analyses[finiteYmask] - (intercept + slope * years_mod3[finiteYmask])
    r1 = max(np.nan_to_num(np.corrcoef(residuals[:-1], residuals[1:])[0, 1]), 0.0)
    n_t = len(residuals)
    n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
    meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged_trend[0, k] = slope
    meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged_trend[1, k] = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
    meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged_trend[2, k] = n_eff

    observations = np.array(np.nanmean(meridional_wind_radiosondes_1980_2024_reconstructed[:36, k, NHC_mask], axis=1))
    finiteYmask = np.isfinite(observations)
    slope, intercept, r_value, p_value, standard_error = stats.linregress(years_mod3[finiteYmask], observations[finiteYmask])
    residuals = observations[finiteYmask] - (intercept + slope * years_mod3[finiteYmask])
    r1 = max(np.nan_to_num(np.corrcoef(residuals[:-1], residuals[1:])[0, 1]), 0.0)
    n_t = len(residuals)
    n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
    meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged_trend[0, k] = slope
    meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged_trend[1, k] = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
    meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged_trend[2, k] = n_eff

# Scale slope and standard error only (rows 0 and 1), not n_eff (row 2)
meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend[:2, :] = (10**3)*meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend[:2, :]
meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend[:2, :] = (10**3)*meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend[:2, :]
meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged_trend[:2, :] = (10**3)*meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged_trend[:2, :]
meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged_trend[:2, :] = (10**3)*meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged_trend[:2, :]
meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged_trend[:2, :] = (10**3)*meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged_trend[:2, :]
meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged_trend[:2, :] = (10**3)*meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged_trend[:2, :]
meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend[:2, :] = (10**3)*meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend[:2, :]
meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged_trend[:2, :] = (10**3)*meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged_trend[:2, :]

grid_levels_modified = np.concatenate((grid_levels[:1], grid_levels[2:]))

meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend_mod = np.concatenate((meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend[:, :1], meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend[:, 2:]), axis=1)
meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend_mod = np.concatenate((meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend[:, :1], meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend[:, 2:]), axis=1)
meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged_trend_mod = np.concatenate((meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged_trend[:, :1], meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged_trend[:, 2:]), axis=1)
meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged_trend_mod = np.concatenate((meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged_trend[:, :1], meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged_trend[:, 2:]), axis=1)
meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged_trend_mod = np.concatenate((meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged_trend[:, :1], meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged_trend[:, 2:]), axis=1)
meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged_trend_mod = np.concatenate((meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged_trend[:, :1], meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged_trend[:, 2:]), axis=1)
meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod = np.concatenate((meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend[:, :1], meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend[:, 2:]), axis=1)
meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged_trend_mod = np.concatenate((meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged_trend[:, :1], meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged_trend[:, 2:]), axis=1)

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = min(np.nanmin(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod[1]), np.nanmin(meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend_mod[1]), np.nanmin(meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged_trend_mod[1]), np.nanmin(meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged_trend_mod[1]), np.nanmin(meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged_trend_mod[1]))
_max = max(np.nanmax(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod[1]), np.nanmax(meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend_mod[1]), np.nanmax(meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged_trend_mod[1]), np.nanmax(meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged_trend_mod[1]), np.nanmax(meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged_trend_mod[1]))
print(_min, _max)
plt.plot(meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0], grid_levels_modified, color='C6', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=20, label='MERRA-2')
plt.fill_betweenx(grid_levels_modified, meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged_trend_mod[1], meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged_trend_mod[1], facecolor='C6', linestyle='-', linewidth=2, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.2)
plt.fill_betweenx(grid_levels_modified, meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged_trend_mod[1], meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged_trend_mod[1], facecolor='none', hatch='..', edgecolor='C6', linewidth=0.2, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.2)
plt.plot(meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged_trend_mod[0], grid_levels_modified, color='C5', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=20, label='JRA-55')
plt.fill_betweenx(grid_levels_modified, meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged_trend_mod[1], meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged_trend_mod[1], facecolor='C5', linestyle='-', linewidth=2, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.2)
plt.fill_betweenx(grid_levels_modified, meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged_trend_mod[1], meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged_trend_mod[1], facecolor='none', hatch='..', edgecolor='C5', linewidth=0.2, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.2)
plt.plot(meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0], grid_levels_modified, color='C3', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=20, label='JRA-3Q')
plt.fill_betweenx(grid_levels_modified, meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged_trend_mod[1], meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged_trend_mod[1], facecolor='C3', linestyle='-', linewidth=2, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.2)
plt.fill_betweenx(grid_levels_modified, meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged_trend_mod[1], meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged_trend_mod[1], facecolor='none', hatch='..', edgecolor='C3', linewidth=0.2, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.2)
plt.plot(meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0], grid_levels_modified, color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=20, label='ERA5')
plt.plot(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod[0], grid_levels_modified, color='C1', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=20, label='obs.')
plt.fill_betweenx(grid_levels_modified, meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend_mod[1], meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend_mod[1], facecolor='C0', linestyle='-', linewidth=2, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.2)
plt.fill_betweenx(grid_levels_modified, meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend_mod[1], meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend_mod[1], facecolor='none', hatch='..', edgecolor='C0', linewidth=0.2, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.2)
plt.fill_betweenx(grid_levels_modified, meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod[1], meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod[1], facecolor='C1', linestyle='-', linewidth=2, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.2)
plt.fill_betweenx(grid_levels_modified, meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod[1], meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod[1], facecolor='none', hatch='..', edgecolor='C1', linewidth=0.2, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.2)
sub_plot.axhline(c='k')
sub_plot.axvline(c='k')
sub_plot.legend(loc="best").set_zorder(100)
axis_x = u"Meridional wind trend [10$^{-3}$ m/s/year]"
axis_y = u"Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(-8., 3.)
sub_plot.set_ylim(1000, 50)
sub_plot.set_xticks(np.linspace(-8., 2., 6))
sub_plot.set_xticks(np.linspace(-8., 3., 12), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_background_analysis_observations_trend_1980_2024_NHC_reconstructed_mod.pdf", dpi=300)
title = u"Meridional wind trend from background, analysis and observations, 1980-2024, NHC"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = min(np.nanmin(meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged_trend_mod[1]), np.nanmin(meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged_trend_mod[1]))
_max = max(np.nanmax(meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged_trend_mod[1]), np.nanmax(meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged_trend_mod[1]))
print(_min, _max)
plt.plot(meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged_trend_mod[0], grid_levels_modified, color='C2', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=20, label='NOAA')
plt.plot(meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged_trend_mod[0], grid_levels_modified, color='C1', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=20, label='obs.')
plt.fill_betweenx(grid_levels_modified, meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged_trend_mod[1], meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged_trend_mod[1], facecolor='C2', linestyle='-', linewidth=2, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.2)
plt.fill_betweenx(grid_levels_modified, meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged_trend_mod[1], meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged_trend_mod[1], facecolor='none', hatch='..', edgecolor='C2', linewidth=0.2, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.2)
plt.fill_betweenx(grid_levels_modified, meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged_trend_mod[1], meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged_trend_mod[1], facecolor='C1', linestyle='-', linewidth=2, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.2)
plt.fill_betweenx(grid_levels_modified, meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged_trend_mod[1], meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged_trend_mod[1], facecolor='none', hatch='..', edgecolor='C1', linewidth=0.2, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.2)
sub_plot.axhline(c='k')
sub_plot.axvline(c='k')
sub_plot.legend(loc="best").set_zorder(100)
axis_x = u"Meridional wind trend [10$^{-3}$ m/s/year]"
axis_y = u"Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(-8., 3.)
sub_plot.set_ylim(1000, 50)
sub_plot.set_xticks(np.linspace(-8., 2., 6))
sub_plot.set_xticks(np.linspace(-8., 3., 12), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_analysis_observations_trend_1980_2015_NHC_reconstructed_mod.pdf", dpi=300)
title = u"Meridional wind from analysis and observations, 1980-2015, NHC"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = min(np.nanmin(meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend_mod[1]), np.nanmin(meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend_mod[1]), np.nanmin(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod[1]))
_max = max(np.nanmax(meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend_mod[1]), np.nanmax(meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend_mod[1]), np.nanmax(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod[1]))
print(_min, _max)
plt.plot(meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend_mod[0], grid_levels_modified, color='C8', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=20, label='ERA5 bg.')
plt.plot(meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0], grid_levels_modified, color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=20, label='ERA5 an.')
plt.plot(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod[0], grid_levels_modified, color='C1', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=20, label='obs.')
plt.fill_betweenx(grid_levels_modified, meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend_mod[1], meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend_mod[1], facecolor='C8', linestyle='-', linewidth=2, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.2)
plt.fill_betweenx(grid_levels_modified, meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend_mod[1], meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend_mod[1], facecolor='none', hatch='..', edgecolor='C8', linewidth=0.2, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.2)
plt.fill_betweenx(grid_levels_modified, meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend_mod[1], meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend_mod[1], facecolor='C0', linestyle='-', linewidth=2, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.2)
plt.fill_betweenx(grid_levels_modified, meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend_mod[1], meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend_mod[1], facecolor='none', hatch='..', edgecolor='C0', linewidth=0.2, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.2)
plt.fill_betweenx(grid_levels_modified, meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod[1], meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod[1], facecolor='C1', linestyle='-', linewidth=2, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.2)
plt.fill_betweenx(grid_levels_modified, meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod[1], meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod[1], facecolor='none', hatch='..', edgecolor='C1', linewidth=0.2, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.2)
sub_plot.axhline(c='k')
sub_plot.axvline(c='k')
sub_plot.legend(loc="best").set_zorder(100)
axis_x = u"Meridional wind trend [10$^{-3}$ m/s/year]"
axis_y = u"Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(-8., 3.)
sub_plot.set_ylim(1000, 50)
sub_plot.set_xticks(np.linspace(-8., 2., 6))
sub_plot.set_xticks(np.linspace(-8., 3., 12), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_background_analysis_observations_trend_1980_2024_NHC_reconstructed_mod.pdf", dpi=300)
title = u"Meridional wind trend from background, analysis and observations, ERA5, 1980-2024, NHC"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()

np.save(directory_name+"/meridional_wind_ERA5_analysis_trend_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+version+".npy", meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend_mod)
np.save(directory_name+"/meridional_wind_ERA5_background_trend_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+version+".npy", meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend_mod)
np.save(directory_name+"/meridional_wind_JRA3Q_analysis_trend_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+version+".npy", meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged_trend_mod)
np.save(directory_name+"/meridional_wind_JRA55_analysis_trend_1980_2023_NHC_reconstructed_"+reanalysis_mapping+"_v"+version+".npy", meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged_trend_mod)
np.save(directory_name+"/meridional_wind_MERRA2_analysis_trend_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+version+".npy", meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged_trend_mod)
np.save(directory_name+"/meridional_wind_NOAA_20CRv3_analysis_trend_1980_2015_NHC_reconstructed_"+reanalysis_mapping+"_v"+version+".npy", meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged_trend_mod)
np.save(directory_name+"/meridional_wind_radiosondes_trend_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+version+".npy", meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod)
np.save(directory_name+"/meridional_wind_radiosondes_trend_1980_2015_NHC_reconstructed_"+reanalysis_mapping+"_v"+version+".npy", meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged_trend_mod)

meridional_wind_ERA5_ai_1980_2024_original_NHC_mod = np.nanmean(meridional_wind_ERA5_ai_1980_2024_original[:, ::-1, NHC_mask], axis=2)
meridional_wind_ERA5_fg_1980_2024_original_NHC_mod = np.nanmean(meridional_wind_ERA5_fg_1980_2024_original[:, ::-1, NHC_mask], axis=2)
meridional_wind_ERA5_an_1980_2024_original_NHC_mod = np.nanmean(meridional_wind_ERA5_an_1980_2024_original[:, ::-1, NHC_mask], axis=2)
meridional_wind_JRA3Q_an_1980_2024_original_NHC_mod = np.nanmean(meridional_wind_JRA3Q_an_1980_2024_original[:, ::-1, NHC_mask], axis=2)
meridional_wind_JRA55_an_1980_2023_original_NHC_mod = np.nanmean(meridional_wind_JRA55_an_1980_2023_original[:, ::-1, NHC_mask], axis=2)
meridional_wind_MERRA2_an_1980_2024_original_NHC_mod = np.nanmean(meridional_wind_MERRA2_an_1980_2024_original[:, ::-1, NHC_mask], axis=2)
meridional_wind_NOAA_an_1980_2015_original_NHC_mod = np.nanmean(meridional_wind_NOAA_an_1980_2015_original[:, ::-1, NHC_mask], axis=2)

meridional_wind_ERA5_ai_1980_2024_original_mod = np.zeros((len(years), len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
meridional_wind_ERA5_fg_1980_2024_original_mod = np.zeros((len(years), len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
meridional_wind_ERA5_an_1980_2024_original_mod = np.zeros((len(years), len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
meridional_wind_JRA3Q_an_1980_2024_original_mod = np.zeros((len(years), len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
meridional_wind_JRA55_an_1980_2023_original_mod = np.zeros((len(years)-1, len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
meridional_wind_MERRA2_an_1980_2024_original_mod = np.zeros((len(years), len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
meridional_wind_NOAA_an_1980_2015_original_mod = np.zeros((len(years)-9, len(grid_levels_mod), len(unique_lats)), dtype=np.float32)

meridional_wind_ERA5_an_1980_2024_reconstructed_mod = np.zeros((len(years), len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
meridional_wind_ERA5_fg_1980_2024_reconstructed_mod = np.zeros((len(years), len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
meridional_wind_ERA5_fgdep_1980_2024_reconstructed_mod = np.zeros((len(years), len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
meridional_wind_ERA5_ai_1980_2024_reconstructed_mod = np.zeros((len(years), len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
meridional_wind_JRA3Q_an_1980_2024_reconstructed_mod = np.zeros((len(years), len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
meridional_wind_JRA55_an_1980_2023_reconstructed_mod = np.zeros((len(years)-1, len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
meridional_wind_MERRA2_an_1980_2024_reconstructed_mod = np.zeros((len(years), len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
meridional_wind_NOAA_an_1980_2015_reconstructed_mod = np.zeros((len(years)-9, len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
meridional_wind_radiosondes_1980_2024_reconstructed_mod = np.zeros((len(years), len(grid_levels_mod), len(unique_lats)), dtype=np.float32)

for lat_index, lat in enumerate(unique_lats):
    lat_mask_2d = (grid_lats == lat)
    if np.sum(lat_mask_2d) == 0:
        continue
    meridional_wind_ERA5_ai_1980_2024_original_mod[:, :, lat_index] = np.nanmean(meridional_wind_ERA5_ai_1980_2024_original[:, ::-1, lat_mask_2d], axis=2)
    meridional_wind_ERA5_fg_1980_2024_original_mod[:, :, lat_index] = np.nanmean(meridional_wind_ERA5_fg_1980_2024_original[:, ::-1, lat_mask_2d], axis=2)
    meridional_wind_ERA5_an_1980_2024_original_mod[:, :, lat_index] = np.nanmean(meridional_wind_ERA5_an_1980_2024_original[:, ::-1, lat_mask_2d], axis=2)
    meridional_wind_JRA3Q_an_1980_2024_original_mod[:, :, lat_index] = np.nanmean(meridional_wind_JRA3Q_an_1980_2024_original[:, ::-1, lat_mask_2d], axis=2)
    meridional_wind_JRA55_an_1980_2023_original_mod[:, :, lat_index] = np.nanmean(meridional_wind_JRA55_an_1980_2023_original[:, ::-1, lat_mask_2d], axis=2)
    meridional_wind_MERRA2_an_1980_2024_original_mod[:, :, lat_index] = np.nanmean(meridional_wind_MERRA2_an_1980_2024_original[:, ::-1, lat_mask_2d], axis=2)
    meridional_wind_NOAA_an_1980_2015_original_mod[:, :, lat_index] = np.nanmean(meridional_wind_NOAA_an_1980_2015_original[:, ::-1, lat_mask_2d], axis=2)
    
    meridional_wind_ERA5_an_1980_2024_reconstructed_mod[:, :, lat_index] = np.nanmean(meridional_wind_ERA5_an_1980_2024_reconstructed[:, ::-1, lat_mask_2d], axis=2)
    meridional_wind_ERA5_fg_1980_2024_reconstructed_mod[:, :, lat_index] = np.nanmean(meridional_wind_ERA5_fg_1980_2024_reconstructed[:, ::-1, lat_mask_2d], axis=2)
    meridional_wind_ERA5_fgdep_1980_2024_reconstructed_mod[:, :, lat_index] = np.nanmean(meridional_wind_ERA5_fgdep_1980_2024_reconstructed[:, ::-1, lat_mask_2d], axis=2)
    meridional_wind_ERA5_ai_1980_2024_reconstructed_mod[:, :, lat_index] = np.nanmean(meridional_wind_ERA5_ai_1980_2024_reconstructed[:, ::-1, lat_mask_2d], axis=2)
    meridional_wind_JRA3Q_an_1980_2024_reconstructed_mod[:, :, lat_index] = np.nanmean(meridional_wind_JRA3Q_an_1980_2024_reconstructed[:, ::-1, lat_mask_2d], axis=2)
    meridional_wind_JRA55_an_1980_2023_reconstructed_mod[:, :, lat_index] = np.nanmean(meridional_wind_JRA55_an_1980_2023_reconstructed[:, ::-1, lat_mask_2d], axis=2)
    meridional_wind_MERRA2_an_1980_2024_reconstructed_mod[:, :, lat_index] = np.nanmean(meridional_wind_MERRA2_an_1980_2024_reconstructed[:, ::-1, lat_mask_2d], axis=2)
    meridional_wind_NOAA_an_1980_2015_reconstructed_mod[:, :, lat_index] = np.nanmean(meridional_wind_NOAA_an_1980_2015_reconstructed[:, ::-1, lat_mask_2d], axis=2)
    meridional_wind_radiosondes_1980_2024_reconstructed_mod[:, :, lat_index] = np.nanmean(meridional_wind_radiosondes_1980_2024_reconstructed[:, ::-1, lat_mask_2d], axis=2)
meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_mod = np.nanmean(meridional_wind_ERA5_an_1980_2024_reconstructed[:, ::-1, NHC_mask], axis=2)
meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_mod = np.nanmean(meridional_wind_ERA5_fg_1980_2024_reconstructed[:, ::-1, NHC_mask], axis=2)
meridional_wind_ERA5_ai_1980_2024_reconstructed_NHC_mod = np.nanmean(meridional_wind_ERA5_ai_1980_2024_reconstructed[:, ::-1, NHC_mask], axis=2)
meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_mod = np.nanmean(meridional_wind_JRA3Q_an_1980_2024_reconstructed[:, ::-1, NHC_mask], axis=2)
meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_mod = np.nanmean(meridional_wind_JRA55_an_1980_2023_reconstructed[:, ::-1, NHC_mask], axis=2)
meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_mod = np.nanmean(meridional_wind_MERRA2_an_1980_2024_reconstructed[:, ::-1, NHC_mask], axis=2)
meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_mod = np.nanmean(meridional_wind_NOAA_an_1980_2015_reconstructed[:, ::-1, NHC_mask], axis=2)
meridional_wind_radiosondes_1980_2024_reconstructed_NHC_mod = np.nanmean(meridional_wind_radiosondes_1980_2024_reconstructed[:, ::-1, NHC_mask], axis=2)
meridional_wind_radiosondes_1980_2015_reconstructed_NHC_mod = np.nanmean(meridional_wind_radiosondes_1980_2024_reconstructed[::36, ::-1, NHC_mask], axis=2)

meridional_wind_ERA5_an_1980_2024_NHC_Voronoi_mod = meridional_wind_ERA5_an_1980_2024_NHC_Voronoi[::-1, :]
meridional_wind_JRA3Q_an_1980_2024_NHC_Voronoi_mod = meridional_wind_JRA3Q_an_1980_2024_NHC_Voronoi[::-1, :]
meridional_wind_JRA55_an_1980_2023_NHC_Voronoi_mod = meridional_wind_JRA55_an_1980_2023_NHC_Voronoi[::-1, :]
meridional_wind_MERRA2_an_1980_2024_NHC_Voronoi_mod = meridional_wind_MERRA2_an_1980_2024_NHC_Voronoi[::-1, :]
meridional_wind_NOAA_an_1980_2015_NHC_Voronoi_mod = meridional_wind_NOAA_an_1980_2015_NHC_Voronoi[::-1, :]
meridional_wind_radiosondes_1980_2024_NHC_Voronoi_mod = meridional_wind_radiosondes_1980_2024_NHC_Voronoi[::-1, :]

psi_NHC_ai_ERA5_original = np.zeros((len(years), len(grid_levels_mod)), dtype=np.float32)
psi_NHC_fg_ERA5_original = np.zeros((len(years), len(grid_levels_mod)), dtype=np.float32)
psi_NHC_an_ERA5_original = np.zeros((len(years), len(grid_levels_mod)), dtype=np.float32)
psi_NHC_an_JRA3Q_original = np.zeros((len(years), len(grid_levels_mod)), dtype=np.float32)
psi_NHC_an_JRA55_original = np.zeros((len(years)-1, len(grid_levels_mod)), dtype=np.float32)
psi_NHC_an_MERRA2_original = np.zeros((len(years), len(grid_levels_mod)), dtype=np.float32)
psi_NHC_an_NOAA_original = np.zeros((len(years)-9, len(grid_levels_mod)), dtype=np.float32)

psi_ai_ERA5_original = np.zeros((len(years), len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
psi_fg_ERA5_original = np.zeros((len(years), len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
psi_an_ERA5_original = np.zeros((len(years), len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
psi_an_JRA3Q_original = np.zeros((len(years), len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
psi_an_JRA55_original = np.zeros((len(years)-1, len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
psi_an_MERRA2_original = np.zeros((len(years), len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
psi_an_NOAA_original = np.zeros((len(years)-9, len(grid_levels_mod), len(unique_lats)), dtype=np.float32)

psi_ai_ERA5_reconstructed = np.zeros((len(years), len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
psi_fg_ERA5_reconstructed = np.zeros((len(years), len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
psi_an_ERA5_reconstructed = np.zeros((len(years), len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
psi_an_JRA3Q_reconstructed = np.zeros((len(years), len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
psi_an_JRA55_reconstructed = np.zeros((len(years)-1, len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
psi_an_MERRA2_reconstructed = np.zeros((len(years), len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
psi_an_NOAA_reconstructed = np.zeros((len(years)-9, len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
psi_radiosondes_reconstructed = np.zeros((len(years), len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
psi_radiosondes_2015_reconstructed = np.zeros((len(years)-9, len(grid_levels_mod), len(unique_lats)), dtype=np.float32)

integral_ai_ERA5_original = np.zeros((len(years), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
streamfunction_ai_ERA5_original = np.zeros((len(years), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
integral_an_ERA5_original = np.zeros((len(years), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
streamfunction_an_ERA5_original = np.zeros((len(years), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)

psi_NHC_an_ERA5_Voronoi = np.zeros((len(years), len(grid_levels_mod)), dtype=np.float32)
psi_NHC_an_JRA3Q_Voronoi = np.zeros((len(years), len(grid_levels_mod)), dtype=np.float32)
psi_NHC_an_JRA55_Voronoi = np.zeros((len(years)-1, len(grid_levels_mod)), dtype=np.float32)
psi_NHC_an_MERRA2_Voronoi = np.zeros((len(years), len(grid_levels_mod)), dtype=np.float32)
psi_NHC_an_NOAA_Voronoi = np.zeros((len(years)-9, len(grid_levels_mod)), dtype=np.float32)
psi_NHC_radiosondes_Voronoi = np.zeros((len(years), len(grid_levels_mod)), dtype=np.float32)

psi_NHC_ai_ERA5_reconstructed = np.zeros((len(years), len(grid_levels_mod)), dtype=np.float32)
psi_NHC_fg_ERA5_reconstructed = np.zeros((len(years), len(grid_levels_mod)), dtype=np.float32)
psi_NHC_an_ERA5_reconstructed = np.zeros((len(years), len(grid_levels_mod)), dtype=np.float32)
psi_NHC_an_JRA3Q_reconstructed = np.zeros((len(years), len(grid_levels_mod)), dtype=np.float32)
psi_NHC_an_JRA55_reconstructed = np.zeros((len(years)-1, len(grid_levels_mod)), dtype=np.float32)
psi_NHC_an_MERRA2_reconstructed = np.zeros((len(years), len(grid_levels_mod)), dtype=np.float32)
psi_NHC_an_NOAA_reconstructed = np.zeros((len(years)-9, len(grid_levels_mod)), dtype=np.float32)
psi_NHC_radiosondes_reconstructed = np.zeros((len(years), len(grid_levels_mod)), dtype=np.float32)
psi_NHC_radiosondes_2015_reconstructed = np.zeros((len(years)-9, len(grid_levels_mod)), dtype=np.float32)

psi_NHC_ai_ERA5_original_average = np.zeros(len(years), dtype=np.float32)
psi_NHC_fg_ERA5_original_average = np.zeros(len(years), dtype=np.float32)
psi_NHC_an_ERA5_original_average = np.zeros(len(years), dtype=np.float32)
psi_NHC_an_JRA3Q_original_average = np.zeros(len(years), dtype=np.float32)
psi_NHC_an_JRA55_original_average = np.zeros(len(years)-1, dtype=np.float32)
psi_NHC_an_MERRA2_original_average = np.zeros(len(years), dtype=np.float32)
psi_NHC_an_NOAA_original_average = np.zeros(len(years)-9, dtype=np.float32)

psi_an_ERA5_original_average = np.zeros(len(years), dtype=np.float32)
psi_an_JRA3Q_original_average = np.zeros(len(years), dtype=np.float32)
psi_an_JRA55_original_average = np.zeros(len(years)-1, dtype=np.float32)
psi_an_MERRA2_original_average = np.zeros(len(years), dtype=np.float32)
psi_an_NOAA_original_average = np.zeros(len(years)-9, dtype=np.float32)

psi_NHC_ai_ERA5_reconstructed_average = np.zeros(len(years), dtype=np.float32)
psi_NHC_fg_ERA5_reconstructed_average = np.zeros(len(years), dtype=np.float32)
psi_NHC_an_ERA5_reconstructed_average = np.zeros(len(years), dtype=np.float32)
psi_NHC_an_JRA3Q_reconstructed_average = np.zeros(len(years), dtype=np.float32)
psi_NHC_an_JRA55_reconstructed_average = np.zeros(len(years)-1, dtype=np.float32)
psi_NHC_an_MERRA2_reconstructed_average = np.zeros(len(years), dtype=np.float32)
psi_NHC_an_NOAA_reconstructed_average = np.zeros(len(years)-9, dtype=np.float32)
psi_NHC_radiosondes_reconstructed_average = np.zeros(len(years), dtype=np.float32)
psi_NHC_radiosondes_2015_reconstructed_average = np.zeros(len(years)-9, dtype=np.float32)

psi_NHC_ai_ERA5_original_max_500hPa = np.zeros(len(years), dtype=np.float32)
psi_NHC_fg_ERA5_original_max_500hPa = np.zeros(len(years), dtype=np.float32)
psi_NHC_an_ERA5_original_max_500hPa = np.zeros(len(years), dtype=np.float32)
psi_NHC_an_JRA3Q_original_max_500hPa = np.zeros(len(years), dtype=np.float32)
psi_NHC_an_JRA55_original_max_500hPa = np.zeros(len(years)-1, dtype=np.float32)
psi_NHC_an_MERRA2_original_max_500hPa = np.zeros(len(years), dtype=np.float32)
psi_NHC_an_NOAA_original_max_500hPa = np.zeros(len(years)-9, dtype=np.float32)

psi_NHC_ai_ERA5_reconstructed_max_500hPa = np.zeros(len(years), dtype=np.float32)
psi_NHC_fg_ERA5_reconstructed_max_500hPa = np.zeros(len(years), dtype=np.float32)
psi_NHC_an_ERA5_reconstructed_max_500hPa = np.zeros(len(years), dtype=np.float32)
psi_NHC_an_JRA3Q_reconstructed_max_500hPa = np.zeros(len(years), dtype=np.float32)
psi_NHC_an_JRA55_reconstructed_max_500hPa = np.zeros(len(years)-1, dtype=np.float32)
psi_NHC_an_MERRA2_reconstructed_max_500hPa = np.zeros(len(years), dtype=np.float32)
psi_NHC_an_NOAA_reconstructed_max_500hPa = np.zeros(len(years)-9, dtype=np.float32)
psi_NHC_radiosondes_reconstructed_max_500hPa = np.zeros(len(years), dtype=np.float32)
psi_NHC_radiosondes_2015_reconstructed_max_500hPa = np.zeros(len(years)-9, dtype=np.float32)

psi_NHC_ai_ERA5_original_max = np.zeros(len(years), dtype=np.float32)
psi_NHC_fg_ERA5_original_max = np.zeros(len(years), dtype=np.float32)
psi_NHC_an_ERA5_original_max = np.zeros(len(years), dtype=np.float32)
psi_NHC_an_JRA3Q_original_max = np.zeros(len(years), dtype=np.float32)
psi_NHC_an_JRA55_original_max = np.zeros(len(years)-1, dtype=np.float32)
psi_NHC_an_MERRA2_original_max = np.zeros(len(years), dtype=np.float32)
psi_NHC_an_NOAA_original_max = np.zeros(len(years)-9, dtype=np.float32)

psi_NHC_ai_ERA5_reconstructed_max = np.zeros(len(years), dtype=np.float32)
psi_NHC_fg_ERA5_reconstructed_max = np.zeros(len(years), dtype=np.float32)
psi_NHC_an_ERA5_reconstructed_max = np.zeros(len(years), dtype=np.float32)
psi_NHC_an_JRA3Q_reconstructed_max = np.zeros(len(years), dtype=np.float32)
psi_NHC_an_JRA55_reconstructed_max = np.zeros(len(years)-1, dtype=np.float32)
psi_NHC_an_MERRA2_reconstructed_max = np.zeros(len(years), dtype=np.float32)
psi_NHC_an_NOAA_reconstructed_max = np.zeros(len(years)-9, dtype=np.float32)
psi_NHC_radiosondes_reconstructed_max = np.zeros(len(years), dtype=np.float32)
psi_NHC_radiosondes_2015_reconstructed_max = np.zeros(len(years)-9, dtype=np.float32)

north_tropics_mask = (unique_lats >= -15.) & (unique_lats <= 45.)
HC_mask = (unique_lats >= -40.) & (unique_lats <= 40.)

NHC_mask = (unique_lats >= NHC_min) & (unique_lats <= NHC_max)
num_points_in_band = np.sum(NHC_mask)

R_Earth = 6371000.
g = 9.81
constant = (2*np.pi*R_Earth)/g

angle_constant = np.pi/180.
cos_lat = np.cos(angle_constant*np.array(unique_lats)[:])

for m in range(len(years)):
    sum_NHC_ai_ERA5_original = 0
    sum_NHC_fg_ERA5_original = 0
    sum_NHC_an_ERA5_original = 0
    sum_NHC_an_JRA3Q_original = 0
    if years[m] <= 2023:
        sum_NHC_an_JRA55_original = 0
    sum_NHC_an_MERRA2_original = 0
    if years[m] <= 2015:
        sum_NHC_an_NOAA_original = 0
    sum_an_ERA5_original = np.zeros(len(unique_lats), dtype=np.float32)
    sum_an_JRA3Q_original = np.zeros(len(unique_lats), dtype=np.float32)
    sum_an_JRA55_original = np.zeros(len(unique_lats), dtype=np.float32)
    sum_an_MERRA2_original = np.zeros(len(unique_lats), dtype=np.float32)
    sum_an_NOAA_original = np.zeros(len(unique_lats), dtype=np.float32)
    sum_pressure_original = 0

    sum_NHC_ai_ERA5_reconstructed = 0
    sum_NHC_fg_ERA5_reconstructed = 0
    sum_NHC_an_ERA5_reconstructed = 0
    sum_NHC_an_JRA3Q_reconstructed = 0
    if years[m] <= 2023:
        sum_NHC_an_JRA55_reconstructed = 0
    sum_NHC_an_MERRA2_reconstructed = 0
    if years[m] <= 2015:
        sum_NHC_an_NOAA_reconstructed = 0
        sum_NHC_radiosondes_2015_reconstructed = 0
    sum_NHC_radiosondes_reconstructed = 0
    sum_pressure_reconstructed = 0
    for k in range(len(grid_levels_mod)):
        if k == 0:
            psi_NHC_ai_ERA5_original[m, k] = 0.5*np.nansum(meridional_wind_ERA5_ai_1980_2024_original_NHC_mod[m, k:k+1], axis=0)*100.*grid_levels_mod[k]
            psi_NHC_fg_ERA5_original[m, k] = 0.5*np.nansum(meridional_wind_ERA5_fg_1980_2024_original_NHC_mod[m, k:k+1], axis=0)*100.*grid_levels_mod[k]
            psi_NHC_an_ERA5_original[m, k] = 0.5*np.nansum(meridional_wind_ERA5_an_1980_2024_original_NHC_mod[m, k:k+1], axis=0)*100.*grid_levels_mod[k]
            psi_NHC_an_JRA3Q_original[m, k] = 0.5*np.nansum(meridional_wind_JRA3Q_an_1980_2024_original_NHC_mod[m, k:k+1], axis=0)*100.*grid_levels_mod[k]
            if years[m] <= 2023:
                psi_NHC_an_JRA55_original[m, k] = 0.5*np.nansum(meridional_wind_JRA55_an_1980_2023_original_NHC_mod[m, k:k+1], axis=0)*100.*grid_levels_mod[k]
            psi_NHC_an_MERRA2_original[m, k] = 0.5*np.nansum(meridional_wind_MERRA2_an_1980_2024_original_NHC_mod[m, k:k+1], axis=0)*100.*grid_levels_mod[k]
            if years[m] <= 2015:
                psi_NHC_an_NOAA_original[m, k] = 0.5*np.nansum(meridional_wind_NOAA_an_1980_2015_original_NHC_mod[m, k:k+1], axis=0)*100.*grid_levels_mod[k]
            psi_ai_ERA5_original[m, k, :] = 0.5*np.nansum(meridional_wind_ERA5_ai_1980_2024_original_mod[m, k:k+1, :], axis=0)*100.*grid_levels_mod[k]
            integral_ai_ERA5_original[m, k, :] = 0.5*np.nansum(meridional_wind_ERA5_ai_1980_2024_original_mod[m, k:k+1, :], axis=0)*100.*grid_levels_mod[k]
            streamfunction_ai_ERA5_original[m, k, :] = constant*cos_lat*integral_ai_ERA5_original[m, k, :]
            psi_fg_ERA5_original[m, k, :] = 0.5*np.nansum(meridional_wind_ERA5_fg_1980_2024_original_mod[m, k:k+1, :], axis=0)*100.*grid_levels_mod[k]
            psi_an_ERA5_original[m, k, :] = 0.5*np.nansum(meridional_wind_ERA5_an_1980_2024_original_mod[m, k:k+1, :], axis=0)*100.*grid_levels_mod[k]
            integral_an_ERA5_original[m, k, :] = 0.5*np.nansum(meridional_wind_ERA5_an_1980_2024_original_mod[m, k:k+1, :], axis=0)*100.*grid_levels_mod[k]
            streamfunction_an_ERA5_original[m, k, :] = constant*cos_lat*integral_an_ERA5_original[m, k, :]
            psi_an_JRA3Q_original[m, k, :] = 0.5*np.nansum(meridional_wind_JRA3Q_an_1980_2024_original_mod[m, k:k+1, :], axis=0)*100.*grid_levels_mod[k]
            if years[m] <= 2023:
                psi_an_JRA55_original[m, k, :] = 0.5*np.nansum(meridional_wind_JRA55_an_1980_2023_original_mod[m, k:k+1, :], axis=0)*100.*grid_levels_mod[k]
            psi_an_MERRA2_original[m, k, :] = 0.5*np.nansum(meridional_wind_MERRA2_an_1980_2024_original_mod[m, k:k+1, :], axis=0)*100.*grid_levels_mod[k]
            if years[m] <= 2015:
                psi_an_NOAA_original[m, k, :] = 0.5*np.nansum(meridional_wind_NOAA_an_1980_2015_original_mod[m, k:k+1, :], axis=0)*100.*grid_levels_mod[k]
        else:
            psi_NHC_ai_ERA5_original[m, k] = psi_NHC_ai_ERA5_original[m, k-1] + 0.5*np.nansum(meridional_wind_ERA5_ai_1980_2024_original_NHC_mod[m, k-1:k+1], axis=0)*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
            psi_NHC_fg_ERA5_original[m, k] = psi_NHC_fg_ERA5_original[m, k-1] + 0.5*np.nansum(meridional_wind_ERA5_fg_1980_2024_original_NHC_mod[m, k-1:k+1], axis=0)*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
            psi_NHC_an_ERA5_original[m, k] = psi_NHC_an_ERA5_original[m, k-1] + 0.5*np.nansum(meridional_wind_ERA5_an_1980_2024_original_NHC_mod[m, k-1:k+1], axis=0)*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
            psi_NHC_an_JRA3Q_original[m, k] = psi_NHC_an_JRA3Q_original[m, k-1] + 0.5*np.nansum(meridional_wind_JRA3Q_an_1980_2024_original_NHC_mod[m, k-1:k+1], axis=0)*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
            if years[m] <= 2023:
                psi_NHC_an_JRA55_original[m, k] = psi_NHC_an_JRA55_original[m, k-1] + 0.5*np.nansum(meridional_wind_JRA55_an_1980_2023_original_NHC_mod[m, k-1:k+1], axis=0)*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
            psi_NHC_an_MERRA2_original[m, k] = psi_NHC_an_MERRA2_original[m, k-1] + 0.5*np.nansum(meridional_wind_MERRA2_an_1980_2024_original_NHC_mod[m, k-1:k+1], axis=0)*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
            if years[m] <= 2015:
                psi_NHC_an_NOAA_original[m, k] = psi_NHC_an_NOAA_original[m, k-1] + 0.5*np.nansum(meridional_wind_NOAA_an_1980_2015_original_NHC_mod[m, k-1:k+1], axis=0)*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
            psi_ai_ERA5_original[m, k, :] = psi_ai_ERA5_original[m, k-1, :] + 0.5*np.nansum(meridional_wind_ERA5_ai_1980_2024_original_mod[m, k-1:k+1, :], axis=0)*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
            integral_ai_ERA5_original[m, k, :] = integral_ai_ERA5_original[m, k-1, :] + 0.5*np.nansum(meridional_wind_ERA5_ai_1980_2024_original_mod[m, k-1:k+1, :], axis=0)*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
            streamfunction_ai_ERA5_original[m, k, :] = constant*cos_lat*integral_ai_ERA5_original[m, k, :]
            psi_fg_ERA5_original[m, k, :] = psi_fg_ERA5_original[m, k-1, :] + 0.5*np.nansum(meridional_wind_ERA5_fg_1980_2024_original_mod[m, k-1:k+1, :], axis=0)*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
            psi_an_ERA5_original[m, k, :] = psi_an_ERA5_original[m, k-1, :] + 0.5*np.nansum(meridional_wind_ERA5_an_1980_2024_original_mod[m, k-1:k+1, :], axis=0)*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
            integral_an_ERA5_original[m, k, :] = integral_an_ERA5_original[m, k-1, :] + 0.5*np.nansum(meridional_wind_ERA5_an_1980_2024_original_mod[m, k-1:k+1, :], axis=0)*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
            streamfunction_an_ERA5_original[m, k, :] = constant*cos_lat*integral_an_ERA5_original[m, k, :]
            psi_an_JRA3Q_original[m, k, :] = psi_an_JRA3Q_original[m, k-1, :] + 0.5*np.nansum(meridional_wind_JRA3Q_an_1980_2024_original_mod[m, k-1:k+1, :], axis=0)*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
            if years[m] <= 2023:
                psi_an_JRA55_original[m, k, :] = psi_an_JRA55_original[m, k-1, :] + 0.5*np.nansum(meridional_wind_JRA55_an_1980_2023_original_mod[m, k-1:k+1, :], axis=0)*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
            psi_an_MERRA2_original[m, k, :] = psi_an_MERRA2_original[m, k-1, :] + 0.5*np.nansum(meridional_wind_MERRA2_an_1980_2024_original_mod[m, k-1:k+1, :], axis=0)*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
            if years[m] <= 2015:
                psi_an_NOAA_original[m, k, :] = psi_an_NOAA_original[m, k-1, :] + 0.5*np.nansum(meridional_wind_NOAA_an_1980_2015_original_mod[m, k-1:k+1, :], axis=0)*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
            if grid_levels_mod[k] >= 100.:
                if grid_levels_mod[k] < 1000.:
                    sum_NHC_ai_ERA5_original = sum_NHC_ai_ERA5_original + psi_NHC_ai_ERA5_original[m, k]*0.5*100.*np.subtract(grid_levels_mod[k+1], grid_levels_mod[k-1])
                    sum_NHC_fg_ERA5_original = sum_NHC_fg_ERA5_original + psi_NHC_fg_ERA5_original[m, k]*0.5*100.*np.subtract(grid_levels_mod[k+1], grid_levels_mod[k-1])
                    sum_NHC_an_ERA5_original = sum_NHC_an_ERA5_original + psi_NHC_an_ERA5_original[m, k]*0.5*100.*np.subtract(grid_levels_mod[k+1], grid_levels_mod[k-1])
                    sum_NHC_an_JRA3Q_original = sum_NHC_an_JRA3Q_original + psi_NHC_an_JRA3Q_original[m, k]*0.5*100.*np.subtract(grid_levels_mod[k+1], grid_levels_mod[k-1])
                    if years[m] <= 2023:
                        sum_NHC_an_JRA55_original = sum_NHC_an_JRA55_original + psi_NHC_an_JRA55_original[m, k]*0.5*100.*np.subtract(grid_levels_mod[k+1], grid_levels_mod[k-1])
                    sum_NHC_an_MERRA2_original = sum_NHC_an_MERRA2_original + psi_NHC_an_MERRA2_original[m, k]*0.5*100.*np.subtract(grid_levels_mod[k+1], grid_levels_mod[k-1])
                    if years[m] <= 2015:
                        sum_NHC_an_NOAA_original = sum_NHC_an_NOAA_original + psi_NHC_an_NOAA_original[m, k]*0.5*100.*np.subtract(grid_levels_mod[k+1], grid_levels_mod[k-1])
                    sum_an_ERA5_original[:] = sum_an_ERA5_original[:] + psi_an_ERA5_original[m, k, :]*0.5*100.*np.subtract(grid_levels_mod[k+1], grid_levels_mod[k-1])
                    sum_an_JRA3Q_original[:] = sum_an_JRA3Q_original[:] + psi_an_JRA3Q_original[m, k, :]*0.5*100.*np.subtract(grid_levels_mod[k+1], grid_levels_mod[k-1])
                    if years[m] <= 2023:
                        sum_an_JRA55_original[:] = sum_an_JRA55_original[:] + psi_an_JRA55_original[m, k, :]*0.5*100.*np.subtract(grid_levels_mod[k+1], grid_levels_mod[k-1])
                    sum_an_MERRA2_original[:] = sum_an_MERRA2_original[:] + psi_an_MERRA2_original[m, k, :]*0.5*100.*np.subtract(grid_levels_mod[k+1], grid_levels_mod[k-1])
                    if years[m] <= 2015:
                        sum_an_NOAA_original[:] = sum_an_NOAA_original[:] + psi_an_NOAA_original[m, k, :]*0.5*100.*np.subtract(grid_levels_mod[k+1], grid_levels_mod[k-1])
                    sum_pressure_original = sum_pressure_original + 0.5*100.*np.subtract(grid_levels_mod[k+1], grid_levels_mod[k-1])
                else:
                    sum_NHC_ai_ERA5_original = sum_NHC_ai_ERA5_original + psi_NHC_ai_ERA5_original[m, k]*0.5*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
                    sum_NHC_fg_ERA5_original = sum_NHC_fg_ERA5_original + psi_NHC_fg_ERA5_original[m, k]*0.5*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
                    sum_NHC_an_ERA5_original = sum_NHC_an_ERA5_original + psi_NHC_an_ERA5_original[m, k]*0.5*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
                    sum_NHC_an_JRA3Q_original = sum_NHC_an_JRA3Q_original + psi_NHC_an_JRA3Q_original[m, k]*0.5*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
                    if years[m] <= 2023:
                        sum_NHC_an_JRA55_original = sum_NHC_an_JRA55_original + psi_NHC_an_JRA55_original[m, k]*0.5*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
                    sum_NHC_an_MERRA2_original = sum_NHC_an_MERRA2_original + psi_NHC_an_MERRA2_original[m, k]*0.5*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
                    if years[m] <= 2015:
                        sum_NHC_an_NOAA_original = sum_NHC_an_NOAA_original + psi_NHC_an_NOAA_original[m, k]*0.5*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
                    sum_an_ERA5_original[:] = sum_an_ERA5_original[:] + psi_an_ERA5_original[m, k, :]*0.5*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
                    sum_an_JRA3Q_original[:] = sum_an_JRA3Q_original[:] + psi_an_JRA3Q_original[m, k, :]*0.5*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
                    if years[m] <= 2023:
                        sum_an_JRA55_original[:] = sum_an_JRA55_original[:] + psi_an_JRA55_original[m, k, :]*0.5*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
                    sum_an_MERRA2_original[:] = sum_an_MERRA2_original[:] + psi_an_MERRA2_original[m, k, :]*0.5*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
                    if years[m] <= 2015:
                        sum_an_NOAA_original[:] = sum_an_NOAA_original[:] + psi_an_NOAA_original[m, k, :]*0.5*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
                    sum_pressure_original = sum_pressure_original + 0.5*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
        
        if k == 0:
            psi_NHC_an_ERA5_Voronoi[m, k] = 0.5*np.nansum(meridional_wind_ERA5_an_1980_2024_NHC_Voronoi_mod[k:k+1, m], axis=0)*100.*grid_levels_mod[k]
            psi_NHC_an_JRA3Q_Voronoi[m, k] = 0.5*np.nansum(meridional_wind_JRA3Q_an_1980_2024_NHC_Voronoi_mod[k:k+1, m], axis=0)*100.*grid_levels_mod[k]
            if years[m] <= 2023:
                psi_NHC_an_JRA55_Voronoi[m, k] = 0.5*np.nansum(meridional_wind_JRA55_an_1980_2023_NHC_Voronoi_mod[k:k+1, m], axis=0)*100.*grid_levels_mod[k]
            psi_NHC_an_MERRA2_Voronoi[m, k] = 0.5*np.nansum(meridional_wind_MERRA2_an_1980_2024_NHC_Voronoi_mod[k:k+1, m], axis=0)*100.*grid_levels_mod[k]
            if years[m] <= 2015:
                psi_NHC_an_NOAA_Voronoi[m, k] = 0.5*np.nansum(meridional_wind_NOAA_an_1980_2015_NHC_Voronoi_mod[k:k+1, m], axis=0)*100.*grid_levels_mod[k]
            psi_NHC_radiosondes_Voronoi[m, k] = 0.5*np.nansum(meridional_wind_radiosondes_1980_2024_NHC_Voronoi_mod[k:k+1, m], axis=0)*100.*grid_levels_mod[k]
        else:
            psi_NHC_an_ERA5_Voronoi[m, k] = psi_NHC_an_ERA5_Voronoi[m, k-1] + 0.5*np.nansum(meridional_wind_ERA5_an_1980_2024_NHC_Voronoi_mod[k-1:k+1, m], axis=0)*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
            psi_NHC_an_JRA3Q_Voronoi[m, k] = psi_NHC_an_JRA3Q_Voronoi[m, k-1] + 0.5*np.nansum(meridional_wind_JRA3Q_an_1980_2024_NHC_Voronoi_mod[k-1:k+1, m], axis=0)*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
            if years[m] <= 2023:
                psi_NHC_an_JRA55_Voronoi[m, k] = psi_NHC_an_JRA55_Voronoi[m, k-1] + 0.5*np.nansum(meridional_wind_JRA55_an_1980_2023_NHC_Voronoi_mod[k-1:k+1, m], axis=0)*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
            psi_NHC_an_MERRA2_Voronoi[m, k] = psi_NHC_an_MERRA2_Voronoi[m, k-1] + 0.5*np.nansum(meridional_wind_MERRA2_an_1980_2024_NHC_Voronoi_mod[k-1:k+1, m], axis=0)*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
            if years[m] <= 2015:
                psi_NHC_an_NOAA_Voronoi[m, k] = psi_NHC_an_NOAA_Voronoi[m, k-1] + 0.5*np.nansum(meridional_wind_NOAA_an_1980_2015_NHC_Voronoi_mod[k-1:k+1, m], axis=0)*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
            psi_NHC_radiosondes_Voronoi[m, k] = psi_NHC_radiosondes_Voronoi[m, k-1] + 0.5*np.nansum(meridional_wind_radiosondes_1980_2024_NHC_Voronoi_mod[k-1:k+1, m], axis=0)*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
        
        if k == 0:
            psi_NHC_ai_ERA5_reconstructed[m, k] = 0.5*np.nansum(meridional_wind_ERA5_ai_1980_2024_reconstructed_NHC_mod[m, k:k+1], axis=0)*100.*grid_levels_mod[k]
            psi_NHC_fg_ERA5_reconstructed[m, k] = 0.5*np.nansum(meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_mod[m, k:k+1], axis=0)*100.*grid_levels_mod[k]
            psi_NHC_an_ERA5_reconstructed[m, k] = 0.5*np.nansum(meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_mod[m, k:k+1], axis=0)*100.*grid_levels_mod[k]
            psi_NHC_an_JRA3Q_reconstructed[m, k] = 0.5*np.nansum(meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_mod[m, k:k+1], axis=0)*100.*grid_levels_mod[k]
            if years[m] <= 2023:
                psi_NHC_an_JRA55_reconstructed[m, k] = 0.5*np.nansum(meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_mod[m, k:k+1], axis=0)*100.*grid_levels_mod[k]
            psi_NHC_an_MERRA2_reconstructed[m, k] = 0.5*np.nansum(meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_mod[m, k:k+1], axis=0)*100.*grid_levels_mod[k]
            if years[m] <= 2015:
                psi_NHC_an_NOAA_reconstructed[m, k] = 0.5*np.nansum(meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_mod[m, k:k+1], axis=0)*100.*grid_levels_mod[k]
                psi_NHC_radiosondes_2015_reconstructed[m, k] = 0.5*np.nansum(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_mod[m, k:k+1], axis=0)*100.*grid_levels_mod[k]
            psi_NHC_radiosondes_reconstructed[m, k] = 0.5*np.nansum(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_mod[m, k:k+1], axis=0)*100.*grid_levels_mod[k]
            psi_ai_ERA5_reconstructed[m, k, :] = 0.5*np.nansum(meridional_wind_ERA5_ai_1980_2024_reconstructed_mod[m, k:k+1, :], axis=0)*100.*grid_levels_mod[k]
            psi_fg_ERA5_reconstructed[m, k, :] = 0.5*np.nansum(meridional_wind_ERA5_fg_1980_2024_reconstructed_mod[m, k:k+1, :], axis=0)*100.*grid_levels_mod[k]
            psi_an_ERA5_reconstructed[m, k, :] = 0.5*np.nansum(meridional_wind_ERA5_an_1980_2024_reconstructed_mod[m, k:k+1, :], axis=0)*100.*grid_levels_mod[k]
            psi_an_JRA3Q_reconstructed[m, k, :] = 0.5*np.nansum(meridional_wind_JRA3Q_an_1980_2024_reconstructed_mod[m, k:k+1, :], axis=0)*100.*grid_levels_mod[k]
            if years[m] <= 2023:
                psi_an_JRA55_reconstructed[m, k, :] = 0.5*np.nansum(meridional_wind_JRA55_an_1980_2023_reconstructed_mod[m, k:k+1, :], axis=0)*100.*grid_levels_mod[k]
            psi_an_MERRA2_reconstructed[m, k, :] = 0.5*np.nansum(meridional_wind_MERRA2_an_1980_2024_reconstructed_mod[m, k:k+1, :], axis=0)*100.*grid_levels_mod[k]
            if years[m] <= 2015:
                psi_an_NOAA_reconstructed[m, k, :] = 0.5*np.nansum(meridional_wind_NOAA_an_1980_2015_reconstructed_mod[m, k:k+1, :], axis=0)*100.*grid_levels_mod[k]
                psi_radiosondes_2015_reconstructed[m, k, :] = 0.5*np.nansum(meridional_wind_radiosondes_1980_2024_reconstructed_mod[m, k:k+1, :], axis=0)*100.*grid_levels_mod[k]
            psi_radiosondes_reconstructed[m, k, :] = 0.5*np.nansum(meridional_wind_radiosondes_1980_2024_reconstructed_mod[m, k:k+1, :], axis=0)*100.*grid_levels_mod[k]
            print(grid_levels_mod[k], meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_mod[m, k], psi_NHC_an_ERA5_reconstructed[m, k])
            print(grid_levels_mod[k], meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_mod[m, k], psi_NHC_an_MERRA2_reconstructed[m, k])
        else:
            psi_NHC_ai_ERA5_reconstructed[m, k] = psi_NHC_ai_ERA5_reconstructed[m, k-1] + 0.5*np.nansum(meridional_wind_ERA5_ai_1980_2024_reconstructed_NHC_mod[m, k-1:k+1], axis=0)*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
            psi_NHC_fg_ERA5_reconstructed[m, k] = psi_NHC_fg_ERA5_reconstructed[m, k-1] + 0.5*np.nansum(meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_mod[m, k-1:k+1], axis=0)*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
            psi_NHC_an_ERA5_reconstructed[m, k] = psi_NHC_an_ERA5_reconstructed[m, k-1] + 0.5*np.nansum(meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_mod[m, k-1:k+1], axis=0)*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
            psi_NHC_an_JRA3Q_reconstructed[m, k] = psi_NHC_an_JRA3Q_reconstructed[m, k-1] + 0.5*np.nansum(meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_mod[m, k-1:k+1], axis=0)*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
            if years[m] <= 2023:
                psi_NHC_an_JRA55_reconstructed[m, k] = psi_NHC_an_JRA55_reconstructed[m, k-1] + 0.5*np.nansum(meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_mod[m, k-1:k+1], axis=0)*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
            psi_NHC_an_MERRA2_reconstructed[m, k] = psi_NHC_an_MERRA2_reconstructed[m, k-1] + 0.5*np.nansum(meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_mod[m, k-1:k+1], axis=0)*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
            if years[m] <= 2015:
                psi_NHC_an_NOAA_reconstructed[m, k] = psi_NHC_an_NOAA_reconstructed[m, k-1] + 0.5*np.nansum(meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_mod[m, k-1:k+1], axis=0)*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
                psi_NHC_radiosondes_2015_reconstructed[m, k] = psi_NHC_radiosondes_2015_reconstructed[m, k-1] + 0.5*np.nansum(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_mod[m, k-1:k+1], axis=0)*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
            psi_NHC_radiosondes_reconstructed[m, k] = psi_NHC_radiosondes_reconstructed[m, k-1] + 0.5*np.nansum(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_mod[m, k-1:k+1], axis=0)*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
            psi_ai_ERA5_reconstructed[m, k, :] = psi_ai_ERA5_reconstructed[m, k-1, :] + 0.5*np.nansum(meridional_wind_ERA5_ai_1980_2024_reconstructed_mod[m, k-1:k+1, :], axis=0)*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
            psi_fg_ERA5_reconstructed[m, k, :] = psi_fg_ERA5_reconstructed[m, k-1, :] + 0.5*np.nansum(meridional_wind_ERA5_fg_1980_2024_reconstructed_mod[m, k-1:k+1, :], axis=0)*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
            psi_an_ERA5_reconstructed[m, k, :] = psi_an_ERA5_reconstructed[m, k-1, :] + 0.5*np.nansum(meridional_wind_ERA5_an_1980_2024_reconstructed_mod[m, k-1:k+1, :], axis=0)*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
            psi_an_JRA3Q_reconstructed[m, k, :] = psi_an_JRA3Q_reconstructed[m, k-1, :] + 0.5*np.nansum(meridional_wind_JRA3Q_an_1980_2024_reconstructed_mod[m, k-1:k+1, :], axis=0)*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
            if years[m] <= 2023:
                psi_an_JRA55_reconstructed[m, k, :] = psi_an_JRA55_reconstructed[m, k-1, :] + 0.5*np.nansum(meridional_wind_JRA55_an_1980_2023_reconstructed_mod[m, k-1:k+1, :], axis=0)*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
            psi_an_MERRA2_reconstructed[m, k, :] = psi_an_MERRA2_reconstructed[m, k-1, :] + 0.5*np.nansum(meridional_wind_MERRA2_an_1980_2024_reconstructed_mod[m, k-1:k+1, :], axis=0)*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
            if years[m] <= 2015:
                psi_an_NOAA_reconstructed[m, k, :] = psi_an_NOAA_reconstructed[m, k-1, :] + 0.5*np.nansum(meridional_wind_NOAA_an_1980_2015_reconstructed_mod[m, k-1:k+1, :], axis=0)*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
                psi_radiosondes_2015_reconstructed[m, k, :] = psi_radiosondes_2015_reconstructed[m, k-1, :] + 0.5*np.nansum(meridional_wind_radiosondes_1980_2024_reconstructed_mod[m, k-1:k+1, :], axis=0)*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
            psi_radiosondes_reconstructed[m, k, :] = psi_radiosondes_reconstructed[m, k-1, :] + 0.5*np.nansum(meridional_wind_radiosondes_1980_2024_reconstructed_mod[m, k-1:k+1, :], axis=0)*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
            if k >= 2:
                if k < (len(grid_levels_mod) - 1):
                    sum_NHC_ai_ERA5_reconstructed = sum_NHC_ai_ERA5_reconstructed + psi_NHC_ai_ERA5_reconstructed[m, k]*0.5*100.*np.subtract(grid_levels_mod[k+1], grid_levels_mod[k-1])
                    sum_NHC_fg_ERA5_reconstructed = sum_NHC_fg_ERA5_reconstructed + psi_NHC_fg_ERA5_reconstructed[m, k]*0.5*100.*np.subtract(grid_levels_mod[k+1], grid_levels_mod[k-1])
                    sum_NHC_an_ERA5_reconstructed = sum_NHC_an_ERA5_reconstructed + psi_NHC_an_ERA5_reconstructed[m, k]*0.5*100.*np.subtract(grid_levels_mod[k+1], grid_levels_mod[k-1])
                    sum_NHC_an_JRA3Q_reconstructed = sum_NHC_an_JRA3Q_reconstructed + psi_NHC_an_JRA3Q_reconstructed[m, k]*0.5*100.*np.subtract(grid_levels_mod[k+1], grid_levels_mod[k-1])
                    if years[m] <= 2023:
                        sum_NHC_an_JRA55_reconstructed = sum_NHC_an_JRA55_reconstructed + psi_NHC_an_JRA55_reconstructed[m, k]*0.5*100.*np.subtract(grid_levels_mod[k+1], grid_levels_mod[k-1])
                    sum_NHC_an_MERRA2_reconstructed = sum_NHC_an_MERRA2_reconstructed + psi_NHC_an_MERRA2_reconstructed[m, k]*0.5*100.*np.subtract(grid_levels_mod[k+1], grid_levels_mod[k-1])
                    if years[m] <= 2015:
                        sum_NHC_an_NOAA_reconstructed = sum_NHC_an_NOAA_reconstructed + psi_NHC_an_NOAA_reconstructed[m, k]*0.5*100.*np.subtract(grid_levels_mod[k+1], grid_levels_mod[k-1])
                        sum_NHC_radiosondes_2015_reconstructed = sum_NHC_radiosondes_2015_reconstructed + psi_NHC_radiosondes_2015_reconstructed[m, k]*0.5*100.*np.subtract(grid_levels_mod[k+1], grid_levels_mod[k-1])
                    sum_NHC_radiosondes_reconstructed = sum_NHC_radiosondes_reconstructed + psi_NHC_radiosondes_reconstructed[m, k]*0.5*100.*np.subtract(grid_levels_mod[k+1], grid_levels_mod[k-1])
                    sum_pressure_reconstructed = sum_pressure_reconstructed + 0.5*100.*np.subtract(grid_levels_mod[k+1], grid_levels_mod[k-1])
                else:
                    sum_NHC_ai_ERA5_reconstructed = sum_NHC_ai_ERA5_reconstructed + psi_NHC_ai_ERA5_reconstructed[m, k]*0.5*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
                    sum_NHC_fg_ERA5_reconstructed = sum_NHC_fg_ERA5_reconstructed + psi_NHC_fg_ERA5_reconstructed[m, k]*0.5*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
                    sum_NHC_an_ERA5_reconstructed = sum_NHC_an_ERA5_reconstructed + psi_NHC_an_ERA5_reconstructed[m, k]*0.5*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
                    sum_NHC_an_JRA3Q_reconstructed = sum_NHC_an_JRA3Q_reconstructed + psi_NHC_an_JRA3Q_reconstructed[m, k]*0.5*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
                    if years[m] <= 2023:
                        sum_NHC_an_JRA55_reconstructed = sum_NHC_an_JRA55_reconstructed + psi_NHC_an_JRA55_reconstructed[m, k]*0.5*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
                    sum_NHC_an_MERRA2_reconstructed = sum_NHC_an_MERRA2_reconstructed + psi_NHC_an_MERRA2_reconstructed[m, k]*0.5*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
                    if years[m] <= 2015:
                        sum_NHC_an_NOAA_reconstructed = sum_NHC_an_NOAA_reconstructed + psi_NHC_an_NOAA_reconstructed[m, k]*0.5*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
                        sum_NHC_radiosondes_2015_reconstructed = sum_NHC_radiosondes_2015_reconstructed + psi_NHC_radiosondes_2015_reconstructed[m, k]*0.5*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
                    sum_NHC_radiosondes_reconstructed = sum_NHC_radiosondes_reconstructed + psi_NHC_radiosondes_reconstructed[m, k]*0.5*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
                    sum_pressure_reconstructed = sum_pressure_reconstructed + 0.5*100.*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
    
    psi_NHC_ai_ERA5_original_average[m] = sum_NHC_ai_ERA5_original/sum_pressure_original
    psi_NHC_fg_ERA5_original_average[m] = sum_NHC_fg_ERA5_original/sum_pressure_original
    psi_NHC_an_ERA5_original_average[m] = sum_NHC_an_ERA5_original/sum_pressure_original
    psi_NHC_an_JRA3Q_original_average[m] = sum_NHC_an_JRA3Q_original/sum_pressure_original
    if years[m] <= 2023:
        psi_NHC_an_JRA55_original_average[m] = sum_NHC_an_JRA55_original/sum_pressure_original
    psi_NHC_an_MERRA2_original_average[m] = sum_NHC_an_MERRA2_original/sum_pressure_original
    if years[m] <= 2015:
        psi_NHC_an_NOAA_original_average[m] = sum_NHC_an_NOAA_original/sum_pressure_original
    psi_an_ERA5_original_average[m] = np.mean(sum_an_ERA5_original[NHC_mask])/sum_pressure_original
    psi_an_JRA3Q_original_average[m] = np.mean(sum_an_JRA3Q_original[NHC_mask])/sum_pressure_original
    if years[m] <= 2023:
        psi_an_JRA55_original_average[m] = np.mean(sum_an_JRA55_original[NHC_mask])/sum_pressure_original
    psi_an_MERRA2_original_average[m] = np.mean(sum_an_MERRA2_original[NHC_mask])/sum_pressure_original
    if years[m] <= 2015:
        psi_an_NOAA_original_average[m] = np.mean(sum_an_NOAA_original[NHC_mask])/sum_pressure_original

    psi_NHC_ai_ERA5_reconstructed_average[m] = sum_NHC_ai_ERA5_reconstructed/sum_pressure_reconstructed
    psi_NHC_fg_ERA5_reconstructed_average[m] = sum_NHC_fg_ERA5_reconstructed/sum_pressure_reconstructed
    psi_NHC_an_ERA5_reconstructed_average[m] = sum_NHC_an_ERA5_reconstructed/sum_pressure_reconstructed
    psi_NHC_an_JRA3Q_reconstructed_average[m] = sum_NHC_an_JRA3Q_reconstructed/sum_pressure_reconstructed
    if years[m] <= 2023:
        psi_NHC_an_JRA55_reconstructed_average[m] = sum_NHC_an_JRA55_reconstructed/sum_pressure_reconstructed
    psi_NHC_an_MERRA2_reconstructed_average[m] = sum_NHC_an_MERRA2_reconstructed/sum_pressure_reconstructed
    if years[m] <= 2015:
        psi_NHC_an_NOAA_reconstructed_average[m] = sum_NHC_an_NOAA_reconstructed/sum_pressure_reconstructed
        psi_NHC_radiosondes_2015_reconstructed_average[m] = sum_NHC_radiosondes_2015_reconstructed/sum_pressure_reconstructed
    psi_NHC_radiosondes_reconstructed_average[m] = sum_NHC_radiosondes_reconstructed/sum_pressure_reconstructed
    psi_NHC_ai_ERA5_original_max_500hPa[m] = np.max(psi_ai_ERA5_original[m, list(grid_levels_mod).index(500.), NHC_mask])
    psi_NHC_fg_ERA5_original_max_500hPa[m] = np.max(psi_fg_ERA5_original[m, list(grid_levels_mod).index(500.), NHC_mask])
    psi_NHC_an_ERA5_original_max_500hPa[m] = np.max(psi_an_ERA5_original[m, list(grid_levels_mod).index(500.), NHC_mask])
    psi_NHC_an_JRA3Q_original_max_500hPa[m] = np.max(psi_an_JRA3Q_original[m, list(grid_levels_mod).index(500.), NHC_mask])
    if years[m] <= 2023:
        psi_NHC_an_JRA55_original_max_500hPa[m] = np.max(psi_an_JRA55_original[m, list(grid_levels_mod).index(500.), NHC_mask])
    psi_NHC_an_MERRA2_original_max_500hPa[m] = np.max(psi_an_MERRA2_original[m, list(grid_levels_mod).index(500.), NHC_mask])
    if years[m] <= 2015:
        psi_NHC_an_NOAA_original_max_500hPa[m] = np.max(psi_an_NOAA_original[m, list(grid_levels_mod).index(500.), NHC_mask])

    print("year, lat_max_ERA5_orig, lat_max_ERA5_recon, lat_max_radiosondes_recon: ", years[m], unique_lats[NHC_mask][np.argmax(psi_an_ERA5_original[m, list(grid_levels_mod).index(500.), NHC_mask])], unique_lats[NHC_mask][np.argmax(psi_an_ERA5_reconstructed[m, list(grid_levels_mod).index(500.), NHC_mask])], unique_lats[NHC_mask][np.argmax(psi_radiosondes_reconstructed[m, list(grid_levels_mod).index(500.), NHC_mask])])

    psi_NHC_ai_ERA5_reconstructed_max_500hPa[m] = np.max(psi_ai_ERA5_reconstructed[m, list(grid_levels_mod).index(500.), NHC_mask])
    psi_NHC_fg_ERA5_reconstructed_max_500hPa[m] = np.max(psi_fg_ERA5_reconstructed[m, list(grid_levels_mod).index(500.), NHC_mask])
    psi_NHC_an_ERA5_reconstructed_max_500hPa[m] = np.max(psi_an_ERA5_reconstructed[m, list(grid_levels_mod).index(500.), NHC_mask])
    psi_NHC_an_JRA3Q_reconstructed_max_500hPa[m] = np.max(psi_an_JRA3Q_reconstructed[m, list(grid_levels_mod).index(500.), NHC_mask])
    if years[m] <= 2023:
        psi_NHC_an_JRA55_reconstructed_max_500hPa[m] = np.max(psi_an_JRA55_reconstructed[m, list(grid_levels_mod).index(500.), NHC_mask])
    psi_NHC_an_MERRA2_reconstructed_max_500hPa[m] = np.max(psi_an_MERRA2_reconstructed[m, list(grid_levels_mod).index(500.), NHC_mask])
    if years[m] <= 2015:
        psi_NHC_an_NOAA_reconstructed_max_500hPa[m] = np.max(psi_an_NOAA_reconstructed[m, list(grid_levels_mod).index(500.), NHC_mask])
        psi_NHC_radiosondes_2015_reconstructed_max_500hPa[m] = np.max(psi_radiosondes_2015_reconstructed[m, list(grid_levels_mod).index(500.), NHC_mask])
    psi_NHC_radiosondes_reconstructed_max_500hPa[m] = np.max(psi_radiosondes_reconstructed[m, list(grid_levels_mod).index(500.), NHC_mask])

    psi_NHC_ai_ERA5_original_max[m] = np.max(psi_ai_ERA5_original[m, list(grid_levels_mod).index(200.):list(grid_levels_mod).index(925.)+1, NHC_mask])
    psi_NHC_fg_ERA5_original_max[m] = np.max(psi_fg_ERA5_original[m, list(grid_levels_mod).index(200.):list(grid_levels_mod).index(925.)+1, NHC_mask])
    psi_NHC_an_ERA5_original_max[m] = np.max(psi_an_ERA5_original[m, list(grid_levels_mod).index(200.):list(grid_levels_mod).index(925.)+1, NHC_mask])
    psi_NHC_an_JRA3Q_original_max[m] = np.max(psi_an_JRA3Q_original[m, list(grid_levels_mod).index(200.):list(grid_levels_mod).index(925.)+1, NHC_mask])
    if years[m] <= 2023:
        psi_NHC_an_JRA55_original_max[m] = np.max(psi_an_JRA55_original[m, list(grid_levels_mod).index(200.):list(grid_levels_mod).index(925.)+1, NHC_mask])
    psi_NHC_an_MERRA2_original_max[m] = np.max(psi_an_MERRA2_original[m, list(grid_levels_mod).index(200.):list(grid_levels_mod).index(925.)+1, NHC_mask])
    if years[m] <= 2015:
        psi_NHC_an_NOAA_original_max[m] = np.max(psi_an_NOAA_original[m, list(grid_levels_mod).index(200.):list(grid_levels_mod).index(925.)+1, NHC_mask])

    print("year, press_lat_max_ERA5_orig, press_lat_max_ERA5_recon, press_lat_max_radiosondes_recon: ", years[m], np.unravel_index(np.argmax(psi_an_ERA5_original[m, list(grid_levels_mod).index(200.):list(grid_levels_mod).index(925.)+1, NHC_mask]), psi_an_ERA5_original[m, list(grid_levels_mod).index(200.):list(grid_levels_mod).index(925.)+1, NHC_mask].shape), np.unravel_index(np.argmax(psi_an_ERA5_reconstructed[m, list(grid_levels_mod).index(200.):list(grid_levels_mod).index(925.)+1, NHC_mask]), psi_an_ERA5_reconstructed[m, list(grid_levels_mod).index(200.):list(grid_levels_mod).index(925.)+1, NHC_mask].shape), np.unravel_index(np.argmax(psi_radiosondes_reconstructed[m, list(grid_levels_mod).index(200.):list(grid_levels_mod).index(925.)+1, NHC_mask]), psi_radiosondes_reconstructed[m, list(grid_levels_mod).index(200.):list(grid_levels_mod).index(925.)+1, NHC_mask].shape))

    psi_NHC_ai_ERA5_reconstructed_max[m] = np.max(psi_ai_ERA5_reconstructed[m, list(grid_levels_mod).index(200.):list(grid_levels_mod).index(925.)+1, NHC_mask])
    psi_NHC_fg_ERA5_reconstructed_max[m] = np.max(psi_fg_ERA5_reconstructed[m, list(grid_levels_mod).index(200.):list(grid_levels_mod).index(925.)+1, NHC_mask])
    psi_NHC_an_ERA5_reconstructed_max[m] = np.max(psi_an_ERA5_reconstructed[m, list(grid_levels_mod).index(200.):list(grid_levels_mod).index(925.)+1, NHC_mask])
    psi_NHC_an_JRA3Q_reconstructed_max[m] = np.max(psi_an_JRA3Q_reconstructed[m, list(grid_levels_mod).index(200.):list(grid_levels_mod).index(925.)+1, NHC_mask])
    if years[m] <= 2023:
        psi_NHC_an_JRA55_reconstructed_max[m] = np.max(psi_an_JRA55_reconstructed[m, list(grid_levels_mod).index(200.):list(grid_levels_mod).index(925.)+1, NHC_mask])
    psi_NHC_an_MERRA2_reconstructed_max[m] = np.max(psi_an_MERRA2_reconstructed[m, list(grid_levels_mod).index(200.):list(grid_levels_mod).index(925.)+1, NHC_mask])
    if years[m] <= 2015:
        psi_NHC_an_NOAA_reconstructed_max[m] = np.max(psi_an_NOAA_reconstructed[m, list(grid_levels_mod).index(200.):list(grid_levels_mod).index(925.)+1, NHC_mask])
        psi_NHC_radiosondes_2015_reconstructed_max[m] = np.max(psi_radiosondes_2015_reconstructed[m, list(grid_levels_mod).index(200.):list(grid_levels_mod).index(925.)+1, NHC_mask])
    psi_NHC_radiosondes_reconstructed_max[m] = np.max(psi_radiosondes_reconstructed[m, list(grid_levels_mod).index(200.):list(grid_levels_mod).index(925.)+1, NHC_mask])
psi_NHC_ai_ERA5_original_average = 10**(-11)*constant*psi_NHC_ai_ERA5_original_average
psi_NHC_fg_ERA5_original_average = 10**(-11)*constant*psi_NHC_fg_ERA5_original_average
psi_NHC_an_ERA5_original_average = 10**(-11)*constant*psi_NHC_an_ERA5_original_average
psi_NHC_an_JRA3Q_original_average = 10**(-11)*constant*psi_NHC_an_JRA3Q_original_average
psi_NHC_an_JRA55_original_average = 10**(-11)*constant*psi_NHC_an_JRA55_original_average
psi_NHC_an_MERRA2_original_average = 10**(-11)*constant*psi_NHC_an_MERRA2_original_average
psi_NHC_an_NOAA_original_average = 10**(-11)*constant*psi_NHC_an_NOAA_original_average
psi_an_ERA5_original_average = 10**(-11)*constant*psi_an_ERA5_original_average
psi_an_JRA3Q_original_average = 10**(-11)*constant*psi_an_JRA3Q_original_average
psi_an_JRA55_original_average = 10**(-11)*constant*psi_an_JRA55_original_average
psi_an_MERRA2_original_average = 10**(-11)*constant*psi_an_MERRA2_original_average
psi_an_NOAA_original_average = 10**(-11)*constant*psi_an_NOAA_original_average

plt.figure(figsize=fig_size_4)
sub_plot = plt.subplot()
_min = min(min(psi_an_ERA5_original_average), min(psi_NHC_an_ERA5_original_average), min(psi_an_JRA55_original_average), min(psi_NHC_an_JRA55_original_average), min(psi_an_MERRA2_original_average), min(psi_NHC_an_MERRA2_original_average), min(psi_an_NOAA_original_average), min(psi_NHC_an_NOAA_original_average))
_max = max(max(psi_an_ERA5_original_average), max(psi_NHC_an_ERA5_original_average), max(psi_an_JRA55_original_average), max(psi_NHC_an_JRA55_original_average), max(psi_an_MERRA2_original_average), max(psi_NHC_an_MERRA2_original_average), max(psi_an_NOAA_original_average), max(psi_NHC_an_NOAA_original_average))
print(_min, _max)
plt.plot(years[:-9], (psi_an_NOAA_original_average-np.mean(psi_an_NOAA_original_average))/np.std(psi_an_NOAA_original_average), color='C2', linestyle='--', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='NOAA original (Eq. (7))')
plt.plot(years[:-9], (psi_NHC_an_NOAA_original_average-np.mean(psi_NHC_an_NOAA_original_average))/np.std(psi_NHC_an_NOAA_original_average), color='C2', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='NOAA original (Eq. (8))')
plt.plot(years, (psi_an_MERRA2_original_average-np.mean(psi_an_MERRA2_original_average))/np.std(psi_an_MERRA2_original_average), color='C6', linestyle='--', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='MERRA-2 original (Eq. (7))')
plt.plot(years, (psi_NHC_an_MERRA2_original_average-np.mean(psi_NHC_an_MERRA2_original_average))/np.std(psi_NHC_an_MERRA2_original_average), color='C6', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='MERRA-2 original (Eq. (8))')
plt.plot(years[:-1], (psi_an_JRA55_original_average-np.mean(psi_an_JRA55_original_average))/np.std(psi_an_JRA55_original_average), color='C5', linestyle='--', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='JRA-55 original (Eq. (7))')
plt.plot(years[:-1], (psi_NHC_an_JRA55_original_average-np.mean(psi_NHC_an_JRA55_original_average))/np.std(psi_NHC_an_JRA55_original_average), color='C5', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='JRA-55 original (Eq. (8))')
plt.plot(years, (psi_an_JRA3Q_original_average-np.mean(psi_an_JRA3Q_original_average))/np.std(psi_an_JRA3Q_original_average), color='C3', linestyle='--', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='JRA-3Q original (Eq. (7))')
plt.plot(years, (psi_NHC_an_JRA3Q_original_average-np.mean(psi_NHC_an_JRA3Q_original_average))/np.std(psi_NHC_an_JRA3Q_original_average), color='C3', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='JRA-3Q original (Eq. (8))')
plt.plot(years, (psi_an_ERA5_original_average-np.mean(psi_an_ERA5_original_average))/np.std(psi_an_ERA5_original_average), color='C0', linestyle='--', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='ERA5 original (Eq. (7))')
plt.plot(years, (psi_NHC_an_ERA5_original_average-np.mean(psi_NHC_an_ERA5_original_average))/np.std(psi_NHC_an_ERA5_original_average), color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='ERA5 original (Eq. (8))')
sub_plot.axhline(c="k", zorder=-1)
sub_plot.axvline(c="k", zorder=-1)
sub_plot.legend(ncol=3, loc="best", fontsize=11).set_zorder(100)
axis_x = "Year"
axis_y = r"Stand. time series of $\overline{\tilde\psi}$"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim([1979, 2025])
sub_plot.set_xticks(np.linspace(1980, 2020, 9))
sub_plot.set_xticks(np.linspace(1980, 2024, 45), minor=True)
sub_plot.set_ylim(-3, 3)
sub_plot.set_yticks(np.linspace(-3, 3, 7))
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_analysis_time_series_1980_2024_NHC_original_space_relative_modified_mod.pdf", dpi=300)
title = r"$\frac{\overline{\tilde\psi}(t) - \overline{\tilde\psi}_{1980-2024}}{\sigma_{\overline{\tilde\psi}(t)}}$ from reanalyses, 1980-2024, NHC, original"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_analysis_time_series_1980_2024_NHC_original_space_relative_modified.pdf", dpi=300)

plt.figure(figsize=fig_size_4)
sub_plot = plt.subplot()
_min = min(min(psi_NHC_an_ERA5_original_average), min(psi_NHC_an_JRA55_original_average), min(psi_NHC_an_MERRA2_original_average), min(psi_NHC_an_NOAA_original_average))
_max = max(max(psi_NHC_an_ERA5_original_average), max(psi_NHC_an_JRA55_original_average), max(psi_NHC_an_MERRA2_original_average), max(psi_NHC_an_NOAA_original_average))
print(_min, _max)
plt.plot(years[:-9], (psi_NHC_an_NOAA_original_average-np.mean(psi_NHC_an_NOAA_original_average))/np.std(psi_NHC_an_NOAA_original_average), color='C2', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='NOAA')
plt.plot(years, (psi_NHC_an_MERRA2_original_average-np.mean(psi_NHC_an_MERRA2_original_average))/np.std(psi_NHC_an_MERRA2_original_average), color='C6', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='MERRA-2')
plt.plot(years[:-1], (psi_NHC_an_JRA55_original_average-np.mean(psi_NHC_an_JRA55_original_average))/np.std(psi_NHC_an_JRA55_original_average), color='C5', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='JRA-55')
plt.plot(years, (psi_NHC_an_JRA3Q_original_average-np.mean(psi_NHC_an_JRA3Q_original_average))/np.std(psi_NHC_an_JRA3Q_original_average), color='C3', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='JRA-3Q')
plt.plot(years, (psi_NHC_an_ERA5_original_average-np.mean(psi_NHC_an_ERA5_original_average))/np.std(psi_NHC_an_ERA5_original_average), color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='ERA5')
sub_plot.axhline(c="k", zorder=-1)
sub_plot.axvline(c="k", zorder=-1)
sub_plot.legend(ncol=3, loc="best").set_zorder(100)
axis_x = "Year"
axis_y = r"Stand. time series of $\overline{\tilde\psi}$"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim([1979, 2025])
sub_plot.set_xticks(np.linspace(1980, 2020, 9))
sub_plot.set_xticks(np.linspace(1980, 2024, 45), minor=True)
sub_plot.set_ylim(-3, 4)
sub_plot.set_yticks(np.linspace(-3, 4, 8))
sub_plot.set_yticks(np.linspace(-3., 4., 15), minor=True)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_ERA5_analysis_observations_time_series_1980_2024_NHC_original_space_relative_modified_mod.pdf", dpi=300)
title = r"$\frac{\overline{\tilde\psi}(t) - \overline{\tilde\psi}_{1980-2024}}{\sigma_{\overline{\tilde\psi}(t)}}$ from reanalyses, 1980-2024, NHC, original"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_ERA5_analysis_observations_time_series_1980_2024_NHC_original_space_relative_modified.pdf", dpi=300)

psi_NHC_ai_ERA5_reconstructed_average = 10**(-11)*constant*psi_NHC_ai_ERA5_reconstructed_average
psi_NHC_fg_ERA5_reconstructed_average = 10**(-11)*constant*psi_NHC_fg_ERA5_reconstructed_average
psi_NHC_an_ERA5_reconstructed_average = 10**(-11)*constant*psi_NHC_an_ERA5_reconstructed_average
psi_NHC_an_JRA3Q_reconstructed_average = 10**(-11)*constant*psi_NHC_an_JRA3Q_reconstructed_average
psi_NHC_an_JRA55_reconstructed_average = 10**(-11)*constant*psi_NHC_an_JRA55_reconstructed_average
psi_NHC_an_MERRA2_reconstructed_average = 10**(-11)*constant*psi_NHC_an_MERRA2_reconstructed_average
psi_NHC_an_NOAA_reconstructed_average = 10**(-11)*constant*psi_NHC_an_NOAA_reconstructed_average
psi_NHC_radiosondes_2015_reconstructed_average = 10**(-11)*constant*psi_NHC_radiosondes_2015_reconstructed_average
psi_NHC_radiosondes_reconstructed_average = 10**(-11)*constant*psi_NHC_radiosondes_reconstructed_average

corr_ERA5_ai = np.corrcoef(psi_NHC_ai_ERA5_original_average, psi_NHC_ai_ERA5_reconstructed_average)[0, 1]
print("correlation raw-reconstructed ERA5 analysis increments:", corr_ERA5_ai)
corr_ERA5_fg = np.corrcoef(psi_NHC_fg_ERA5_original_average, psi_NHC_fg_ERA5_reconstructed_average)[0, 1]
print("correlation raw-reconstructed ERA5 background:", corr_ERA5_fg)
corr_ERA5_an = np.corrcoef(psi_NHC_an_ERA5_original_average, psi_NHC_an_ERA5_reconstructed_average)[0, 1]
print("correlation raw-reconstructed ERA5 analysis:", corr_ERA5_an)
corr_JRA3Q_an = np.corrcoef(psi_NHC_an_JRA3Q_original_average, psi_NHC_an_JRA3Q_reconstructed_average)[0, 1]
print("correlation raw-reconstructed JRA-3Q analysis:", corr_JRA3Q_an)
corr_JRA55_an = np.corrcoef(psi_NHC_an_JRA55_original_average, psi_NHC_an_JRA55_reconstructed_average)[0, 1]
print("correlation raw-reconstructed JRA-55 analysis:", corr_JRA55_an)
corr_MERRA2_an = np.corrcoef(psi_NHC_an_MERRA2_original_average, psi_NHC_an_MERRA2_reconstructed_average)[0, 1]
print("correlation raw-reconstructed MERRA-2 analysis:", corr_MERRA2_an)
corr_NOAA_an = np.corrcoef(psi_NHC_an_NOAA_original_average, psi_NHC_an_NOAA_reconstructed_average)[0, 1]
print("correlation raw-reconstructed NOAA analysis:", corr_NOAA_an)

plt.figure(figsize=fig_size_4)
sub_plot = plt.subplot()
_min = min(min(psi_NHC_an_ERA5_reconstructed_average), min(psi_NHC_radiosondes_reconstructed_average), min(psi_NHC_an_JRA55_reconstructed_average), min(psi_NHC_an_MERRA2_reconstructed_average), min(psi_NHC_an_NOAA_reconstructed_average))
_max = max(max(psi_NHC_an_ERA5_reconstructed_average), max(psi_NHC_radiosondes_reconstructed_average), max(psi_NHC_an_JRA55_reconstructed_average), max(psi_NHC_an_MERRA2_reconstructed_average), max(psi_NHC_an_NOAA_reconstructed_average))
print(_min, _max)
plt.plot(years[:-9], (psi_NHC_an_NOAA_reconstructed_average-np.mean(psi_NHC_an_NOAA_reconstructed_average))/np.std(psi_NHC_an_NOAA_reconstructed_average), color='C2', linestyle='-', linewidth=2, marker='o', markersize=6, label='NOAA')
plt.plot(years, (psi_NHC_an_MERRA2_reconstructed_average-np.mean(psi_NHC_an_MERRA2_reconstructed_average))/np.std(psi_NHC_an_MERRA2_reconstructed_average), color='C6', linestyle='-', linewidth=2, marker='o', markersize=6, label='MERRA-2')
plt.plot(years[:-1], (psi_NHC_an_JRA55_reconstructed_average-np.mean(psi_NHC_an_JRA55_reconstructed_average))/np.std(psi_NHC_an_JRA55_reconstructed_average), color='C5', linestyle='-', linewidth=2, marker='o', markersize=6, label='JRA-55')
plt.plot(years, (psi_NHC_an_JRA3Q_reconstructed_average-np.mean(psi_NHC_an_JRA3Q_reconstructed_average))/np.std(psi_NHC_an_JRA3Q_reconstructed_average), color='C3', linestyle='-', linewidth=2, marker='o', markersize=6, label='JRA-3Q')
plt.plot(years, (psi_NHC_an_ERA5_reconstructed_average-np.mean(psi_NHC_an_ERA5_reconstructed_average))/np.std(psi_NHC_an_ERA5_reconstructed_average), color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, label='ERA5')
plt.plot(years, (psi_NHC_radiosondes_reconstructed_average-np.mean(psi_NHC_radiosondes_reconstructed_average))/np.std(psi_NHC_radiosondes_reconstructed_average), color='C1', linestyle='-', linewidth=2, marker='o', markersize=6, label='obs.')
sub_plot.axhline(c="k", zorder=-1)
sub_plot.axvline(c="k", zorder=-1)
sub_plot.legend(ncol=3, loc="best")
axis_x = "Year"
axis_y = r"Stand. time series of $\overline{\tilde\psi}$"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim([1979, 2025])
sub_plot.set_xticks(np.linspace(1980, 2020, 9))
sub_plot.set_xticks(np.linspace(1980, 2024, 45), minor=True)
sub_plot.set_ylim(-3., 4.)
sub_plot.set_yticks(np.linspace(-3., 4., 8))
sub_plot.set_yticks(np.linspace(-3., 4., 15), minor=True)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_analysis_observations_time_series_1980_2024_NHC_reconstructed_relative_modified_mod.pdf", dpi=300)
title = r"$\frac{\overline{\tilde\psi}(t) - \overline{\tilde\psi}_{1980-2024}}{\sigma_{\overline{\tilde\psi}(t)}}$ from analyses and observations, 1980-2024, NHC"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_analysis_observations_time_series_1980_2024_NHC_reconstructed_relative_modified.pdf", dpi=300)

plt.figure(figsize=fig_size_4)
sub_plot = plt.subplot()
_min = min(min(psi_NHC_radiosondes_reconstructed_average), min(psi_NHC_an_ERA5_original_average), min(psi_NHC_an_ERA5_reconstructed_average))#, min(psi_NHC_an_JRA55_original_average), min(psi_NHC_an_MERRA2_original_average), min(psi_NHC_an_NOAA_original_average))
_max = max(max(psi_NHC_radiosondes_reconstructed_average), max(psi_NHC_an_ERA5_original_average), max(psi_NHC_an_ERA5_reconstructed_average))#, max(psi_NHC_an_JRA55_original_average), max(psi_NHC_an_MERRA2_original_average), max(psi_NHC_an_NOAA_original_average))
plt.plot(years, psi_NHC_an_ERA5_original_average, color='C0', linestyle='--', linewidth=2, marker='o', markersize=6, label='ERA5 original')
plt.plot(years, psi_NHC_an_ERA5_reconstructed_average, color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, label='ERA5')
plt.plot(years, psi_NHC_radiosondes_reconstructed_average, color='C1', linestyle='-', linewidth=2, marker='o', markersize=6, label='obs.')
sub_plot.axhline(c="k", zorder=-1)
sub_plot.axvline(c="k", zorder=-1)
sub_plot.legend(ncol=3, loc="best", framealpha=0.95)
axis_x = "Year"
axis_y = r"Time series of $\overline{\tilde\psi}$ [10$^{11}$ kg/s]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim([1979, 2025])
sub_plot.set_xticks(np.linspace(1980, 2020, 9))
sub_plot.set_xticks(np.linspace(1980, 2024, 45), minor=True)
sub_plot.set_ylim(0.05, 0.75)
sub_plot.set_yticks(np.linspace(0.1, 0.7, 4))
sub_plot.set_yticks(np.linspace(0.1, 0.7, 7), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_analysis_observations_time_series_1980_2024_NHC_mod.pdf", dpi=300)
title = r"$\overline{\tilde\psi}$(t), 1980-2024, NHC"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_analysis_observations_time_series_1980_2024_NHC.pdf", dpi=300)

moving_average_psi_NHC_ai_ERA5_original_average = np.zeros(len(psi_NHC_ai_ERA5_original_average), dtype=np.float32)
moving_average_psi_NHC_fg_ERA5_original_average = np.zeros(len(psi_NHC_fg_ERA5_original_average), dtype=np.float32)
moving_average_psi_NHC_an_ERA5_original_average = np.zeros(len(psi_NHC_an_ERA5_original_average), dtype=np.float32)
moving_average_psi_NHC_an_JRA3Q_original_average = np.zeros(len(psi_NHC_an_JRA3Q_original_average), dtype=np.float32)
moving_average_psi_NHC_an_JRA55_original_average = np.zeros(len(psi_NHC_an_JRA55_original_average), dtype=np.float32)
moving_average_psi_NHC_an_MERRA2_original_average = np.zeros(len(psi_NHC_an_MERRA2_original_average), dtype=np.float32)
moving_average_psi_NHC_an_NOAA_original_average = np.zeros(len(psi_NHC_an_NOAA_original_average), dtype=np.float32)
moving_average_psi_NHC_ai_ERA5_reconstructed_average = np.zeros(len(psi_NHC_ai_ERA5_reconstructed_average), dtype=np.float32)
moving_average_psi_NHC_fg_ERA5_reconstructed_average = np.zeros(len(psi_NHC_fg_ERA5_reconstructed_average), dtype=np.float32)
moving_average_psi_NHC_an_ERA5_reconstructed_average = np.zeros(len(psi_NHC_an_ERA5_reconstructed_average), dtype=np.float32)
moving_average_psi_NHC_an_JRA3Q_reconstructed_average = np.zeros(len(psi_NHC_an_JRA3Q_reconstructed_average), dtype=np.float32)
moving_average_psi_NHC_an_JRA55_reconstructed_average = np.zeros(len(psi_NHC_an_JRA55_reconstructed_average), dtype=np.float32)
moving_average_psi_NHC_an_MERRA2_reconstructed_average = np.zeros(len(psi_NHC_an_MERRA2_reconstructed_average), dtype=np.float32)
moving_average_psi_NHC_an_NOAA_reconstructed_average = np.zeros(len(psi_NHC_an_NOAA_reconstructed_average), dtype=np.float32)
moving_average_psi_NHC_radiosondes_reconstructed_average = np.zeros(len(psi_NHC_radiosondes_reconstructed_average), dtype=np.float32)

time_window = 5
offset = int((time_window - 1)/2.)

for n in range(len(moving_average_psi_NHC_an_ERA5_reconstructed_average)):
    if n < len(moving_average_psi_NHC_an_NOAA_reconstructed_average):
        if n < offset:
            moving_average_psi_NHC_an_NOAA_original_average[n] = np.mean(psi_NHC_an_NOAA_original_average[:offset+1+n])
            moving_average_psi_NHC_an_NOAA_reconstructed_average[n] = np.mean(psi_NHC_an_NOAA_reconstructed_average[:offset+1+n])
        elif n > (len(moving_average_psi_NHC_an_NOAA_reconstructed_average) - offset - 1):
            moving_average_psi_NHC_an_NOAA_original_average[n] = np.mean(psi_NHC_an_NOAA_original_average[n-offset:len(moving_average_psi_NHC_an_NOAA_reconstructed_average)])
            moving_average_psi_NHC_an_NOAA_reconstructed_average[n] = np.mean(psi_NHC_an_NOAA_reconstructed_average[n-offset:len(moving_average_psi_NHC_an_NOAA_reconstructed_average)])
        elif n >= offset and n <= (len(moving_average_psi_NHC_an_NOAA_reconstructed_average) - offset - 1):
            moving_average_psi_NHC_an_NOAA_original_average[n] = np.mean(psi_NHC_an_NOAA_original_average[n-offset:n+offset+1])
            moving_average_psi_NHC_an_NOAA_reconstructed_average[n] = np.mean(psi_NHC_an_NOAA_reconstructed_average[n-offset:n+offset+1])
    if n < len(moving_average_psi_NHC_an_JRA55_reconstructed_average):
        if n < offset:
            moving_average_psi_NHC_an_JRA55_original_average[n] = np.mean(psi_NHC_an_JRA55_original_average[:offset+1+n])
            moving_average_psi_NHC_an_JRA55_reconstructed_average[n] = np.mean(psi_NHC_an_JRA55_reconstructed_average[:offset+1+n])
        elif n > (len(moving_average_psi_NHC_an_JRA55_reconstructed_average) - offset - 1):
            moving_average_psi_NHC_an_JRA55_original_average[n] = np.mean(psi_NHC_an_JRA55_original_average[n-offset:len(moving_average_psi_NHC_an_JRA55_reconstructed_average)])
            moving_average_psi_NHC_an_JRA55_reconstructed_average[n] = np.mean(psi_NHC_an_JRA55_reconstructed_average[n-offset:len(moving_average_psi_NHC_an_JRA55_reconstructed_average)])
        elif n >= offset and n <= (len(moving_average_psi_NHC_an_JRA55_reconstructed_average) - offset - 1):
            moving_average_psi_NHC_an_JRA55_original_average[n] = np.mean(psi_NHC_an_JRA55_original_average[n-offset:n+offset+1])
            moving_average_psi_NHC_an_JRA55_reconstructed_average[n] = np.mean(psi_NHC_an_JRA55_reconstructed_average[n-offset:n+offset+1])
    if n < offset:
        moving_average_psi_NHC_ai_ERA5_original_average[n] = np.mean(psi_NHC_ai_ERA5_original_average[:offset+1+n])
        moving_average_psi_NHC_fg_ERA5_original_average[n] = np.mean(psi_NHC_fg_ERA5_original_average[:offset+1+n])
        moving_average_psi_NHC_an_ERA5_original_average[n] = np.mean(psi_NHC_an_ERA5_original_average[:offset+1+n])
        moving_average_psi_NHC_an_JRA3Q_original_average[n] = np.mean(psi_NHC_an_JRA3Q_original_average[:offset+1+n])
        moving_average_psi_NHC_an_MERRA2_original_average[n] = np.mean(psi_NHC_an_MERRA2_original_average[:offset+1+n])
        moving_average_psi_NHC_ai_ERA5_reconstructed_average[n] = np.mean(psi_NHC_ai_ERA5_reconstructed_average[:offset+1+n])
        moving_average_psi_NHC_fg_ERA5_reconstructed_average[n] = np.mean(psi_NHC_fg_ERA5_reconstructed_average[:offset+1+n])
        moving_average_psi_NHC_an_ERA5_reconstructed_average[n] = np.mean(psi_NHC_an_ERA5_reconstructed_average[:offset+1+n])
        moving_average_psi_NHC_an_JRA3Q_reconstructed_average[n] = np.mean(psi_NHC_an_JRA3Q_reconstructed_average[:offset+1+n])
        moving_average_psi_NHC_an_MERRA2_reconstructed_average[n] = np.mean(psi_NHC_an_MERRA2_reconstructed_average[:offset+1+n])
        moving_average_psi_NHC_radiosondes_reconstructed_average[n] = np.mean(psi_NHC_radiosondes_reconstructed_average[:offset+1+n])
    elif n > (len(moving_average_psi_NHC_an_ERA5_reconstructed_average) - offset - 1):
        moving_average_psi_NHC_ai_ERA5_original_average[n] = np.mean(psi_NHC_ai_ERA5_original_average[n-offset:len(moving_average_psi_NHC_an_ERA5_reconstructed_average)])
        moving_average_psi_NHC_fg_ERA5_original_average[n] = np.mean(psi_NHC_fg_ERA5_original_average[n-offset:len(moving_average_psi_NHC_an_ERA5_reconstructed_average)])
        moving_average_psi_NHC_an_ERA5_original_average[n] = np.mean(psi_NHC_an_ERA5_original_average[n-offset:len(moving_average_psi_NHC_an_ERA5_reconstructed_average)])
        moving_average_psi_NHC_an_JRA3Q_original_average[n] = np.mean(psi_NHC_an_JRA3Q_original_average[n-offset:len(moving_average_psi_NHC_an_ERA5_reconstructed_average)])
        moving_average_psi_NHC_an_MERRA2_original_average[n] = np.mean(psi_NHC_an_MERRA2_original_average[n-offset:len(moving_average_psi_NHC_an_ERA5_reconstructed_average)])
        moving_average_psi_NHC_ai_ERA5_reconstructed_average[n] = np.mean(psi_NHC_ai_ERA5_reconstructed_average[n-offset:len(moving_average_psi_NHC_an_ERA5_reconstructed_average)])
        moving_average_psi_NHC_fg_ERA5_reconstructed_average[n] = np.mean(psi_NHC_fg_ERA5_reconstructed_average[n-offset:len(moving_average_psi_NHC_an_ERA5_reconstructed_average)])
        moving_average_psi_NHC_an_ERA5_reconstructed_average[n] = np.mean(psi_NHC_an_ERA5_reconstructed_average[n-offset:len(moving_average_psi_NHC_an_ERA5_reconstructed_average)])
        moving_average_psi_NHC_an_JRA3Q_reconstructed_average[n] = np.mean(psi_NHC_an_JRA3Q_reconstructed_average[n-offset:len(moving_average_psi_NHC_an_ERA5_reconstructed_average)])
        moving_average_psi_NHC_an_MERRA2_reconstructed_average[n] = np.mean(psi_NHC_an_MERRA2_reconstructed_average[n-offset:len(moving_average_psi_NHC_an_ERA5_reconstructed_average)])
        moving_average_psi_NHC_radiosondes_reconstructed_average[n] = np.mean(psi_NHC_radiosondes_reconstructed_average[n-offset:len(moving_average_psi_NHC_an_ERA5_reconstructed_average)])
    elif n >= offset and n <= (len(moving_average_psi_NHC_an_ERA5_reconstructed_average) - offset - 1):
        moving_average_psi_NHC_ai_ERA5_original_average[n] = np.mean(psi_NHC_ai_ERA5_original_average[n-offset:n+offset+1])
        moving_average_psi_NHC_fg_ERA5_original_average[n] = np.mean(psi_NHC_fg_ERA5_original_average[n-offset:n+offset+1])
        moving_average_psi_NHC_an_ERA5_original_average[n] = np.mean(psi_NHC_an_ERA5_original_average[n-offset:n+offset+1])
        moving_average_psi_NHC_an_JRA3Q_original_average[n] = np.mean(psi_NHC_an_JRA3Q_original_average[n-offset:n+offset+1])
        moving_average_psi_NHC_an_MERRA2_original_average[n] = np.mean(psi_NHC_an_MERRA2_original_average[n-offset:n+offset+1])
        moving_average_psi_NHC_ai_ERA5_reconstructed_average[n] = np.mean(psi_NHC_ai_ERA5_reconstructed_average[n-offset:n+offset+1])
        moving_average_psi_NHC_fg_ERA5_reconstructed_average[n] = np.mean(psi_NHC_fg_ERA5_reconstructed_average[n-offset:n+offset+1])
        moving_average_psi_NHC_an_ERA5_reconstructed_average[n] = np.mean(psi_NHC_an_ERA5_reconstructed_average[n-offset:n+offset+1])
        moving_average_psi_NHC_an_JRA3Q_reconstructed_average[n] = np.mean(psi_NHC_an_JRA3Q_reconstructed_average[n-offset:n+offset+1])
        moving_average_psi_NHC_an_MERRA2_reconstructed_average[n] = np.mean(psi_NHC_an_MERRA2_reconstructed_average[n-offset:n+offset+1])
        moving_average_psi_NHC_radiosondes_reconstructed_average[n] = np.mean(psi_NHC_radiosondes_reconstructed_average[n-offset:n+offset+1])

plt.figure(figsize=fig_size_4)
sub_plot = plt.subplot()
_min = min(min(moving_average_psi_NHC_radiosondes_reconstructed_average), min(moving_average_psi_NHC_an_ERA5_original_average), min(moving_average_psi_NHC_an_ERA5_reconstructed_average))#, min(psi_NHC_an_JRA55_original_average), min(psi_NHC_an_MERRA2_original_average), min(psi_NHC_an_NOAA_original_average))
_max = max(max(moving_average_psi_NHC_radiosondes_reconstructed_average), max(moving_average_psi_NHC_an_ERA5_original_average), max(moving_average_psi_NHC_an_ERA5_reconstructed_average))#, max(psi_NHC_an_JRA55_original_average), max(psi_NHC_an_MERRA2_original_average), max(psi_NHC_an_NOAA_original_average))
plt.plot(years, moving_average_psi_NHC_an_ERA5_original_average, color='C0', linestyle='--', linewidth=2, marker='o', markersize=6, label='ERA5 original')
plt.plot(years, moving_average_psi_NHC_an_ERA5_reconstructed_average, color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, label='ERA5')
plt.plot(years, moving_average_psi_NHC_radiosondes_reconstructed_average, color='C1', linestyle='-', linewidth=2, marker='o', markersize=6, label='obs.')
sub_plot.axhline(c="k", zorder=-1)
sub_plot.axvline(c="k", zorder=-1)
sub_plot.legend(ncol=3, loc="best", framealpha=0.95)
axis_x = "Year"
axis_y = r"Time series of $\overline{\tilde\psi}$ [10$^{11}$ kg/s]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim([1979, 2025])
sub_plot.set_xticks(np.linspace(1980, 2020, 9))
sub_plot.set_xticks(np.linspace(1980, 2024, 45), minor=True)
sub_plot.set_ylim(0.2, 0.55)
sub_plot.set_yticks(np.linspace(0.2, 0.5, 4))
sub_plot.set_yticks(np.linspace(0.2, 0.55, 8), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_analysis_observations_time_series_1980_2024_NHC_5year_average_mod.pdf", dpi=300)
title = r"$\overline{\tilde\psi}$(t), 1980-2024, NHC"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_analysis_observations_time_series_1980_2024_NHC_5year_average.pdf", dpi=300)

psi_NHC_ai_ERA5_original_max_500hPa = 10**(-11)*constant*psi_NHC_ai_ERA5_original_max_500hPa
psi_NHC_fg_ERA5_original_max_500hPa = 10**(-11)*constant*psi_NHC_fg_ERA5_original_max_500hPa
psi_NHC_an_ERA5_original_max_500hPa = 10**(-11)*constant*psi_NHC_an_ERA5_original_max_500hPa
psi_NHC_an_JRA3Q_original_max_500hPa = 10**(-11)*constant*psi_NHC_an_JRA3Q_original_max_500hPa
psi_NHC_an_JRA55_original_max_500hPa = 10**(-11)*constant*psi_NHC_an_JRA55_original_max_500hPa
psi_NHC_an_MERRA2_original_max_500hPa = 10**(-11)*constant*psi_NHC_an_MERRA2_original_max_500hPa
psi_NHC_an_NOAA_original_max_500hPa = 10**(-11)*constant*psi_NHC_an_NOAA_original_max_500hPa

psi_NHC_ai_ERA5_reconstructed_max_500hPa = 10**(-11)*constant*psi_NHC_ai_ERA5_reconstructed_max_500hPa
psi_NHC_fg_ERA5_reconstructed_max_500hPa = 10**(-11)*constant*psi_NHC_fg_ERA5_reconstructed_max_500hPa
psi_NHC_an_ERA5_reconstructed_max_500hPa = 10**(-11)*constant*psi_NHC_an_ERA5_reconstructed_max_500hPa
psi_NHC_an_JRA3Q_reconstructed_max_500hPa = 10**(-11)*constant*psi_NHC_an_JRA3Q_reconstructed_max_500hPa
psi_NHC_an_JRA55_reconstructed_max_500hPa = 10**(-11)*constant*psi_NHC_an_JRA55_reconstructed_max_500hPa
psi_NHC_an_MERRA2_reconstructed_max_500hPa = 10**(-11)*constant*psi_NHC_an_MERRA2_reconstructed_max_500hPa
psi_NHC_an_NOAA_reconstructed_max_500hPa = 10**(-11)*constant*psi_NHC_an_NOAA_reconstructed_max_500hPa
psi_NHC_radiosondes_2015_reconstructed_max_500hPa = 10**(-11)*constant*psi_NHC_radiosondes_2015_reconstructed_max_500hPa
psi_NHC_radiosondes_reconstructed_max_500hPa = 10**(-11)*constant*psi_NHC_radiosondes_reconstructed_max_500hPa

plt.figure(figsize=fig_size_4)
sub_plot = plt.subplot()
_min = min(min(psi_NHC_radiosondes_reconstructed_max_500hPa), min(psi_NHC_an_ERA5_reconstructed_max_500hPa), min(psi_NHC_an_JRA3Q_reconstructed_max_500hPa), min(psi_NHC_an_JRA55_reconstructed_max_500hPa), min(psi_NHC_an_MERRA2_reconstructed_max_500hPa), min(psi_NHC_an_NOAA_reconstructed_max_500hPa))
_max = max(max(psi_NHC_radiosondes_reconstructed_max_500hPa), max(psi_NHC_an_ERA5_reconstructed_max_500hPa), max(psi_NHC_an_JRA3Q_reconstructed_max_500hPa), max(psi_NHC_an_JRA55_reconstructed_max_500hPa), max(psi_NHC_an_MERRA2_reconstructed_max_500hPa), max(psi_NHC_an_NOAA_reconstructed_max_500hPa))
print("(min, max) for psi_NHC_max_500hPa: ", _min, _max)
plt.plot(years[:-9], psi_NHC_an_NOAA_reconstructed_max_500hPa, color='C2', linestyle=':', linewidth=2, marker='o', markersize=6, label='NOAA')
plt.plot(years, psi_NHC_an_MERRA2_reconstructed_max_500hPa, color='C6', linestyle=':', linewidth=2, marker='o', markersize=6, label='MERRA-2')
plt.plot(years[:-1], psi_NHC_an_JRA55_reconstructed_max_500hPa, color='C5', linestyle='--', linewidth=2, marker='o', markersize=6, label='JRA-55')
plt.plot(years, psi_NHC_an_JRA3Q_reconstructed_max_500hPa, color='C3', linestyle='--', linewidth=2, marker='o', markersize=6, label='JRA-3Q')
plt.plot(years, psi_NHC_an_ERA5_reconstructed_max_500hPa, color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, label='ERA5')
plt.plot(years, psi_NHC_radiosondes_reconstructed_max_500hPa, color='C1', linestyle='-', linewidth=2, marker='o', markersize=6, label='obs.')
sub_plot.axhline(c="k", zorder=-1)
sub_plot.axvline(c="k", zorder=-1)
sub_plot.legend(ncol=3, loc="best", framealpha=0.95)
axis_x = "Year"
axis_y = r"Time series of $\psi_{max}^{500 hPa}$ [10$^{11}$ kg/s]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim([1979, 2025])
sub_plot.set_xticks(np.linspace(1980, 2020, 9))
sub_plot.set_xticks(np.linspace(1980, 2024, 45), minor=True)
sub_plot.set_ylim(0., 1.6)
sub_plot.set_yticks(np.linspace(0., 1.6, 5))
sub_plot.set_yticks(np.linspace(0., 1.6, 9), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_analysis_observations_time_series_1980_2024_NHC_reconstructed_max_500hPa_mod.pdf", dpi=300)
title = r"$\psi_{max}^{500 hPa}$(t), 1980-2024, NHC"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_analysis_observations_time_series_1980_2024_NHC_reconstructed_max_500hPa.pdf", dpi=300)

plt.figure(figsize=fig_size_4)
sub_plot = plt.subplot()
_min = min(min(psi_NHC_an_ERA5_original_max_500hPa), min(psi_NHC_an_JRA3Q_original_max_500hPa), min(psi_NHC_an_JRA55_original_max_500hPa), min(psi_NHC_an_MERRA2_original_max_500hPa), min(psi_NHC_an_NOAA_original_max_500hPa))
_max = max(max(psi_NHC_an_ERA5_original_max_500hPa), max(psi_NHC_an_JRA3Q_original_max_500hPa), max(psi_NHC_an_JRA55_original_max_500hPa), max(psi_NHC_an_MERRA2_original_max_500hPa), max(psi_NHC_an_NOAA_original_max_500hPa))
print("(min, max) for psi_NHC_max_500hPa orig: ", _min, _max)
plt.plot(years[:-9], psi_NHC_an_NOAA_original_max_500hPa, color='C2', linestyle=':', linewidth=2, marker='o', markersize=6, label='NOAA original')
plt.plot(years, psi_NHC_an_MERRA2_original_max_500hPa, color='C6', linestyle=':', linewidth=2, marker='o', markersize=6, label='MERRA-2 original')
plt.plot(years[:-1], psi_NHC_an_JRA55_original_max_500hPa, color='C5', linestyle='--', linewidth=2, marker='o', markersize=6, label='JRA-55 original')
plt.plot(years, psi_NHC_an_JRA3Q_original_max_500hPa, color='C3', linestyle='--', linewidth=2, marker='o', markersize=6, label='JRA-3Q original')
plt.plot(years, psi_NHC_an_ERA5_original_max_500hPa, color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, label='ERA5 original')
sub_plot.axhline(c="k", zorder=-1)
sub_plot.axvline(c="k", zorder=-1)
sub_plot.legend(ncol=3, loc="best", framealpha=0.95)
axis_x = "Year"
axis_y = r"Time series of $\psi_{max}^{500 hPa}$ [10$^{11}$ kg/s]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim([1979, 2025])
sub_plot.set_xticks(np.linspace(1980, 2020, 9))
sub_plot.set_xticks(np.linspace(1980, 2024, 45), minor=True)
sub_plot.set_ylim(0.5, 1.2)
sub_plot.set_yticks(np.linspace(0.5, 1.1, 4))
sub_plot.set_yticks(np.linspace(0.5, 1.2, 8), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_analysis_time_series_1980_2024_NHC_original_space_max_500hPa_mod.pdf", dpi=300)
title = r"$\psi_{max}^{500 hPa}$(t), 1980-2024, NHC"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_analysis_time_series_1980_2024_NHC_original_space_max_500hPa.pdf", dpi=300)

np.save(directory_name+"/streamfunction_ERA5_analysis_1980_2024_NHC_reconstructed_max_500hPa_"+reanalysis_mapping+"_v"+version+".npy", psi_NHC_an_ERA5_reconstructed_max_500hPa)
np.save(directory_name+"/streamfunction_ERA5_background_1980_2024_NHC_reconstructed_max_500hPa_"+reanalysis_mapping+"_v"+version+".npy", psi_NHC_fg_ERA5_reconstructed_max_500hPa)
np.save(directory_name+"/streamfunction_ERA5_analysis_increments_1980_2024_NHC_reconstructed_max_500hPa_"+reanalysis_mapping+"_v"+version+".npy", psi_NHC_ai_ERA5_reconstructed_max_500hPa)
np.save(directory_name+"/streamfunction_JRA3Q_analysis_1980_2024_NHC_reconstructed_max_500hPa_"+reanalysis_mapping+"_v"+version+".npy", psi_NHC_an_JRA3Q_reconstructed_max_500hPa)
np.save(directory_name+"/streamfunction_JRA55_analysis_1980_2023_NHC_reconstructed_max_500hPa_"+reanalysis_mapping+"_v"+version+".npy", psi_NHC_an_JRA55_reconstructed_max_500hPa)
np.save(directory_name+"/streamfunction_MERRA2_analysis_1980_2024_NHC_reconstructed_max_500hPa_"+reanalysis_mapping+"_v"+version+".npy", psi_NHC_an_MERRA2_reconstructed_max_500hPa)
np.save(directory_name+"/streamfunction_NOAA_20CRv3_analysis_1980_2015_NHC_reconstructed_max_500hPa_"+reanalysis_mapping+"_v"+version+".npy", psi_NHC_an_NOAA_reconstructed_max_500hPa)
np.save(directory_name+"/streamfunction_radiosondes_1980_2024_NHC_reconstructed_max_500hPa_"+reanalysis_mapping+"_v"+version+".npy", psi_NHC_radiosondes_reconstructed_max_500hPa)

psi_NHC_ai_ERA5_original_max = 10**(-11)*constant*psi_NHC_ai_ERA5_original_max
psi_NHC_fg_ERA5_original_max = 10**(-11)*constant*psi_NHC_fg_ERA5_original_max
psi_NHC_an_ERA5_original_max = 10**(-11)*constant*psi_NHC_an_ERA5_original_max
psi_NHC_an_JRA3Q_original_max = 10**(-11)*constant*psi_NHC_an_JRA3Q_original_max
psi_NHC_an_JRA55_original_max = 10**(-11)*constant*psi_NHC_an_JRA55_original_max
psi_NHC_an_MERRA2_original_max = 10**(-11)*constant*psi_NHC_an_MERRA2_original_max
psi_NHC_an_NOAA_original_max = 10**(-11)*constant*psi_NHC_an_NOAA_original_max

psi_NHC_ai_ERA5_reconstructed_max = 10**(-11)*constant*psi_NHC_ai_ERA5_reconstructed_max
psi_NHC_fg_ERA5_reconstructed_max = 10**(-11)*constant*psi_NHC_fg_ERA5_reconstructed_max
psi_NHC_an_ERA5_reconstructed_max = 10**(-11)*constant*psi_NHC_an_ERA5_reconstructed_max
psi_NHC_an_JRA3Q_reconstructed_max = 10**(-11)*constant*psi_NHC_an_JRA3Q_reconstructed_max
psi_NHC_an_JRA55_reconstructed_max = 10**(-11)*constant*psi_NHC_an_JRA55_reconstructed_max
psi_NHC_an_MERRA2_reconstructed_max = 10**(-11)*constant*psi_NHC_an_MERRA2_reconstructed_max
psi_NHC_an_NOAA_reconstructed_max = 10**(-11)*constant*psi_NHC_an_NOAA_reconstructed_max
psi_NHC_radiosondes_2015_reconstructed_max = 10**(-11)*constant*psi_NHC_radiosondes_2015_reconstructed_max
psi_NHC_radiosondes_reconstructed_max = 10**(-11)*constant*psi_NHC_radiosondes_reconstructed_max

plt.figure(figsize=fig_size_4)
sub_plot = plt.subplot()
_min = min(min(psi_NHC_radiosondes_reconstructed_max), min(psi_NHC_an_ERA5_reconstructed_max), min(psi_NHC_an_JRA3Q_reconstructed_max), min(psi_NHC_an_JRA55_reconstructed_max), min(psi_NHC_an_MERRA2_reconstructed_max), min(psi_NHC_an_NOAA_reconstructed_max))
_max = max(max(psi_NHC_radiosondes_reconstructed_max), max(psi_NHC_an_ERA5_reconstructed_max), max(psi_NHC_an_JRA3Q_reconstructed_max), max(psi_NHC_an_JRA55_reconstructed_max), max(psi_NHC_an_MERRA2_reconstructed_max), max(psi_NHC_an_NOAA_reconstructed_max))
print("(min, max) for psi_NHC_max: ", _min, _max)
plt.plot(years[:-9], psi_NHC_an_NOAA_reconstructed_max, color='C2', linestyle=':', linewidth=2, marker='o', markersize=6, label='NOAA')
plt.plot(years, psi_NHC_an_MERRA2_reconstructed_max, color='C6', linestyle=':', linewidth=2, marker='o', markersize=6, label='MERRA-2')
plt.plot(years[:-1], psi_NHC_an_JRA55_reconstructed_max, color='C5', linestyle='--', linewidth=2, marker='o', markersize=6, label='JRA-55')
plt.plot(years, psi_NHC_an_JRA3Q_reconstructed_max, color='C3', linestyle='--', linewidth=2, marker='o', markersize=6, label='JRA-3Q')
plt.plot(years, psi_NHC_an_ERA5_reconstructed_max, color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, label='ERA5')
plt.plot(years, psi_NHC_radiosondes_reconstructed_max, color='C1', linestyle='-', linewidth=2, marker='o', markersize=6, label='obs.')
sub_plot.axhline(c="k", zorder=-1)
sub_plot.axvline(c="k", zorder=-1)
sub_plot.legend(ncol=3, loc="best", framealpha=0.95)
axis_x = "Year"
axis_y = r"Time series of $\psi_{max}$ [10$^{11}$ kg/s]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim([1979, 2025])
sub_plot.set_xticks(np.linspace(1980, 2020, 9))
sub_plot.set_xticks(np.linspace(1980, 2024, 45), minor=True)
sub_plot.set_ylim(0.4, 1.4)
sub_plot.set_yticks(np.linspace(0.4, 1.4, 6))
sub_plot.set_yticks(np.linspace(0.4, 1.4, 11), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_analysis_observations_time_series_1980_2024_NHC_reconstructed_max_mod.pdf", dpi=300)
title = r"$\psi_{max}$(t), 1980-2024, NHC"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_analysis_observations_time_series_1980_2024_NHC_reconstructed_max.pdf", dpi=300)

plt.figure(figsize=fig_size_4)
sub_plot = plt.subplot()
_min = min(min(psi_NHC_an_ERA5_original_max), min(psi_NHC_an_JRA3Q_original_max), min(psi_NHC_an_JRA55_original_max), min(psi_NHC_an_MERRA2_original_max), min(psi_NHC_an_NOAA_original_max))
_max = max(max(psi_NHC_an_ERA5_original_max), max(psi_NHC_an_JRA3Q_original_max), max(psi_NHC_an_JRA55_original_max), max(psi_NHC_an_MERRA2_original_max), max(psi_NHC_an_NOAA_original_max))
print("(min, max) for psi_NHC_max orig: ", _min, _max)
plt.plot(years[:-9], psi_NHC_an_NOAA_original_max, color='C2', linestyle=':', linewidth=2, marker='o', markersize=6, label='NOAA original')
plt.plot(years, psi_NHC_an_MERRA2_original_max, color='C6', linestyle=':', linewidth=2, marker='o', markersize=6, label='MERRA-2 original')
plt.plot(years[:-1], psi_NHC_an_JRA55_original_max, color='C5', linestyle='--', linewidth=2, marker='o', markersize=6, label='JRA-55 original')
plt.plot(years, psi_NHC_an_JRA3Q_original_max, color='C3', linestyle='--', linewidth=2, marker='o', markersize=6, label='JRA-3Q original')
plt.plot(years, psi_NHC_an_ERA5_original_max, color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, label='ERA5 original')
sub_plot.axhline(c="k", zorder=-1)
sub_plot.axvline(c="k", zorder=-1)
sub_plot.legend(ncol=3, loc="best", framealpha=0.95)
axis_x = "Year"
axis_y = r"Time series of $\psi_{max}$ [10$^{11}$ kg/s]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim([1979, 2025])
sub_plot.set_xticks(np.linspace(1980, 2020, 9))
sub_plot.set_xticks(np.linspace(1980, 2024, 45), minor=True)
sub_plot.set_ylim(0.6, 1.2)
sub_plot.set_yticks(np.linspace(0.6, 1.2, 4))
sub_plot.set_yticks(np.linspace(0.6, 1.2, 7), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_analysis_time_series_1980_2024_NHC_original_space_max_mod.pdf", dpi=300)
title = r"$\psi_{max}$(t), 1980-2024, NHC"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_analysis_time_series_1980_2024_NHC_original_space_max.pdf", dpi=300)

np.save(directory_name+"/streamfunction_ERA5_analysis_1980_2024_NHC_reconstructed_max_"+reanalysis_mapping+"_v"+version+".npy", psi_NHC_an_ERA5_reconstructed_max)
np.save(directory_name+"/streamfunction_ERA5_background_1980_2024_NHC_reconstructed_max_"+reanalysis_mapping+"_v"+version+".npy", psi_NHC_fg_ERA5_reconstructed_max)
np.save(directory_name+"/streamfunction_ERA5_analysis_increments_1980_2024_NHC_reconstructed_max_"+reanalysis_mapping+"_v"+version+".npy", psi_NHC_ai_ERA5_reconstructed_max)
np.save(directory_name+"/streamfunction_JRA3Q_analysis_1980_2024_NHC_reconstructed_max_"+reanalysis_mapping+"_v"+version+".npy", psi_NHC_an_JRA3Q_reconstructed_max)
np.save(directory_name+"/streamfunction_JRA55_analysis_1980_2023_NHC_reconstructed_max_"+reanalysis_mapping+"_v"+version+".npy", psi_NHC_an_JRA55_reconstructed_max)
np.save(directory_name+"/streamfunction_MERRA2_analysis_1980_2024_NHC_reconstructed_max_"+reanalysis_mapping+"_v"+version+".npy", psi_NHC_an_MERRA2_reconstructed_max)
np.save(directory_name+"/streamfunction_NOAA_20CRv3_analysis_1980_2015_NHC_reconstructed_max_"+reanalysis_mapping+"_v"+version+".npy", psi_NHC_an_NOAA_reconstructed_max)
np.save(directory_name+"/streamfunction_radiosondes_1980_2024_NHC_reconstructed_max_"+reanalysis_mapping+"_v"+version+".npy", psi_NHC_radiosondes_reconstructed_max)

plt.figure(figsize=(2, 3))
axis_x = r"$\overline{\tilde\psi}$ [10$^{11}$ kg/s]"
label_size = matplotlib.rcParams['axes.labelsize'] # Could be a number or string like 'medium'
plt.title(axis_x, fontsize=label_size)
plt.axis('off')
plt.savefig(directory_name+"/xlabel.pdf", dpi=300)

psi_NHC_an_ERA5_original = 10**(-11)*constant*psi_NHC_an_ERA5_original
psi_NHC_an_JRA3Q_original = 10**(-11)*constant*psi_NHC_an_JRA3Q_original
psi_NHC_an_JRA55_original = 10**(-11)*constant*psi_NHC_an_JRA55_original
psi_NHC_an_MERRA2_original = 10**(-11)*constant*psi_NHC_an_MERRA2_original
psi_NHC_an_NOAA_original = 10**(-11)*constant*psi_NHC_an_NOAA_original

plt.figure(figsize=fig_size_3)
sub_plot = plt.subplot()
_min = np.nanmin(psi_NHC_an_JRA55_original)
_max = np.nanmax(psi_NHC_an_JRA55_original)
print(_min, _max)
plt.plot(np.mean(psi_NHC_an_NOAA_original[:, :], axis=0), grid_levels_mod, color='C2', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='NOAA')
plt.plot(np.mean(psi_NHC_an_MERRA2_original[:, :], axis=0), grid_levels_mod, color='C6', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='MERRA-2')
plt.plot(np.mean(psi_NHC_an_JRA55_original[:, :], axis=0), grid_levels_mod, color='C5', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='JRA-55')
plt.plot(np.mean(psi_NHC_an_JRA3Q_original[:, :], axis=0), grid_levels_mod, color='C3', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='JRA-3Q')
plt.plot(np.mean(psi_NHC_an_ERA5_original[:, :], axis=0), grid_levels_mod, color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='ERA5')
sub_plot.axvline(c='k', zorder=-1)
sub_plot.legend(loc="best")
axis_x = "Meridional wind [m/s]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(-0.2, 0.6)
sub_plot.set_ylim(1000, 50)
sub_plot.set_xticks(np.linspace(-0.2, 0.6, 5))
sub_plot.set_xticks(np.linspace(-0.2, 0.6, 9), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.xaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
title = "NHC, original"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_analysis_1980_2024_NHC_original_space_modified_mod.pdf", dpi=300)
title = r"$\overline{\tilde\psi}$(p) from analyses, 1980-2024, NHC, original"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_analysis_1980_2024_NHC_original_space_modified.pdf", dpi=300)

psi_NHC_an_ERA5_Voronoi = 10**(-11)*constant*psi_NHC_an_ERA5_Voronoi
psi_NHC_an_JRA3Q_Voronoi = 10**(-11)*constant*psi_NHC_an_JRA3Q_Voronoi
psi_NHC_an_JRA55_Voronoi = 10**(-11)*constant*psi_NHC_an_JRA55_Voronoi
psi_NHC_an_MERRA2_Voronoi = 10**(-11)*constant*psi_NHC_an_MERRA2_Voronoi
psi_NHC_an_NOAA_Voronoi = 10**(-11)*constant*psi_NHC_an_NOAA_Voronoi
psi_NHC_radiosondes_Voronoi = 10**(-11)*constant*psi_NHC_radiosondes_Voronoi

plt.figure(figsize=fig_size_3)
sub_plot = plt.subplot()
_min = np.nanmin(psi_NHC_radiosondes_Voronoi)
_max = np.nanmax(psi_NHC_radiosondes_Voronoi)
print(_min, _max)
plt.plot(np.mean(psi_NHC_an_NOAA_Voronoi[:, :], axis=0), grid_levels_mod, color='C2', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='NOAA')
plt.plot(np.mean(psi_NHC_an_MERRA2_Voronoi[:, :], axis=0), grid_levels_mod, color='C6', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='MERRA-2')
plt.plot(np.mean(psi_NHC_an_JRA55_Voronoi[:, :], axis=0), grid_levels_mod, color='C5', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='JRA-55')
plt.plot(np.mean(psi_NHC_an_JRA3Q_Voronoi[:, :], axis=0), grid_levels_mod, color='C3', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='JRA-3Q')
plt.plot(np.mean(psi_NHC_an_ERA5_Voronoi[:, :], axis=0), grid_levels_mod, color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='ERA5')
plt.plot(np.mean(psi_NHC_radiosondes_Voronoi[:, :], axis=0), grid_levels_mod, color='C1', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='obs.')
sub_plot.axvline(c='k', zorder=-1)
sub_plot.legend(loc="best")
axis_x = "Meridional wind [m/s]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(-0.2, 1.)
sub_plot.set_ylim(1000, 50)
sub_plot.set_xticks(np.linspace(-0.2, 1., 7))
sub_plot.set_xticks(np.linspace(-0.2, 1., 13), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
title = "NHC, Voronoi"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_analysis_observations_1980_2024_NHC_Voronoi_modified_mod.pdf", dpi=300)
title = r"$\overline{\tilde\psi}$(p) from analyses and radiosonde observations, 1980-2024, NHC"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_analysis_observations_1980_2024_NHC_Voronoi_modified.pdf", dpi=300)

psi_NHC_fg_ERA5_reconstructed = 10**(-11)*constant*psi_NHC_fg_ERA5_reconstructed
psi_NHC_an_ERA5_reconstructed = 10**(-11)*constant*psi_NHC_an_ERA5_reconstructed
psi_NHC_an_JRA3Q_reconstructed = 10**(-11)*constant*psi_NHC_an_JRA3Q_reconstructed
psi_NHC_an_JRA55_reconstructed = 10**(-11)*constant*psi_NHC_an_JRA55_reconstructed
psi_NHC_an_MERRA2_reconstructed = 10**(-11)*constant*psi_NHC_an_MERRA2_reconstructed
psi_NHC_an_NOAA_reconstructed = 10**(-11)*constant*psi_NHC_an_NOAA_reconstructed
psi_NHC_radiosondes_2015_reconstructed = 10**(-11)*constant*psi_NHC_radiosondes_2015_reconstructed
psi_NHC_radiosondes_reconstructed = 10**(-11)*constant*psi_NHC_radiosondes_reconstructed

data_file = open(directory_name+"/streamfunction_analysis_observations_1980_2024_NHC_reconstructed_modified_"+reanalysis_mapping+"_v"+version+".txt", "w+")
data_file.write("{0:32}{1:32}{2:32}{3:32}{4:32}{5:32}{6:16}\n".format("X_[PSI_NHC_NOAA_RECON]", "X_[PSI_NHC_MERRA2_RECON]", "X_[PSI_NHC_JRA55_RECON]", "X_[PSI_NHC_JRA3Q_RECON]", "X_[PSI_NHC_ERA5_RECON]", "X_[PSI_NHC_OBS_RECON]", "Y_[LEVEL]"))
for j in range(len(grid_levels_mod)):
    data_file.write("{:<32.8f}".format(np.mean(psi_NHC_an_NOAA_reconstructed[:, :], axis=0)[j]))
    data_file.write("{:<32.8f}".format(np.mean(psi_NHC_an_MERRA2_reconstructed[:, :], axis=0)[j]))
    data_file.write("{:<32.8f}".format(np.mean(psi_NHC_an_JRA55_reconstructed[:, :], axis=0)[j]))
    data_file.write("{:<32.8f}".format(np.mean(psi_NHC_an_JRA3Q_reconstructed[:, :], axis=0)[j]))
    data_file.write("{:<32.8f}".format(np.mean(psi_NHC_an_ERA5_reconstructed[:, :], axis=0)[j]))
    data_file.write("{:<32.8f}".format(np.mean(psi_NHC_radiosondes_reconstructed[:, :], axis=0)[j]))
    data_file.write("{:<16}\n".format(grid_levels_mod[j]))
data_file.close()

plt.figure(figsize=fig_size_3)
sub_plot = plt.subplot()
_min = min(np.nanmin(np.mean(psi_NHC_an_NOAA_reconstructed[:, :], axis=0)), np.nanmin(np.mean(psi_NHC_an_MERRA2_reconstructed[:, :], axis=0)), np.nanmin(np.mean(psi_NHC_an_JRA55_reconstructed[:, :], axis=0)), np.nanmin(np.mean(psi_NHC_an_JRA3Q_reconstructed[:, :], axis=0)), np.nanmin(np.mean(psi_NHC_an_ERA5_reconstructed[:, :], axis=0)), np.nanmin(np.mean(psi_NHC_radiosondes_reconstructed[:, :], axis=0)))
_max = max(np.nanmax(np.mean(psi_NHC_an_NOAA_reconstructed[:, :], axis=0)), np.nanmax(np.mean(psi_NHC_an_MERRA2_reconstructed[:, :], axis=0)), np.nanmax(np.mean(psi_NHC_an_JRA55_reconstructed[:, :], axis=0)), np.nanmax(np.mean(psi_NHC_an_JRA3Q_reconstructed[:, :], axis=0)), np.nanmax(np.mean(psi_NHC_an_ERA5_reconstructed[:, :], axis=0)), np.nanmax(np.mean(psi_NHC_radiosondes_reconstructed[:, :], axis=0)))
print(_min, _max)
plt.plot(np.mean(psi_NHC_an_NOAA_reconstructed[:, :], axis=0), grid_levels_mod, color='C2', linestyle=':', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='NOAA')
plt.plot(np.mean(psi_NHC_an_MERRA2_reconstructed[:, :], axis=0), grid_levels_mod, color='C6', linestyle=':', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='MERRA-2')
plt.plot(np.mean(psi_NHC_an_JRA55_reconstructed[:, :], axis=0), grid_levels_mod, color='C5', linestyle='--', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='JRA-55')
plt.plot(np.mean(psi_NHC_an_JRA3Q_reconstructed[:, :], axis=0), grid_levels_mod, color='C3', linestyle='--', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='JRA-3Q')
plt.plot(np.mean(psi_NHC_an_ERA5_reconstructed[:, :], axis=0), grid_levels_mod, color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='ERA5')
plt.plot(np.mean(psi_NHC_radiosondes_reconstructed[:, :], axis=0), grid_levels_mod, color='C1', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='obs.')
sub_plot.axvline(c='k', zorder=-1)
sub_plot.legend(loc="best", framealpha=0.95)
axis_x = "Meridional wind [m/s]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(round((_min/0.2)-0.5, 0)*0.2, round((_max/0.2)+0.5, 0)*0.2)
sub_plot.set_ylim(1000, 50)
sub_plot.set_xticks(np.linspace(round((_min/0.2)-0.5, 0)*0.2, round((_max/0.2)+0.5, 0)*0.2, int(5.*((round((_max/0.2)+0.5, 0)*0.2)-(round((_min/0.2)-0.5, 0)*0.2)))+1))
sub_plot.set_xticks(np.linspace(round((_min/0.2)-0.5, 0)*0.2, round((_max/0.2)+0.5, 0)*0.2, int(10.*((round((_max/0.2)+0.5, 0)*0.2)-(round((_min/0.2)-0.5, 0)*0.2)))+1), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.xaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
title = "NHC stream function"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_analysis_observations_1980_2024_NHC_reconstructed_modified_"+reanalysis_mapping+"_v"+version+"_mod.pdf", dpi=300)
title = r"$\overline{\tilde\psi}$(p) from analyses and radiosonde observations, 1980-2024, NHC"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_analysis_observations_1980_2024_NHC_reconstructed_modified_"+reanalysis_mapping+"_v"+version+".pdf", dpi=300)

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = min(np.nanmin(np.mean(psi_NHC_an_NOAA_reconstructed[:, :], axis=0)), np.nanmin(np.mean(psi_NHC_an_MERRA2_reconstructed[:, :], axis=0)), np.nanmin(np.mean(psi_NHC_an_JRA55_reconstructed[:, :], axis=0)), np.nanmin(np.mean(psi_NHC_an_JRA3Q_reconstructed[:, :], axis=0)), np.nanmin(np.mean(psi_NHC_an_ERA5_reconstructed[:, :], axis=0)), np.nanmin(np.mean(psi_NHC_radiosondes_reconstructed[:, :], axis=0)))
_max = max(np.nanmax(np.mean(psi_NHC_an_NOAA_reconstructed[:, :], axis=0)), np.nanmax(np.mean(psi_NHC_an_MERRA2_reconstructed[:, :], axis=0)), np.nanmax(np.mean(psi_NHC_an_JRA55_reconstructed[:, :], axis=0)), np.nanmax(np.mean(psi_NHC_an_JRA3Q_reconstructed[:, :], axis=0)), np.nanmax(np.mean(psi_NHC_an_ERA5_reconstructed[:, :], axis=0)), np.nanmax(np.mean(psi_NHC_radiosondes_reconstructed[:, :], axis=0)))
print(_min, _max)
plt.plot(np.mean(psi_NHC_an_NOAA_reconstructed[:, :], axis=0), grid_levels_mod, color='C2', linestyle=':', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='NOAA')
plt.plot(np.mean(psi_NHC_an_MERRA2_reconstructed[:, :], axis=0), grid_levels_mod, color='C6', linestyle=':', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='MERRA-2')
plt.plot(np.mean(psi_NHC_an_JRA55_reconstructed[:, :], axis=0), grid_levels_mod, color='C5', linestyle='--', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='JRA-55')
plt.plot(np.mean(psi_NHC_an_JRA3Q_reconstructed[:, :], axis=0), grid_levels_mod, color='C3', linestyle='--', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='JRA-3Q')
plt.plot(np.mean(psi_NHC_an_ERA5_reconstructed[:, :], axis=0), grid_levels_mod, color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='ERA5')
plt.plot(np.mean(psi_NHC_radiosondes_reconstructed[:, :], axis=0), grid_levels_mod, color='C1', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='obs.')
sub_plot.axvline(c='k', zorder=-1)
sub_plot.legend(loc="best", framealpha=0.95)
axis_x = "Meridional wind [m/s]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(round((_min/0.2)-0.5, 0)*0.2, round((_max/0.2)+0.5, 0)*0.2)
sub_plot.set_ylim(1000, 50)
sub_plot.set_xticks(np.linspace(round((_min/0.2)-0.5, 0)*0.2, round((_max/0.2)+0.5, 0)*0.2, int(5.*((round((_max/0.2)+0.5, 0)*0.2)-(round((_min/0.2)-0.5, 0)*0.2)))+1))
sub_plot.set_xticks(np.linspace(round((_min/0.2)-0.5, 0)*0.2, round((_max/0.2)+0.5, 0)*0.2, int(10.*((round((_max/0.2)+0.5, 0)*0.2)-(round((_min/0.2)-0.5, 0)*0.2)))+1), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.xaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
title = "NHC stream function"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_analysis_observations_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+version+"_mod.pdf", dpi=300)
title = r"$\overline{\tilde\psi}$(p) from analyses and radiosonde observations, 1980-2024, NHC"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_analysis_observations_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+version+".pdf", dpi=300)

plt.figure(figsize=fig_size_3)
sub_plot = plt.subplot()
_min = np.nanmin(psi_NHC_radiosondes_reconstructed)
_max = np.nanmax(psi_NHC_radiosondes_reconstructed)
print(_min, _max)
plt.plot(np.mean(psi_NHC_fg_ERA5_reconstructed[:, :], axis=0), grid_levels_mod, color='C8', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='ERA5 bg.')
plt.plot(np.mean(psi_NHC_an_ERA5_reconstructed[:, :], axis=0), grid_levels_mod, color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='ERA5 an.')
plt.plot(np.mean(psi_NHC_radiosondes_reconstructed[:, :], axis=0), grid_levels_mod, color='C1', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='obs.')
sub_plot.axvline(c='k', zorder=-1)
sub_plot.legend(loc="center left", framealpha=0.8)
axis_x = "Meridional wind [m/s]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(-0.2, 0.6)
sub_plot.set_ylim(1000, 50)
sub_plot.set_xticks(np.linspace(-0.2, 0.6, 5))
sub_plot.set_xticks(np.linspace(-0.2, 0.6, 9), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
title = "NHC stream function"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_ERA5_analysis_observations_1980_2024_NHC_reconstructed_modified_mod.pdf", dpi=300)
title = r"$\overline{\tilde\psi}$(p) from ERA5 and radiosonde observations, 1980-2024, NHC"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_ERA5_analysis_observations_1980_2024_NHC_reconstructed_modified.pdf", dpi=300)

np.save(directory_name+"/streamfunction_ERA5_analysis_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+version+".npy", psi_NHC_an_ERA5_reconstructed)
np.save(directory_name+"/streamfunction_ERA5_background_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+version+".npy", psi_NHC_fg_ERA5_reconstructed)
np.save(directory_name+"/streamfunction_JRA3Q_analysis_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+version+".npy", psi_NHC_an_JRA3Q_reconstructed)
np.save(directory_name+"/streamfunction_JRA55_analysis_1980_2023_NHC_reconstructed_"+reanalysis_mapping+"_v"+version+".npy", psi_NHC_an_JRA55_reconstructed)
np.save(directory_name+"/streamfunction_MERRA2_analysis_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+version+".npy", psi_NHC_an_MERRA2_reconstructed)
np.save(directory_name+"/streamfunction_NOAA_20CRv3_analysis_1980_2015_NHC_reconstructed_"+reanalysis_mapping+"_v"+version+".npy", psi_NHC_an_NOAA_reconstructed)
np.save(directory_name+"/streamfunction_radiosondes_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+version+".npy", psi_NHC_radiosondes_reconstructed)

np.save(directory_name+"/streamfunction_ERA5_analysis_1980_2024_NHC_reconstructed_fixed_"+reanalysis_mapping+"_v"+version+".npy", psi_NHC_an_ERA5_reconstructed_average)
np.save(directory_name+"/streamfunction_ERA5_background_1980_2024_NHC_reconstructed_fixed_"+reanalysis_mapping+"_v"+version+".npy", psi_NHC_fg_ERA5_reconstructed_average)
np.save(directory_name+"/streamfunction_ERA5_analysis_increments_1980_2024_NHC_reconstructed_fixed_"+reanalysis_mapping+"_v"+version+".npy", psi_NHC_ai_ERA5_reconstructed_average)
np.save(directory_name+"/streamfunction_JRA3Q_analysis_1980_2024_NHC_reconstructed_fixed_"+reanalysis_mapping+"_v"+version+".npy", psi_NHC_an_JRA3Q_reconstructed_average)
np.save(directory_name+"/streamfunction_JRA55_analysis_1980_2023_NHC_reconstructed_fixed_"+reanalysis_mapping+"_v"+version+".npy", psi_NHC_an_JRA55_reconstructed_average)
np.save(directory_name+"/streamfunction_MERRA2_analysis_1980_2024_NHC_reconstructed_fixed_"+reanalysis_mapping+"_v"+version+".npy", psi_NHC_an_MERRA2_reconstructed_average)
np.save(directory_name+"/streamfunction_NOAA_20CRv3_analysis_1980_2015_NHC_reconstructed_fixed_"+reanalysis_mapping+"_v"+version+".npy", psi_NHC_an_NOAA_reconstructed_average)
np.save(directory_name+"/streamfunction_radiosondes_1980_2024_NHC_reconstructed_fixed_"+reanalysis_mapping+"_v"+version+".npy", psi_NHC_radiosondes_reconstructed_average)
np.save(directory_name+"/streamfunction_radiosondes_1980_2015_NHC_reconstructed_fixed_"+reanalysis_mapping+"_v"+version+".npy", psi_NHC_radiosondes_2015_reconstructed_average)

psi_NHC_trends_reconstructed = np.zeros((10, 3), dtype=np.float32)
psi_NHC_trends_original = np.zeros((10, 3), dtype=np.float32)
psi_NHC_trends = np.zeros((11, len(years)-1, 3), dtype=np.float32)
psi_NHC_trends_mod = np.zeros((11, len(years)-1, 3), dtype=np.float32)

slope_ai_MAE, intercept, r_value, p_value, standard_error_ai_MAE = stats.linregress(years, psi_NHC_ai_ERA5_reconstructed_average)
residuals = psi_NHC_ai_ERA5_reconstructed_average - (intercept + slope_ai_MAE * np.asarray(years))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff_ai_MAE = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_ai_MAE_adj = standard_error_ai_MAE * np.sqrt((n_t - 2) / (n_eff_ai_MAE - 2))
print("ERA5 analysis increments masked AE: ", slope_ai_MAE, standard_error_ai_MAE_adj, p_value)
slope_bg_MAE, intercept, r_value, p_value, standard_error_bg_MAE = stats.linregress(years, psi_NHC_fg_ERA5_reconstructed_average)
residuals = psi_NHC_fg_ERA5_reconstructed_average - (intercept + slope_bg_MAE * np.asarray(years))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff_bg_MAE = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_bg_MAE_adj = standard_error_bg_MAE * np.sqrt((n_t - 2) / (n_eff_bg_MAE - 2))
print("ERA5 background masked AE: ", slope_bg_MAE, standard_error_bg_MAE_adj, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, psi_NHC_an_ERA5_reconstructed_average)
residuals = psi_NHC_an_ERA5_reconstructed_average - (intercept + slope * np.asarray(years))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_trends_reconstructed[0, 0] = (10**3)*slope
psi_NHC_trends_reconstructed[0, 1] = (10**3)*standard_error_adj
psi_NHC_trends_reconstructed[0, 2] = n_eff
print("ERA5 analysis masked AE: ", slope, standard_error_adj, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, psi_NHC_radiosondes_reconstructed_average)
residuals = psi_NHC_radiosondes_reconstructed_average - (intercept + slope * np.asarray(years))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_trends_reconstructed[1, 0] = (10**3)*slope
psi_NHC_trends_reconstructed[1, 1] = (10**3)*standard_error_adj
psi_NHC_trends_reconstructed[1, 2] = n_eff
print("ERA5 observations masked AE: ", slope, standard_error_adj, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, psi_NHC_an_JRA3Q_reconstructed_average)
residuals = psi_NHC_an_JRA3Q_reconstructed_average - (intercept + slope * np.asarray(years))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_trends_reconstructed[2, 0] = (10**3)*slope
psi_NHC_trends_reconstructed[2, 1] = (10**3)*standard_error_adj
psi_NHC_trends_reconstructed[2, 2] = n_eff
print("JRA-3Q analysis masked AE: ", slope, standard_error_adj, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, psi_NHC_radiosondes_reconstructed_average)
residuals = psi_NHC_radiosondes_reconstructed_average - (intercept + slope * np.asarray(years))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_trends_reconstructed[3, 0] = (10**3)*slope
psi_NHC_trends_reconstructed[3, 1] = (10**3)*standard_error_adj
psi_NHC_trends_reconstructed[3, 2] = n_eff
print("JRA-3Q observations masked AE: ", slope, standard_error_adj, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years[:-1], psi_NHC_an_JRA55_reconstructed_average)
residuals = psi_NHC_an_JRA55_reconstructed_average - (intercept + slope * np.asarray(years[:-1]))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_trends_reconstructed[4, 0] = (10**3)*slope
psi_NHC_trends_reconstructed[4, 1] = (10**3)*standard_error_adj
psi_NHC_trends_reconstructed[4, 2] = n_eff
print("JRA-55 analysis masked AE: ", slope, standard_error_adj, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years[:-1], psi_NHC_radiosondes_reconstructed_average[:-1])
residuals = psi_NHC_radiosondes_reconstructed_average[:-1] - (intercept + slope * np.asarray(years[:-1]))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_trends_reconstructed[5, 0] = (10**3)*slope
psi_NHC_trends_reconstructed[5, 1] = (10**3)*standard_error_adj
psi_NHC_trends_reconstructed[5, 2] = n_eff
print("JRA-55 observations masked AE: ", slope, standard_error_adj, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, psi_NHC_an_MERRA2_reconstructed_average)
residuals = psi_NHC_an_MERRA2_reconstructed_average - (intercept + slope * np.asarray(years))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_trends_reconstructed[6, 0] = (10**3)*slope
psi_NHC_trends_reconstructed[6, 1] = (10**3)*standard_error_adj
psi_NHC_trends_reconstructed[6, 2] = n_eff
print("MERRA-2 analysis masked AE: ", slope, standard_error_adj, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, psi_NHC_radiosondes_reconstructed_average)
residuals = psi_NHC_radiosondes_reconstructed_average - (intercept + slope * np.asarray(years))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_trends_reconstructed[7, 0] = (10**3)*slope
psi_NHC_trends_reconstructed[7, 1] = (10**3)*standard_error_adj
psi_NHC_trends_reconstructed[7, 2] = n_eff
print("MERRA-2 observations masked AE: ", slope, standard_error_adj, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years[:-9], psi_NHC_an_NOAA_reconstructed_average)
residuals = psi_NHC_an_NOAA_reconstructed_average - (intercept + slope * np.asarray(years[:-9]))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_trends_reconstructed[8, 0] = (10**3)*slope
psi_NHC_trends_reconstructed[8, 1] = (10**3)*standard_error_adj
psi_NHC_trends_reconstructed[8, 2] = n_eff
print("NOAA analysis masked AE: ", slope, standard_error_adj, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years[:-9], psi_NHC_radiosondes_2015_reconstructed_average)
residuals = psi_NHC_radiosondes_2015_reconstructed_average - (intercept + slope * np.asarray(years[:-9]))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_trends_reconstructed[9, 0] = (10**3)*slope
psi_NHC_trends_reconstructed[9, 1] = (10**3)*standard_error_adj
psi_NHC_trends_reconstructed[9, 2] = n_eff
print("NOAA observations masked AE: ", slope, standard_error_adj, p_value)

slope_ai, intercept, r_value, p_value, standard_error_ai = stats.linregress(years, psi_NHC_ai_ERA5_original_average)
residuals = psi_NHC_ai_ERA5_original_average - (intercept + slope_ai * np.asarray(years))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff_ai = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_ai_adj = standard_error_ai * np.sqrt((n_t - 2) / (n_eff_ai - 2))
print("ERA5 analysis increments: ", slope_ai, standard_error_ai_adj, p_value)
slope_bg, intercept, r_value, p_value, standard_error_bg = stats.linregress(years, psi_NHC_fg_ERA5_original_average)
residuals = psi_NHC_fg_ERA5_original_average - (intercept + slope_bg * np.asarray(years))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff_bg = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_bg_adj = standard_error_bg * np.sqrt((n_t - 2) / (n_eff_bg - 2))
print("ERA5 background: ", slope_bg, standard_error_bg_adj, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, psi_NHC_an_ERA5_original_average)
residuals = psi_NHC_an_ERA5_original_average - (intercept + slope * np.asarray(years))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_trends_original[1, 0] = (10**3)*slope
psi_NHC_trends_original[1, 1] = (10**3)*standard_error_adj
psi_NHC_trends_original[1, 2] = n_eff
print("ERA5 analysis: ", slope, standard_error_adj, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, psi_NHC_an_JRA3Q_original_average)
residuals = psi_NHC_an_JRA3Q_original_average - (intercept + slope * np.asarray(years))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_trends_original[3, 0] = (10**3)*slope
psi_NHC_trends_original[3, 1] = (10**3)*standard_error_adj
psi_NHC_trends_original[3, 2] = n_eff
print("JRA-3Q analysis: ", slope, standard_error_adj, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years[:-1], psi_NHC_an_JRA55_original_average)
residuals = psi_NHC_an_JRA55_original_average - (intercept + slope * np.asarray(years[:-1]))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_trends_original[5, 0] = (10**3)*slope
psi_NHC_trends_original[5, 1] = (10**3)*standard_error_adj
psi_NHC_trends_original[5, 2] = n_eff
print("JRA-55 analysis: ", slope, standard_error_adj, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, psi_NHC_an_MERRA2_original_average)
residuals = psi_NHC_an_MERRA2_original_average - (intercept + slope * np.asarray(years))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_trends_original[7, 0] = (10**3)*slope
psi_NHC_trends_original[7, 1] = (10**3)*standard_error_adj
psi_NHC_trends_original[7, 2] = n_eff
print("MERRA-2 analysis: ", slope, standard_error_adj, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years[:-9], psi_NHC_an_NOAA_original_average)
residuals = psi_NHC_an_NOAA_original_average - (intercept + slope * np.asarray(years[:-9]))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_trends_original[9, 0] = (10**3)*slope
psi_NHC_trends_original[9, 1] = (10**3)*standard_error_adj
psi_NHC_trends_original[9, 2] = n_eff
print("NOAA analysis: ", slope, standard_error_adj, p_value)

for n in range(int(len(years)-1)):
    x = np.asarray(years[:(n+2)])
    n_t = n+2

    slope, intercept, r_value, p_value, standard_error = stats.linregress(x, psi_NHC_radiosondes_reconstructed_average[:(n+2)])
    residuals = psi_NHC_radiosondes_reconstructed_average[:(n+2)] - (intercept + slope * x)
    if n_t >= 4:
        r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
        n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
        standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
    else:
        n_eff = n_t
        standard_error_adj = standard_error
    psi_NHC_trends[0, n, 0] = (10**3)*slope
    psi_NHC_trends[0, n, 1] = (10**3)*standard_error_adj
    psi_NHC_trends[0, n, 2] = n_eff

    slope, intercept, r_value, p_value, standard_error = stats.linregress(x, psi_NHC_an_ERA5_reconstructed_average[:(n+2)])
    residuals = psi_NHC_an_ERA5_reconstructed_average[:(n+2)] - (intercept + slope * x)
    if n_t >= 4:
        r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
        n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
        standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
    else:
        n_eff = n_t
        standard_error_adj = standard_error
    psi_NHC_trends[1, n, 0] = (10**3)*slope
    psi_NHC_trends[1, n, 1] = (10**3)*standard_error_adj
    psi_NHC_trends[1, n, 2] = n_eff

    slope, intercept, r_value, p_value, standard_error = stats.linregress(x, psi_NHC_an_JRA3Q_reconstructed_average[:(n+2)])
    residuals = psi_NHC_an_JRA3Q_reconstructed_average[:(n+2)] - (intercept + slope * x)
    if n_t >= 4:
        r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
        n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
        standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
    else:
        n_eff = n_t
        standard_error_adj = standard_error
    psi_NHC_trends[2, n, 0] = (10**3)*slope
    psi_NHC_trends[2, n, 1] = (10**3)*standard_error_adj
    psi_NHC_trends[2, n, 2] = n_eff

    if n < (int(len(years)-1)-1):
        slope, intercept, r_value, p_value, standard_error = stats.linregress(x, psi_NHC_an_JRA55_reconstructed_average[:(n+2)])
        residuals = psi_NHC_an_JRA55_reconstructed_average[:(n+2)] - (intercept + slope * x)
        if n_t >= 4:
            r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
            n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
            standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
        else:
            n_eff = n_t
            standard_error_adj = standard_error
        psi_NHC_trends[3, n, 0] = (10**3)*slope
        psi_NHC_trends[3, n, 1] = (10**3)*standard_error_adj
        psi_NHC_trends[3, n, 2] = n_eff

    slope, intercept, r_value, p_value, standard_error = stats.linregress(x, psi_NHC_an_MERRA2_reconstructed_average[:(n+2)])
    residuals = psi_NHC_an_MERRA2_reconstructed_average[:(n+2)] - (intercept + slope * x)
    if n_t >= 4:
        r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
        n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
        standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
    else:
        n_eff = n_t
        standard_error_adj = standard_error
    psi_NHC_trends[4, n, 0] = (10**3)*slope
    psi_NHC_trends[4, n, 1] = (10**3)*standard_error_adj
    psi_NHC_trends[4, n, 2] = n_eff

    if n < (int(len(years)-1)-9):
        slope, intercept, r_value, p_value, standard_error = stats.linregress(x, psi_NHC_an_NOAA_reconstructed_average[:(n+2)])
        residuals = psi_NHC_an_NOAA_reconstructed_average[:(n+2)] - (intercept + slope * x)
        if n_t >= 4:
            r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
            n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
            standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
        else:
            n_eff = n_t
            standard_error_adj = standard_error
        psi_NHC_trends[5, n, 0] = (10**3)*slope
        psi_NHC_trends[5, n, 1] = (10**3)*standard_error_adj
        psi_NHC_trends[5, n, 2] = n_eff

    slope, intercept, r_value, p_value, standard_error = stats.linregress(x, psi_NHC_an_ERA5_original_average[:(n+2)])
    residuals = psi_NHC_an_ERA5_original_average[:(n+2)] - (intercept + slope * x)
    if n_t >= 4:
        r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
        n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
        standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
    else:
        n_eff = n_t
        standard_error_adj = standard_error
    psi_NHC_trends[6, n, 0] = (10**3)*slope
    psi_NHC_trends[6, n, 1] = (10**3)*standard_error_adj
    psi_NHC_trends[6, n, 2] = n_eff

    slope, intercept, r_value, p_value, standard_error = stats.linregress(x, psi_NHC_an_JRA3Q_original_average[:(n+2)])
    residuals = psi_NHC_an_JRA3Q_original_average[:(n+2)] - (intercept + slope * x)
    if n_t >= 4:
        r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
        n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
        standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
    else:
        n_eff = n_t
        standard_error_adj = standard_error
    psi_NHC_trends[7, n, 0] = (10**3)*slope
    psi_NHC_trends[7, n, 1] = (10**3)*standard_error_adj
    psi_NHC_trends[7, n, 2] = n_eff

    if n < (int(len(years)-1)-1):
        slope, intercept, r_value, p_value, standard_error = stats.linregress(x, psi_NHC_an_JRA55_original_average[:(n+2)])
        residuals = psi_NHC_an_JRA55_original_average[:(n+2)] - (intercept + slope * x)
        if n_t >= 4:
            r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
            n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
            standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
        else:
            n_eff = n_t
            standard_error_adj = standard_error
        psi_NHC_trends[8, n, 0] = (10**3)*slope
        psi_NHC_trends[8, n, 1] = (10**3)*standard_error_adj
        psi_NHC_trends[8, n, 2] = n_eff

    slope, intercept, r_value, p_value, standard_error = stats.linregress(x, psi_NHC_an_MERRA2_original_average[:(n+2)])
    residuals = psi_NHC_an_MERRA2_original_average[:(n+2)] - (intercept + slope * x)
    if n_t >= 4:
        r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
        n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
        standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
    else:
        n_eff = n_t
        standard_error_adj = standard_error
    psi_NHC_trends[9, n, 0] = (10**3)*slope
    psi_NHC_trends[9, n, 1] = (10**3)*standard_error_adj
    psi_NHC_trends[9, n, 2] = n_eff

    if n < (int(len(years)-1)-9):
        slope, intercept, r_value, p_value, standard_error = stats.linregress(x, psi_NHC_an_NOAA_original_average[:(n+2)])
        residuals = psi_NHC_an_NOAA_original_average[:(n+2)] - (intercept + slope * x)
        if n_t >= 4:
            r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
            n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
            standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
        else:
            n_eff = n_t
            standard_error_adj = standard_error
        psi_NHC_trends[10, n, 0] = (10**3)*slope
        psi_NHC_trends[10, n, 1] = (10**3)*standard_error_adj
        psi_NHC_trends[10, n, 2] = n_eff

    x_mod = np.asarray(years[n:])
    n_t_mod = len(x_mod)
    x_JRA55_mod = np.asarray(years[n:int(len(years)-1)])
    n_t_JRA55_mod = len(x_JRA55_mod)
    x_NOAA_mod = np.asarray(years[n:int(len(years)-9)])
    n_t_NOAA_mod = len(x_NOAA_mod)

    slope, intercept, r_value, p_value, standard_error = stats.linregress(x_mod, psi_NHC_radiosondes_reconstructed_average[n:])
    residuals = psi_NHC_radiosondes_reconstructed_average[n:] - (intercept + slope * x_mod)
    if n_t_mod >= 4:
        r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
        n_eff = max(n_t_mod * (1 - r1) / (1 + r1), 3.0)
        standard_error_adj = standard_error * np.sqrt((n_t_mod - 2) / (n_eff - 2))
    else:
        n_eff = n_t_mod
        standard_error_adj = standard_error
    psi_NHC_trends_mod[0, n, 0] = (10**3)*slope
    psi_NHC_trends_mod[0, n, 1] = (10**3)*standard_error_adj
    psi_NHC_trends_mod[0, n, 2] = n_eff

    slope, intercept, r_value, p_value, standard_error = stats.linregress(x_mod, psi_NHC_an_ERA5_reconstructed_average[n:])
    residuals = psi_NHC_an_ERA5_reconstructed_average[n:] - (intercept + slope * x_mod)
    if n_t_mod >= 4:
        r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
        n_eff = max(n_t_mod * (1 - r1) / (1 + r1), 3.0)
        standard_error_adj = standard_error * np.sqrt((n_t_mod - 2) / (n_eff - 2))
    else:
        n_eff = n_t_mod
        standard_error_adj = standard_error
    psi_NHC_trends_mod[1, n, 0] = (10**3)*slope
    psi_NHC_trends_mod[1, n, 1] = (10**3)*standard_error_adj
    psi_NHC_trends_mod[1, n, 2] = n_eff

    slope, intercept, r_value, p_value, standard_error = stats.linregress(x_mod, psi_NHC_an_JRA3Q_reconstructed_average[n:])
    residuals = psi_NHC_an_JRA3Q_reconstructed_average[n:] - (intercept + slope * x_mod)
    if n_t_mod >= 4:
        r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
        n_eff = max(n_t_mod * (1 - r1) / (1 + r1), 3.0)
        standard_error_adj = standard_error * np.sqrt((n_t_mod - 2) / (n_eff - 2))
    else:
        n_eff = n_t_mod
        standard_error_adj = standard_error
    psi_NHC_trends_mod[2, n, 0] = (10**3)*slope
    psi_NHC_trends_mod[2, n, 1] = (10**3)*standard_error_adj
    psi_NHC_trends_mod[2, n, 2] = n_eff

    if n < (int(len(years)-1)-1):
        slope, intercept, r_value, p_value, standard_error = stats.linregress(x_JRA55_mod, psi_NHC_an_JRA55_reconstructed_average[n:])
        residuals = psi_NHC_an_JRA55_reconstructed_average[n:] - (intercept + slope * x_JRA55_mod)
        if n_t_JRA55_mod >= 4:
            r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
            n_eff = max(n_t_JRA55_mod * (1 - r1) / (1 + r1), 3.0)
            standard_error_adj = standard_error * np.sqrt((n_t_JRA55_mod - 2) / (n_eff - 2))
        else:
            n_eff = n_t_JRA55_mod
            standard_error_adj = standard_error
        psi_NHC_trends_mod[3, n, 0] = (10**3)*slope
        psi_NHC_trends_mod[3, n, 1] = (10**3)*standard_error_adj
        psi_NHC_trends_mod[3, n, 2] = n_eff

    slope, intercept, r_value, p_value, standard_error = stats.linregress(x_mod, psi_NHC_an_MERRA2_reconstructed_average[n:])
    residuals = psi_NHC_an_MERRA2_reconstructed_average[n:] - (intercept + slope * x_mod)
    if n_t_mod >= 4:
        r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
        n_eff = max(n_t_mod * (1 - r1) / (1 + r1), 3.0)
        standard_error_adj = standard_error * np.sqrt((n_t_mod - 2) / (n_eff - 2))
    else:
        n_eff = n_t_mod
        standard_error_adj = standard_error
    psi_NHC_trends_mod[4, n, 0] = (10**3)*slope
    psi_NHC_trends_mod[4, n, 1] = (10**3)*standard_error_adj
    psi_NHC_trends_mod[4, n, 2] = n_eff

    if n < (int(len(years)-1)-9):
        slope, intercept, r_value, p_value, standard_error = stats.linregress(x_NOAA_mod, psi_NHC_an_NOAA_reconstructed_average[n:])
        residuals = psi_NHC_an_NOAA_reconstructed_average[n:] - (intercept + slope * x_NOAA_mod)
        if n_t_NOAA_mod >= 4:
            r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
            n_eff = max(n_t_NOAA_mod * (1 - r1) / (1 + r1), 3.0)
            standard_error_adj = standard_error * np.sqrt((n_t_NOAA_mod - 2) / (n_eff - 2))
        else:
            n_eff = n_t_NOAA_mod
            standard_error_adj = standard_error
        psi_NHC_trends_mod[5, n, 0] = (10**3)*slope
        psi_NHC_trends_mod[5, n, 1] = (10**3)*standard_error_adj
        psi_NHC_trends_mod[5, n, 2] = n_eff

    slope, intercept, r_value, p_value, standard_error = stats.linregress(x_mod, psi_NHC_an_ERA5_original_average[n:])
    residuals = psi_NHC_an_ERA5_original_average[n:] - (intercept + slope * x_mod)
    if n_t_mod >= 4:
        r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
        n_eff = max(n_t_mod * (1 - r1) / (1 + r1), 3.0)
        standard_error_adj = standard_error * np.sqrt((n_t_mod - 2) / (n_eff - 2))
    else:
        n_eff = n_t_mod
        standard_error_adj = standard_error
    psi_NHC_trends_mod[6, n, 0] = (10**3)*slope
    psi_NHC_trends_mod[6, n, 1] = (10**3)*standard_error_adj
    psi_NHC_trends_mod[6, n, 2] = n_eff

    slope, intercept, r_value, p_value, standard_error = stats.linregress(x_mod, psi_NHC_an_JRA3Q_original_average[n:])
    residuals = psi_NHC_an_JRA3Q_original_average[n:] - (intercept + slope * x_mod)
    if n_t_mod >= 4:
        r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
        n_eff = max(n_t_mod * (1 - r1) / (1 + r1), 3.0)
        standard_error_adj = standard_error * np.sqrt((n_t_mod - 2) / (n_eff - 2))
    else:
        n_eff = n_t_mod
        standard_error_adj = standard_error
    psi_NHC_trends_mod[7, n, 0] = (10**3)*slope
    psi_NHC_trends_mod[7, n, 1] = (10**3)*standard_error_adj
    psi_NHC_trends_mod[7, n, 2] = n_eff

    if n < (int(len(years)-1)-1):
        slope, intercept, r_value, p_value, standard_error = stats.linregress(x_JRA55_mod, psi_NHC_an_JRA55_original_average[n:])
        residuals = psi_NHC_an_JRA55_original_average[n:] - (intercept + slope * x_JRA55_mod)
        if n_t_JRA55_mod >= 4:
            r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
            n_eff = max(n_t_JRA55_mod * (1 - r1) / (1 + r1), 3.0)
            standard_error_adj = standard_error * np.sqrt((n_t_JRA55_mod - 2) / (n_eff - 2))
        else:
            n_eff = n_t_JRA55_mod
            standard_error_adj = standard_error
        psi_NHC_trends_mod[8, n, 0] = (10**3)*slope
        psi_NHC_trends_mod[8, n, 1] = (10**3)*standard_error_adj
        psi_NHC_trends_mod[8, n, 2] = n_eff

    slope, intercept, r_value, p_value, standard_error = stats.linregress(x_mod, psi_NHC_an_MERRA2_original_average[n:])
    residuals = psi_NHC_an_MERRA2_original_average[n:] - (intercept + slope * x_mod)
    if n_t_mod >= 4:
        r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
        n_eff = max(n_t_mod * (1 - r1) / (1 + r1), 3.0)
        standard_error_adj = standard_error * np.sqrt((n_t_mod - 2) / (n_eff - 2))
    else:
        n_eff = n_t_mod
        standard_error_adj = standard_error
    psi_NHC_trends_mod[9, n, 0] = (10**3)*slope
    psi_NHC_trends_mod[9, n, 1] = (10**3)*standard_error_adj
    psi_NHC_trends_mod[9, n, 2] = n_eff

    if n < (int(len(years)-1)-9):
        slope, intercept, r_value, p_value, standard_error = stats.linregress(x_NOAA_mod, psi_NHC_an_NOAA_original_average[n:])
        residuals = psi_NHC_an_NOAA_original_average[n:] - (intercept + slope * x_NOAA_mod)
        if n_t_NOAA_mod >= 4:
            r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
            n_eff = max(n_t_NOAA_mod * (1 - r1) / (1 + r1), 3.0)
            standard_error_adj = standard_error * np.sqrt((n_t_NOAA_mod - 2) / (n_eff - 2))
        else:
            n_eff = n_t_NOAA_mod
            standard_error_adj = standard_error
        psi_NHC_trends_mod[10, n, 0] = (10**3)*slope
        psi_NHC_trends_mod[10, n, 1] = (10**3)*standard_error_adj
        psi_NHC_trends_mod[10, n, 2] = n_eff

print("trendi ERA5 ...")
print(psi_NHC_trends[6, :, 0])
print(psi_NHC_trends[6, :, 1])

psi_NHC_max_500hPa_trends_reconstructed = np.zeros((10, 3), dtype=np.float32)
psi_NHC_max_500hPa_trends_original = np.zeros((10, 3), dtype=np.float32)
psi_NHC_trends_max_500hPa = np.zeros((11, len(years)-1, 3), dtype=np.float32)
psi_NHC_trends_max_500hPa_mod = np.zeros((11, len(years)-1, 3), dtype=np.float32)

slope_ai_max_500hPa_MAE, intercept, r_value, p_value, standard_error_ai_max_500hPa_MAE = stats.linregress(years, psi_NHC_ai_ERA5_reconstructed_max_500hPa)
residuals = psi_NHC_ai_ERA5_reconstructed_max_500hPa - (intercept + slope_ai_max_500hPa_MAE * np.asarray(years))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff_ai_max_500hPa_MAE = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_ai_max_500hPa_MAE_adj = standard_error_ai_max_500hPa_MAE * np.sqrt((n_t - 2) / (n_eff_ai_max_500hPa_MAE - 2))
print("ERA5 analysis increments masked AE - max 500 hPa: ", slope_ai_max_500hPa_MAE, standard_error_ai_max_500hPa_MAE_adj, p_value)
slope_bg_max_500hPa_MAE, intercept, r_value, p_value, standard_error_bg_max_500hPa_MAE = stats.linregress(years, psi_NHC_fg_ERA5_reconstructed_max_500hPa)
residuals = psi_NHC_fg_ERA5_reconstructed_max_500hPa - (intercept + slope_bg_max_500hPa_MAE * np.asarray(years))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff_bg_max_500hPa_MAE = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_bg_max_500hPa_MAE_adj = standard_error_bg_max_500hPa_MAE * np.sqrt((n_t - 2) / (n_eff_bg_max_500hPa_MAE - 2))
print("ERA5 background masked AE - max 500 hPa: ", slope_bg_max_500hPa_MAE, standard_error_bg_max_500hPa_MAE_adj, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, psi_NHC_an_ERA5_reconstructed_max_500hPa)
residuals = psi_NHC_an_ERA5_reconstructed_max_500hPa - (intercept + slope * np.asarray(years))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_max_500hPa_trends_reconstructed[0, 0] = (10**3)*slope
psi_NHC_max_500hPa_trends_reconstructed[0, 1] = (10**3)*standard_error_adj
psi_NHC_max_500hPa_trends_reconstructed[0, 2] = n_eff
print("ERA5 analysis masked AE - max 500 hPa: ", slope, standard_error_adj, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, psi_NHC_radiosondes_reconstructed_max_500hPa)
residuals = psi_NHC_radiosondes_reconstructed_max_500hPa - (intercept + slope * np.asarray(years))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_max_500hPa_trends_reconstructed[1, 0] = (10**3)*slope
psi_NHC_max_500hPa_trends_reconstructed[1, 1] = (10**3)*standard_error_adj
psi_NHC_max_500hPa_trends_reconstructed[1, 2] = n_eff
print("ERA5 observations masked AE - max 500 hPa: ", slope, standard_error_adj, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, psi_NHC_an_JRA3Q_reconstructed_max_500hPa)
residuals = psi_NHC_an_JRA3Q_reconstructed_max_500hPa - (intercept + slope * np.asarray(years))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_max_500hPa_trends_reconstructed[2, 0] = (10**3)*slope
psi_NHC_max_500hPa_trends_reconstructed[2, 1] = (10**3)*standard_error_adj
psi_NHC_max_500hPa_trends_reconstructed[2, 2] = n_eff
print("JRA-3Q analysis masked AE - max 500 hPa: ", slope, standard_error_adj, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, psi_NHC_radiosondes_reconstructed_max_500hPa)
residuals = psi_NHC_radiosondes_reconstructed_max_500hPa - (intercept + slope * np.asarray(years))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_max_500hPa_trends_reconstructed[3, 0] = (10**3)*slope
psi_NHC_max_500hPa_trends_reconstructed[3, 1] = (10**3)*standard_error_adj
psi_NHC_max_500hPa_trends_reconstructed[3, 2] = n_eff
print("JRA-3Q observations masked AE - max 500 hPa: ", slope, standard_error_adj, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years[:-1], psi_NHC_an_JRA55_reconstructed_max_500hPa)
residuals = psi_NHC_an_JRA55_reconstructed_max_500hPa - (intercept + slope * np.asarray(years[:-1]))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_max_500hPa_trends_reconstructed[4, 0] = (10**3)*slope
psi_NHC_max_500hPa_trends_reconstructed[4, 1] = (10**3)*standard_error_adj
psi_NHC_max_500hPa_trends_reconstructed[4, 2] = n_eff
print("JRA-55 analysis masked AE - max 500 hPa: ", slope, standard_error_adj, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years[:-1], psi_NHC_radiosondes_reconstructed_max_500hPa[:-1])
residuals = psi_NHC_radiosondes_reconstructed_max_500hPa[:-1] - (intercept + slope * np.asarray(years[:-1]))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_max_500hPa_trends_reconstructed[5, 0] = (10**3)*slope
psi_NHC_max_500hPa_trends_reconstructed[5, 1] = (10**3)*standard_error_adj
psi_NHC_max_500hPa_trends_reconstructed[5, 2] = n_eff
print("JRA-55 observations masked AE - max 500 hPa: ", slope, standard_error_adj, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, psi_NHC_an_MERRA2_reconstructed_max_500hPa)
residuals = psi_NHC_an_MERRA2_reconstructed_max_500hPa - (intercept + slope * np.asarray(years))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_max_500hPa_trends_reconstructed[6, 0] = (10**3)*slope
psi_NHC_max_500hPa_trends_reconstructed[6, 1] = (10**3)*standard_error_adj
psi_NHC_max_500hPa_trends_reconstructed[6, 2] = n_eff
print("MERRA-2 analysis masked AE - max 500 hPa: ", slope, standard_error_adj, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, psi_NHC_radiosondes_reconstructed_max_500hPa)
residuals = psi_NHC_radiosondes_reconstructed_max_500hPa - (intercept + slope * np.asarray(years))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_max_500hPa_trends_reconstructed[7, 0] = (10**3)*slope
psi_NHC_max_500hPa_trends_reconstructed[7, 1] = (10**3)*standard_error_adj
psi_NHC_max_500hPa_trends_reconstructed[7, 2] = n_eff
print("MERRA-2 observations masked AE - max 500 hPa: ", slope, standard_error_adj, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years[:-9], psi_NHC_an_NOAA_reconstructed_max_500hPa)
residuals = psi_NHC_an_NOAA_reconstructed_max_500hPa - (intercept + slope * np.asarray(years[:-9]))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_max_500hPa_trends_reconstructed[8, 0] = (10**3)*slope
psi_NHC_max_500hPa_trends_reconstructed[8, 1] = (10**3)*standard_error_adj
psi_NHC_max_500hPa_trends_reconstructed[8, 2] = n_eff
print("NOAA analysis masked AE - max 500 hPa: ", slope, standard_error_adj, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years[:-9], psi_NHC_radiosondes_2015_reconstructed_max_500hPa)
residuals = psi_NHC_radiosondes_2015_reconstructed_max_500hPa - (intercept + slope * np.asarray(years[:-9]))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_max_500hPa_trends_reconstructed[9, 0] = (10**3)*slope
psi_NHC_max_500hPa_trends_reconstructed[9, 1] = (10**3)*standard_error_adj
psi_NHC_max_500hPa_trends_reconstructed[9, 2] = n_eff
print("NOAA observations masked AE - max 500 hPa: ", slope, standard_error_adj, p_value)

slope_ai_max_500hPa, intercept, r_value, p_value, standard_error_ai_max_500hPa = stats.linregress(years, psi_NHC_ai_ERA5_original_max_500hPa)
residuals = psi_NHC_ai_ERA5_original_max_500hPa - (intercept + slope_ai_max_500hPa * np.asarray(years))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff_ai_max_500hPa = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_ai_max_500hPa_adj = standard_error_ai_max_500hPa * np.sqrt((n_t - 2) / (n_eff_ai_max_500hPa - 2))
print("ERA5 analysis increments - max 500 hPa: ", slope_ai_max_500hPa, standard_error_ai_max_500hPa_adj, p_value)
slope_bg_max_500hPa, intercept, r_value, p_value, standard_error_bg_max_500hPa = stats.linregress(years, psi_NHC_fg_ERA5_original_max_500hPa)
residuals = psi_NHC_fg_ERA5_original_max_500hPa - (intercept + slope_bg_max_500hPa * np.asarray(years))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff_bg_max_500hPa = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_bg_max_500hPa_adj = standard_error_bg_max_500hPa * np.sqrt((n_t - 2) / (n_eff_bg_max_500hPa - 2))
print("ERA5 background - max 500 hPa: ", slope_bg_max_500hPa, standard_error_bg_max_500hPa_adj, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, psi_NHC_an_ERA5_original_max_500hPa)
residuals = psi_NHC_an_ERA5_original_max_500hPa - (intercept + slope * np.asarray(years))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_max_500hPa_trends_original[1, 0] = (10**3)*slope
psi_NHC_max_500hPa_trends_original[1, 1] = (10**3)*stats.t.ppf(0.975, n_eff - 2)*standard_error_adj
psi_NHC_max_500hPa_trends_original[1, 2] = n_eff
print("ERA5 analysis - max 500 hPa: ", slope, standard_error_adj, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, psi_NHC_an_JRA3Q_original_max_500hPa)
residuals = psi_NHC_an_JRA3Q_original_max_500hPa - (intercept + slope * np.asarray(years))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_max_500hPa_trends_original[3, 0] = (10**3)*slope
psi_NHC_max_500hPa_trends_original[3, 1] = (10**3)*stats.t.ppf(0.975, n_eff - 2)*standard_error_adj
psi_NHC_max_500hPa_trends_original[3, 2] = n_eff
print("JRA-3Q analysis - max 500 hPa: ", slope, standard_error_adj, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years[:-1], psi_NHC_an_JRA55_original_max_500hPa)
residuals = psi_NHC_an_JRA55_original_max_500hPa - (intercept + slope * np.asarray(years[:-1]))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_max_500hPa_trends_original[5, 0] = (10**3)*slope
psi_NHC_max_500hPa_trends_original[5, 1] = (10**3)*stats.t.ppf(0.975, n_eff - 2)*standard_error_adj
psi_NHC_max_500hPa_trends_original[5, 2] = n_eff
print("JRA-55 analysis - max 500 hPa: ", slope, standard_error_adj, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, psi_NHC_an_MERRA2_original_max_500hPa)
residuals = psi_NHC_an_MERRA2_original_max_500hPa - (intercept + slope * np.asarray(years))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_max_500hPa_trends_original[7, 0] = (10**3)*slope
psi_NHC_max_500hPa_trends_original[7, 1] = (10**3)*stats.t.ppf(0.975, n_eff - 2)*standard_error_adj
psi_NHC_max_500hPa_trends_original[7, 2] = n_eff
print("MERRA-2 analysis - max 500 hPa: ", slope, standard_error_adj, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years[:-9], psi_NHC_an_NOAA_original_max_500hPa)
residuals = psi_NHC_an_NOAA_original_max_500hPa - (intercept + slope * np.asarray(years[:-9]))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_max_500hPa_trends_original[9, 0] = (10**3)*slope
psi_NHC_max_500hPa_trends_original[9, 1] = (10**3)*stats.t.ppf(0.975, n_eff - 2)*standard_error_adj
psi_NHC_max_500hPa_trends_original[9, 2] = n_eff
print("NOAA analysis - max 500 hPa: ", slope, standard_error_adj, p_value)

for n in range(int(len(years)-1)):
    x = np.asarray(years[:(n+2)])
    n_t = n+2

    slope, intercept, r_value, p_value, standard_error = stats.linregress(x, psi_NHC_radiosondes_reconstructed_max_500hPa[:(n+2)])
    residuals = psi_NHC_radiosondes_reconstructed_max_500hPa[:(n+2)] - (intercept + slope * x)
    if n_t >= 4:
        r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
        n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
        standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
    else:
        n_eff = n_t
        standard_error_adj = standard_error
    psi_NHC_trends_max_500hPa[0, n, 0] = (10**3)*slope
    psi_NHC_trends_max_500hPa[0, n, 1] = (10**3)*standard_error_adj
    psi_NHC_trends_max_500hPa[0, n, 2] = n_eff

    slope, intercept, r_value, p_value, standard_error = stats.linregress(x, psi_NHC_an_ERA5_reconstructed_max_500hPa[:(n+2)])
    residuals = psi_NHC_an_ERA5_reconstructed_max_500hPa[:(n+2)] - (intercept + slope * x)
    if n_t >= 4:
        r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
        n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
        standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
    else:
        n_eff = n_t
        standard_error_adj = standard_error
    psi_NHC_trends_max_500hPa[1, n, 0] = (10**3)*slope
    psi_NHC_trends_max_500hPa[1, n, 1] = (10**3)*standard_error_adj
    psi_NHC_trends_max_500hPa[1, n, 2] = n_eff

    slope, intercept, r_value, p_value, standard_error = stats.linregress(x, psi_NHC_an_JRA3Q_reconstructed_max_500hPa[:(n+2)])
    residuals = psi_NHC_an_JRA3Q_reconstructed_max_500hPa[:(n+2)] - (intercept + slope * x)
    if n_t >= 4:
        r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
        n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
        standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
    else:
        n_eff = n_t
        standard_error_adj = standard_error
    psi_NHC_trends_max_500hPa[2, n, 0] = (10**3)*slope
    psi_NHC_trends_max_500hPa[2, n, 1] = (10**3)*standard_error_adj
    psi_NHC_trends_max_500hPa[2, n, 2] = n_eff

    if n < (int(len(years)-1)-1):
        slope, intercept, r_value, p_value, standard_error = stats.linregress(x, psi_NHC_an_JRA55_reconstructed_max_500hPa[:(n+2)])
        residuals = psi_NHC_an_JRA55_reconstructed_max_500hPa[:(n+2)] - (intercept + slope * x)
        if n_t >= 4:
            r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
            n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
            standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
        else:
            n_eff = n_t
            standard_error_adj = standard_error
        psi_NHC_trends_max_500hPa[3, n, 0] = (10**3)*slope
        psi_NHC_trends_max_500hPa[3, n, 1] = (10**3)*standard_error_adj
        psi_NHC_trends_max_500hPa[3, n, 2] = n_eff

    slope, intercept, r_value, p_value, standard_error = stats.linregress(x, psi_NHC_an_MERRA2_reconstructed_max_500hPa[:(n+2)])
    residuals = psi_NHC_an_MERRA2_reconstructed_max_500hPa[:(n+2)] - (intercept + slope * x)
    if n_t >= 4:
        r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
        n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
        standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
    else:
        n_eff = n_t
        standard_error_adj = standard_error
    psi_NHC_trends_max_500hPa[4, n, 0] = (10**3)*slope
    psi_NHC_trends_max_500hPa[4, n, 1] = (10**3)*standard_error_adj
    psi_NHC_trends_max_500hPa[4, n, 2] = n_eff

    if n < (int(len(years)-1)-9):
        slope, intercept, r_value, p_value, standard_error = stats.linregress(x, psi_NHC_an_NOAA_reconstructed_max_500hPa[:(n+2)])
        residuals = psi_NHC_an_NOAA_reconstructed_max_500hPa[:(n+2)] - (intercept + slope * x)
        if n_t >= 4:
            r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
            n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
            standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
        else:
            n_eff = n_t
            standard_error_adj = standard_error
        psi_NHC_trends_max_500hPa[5, n, 0] = (10**3)*slope
        psi_NHC_trends_max_500hPa[5, n, 1] = (10**3)*standard_error_adj
        psi_NHC_trends_max_500hPa[5, n, 2] = n_eff

    slope, intercept, r_value, p_value, standard_error = stats.linregress(x, psi_NHC_an_ERA5_original_max_500hPa[:(n+2)])
    residuals = psi_NHC_an_ERA5_original_max_500hPa[:(n+2)] - (intercept + slope * x)
    if n_t >= 4:
        r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
        n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
        standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
    else:
        n_eff = n_t
        standard_error_adj = standard_error
    psi_NHC_trends_max_500hPa[6, n, 0] = (10**3)*slope
    psi_NHC_trends_max_500hPa[6, n, 1] = (10**3)*standard_error_adj
    psi_NHC_trends_max_500hPa[6, n, 2] = n_eff

    slope, intercept, r_value, p_value, standard_error = stats.linregress(x, psi_NHC_an_JRA3Q_original_max_500hPa[:(n+2)])
    residuals = psi_NHC_an_JRA3Q_original_max_500hPa[:(n+2)] - (intercept + slope * x)
    if n_t >= 4:
        r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
        n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
        standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
    else:
        n_eff = n_t
        standard_error_adj = standard_error
    psi_NHC_trends_max_500hPa[7, n, 0] = (10**3)*slope
    psi_NHC_trends_max_500hPa[7, n, 1] = (10**3)*standard_error_adj
    psi_NHC_trends_max_500hPa[7, n, 2] = n_eff

    if n < (int(len(years)-1)-1):
        slope, intercept, r_value, p_value, standard_error = stats.linregress(x, psi_NHC_an_JRA55_original_max_500hPa[:(n+2)])
        residuals = psi_NHC_an_JRA55_original_max_500hPa[:(n+2)] - (intercept + slope * x)
        if n_t >= 4:
            r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
            n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
            standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
        else:
            n_eff = n_t
            standard_error_adj = standard_error
        psi_NHC_trends_max_500hPa[8, n, 0] = (10**3)*slope
        psi_NHC_trends_max_500hPa[8, n, 1] = (10**3)*standard_error_adj
        psi_NHC_trends_max_500hPa[8, n, 2] = n_eff

    slope, intercept, r_value, p_value, standard_error = stats.linregress(x, psi_NHC_an_MERRA2_original_max_500hPa[:(n+2)])
    residuals = psi_NHC_an_MERRA2_original_max_500hPa[:(n+2)] - (intercept + slope * x)
    if n_t >= 4:
        r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
        n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
        standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
    else:
        n_eff = n_t
        standard_error_adj = standard_error
    psi_NHC_trends_max_500hPa[9, n, 0] = (10**3)*slope
    psi_NHC_trends_max_500hPa[9, n, 1] = (10**3)*standard_error_adj
    psi_NHC_trends_max_500hPa[9, n, 2] = n_eff

    if n < (int(len(years)-1)-9):
        slope, intercept, r_value, p_value, standard_error = stats.linregress(x, psi_NHC_an_NOAA_original_max_500hPa[:(n+2)])
        residuals = psi_NHC_an_NOAA_original_max_500hPa[:(n+2)] - (intercept + slope * x)
        if n_t >= 4:
            r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
            n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
            standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
        else:
            n_eff = n_t
            standard_error_adj = standard_error
        psi_NHC_trends_max_500hPa[10, n, 0] = (10**3)*slope
        psi_NHC_trends_max_500hPa[10, n, 1] = (10**3)*standard_error_adj
        psi_NHC_trends_max_500hPa[10, n, 2] = n_eff

    x_mod = np.asarray(years[n:])
    n_t_mod = len(x_mod)
    x_JRA55_mod = np.asarray(years[n:int(len(years)-1)])
    n_t_JRA55_mod = len(x_JRA55_mod)
    x_NOAA_mod = np.asarray(years[n:int(len(years)-9)])
    n_t_NOAA_mod = len(x_NOAA_mod)

    slope, intercept, r_value, p_value, standard_error = stats.linregress(x_mod, psi_NHC_radiosondes_reconstructed_max_500hPa[n:])
    residuals = psi_NHC_radiosondes_reconstructed_max_500hPa[n:] - (intercept + slope * x_mod)
    if n_t_mod >= 4:
        r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
        n_eff = max(n_t_mod * (1 - r1) / (1 + r1), 3.0)
        standard_error_adj = standard_error * np.sqrt((n_t_mod - 2) / (n_eff - 2))
    else:
        n_eff = n_t_mod
        standard_error_adj = standard_error
    psi_NHC_trends_max_500hPa_mod[0, n, 0] = (10**3)*slope
    psi_NHC_trends_max_500hPa_mod[0, n, 1] = (10**3)*standard_error_adj
    psi_NHC_trends_max_500hPa_mod[0, n, 2] = n_eff

    slope, intercept, r_value, p_value, standard_error = stats.linregress(x_mod, psi_NHC_an_ERA5_reconstructed_max_500hPa[n:])
    residuals = psi_NHC_an_ERA5_reconstructed_max_500hPa[n:] - (intercept + slope * x_mod)
    if n_t_mod >= 4:
        r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
        n_eff = max(n_t_mod * (1 - r1) / (1 + r1), 3.0)
        standard_error_adj = standard_error * np.sqrt((n_t_mod - 2) / (n_eff - 2))
    else:
        n_eff = n_t_mod
        standard_error_adj = standard_error
    psi_NHC_trends_max_500hPa_mod[1, n, 0] = (10**3)*slope
    psi_NHC_trends_max_500hPa_mod[1, n, 1] = (10**3)*standard_error_adj
    psi_NHC_trends_max_500hPa_mod[1, n, 2] = n_eff

    slope, intercept, r_value, p_value, standard_error = stats.linregress(x_mod, psi_NHC_an_JRA3Q_reconstructed_max_500hPa[n:])
    residuals = psi_NHC_an_JRA3Q_reconstructed_max_500hPa[n:] - (intercept + slope * x_mod)
    if n_t_mod >= 4:
        r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
        n_eff = max(n_t_mod * (1 - r1) / (1 + r1), 3.0)
        standard_error_adj = standard_error * np.sqrt((n_t_mod - 2) / (n_eff - 2))
    else:
        n_eff = n_t_mod
        standard_error_adj = standard_error
    psi_NHC_trends_max_500hPa_mod[2, n, 0] = (10**3)*slope
    psi_NHC_trends_max_500hPa_mod[2, n, 1] = (10**3)*standard_error_adj
    psi_NHC_trends_max_500hPa_mod[2, n, 2] = n_eff

    if n < (int(len(years)-1)-1):
        slope, intercept, r_value, p_value, standard_error = stats.linregress(x_JRA55_mod, psi_NHC_an_JRA55_reconstructed_max_500hPa[n:])
        residuals = psi_NHC_an_JRA55_reconstructed_max_500hPa[n:] - (intercept + slope * x_JRA55_mod)
        if n_t_JRA55_mod >= 4:
            r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
            n_eff = max(n_t_JRA55_mod * (1 - r1) / (1 + r1), 3.0)
            standard_error_adj = standard_error * np.sqrt((n_t_JRA55_mod - 2) / (n_eff - 2))
        else:
            n_eff = n_t_JRA55_mod
            standard_error_adj = standard_error
        psi_NHC_trends_max_500hPa_mod[3, n, 0] = (10**3)*slope
        psi_NHC_trends_max_500hPa_mod[3, n, 1] = (10**3)*standard_error_adj
        psi_NHC_trends_max_500hPa_mod[3, n, 2] = n_eff

    slope, intercept, r_value, p_value, standard_error = stats.linregress(x_mod, psi_NHC_an_MERRA2_reconstructed_max_500hPa[n:])
    residuals = psi_NHC_an_MERRA2_reconstructed_max_500hPa[n:] - (intercept + slope * x_mod)
    if n_t_mod >= 4:
        r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
        n_eff = max(n_t_mod * (1 - r1) / (1 + r1), 3.0)
        standard_error_adj = standard_error * np.sqrt((n_t_mod - 2) / (n_eff - 2))
    else:
        n_eff = n_t_mod
        standard_error_adj = standard_error
    psi_NHC_trends_max_500hPa_mod[4, n, 0] = (10**3)*slope
    psi_NHC_trends_max_500hPa_mod[4, n, 1] = (10**3)*standard_error_adj
    psi_NHC_trends_max_500hPa_mod[4, n, 2] = n_eff

    if n < (int(len(years)-1)-9):
        slope, intercept, r_value, p_value, standard_error = stats.linregress(x_NOAA_mod, psi_NHC_an_NOAA_reconstructed_max_500hPa[n:])
        residuals = psi_NHC_an_NOAA_reconstructed_max_500hPa[n:] - (intercept + slope * x_NOAA_mod)
        if n_t_NOAA_mod >= 4:
            r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
            n_eff = max(n_t_NOAA_mod * (1 - r1) / (1 + r1), 3.0)
            standard_error_adj = standard_error * np.sqrt((n_t_NOAA_mod - 2) / (n_eff - 2))
        else:
            n_eff = n_t_NOAA_mod
            standard_error_adj = standard_error
        psi_NHC_trends_max_500hPa_mod[5, n, 0] = (10**3)*slope
        psi_NHC_trends_max_500hPa_mod[5, n, 1] = (10**3)*standard_error_adj
        psi_NHC_trends_max_500hPa_mod[5, n, 2] = n_eff

    slope, intercept, r_value, p_value, standard_error = stats.linregress(x_mod, psi_NHC_an_ERA5_original_max_500hPa[n:])
    residuals = psi_NHC_an_ERA5_original_max_500hPa[n:] - (intercept + slope * x_mod)
    if n_t_mod >= 4:
        r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
        n_eff = max(n_t_mod * (1 - r1) / (1 + r1), 3.0)
        standard_error_adj = standard_error * np.sqrt((n_t_mod - 2) / (n_eff - 2))
    else:
        n_eff = n_t_mod
        standard_error_adj = standard_error
    psi_NHC_trends_max_500hPa_mod[6, n, 0] = (10**3)*slope
    psi_NHC_trends_max_500hPa_mod[6, n, 1] = (10**3)*standard_error_adj
    psi_NHC_trends_max_500hPa_mod[6, n, 2] = n_eff

    slope, intercept, r_value, p_value, standard_error = stats.linregress(x_mod, psi_NHC_an_JRA3Q_original_max_500hPa[n:])
    residuals = psi_NHC_an_JRA3Q_original_max_500hPa[n:] - (intercept + slope * x_mod)
    if n_t_mod >= 4:
        r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
        n_eff = max(n_t_mod * (1 - r1) / (1 + r1), 3.0)
        standard_error_adj = standard_error * np.sqrt((n_t_mod - 2) / (n_eff - 2))
    else:
        n_eff = n_t_mod
        standard_error_adj = standard_error
    psi_NHC_trends_max_500hPa_mod[7, n, 0] = (10**3)*slope
    psi_NHC_trends_max_500hPa_mod[7, n, 1] = (10**3)*standard_error_adj
    psi_NHC_trends_max_500hPa_mod[7, n, 2] = n_eff

    if n < (int(len(years)-1)-1):
        slope, intercept, r_value, p_value, standard_error = stats.linregress(x_JRA55_mod, psi_NHC_an_JRA55_original_max_500hPa[n:])
        residuals = psi_NHC_an_JRA55_original_max_500hPa[n:] - (intercept + slope * x_JRA55_mod)
        if n_t_JRA55_mod >= 4:
            r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
            n_eff = max(n_t_JRA55_mod * (1 - r1) / (1 + r1), 3.0)
            standard_error_adj = standard_error * np.sqrt((n_t_JRA55_mod - 2) / (n_eff - 2))
        else:
            n_eff = n_t_JRA55_mod
            standard_error_adj = standard_error
        psi_NHC_trends_max_500hPa_mod[8, n, 0] = (10**3)*slope
        psi_NHC_trends_max_500hPa_mod[8, n, 1] = (10**3)*standard_error_adj
        psi_NHC_trends_max_500hPa_mod[8, n, 2] = n_eff

    slope, intercept, r_value, p_value, standard_error = stats.linregress(x_mod, psi_NHC_an_MERRA2_original_max_500hPa[n:])
    residuals = psi_NHC_an_MERRA2_original_max_500hPa[n:] - (intercept + slope * x_mod)
    if n_t_mod >= 4:
        r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
        n_eff = max(n_t_mod * (1 - r1) / (1 + r1), 3.0)
        standard_error_adj = standard_error * np.sqrt((n_t_mod - 2) / (n_eff - 2))
    else:
        n_eff = n_t_mod
        standard_error_adj = standard_error
    psi_NHC_trends_max_500hPa_mod[9, n, 0] = (10**3)*slope
    psi_NHC_trends_max_500hPa_mod[9, n, 1] = (10**3)*standard_error_adj
    psi_NHC_trends_max_500hPa_mod[9, n, 2] = n_eff

    if n < (int(len(years)-1)-9):
        slope, intercept, r_value, p_value, standard_error = stats.linregress(x_NOAA_mod, psi_NHC_an_NOAA_original_max_500hPa[n:])
        residuals = psi_NHC_an_NOAA_original_max_500hPa[n:] - (intercept + slope * x_NOAA_mod)
        if n_t_NOAA_mod >= 4:
            r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
            n_eff = max(n_t_NOAA_mod * (1 - r1) / (1 + r1), 3.0)
            standard_error_adj = standard_error * np.sqrt((n_t_NOAA_mod - 2) / (n_eff - 2))
        else:
            n_eff = n_t_NOAA_mod
            standard_error_adj = standard_error
        psi_NHC_trends_max_500hPa_mod[10, n, 0] = (10**3)*slope
        psi_NHC_trends_max_500hPa_mod[10, n, 1] = (10**3)*standard_error_adj
        psi_NHC_trends_max_500hPa_mod[10, n, 2] = n_eff

print("trendi ERA5 ...")
print(psi_NHC_trends_max_500hPa[6, :, 0])
print(psi_NHC_trends_max_500hPa[6, :, 1])

psi_NHC_max_trends_reconstructed = np.zeros((10, 3), dtype=np.float32)
psi_NHC_max_trends_original = np.zeros((10, 3), dtype=np.float32)
psi_NHC_trends_max = np.zeros((11, len(years)-1, 3), dtype=np.float32)
psi_NHC_trends_max_mod = np.zeros((11, len(years)-1, 3), dtype=np.float32)

slope_ai_max_MAE, intercept, r_value, p_value, standard_error_ai_max_MAE = stats.linregress(years, psi_NHC_ai_ERA5_reconstructed_max)
residuals = psi_NHC_ai_ERA5_reconstructed_max - (intercept + slope_ai_max_MAE * np.asarray(years))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff_ai_max_MAE = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_ai_max_MAE_adj = standard_error_ai_max_MAE * np.sqrt((n_t - 2) / (n_eff_ai_max_MAE - 2))
print("ERA5 analysis increments masked AE - max: ", slope_ai_max_MAE, standard_error_ai_max_MAE_adj, p_value)
slope_bg_max_MAE, intercept, r_value, p_value, standard_error_bg_max_MAE = stats.linregress(years, psi_NHC_fg_ERA5_reconstructed_max)
residuals = psi_NHC_fg_ERA5_reconstructed_max - (intercept + slope_bg_max_MAE * np.asarray(years))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff_bg_max_MAE = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_bg_max_MAE_adj = standard_error_bg_max_MAE * np.sqrt((n_t - 2) / (n_eff_bg_max_MAE - 2))
print("ERA5 background masked AE - max: ", slope_bg_max_MAE, standard_error_bg_max_MAE_adj, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, psi_NHC_an_ERA5_reconstructed_max)
residuals = psi_NHC_an_ERA5_reconstructed_max - (intercept + slope * np.asarray(years))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_max_trends_reconstructed[0, 0] = (10**3)*slope
psi_NHC_max_trends_reconstructed[0, 1] = (10**3)*standard_error_adj
psi_NHC_max_trends_reconstructed[0, 2] = n_eff
print("ERA5 analysis masked AE - max: ", slope, standard_error_adj, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, psi_NHC_radiosondes_reconstructed_max)
residuals = psi_NHC_radiosondes_reconstructed_max - (intercept + slope * np.asarray(years))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_max_trends_reconstructed[1, 0] = (10**3)*slope
psi_NHC_max_trends_reconstructed[1, 1] = (10**3)*standard_error_adj
psi_NHC_max_trends_reconstructed[1, 2] = n_eff
print("ERA5 observations masked AE - max: ", slope, standard_error_adj, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, psi_NHC_an_JRA3Q_reconstructed_max)
residuals = psi_NHC_an_JRA3Q_reconstructed_max - (intercept + slope * np.asarray(years))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_max_trends_reconstructed[2, 0] = (10**3)*slope
psi_NHC_max_trends_reconstructed[2, 1] = (10**3)*standard_error_adj
psi_NHC_max_trends_reconstructed[2, 2] = n_eff
print("JRA-3Q analysis masked AE - max: ", slope, standard_error_adj, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, psi_NHC_radiosondes_reconstructed_max)
residuals = psi_NHC_radiosondes_reconstructed_max - (intercept + slope * np.asarray(years))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_max_trends_reconstructed[3, 0] = (10**3)*slope
psi_NHC_max_trends_reconstructed[3, 1] = (10**3)*standard_error_adj
psi_NHC_max_trends_reconstructed[3, 2] = n_eff
print("JRA-3Q observations masked AE - max: ", slope, standard_error_adj, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years[:-1], psi_NHC_an_JRA55_reconstructed_max)
residuals = psi_NHC_an_JRA55_reconstructed_max - (intercept + slope * np.asarray(years[:-1]))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_max_trends_reconstructed[4, 0] = (10**3)*slope
psi_NHC_max_trends_reconstructed[4, 1] = (10**3)*standard_error_adj
psi_NHC_max_trends_reconstructed[4, 2] = n_eff
print("JRA-55 analysis masked AE - max: ", slope, standard_error_adj, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years[:-1], psi_NHC_radiosondes_reconstructed_max[:-1])
residuals = psi_NHC_radiosondes_reconstructed_max[:-1] - (intercept + slope * np.asarray(years[:-1]))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_max_trends_reconstructed[5, 0] = (10**3)*slope
psi_NHC_max_trends_reconstructed[5, 1] = (10**3)*standard_error_adj
psi_NHC_max_trends_reconstructed[5, 2] = n_eff
print("JRA-55 observations masked AE - max: ", slope, standard_error_adj, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, psi_NHC_an_MERRA2_reconstructed_max)
residuals = psi_NHC_an_MERRA2_reconstructed_max - (intercept + slope * np.asarray(years))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_max_trends_reconstructed[6, 0] = (10**3)*slope
psi_NHC_max_trends_reconstructed[6, 1] = (10**3)*standard_error_adj
psi_NHC_max_trends_reconstructed[6, 2] = n_eff
print("MERRA-2 analysis masked AE - max: ", slope, standard_error_adj, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, psi_NHC_radiosondes_reconstructed_max)
residuals = psi_NHC_radiosondes_reconstructed_max - (intercept + slope * np.asarray(years))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_max_trends_reconstructed[7, 0] = (10**3)*slope
psi_NHC_max_trends_reconstructed[7, 1] = (10**3)*standard_error_adj
psi_NHC_max_trends_reconstructed[7, 2] = n_eff
print("MERRA-2 observations masked AE - max: ", slope, standard_error_adj, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years[:-9], psi_NHC_an_NOAA_reconstructed_max)
residuals = psi_NHC_an_NOAA_reconstructed_max - (intercept + slope * np.asarray(years[:-9]))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_max_trends_reconstructed[8, 0] = (10**3)*slope
psi_NHC_max_trends_reconstructed[8, 1] = (10**3)*standard_error_adj
psi_NHC_max_trends_reconstructed[8, 2] = n_eff
print("NOAA analysis masked AE - max: ", slope, standard_error_adj, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years[:-9], psi_NHC_radiosondes_2015_reconstructed_max)
residuals = psi_NHC_radiosondes_2015_reconstructed_max - (intercept + slope * np.asarray(years[:-9]))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_max_trends_reconstructed[9, 0] = (10**3)*slope
psi_NHC_max_trends_reconstructed[9, 1] = (10**3)*standard_error_adj
psi_NHC_max_trends_reconstructed[9, 2] = n_eff
print("NOAA observations masked AE - max: ", slope, standard_error_adj, p_value)

slope_ai_max, intercept, r_value, p_value, standard_error_ai_max = stats.linregress(years, psi_NHC_ai_ERA5_original_max)
residuals = psi_NHC_ai_ERA5_original_max - (intercept + slope_ai_max * np.asarray(years))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff_ai_max = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_ai_max_adj = standard_error_ai_max * np.sqrt((n_t - 2) / (n_eff_ai_max - 2))
print("ERA5 analysis increments - max: ", slope_ai_max, standard_error_ai_max_adj, p_value)
slope_bg_max, intercept, r_value, p_value, standard_error_bg_max = stats.linregress(years, psi_NHC_fg_ERA5_original_max)
residuals = psi_NHC_fg_ERA5_original_max - (intercept + slope_bg_max * np.asarray(years))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff_bg_max = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_bg_max_adj = standard_error_bg_max * np.sqrt((n_t - 2) / (n_eff_bg_max - 2))
print("ERA5 background - max: ", slope_bg_max, standard_error_bg_max_adj, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, psi_NHC_an_ERA5_original_max)
residuals = psi_NHC_an_ERA5_original_max - (intercept + slope * np.asarray(years))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_max_trends_original[1, 0] = (10**3)*slope
psi_NHC_max_trends_original[1, 1] = (10**3)*stats.t.ppf(0.975, n_eff - 2)*standard_error_adj
psi_NHC_max_trends_original[1, 2] = n_eff
print("ERA5 analysis - max: ", slope, standard_error_adj, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, psi_NHC_an_JRA3Q_original_max)
residuals = psi_NHC_an_JRA3Q_original_max - (intercept + slope * np.asarray(years))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_max_trends_original[3, 0] = (10**3)*slope
psi_NHC_max_trends_original[3, 1] = (10**3)*stats.t.ppf(0.975, n_eff - 2)*standard_error_adj
psi_NHC_max_trends_original[3, 2] = n_eff
print("JRA-3Q analysis - max: ", slope, standard_error_adj, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years[:-1], psi_NHC_an_JRA55_original_max)
residuals = psi_NHC_an_JRA55_original_max - (intercept + slope * np.asarray(years[:-1]))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_max_trends_original[5, 0] = (10**3)*slope
psi_NHC_max_trends_original[5, 1] = (10**3)*stats.t.ppf(0.975, n_eff - 2)*standard_error_adj
psi_NHC_max_trends_original[5, 2] = n_eff
print("JRA-55 analysis - max: ", slope, standard_error_adj, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, psi_NHC_an_MERRA2_original_max)
residuals = psi_NHC_an_MERRA2_original_max - (intercept + slope * np.asarray(years))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_max_trends_original[7, 0] = (10**3)*slope
psi_NHC_max_trends_original[7, 1] = (10**3)*stats.t.ppf(0.975, n_eff - 2)*standard_error_adj
psi_NHC_max_trends_original[7, 2] = n_eff
print("MERRA-2 analysis - max: ", slope, standard_error_adj, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years[:-9], psi_NHC_an_NOAA_original_max)
residuals = psi_NHC_an_NOAA_original_max - (intercept + slope * np.asarray(years[:-9]))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_max_trends_original[9, 0] = (10**3)*slope
psi_NHC_max_trends_original[9, 1] = (10**3)*stats.t.ppf(0.975, n_eff - 2)*standard_error_adj
psi_NHC_max_trends_original[9, 2] = n_eff
print("NOAA analysis - max: ", slope, standard_error_adj, p_value)

for n in range(int(len(years)-1)):
    x = np.asarray(years[:(n+2)])
    n_t = n+2

    slope, intercept, r_value, p_value, standard_error = stats.linregress(x, psi_NHC_radiosondes_reconstructed_max[:(n+2)])
    residuals = psi_NHC_radiosondes_reconstructed_max[:(n+2)] - (intercept + slope * x)
    if n_t >= 4:
        r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
        n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
        standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
    else:
        n_eff = n_t
        standard_error_adj = standard_error
    psi_NHC_trends_max[0, n, 0] = (10**3)*slope
    psi_NHC_trends_max[0, n, 1] = (10**3)*standard_error_adj
    psi_NHC_trends_max[0, n, 2] = n_eff

    slope, intercept, r_value, p_value, standard_error = stats.linregress(x, psi_NHC_an_ERA5_reconstructed_max[:(n+2)])
    residuals = psi_NHC_an_ERA5_reconstructed_max[:(n+2)] - (intercept + slope * x)
    if n_t >= 4:
        r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
        n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
        standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
    else:
        n_eff = n_t
        standard_error_adj = standard_error
    psi_NHC_trends_max[1, n, 0] = (10**3)*slope
    psi_NHC_trends_max[1, n, 1] = (10**3)*standard_error_adj
    psi_NHC_trends_max[1, n, 2] = n_eff

    slope, intercept, r_value, p_value, standard_error = stats.linregress(x, psi_NHC_an_JRA3Q_reconstructed_max[:(n+2)])
    residuals = psi_NHC_an_JRA3Q_reconstructed_max[:(n+2)] - (intercept + slope * x)
    if n_t >= 4:
        r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
        n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
        standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
    else:
        n_eff = n_t
        standard_error_adj = standard_error
    psi_NHC_trends_max[2, n, 0] = (10**3)*slope
    psi_NHC_trends_max[2, n, 1] = (10**3)*standard_error_adj
    psi_NHC_trends_max[2, n, 2] = n_eff

    if n < (int(len(years)-1)-1):
        slope, intercept, r_value, p_value, standard_error = stats.linregress(x, psi_NHC_an_JRA55_reconstructed_max[:(n+2)])
        residuals = psi_NHC_an_JRA55_reconstructed_max[:(n+2)] - (intercept + slope * x)
        if n_t >= 4:
            r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
            n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
            standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
        else:
            n_eff = n_t
            standard_error_adj = standard_error
        psi_NHC_trends_max[3, n, 0] = (10**3)*slope
        psi_NHC_trends_max[3, n, 1] = (10**3)*standard_error_adj
        psi_NHC_trends_max[3, n, 2] = n_eff

    slope, intercept, r_value, p_value, standard_error = stats.linregress(x, psi_NHC_an_MERRA2_reconstructed_max[:(n+2)])
    residuals = psi_NHC_an_MERRA2_reconstructed_max[:(n+2)] - (intercept + slope * x)
    if n_t >= 4:
        r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
        n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
        standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
    else:
        n_eff = n_t
        standard_error_adj = standard_error
    psi_NHC_trends_max[4, n, 0] = (10**3)*slope
    psi_NHC_trends_max[4, n, 1] = (10**3)*standard_error_adj
    psi_NHC_trends_max[4, n, 2] = n_eff

    if n < (int(len(years)-1)-9):
        slope, intercept, r_value, p_value, standard_error = stats.linregress(x, psi_NHC_an_NOAA_reconstructed_max[:(n+2)])
        residuals = psi_NHC_an_NOAA_reconstructed_max[:(n+2)] - (intercept + slope * x)
        if n_t >= 4:
            r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
            n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
            standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
        else:
            n_eff = n_t
            standard_error_adj = standard_error
        psi_NHC_trends_max[5, n, 0] = (10**3)*slope
        psi_NHC_trends_max[5, n, 1] = (10**3)*standard_error_adj
        psi_NHC_trends_max[5, n, 2] = n_eff

    slope, intercept, r_value, p_value, standard_error = stats.linregress(x, psi_NHC_an_ERA5_original_max[:(n+2)])
    residuals = psi_NHC_an_ERA5_original_max[:(n+2)] - (intercept + slope * x)
    if n_t >= 4:
        r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
        n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
        standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
    else:
        n_eff = n_t
        standard_error_adj = standard_error
    psi_NHC_trends_max[6, n, 0] = (10**3)*slope
    psi_NHC_trends_max[6, n, 1] = (10**3)*standard_error_adj
    psi_NHC_trends_max[6, n, 2] = n_eff

    slope, intercept, r_value, p_value, standard_error = stats.linregress(x, psi_NHC_an_JRA3Q_original_max[:(n+2)])
    residuals = psi_NHC_an_JRA3Q_original_max[:(n+2)] - (intercept + slope * x)
    if n_t >= 4:
        r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
        n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
        standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
    else:
        n_eff = n_t
        standard_error_adj = standard_error
    psi_NHC_trends_max[7, n, 0] = (10**3)*slope
    psi_NHC_trends_max[7, n, 1] = (10**3)*standard_error_adj
    psi_NHC_trends_max[7, n, 2] = n_eff

    if n < (int(len(years)-1)-1):
        slope, intercept, r_value, p_value, standard_error = stats.linregress(x, psi_NHC_an_JRA55_original_max[:(n+2)])
        residuals = psi_NHC_an_JRA55_original_max[:(n+2)] - (intercept + slope * x)
        if n_t >= 4:
            r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
            n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
            standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
        else:
            n_eff = n_t
            standard_error_adj = standard_error
        psi_NHC_trends_max[8, n, 0] = (10**3)*slope
        psi_NHC_trends_max[8, n, 1] = (10**3)*standard_error_adj
        psi_NHC_trends_max[8, n, 2] = n_eff

    slope, intercept, r_value, p_value, standard_error = stats.linregress(x, psi_NHC_an_MERRA2_original_max[:(n+2)])
    residuals = psi_NHC_an_MERRA2_original_max[:(n+2)] - (intercept + slope * x)
    if n_t >= 4:
        r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
        n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
        standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
    else:
        n_eff = n_t
        standard_error_adj = standard_error
    psi_NHC_trends_max[9, n, 0] = (10**3)*slope
    psi_NHC_trends_max[9, n, 1] = (10**3)*standard_error_adj
    psi_NHC_trends_max[9, n, 2] = n_eff

    if n < (int(len(years)-1)-9):
        slope, intercept, r_value, p_value, standard_error = stats.linregress(x, psi_NHC_an_NOAA_original_max[:(n+2)])
        residuals = psi_NHC_an_NOAA_original_max[:(n+2)] - (intercept + slope * x)
        if n_t >= 4:
            r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
            n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
            standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
        else:
            n_eff = n_t
            standard_error_adj = standard_error
        psi_NHC_trends_max[10, n, 0] = (10**3)*slope
        psi_NHC_trends_max[10, n, 1] = (10**3)*standard_error_adj
        psi_NHC_trends_max[10, n, 2] = n_eff

    x_mod = np.asarray(years[n:])
    n_t_mod = len(x_mod)
    x_JRA55_mod = np.asarray(years[n:int(len(years)-1)])
    n_t_JRA55_mod = len(x_JRA55_mod)
    x_NOAA_mod = np.asarray(years[n:int(len(years)-9)])
    n_t_NOAA_mod = len(x_NOAA_mod)

    slope, intercept, r_value, p_value, standard_error = stats.linregress(x_mod, psi_NHC_radiosondes_reconstructed_max[n:])
    residuals = psi_NHC_radiosondes_reconstructed_max[n:] - (intercept + slope * x_mod)
    if n_t_mod >= 4:
        r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
        n_eff = max(n_t_mod * (1 - r1) / (1 + r1), 3.0)
        standard_error_adj = standard_error * np.sqrt((n_t_mod - 2) / (n_eff - 2))
    else:
        n_eff = n_t_mod
        standard_error_adj = standard_error
    psi_NHC_trends_max_mod[0, n, 0] = (10**3)*slope
    psi_NHC_trends_max_mod[0, n, 1] = (10**3)*standard_error_adj
    psi_NHC_trends_max_mod[0, n, 2] = n_eff

    slope, intercept, r_value, p_value, standard_error = stats.linregress(x_mod, psi_NHC_an_ERA5_reconstructed_max[n:])
    residuals = psi_NHC_an_ERA5_reconstructed_max[n:] - (intercept + slope * x_mod)
    if n_t_mod >= 4:
        r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
        n_eff = max(n_t_mod * (1 - r1) / (1 + r1), 3.0)
        standard_error_adj = standard_error * np.sqrt((n_t_mod - 2) / (n_eff - 2))
    else:
        n_eff = n_t_mod
        standard_error_adj = standard_error
    psi_NHC_trends_max_mod[1, n, 0] = (10**3)*slope
    psi_NHC_trends_max_mod[1, n, 1] = (10**3)*standard_error_adj
    psi_NHC_trends_max_mod[1, n, 2] = n_eff

    slope, intercept, r_value, p_value, standard_error = stats.linregress(x_mod, psi_NHC_an_JRA3Q_reconstructed_max[n:])
    residuals = psi_NHC_an_JRA3Q_reconstructed_max[n:] - (intercept + slope * x_mod)
    if n_t_mod >= 4:
        r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
        n_eff = max(n_t_mod * (1 - r1) / (1 + r1), 3.0)
        standard_error_adj = standard_error * np.sqrt((n_t_mod - 2) / (n_eff - 2))
    else:
        n_eff = n_t_mod
        standard_error_adj = standard_error
    psi_NHC_trends_max_mod[2, n, 0] = (10**3)*slope
    psi_NHC_trends_max_mod[2, n, 1] = (10**3)*standard_error_adj
    psi_NHC_trends_max_mod[2, n, 2] = n_eff

    if n < (int(len(years)-1)-1):
        slope, intercept, r_value, p_value, standard_error = stats.linregress(x_JRA55_mod, psi_NHC_an_JRA55_reconstructed_max[n:])
        residuals = psi_NHC_an_JRA55_reconstructed_max[n:] - (intercept + slope * x_JRA55_mod)
        if n_t_JRA55_mod >= 4:
            r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
            n_eff = max(n_t_JRA55_mod * (1 - r1) / (1 + r1), 3.0)
            standard_error_adj = standard_error * np.sqrt((n_t_JRA55_mod - 2) / (n_eff - 2))
        else:
            n_eff = n_t_JRA55_mod
            standard_error_adj = standard_error
        psi_NHC_trends_max_mod[3, n, 0] = (10**3)*slope
        psi_NHC_trends_max_mod[3, n, 1] = (10**3)*standard_error_adj
        psi_NHC_trends_max_mod[3, n, 2] = n_eff

    slope, intercept, r_value, p_value, standard_error = stats.linregress(x_mod, psi_NHC_an_MERRA2_reconstructed_max[n:])
    residuals = psi_NHC_an_MERRA2_reconstructed_max[n:] - (intercept + slope * x_mod)
    if n_t_mod >= 4:
        r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
        n_eff = max(n_t_mod * (1 - r1) / (1 + r1), 3.0)
        standard_error_adj = standard_error * np.sqrt((n_t_mod - 2) / (n_eff - 2))
    else:
        n_eff = n_t_mod
        standard_error_adj = standard_error
    psi_NHC_trends_max_mod[4, n, 0] = (10**3)*slope
    psi_NHC_trends_max_mod[4, n, 1] = (10**3)*standard_error_adj
    psi_NHC_trends_max_mod[4, n, 2] = n_eff

    if n < (int(len(years)-1)-9):
        slope, intercept, r_value, p_value, standard_error = stats.linregress(x_NOAA_mod, psi_NHC_an_NOAA_reconstructed_max[n:])
        residuals = psi_NHC_an_NOAA_reconstructed_max[n:] - (intercept + slope * x_NOAA_mod)
        if n_t_NOAA_mod >= 4:
            r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
            n_eff = max(n_t_NOAA_mod * (1 - r1) / (1 + r1), 3.0)
            standard_error_adj = standard_error * np.sqrt((n_t_NOAA_mod - 2) / (n_eff - 2))
        else:
            n_eff = n_t_NOAA_mod
            standard_error_adj = standard_error
        psi_NHC_trends_max_mod[5, n, 0] = (10**3)*slope
        psi_NHC_trends_max_mod[5, n, 1] = (10**3)*standard_error_adj
        psi_NHC_trends_max_mod[5, n, 2] = n_eff

    slope, intercept, r_value, p_value, standard_error = stats.linregress(x_mod, psi_NHC_an_ERA5_original_max[n:])
    residuals = psi_NHC_an_ERA5_original_max[n:] - (intercept + slope * x_mod)
    if n_t_mod >= 4:
        r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
        n_eff = max(n_t_mod * (1 - r1) / (1 + r1), 3.0)
        standard_error_adj = standard_error * np.sqrt((n_t_mod - 2) / (n_eff - 2))
    else:
        n_eff = n_t_mod
        standard_error_adj = standard_error
    psi_NHC_trends_max_mod[6, n, 0] = (10**3)*slope
    psi_NHC_trends_max_mod[6, n, 1] = (10**3)*standard_error_adj
    psi_NHC_trends_max_mod[6, n, 2] = n_eff

    slope, intercept, r_value, p_value, standard_error = stats.linregress(x_mod, psi_NHC_an_JRA3Q_original_max[n:])
    residuals = psi_NHC_an_JRA3Q_original_max[n:] - (intercept + slope * x_mod)
    if n_t_mod >= 4:
        r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
        n_eff = max(n_t_mod * (1 - r1) / (1 + r1), 3.0)
        standard_error_adj = standard_error * np.sqrt((n_t_mod - 2) / (n_eff - 2))
    else:
        n_eff = n_t_mod
        standard_error_adj = standard_error
    psi_NHC_trends_max_mod[7, n, 0] = (10**3)*slope
    psi_NHC_trends_max_mod[7, n, 1] = (10**3)*standard_error_adj
    psi_NHC_trends_max_mod[7, n, 2] = n_eff

    if n < (int(len(years)-1)-1):
        slope, intercept, r_value, p_value, standard_error = stats.linregress(x_JRA55_mod, psi_NHC_an_JRA55_original_max[n:])
        residuals = psi_NHC_an_JRA55_original_max[n:] - (intercept + slope * x_JRA55_mod)
        if n_t_JRA55_mod >= 4:
            r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
            n_eff = max(n_t_JRA55_mod * (1 - r1) / (1 + r1), 3.0)
            standard_error_adj = standard_error * np.sqrt((n_t_JRA55_mod - 2) / (n_eff - 2))
        else:
            n_eff = n_t_JRA55_mod
            standard_error_adj = standard_error
        psi_NHC_trends_max_mod[8, n, 0] = (10**3)*slope
        psi_NHC_trends_max_mod[8, n, 1] = (10**3)*standard_error_adj
        psi_NHC_trends_max_mod[8, n, 2] = n_eff

    slope, intercept, r_value, p_value, standard_error = stats.linregress(x_mod, psi_NHC_an_MERRA2_original_max[n:])
    residuals = psi_NHC_an_MERRA2_original_max[n:] - (intercept + slope * x_mod)
    if n_t_mod >= 4:
        r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
        n_eff = max(n_t_mod * (1 - r1) / (1 + r1), 3.0)
        standard_error_adj = standard_error * np.sqrt((n_t_mod - 2) / (n_eff - 2))
    else:
        n_eff = n_t_mod
        standard_error_adj = standard_error
    psi_NHC_trends_max_mod[9, n, 0] = (10**3)*slope
    psi_NHC_trends_max_mod[9, n, 1] = (10**3)*standard_error_adj
    psi_NHC_trends_max_mod[9, n, 2] = n_eff

    if n < (int(len(years)-1)-9):
        slope, intercept, r_value, p_value, standard_error = stats.linregress(x_NOAA_mod, psi_NHC_an_NOAA_original_max[n:])
        residuals = psi_NHC_an_NOAA_original_max[n:] - (intercept + slope * x_NOAA_mod)
        if n_t_NOAA_mod >= 4:
            r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
            n_eff = max(n_t_NOAA_mod * (1 - r1) / (1 + r1), 3.0)
            standard_error_adj = standard_error * np.sqrt((n_t_NOAA_mod - 2) / (n_eff - 2))
        else:
            n_eff = n_t_NOAA_mod
            standard_error_adj = standard_error
        psi_NHC_trends_max_mod[10, n, 0] = (10**3)*slope
        psi_NHC_trends_max_mod[10, n, 1] = (10**3)*standard_error_adj
        psi_NHC_trends_max_mod[10, n, 2] = n_eff

print("trendi ERA5 ...")
print(psi_NHC_trends_max[6, :, 0])
print(psi_NHC_trends_max[6, :, 1])

data_type = ["obs.", "ERA5", "JRA-3Q", "JRA-55", "MERRA-2", "obs.", "NOAA"]# 20CRv3"]

X = np.arange(len(data_type))
print(X)
width = 0.4

fig = plt.figure(figsize=fig_size_3)
ax = fig.add_subplot(1,1,1)
ax.bar(X[0], psi_NHC_trends_reconstructed[1, 0], width, yerr=stats.t.ppf(0.975, psi_NHC_trends_reconstructed[1, 2] - 2)*psi_NHC_trends_reconstructed[1, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C1', edgecolor='black')
ax.bar(X[1], psi_NHC_trends_reconstructed[0, 0], width, yerr=stats.t.ppf(0.975, psi_NHC_trends_reconstructed[0, 2] - 2)*psi_NHC_trends_reconstructed[0, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C0', edgecolor='black')
ax.bar(X[2], psi_NHC_trends_reconstructed[2, 0], width, yerr=stats.t.ppf(0.975, psi_NHC_trends_reconstructed[2, 2] - 2)*psi_NHC_trends_reconstructed[2, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C3', edgecolor='black')
ax.bar(X[3], psi_NHC_trends_reconstructed[4, 0], width, yerr=stats.t.ppf(0.975, psi_NHC_trends_reconstructed[4, 2] - 2)*psi_NHC_trends_reconstructed[4, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C5', edgecolor='black')
ax.bar(X[4], psi_NHC_trends_reconstructed[6, 0], width, yerr=stats.t.ppf(0.975, psi_NHC_trends_reconstructed[6, 2] - 2)*psi_NHC_trends_reconstructed[6, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C6', edgecolor='black')
ax.bar(X[5], psi_NHC_trends_reconstructed[9, 0], width, yerr=stats.t.ppf(0.975, psi_NHC_trends_reconstructed[9, 2] - 2)*psi_NHC_trends_reconstructed[9, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C1', edgecolor='black')
ax.bar(X[6], psi_NHC_trends_reconstructed[8, 0], width, yerr=stats.t.ppf(0.975, psi_NHC_trends_reconstructed[8, 2] - 2)*psi_NHC_trends_reconstructed[8, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C2', edgecolor='black')
ax.axhline(c="k")
ax.axvline(x=0.5*(X[4]+X[5]), c="k", lw=2, ls='--')
axis_x = "Year"
axis_y = r"Trend of $\overline{\tilde\psi}$ [10$^8$ kg/s/year]"
title = r"\frac{d$\overline{\tilde\psi}$}{dt}"
ax.set_xlabel(axis_x)
ax.set_ylabel(axis_y)
ax.set_xlim([-0.5, 6.5])
ax.set_ylim([-5., 2.])
ax.set_xticks(np.linspace(0, 6, 7))
ax.set_xticklabels(data_type, ha='center')
ax.set_yticks(np.linspace(-5., 2., 8))
ax.set_yticks(np.linspace(-5., 2., 15), minor=True)
ax.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.2)
plt.tight_layout()
fig.savefig(directory_name+"/streamfunction_analysis_observations_trend_1980_2024_NHC_reconstructed_modified.pdf", dpi=300)

data_type = ["obs.", "ERA5 bg.", "ERA5 an.", "ERA5 an. inc."]

X = np.arange(len(data_type))
print(X)
width = 0.4

fig = plt.figure(figsize=fig_size_3)
ax = fig.add_subplot(1,1,1)
ax.bar(X[0], psi_NHC_trends_reconstructed[1, 0], width, yerr=stats.t.ppf(0.975, psi_NHC_trends_reconstructed[1, 2] - 2)*psi_NHC_trends_reconstructed[1, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C1', edgecolor='black')
ax.bar(X[1], (10**3)*slope_bg_MAE, width, yerr=(10**3)*stats.t.ppf(0.975, n_eff_bg_MAE - 2)*standard_error_bg_MAE_adj, error_kw=dict(lw=2., capsize=4, capthick=2.), color='C8', edgecolor='black')
ax.bar(X[2], psi_NHC_trends_reconstructed[0, 0], width, yerr=stats.t.ppf(0.975, psi_NHC_trends_reconstructed[0, 2] - 2)*psi_NHC_trends_reconstructed[0, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C0', edgecolor='black')
ax.bar(X[3], (10**3)*slope_ai_MAE, width, yerr=(10**3)*stats.t.ppf(0.975, n_eff_ai_MAE - 2)*standard_error_ai_MAE_adj, error_kw=dict(lw=2., capsize=4, capthick=2.), color='C4', edgecolor='black')
ax.axhline(c="k")
axis_x = "Year"
axis_y = r"Trend of $\overline{\tilde\psi}$ [10$^8$ kg/s/year]"
title = "ERA5"
ax.set_xlabel(axis_x)
ax.set_ylabel(axis_y)
ax.set_xlim([-0.5, 3.5])
ax.set_ylim([-5., 2.])
ax.set_xticks(np.linspace(0, 3, 4))
ax.set_xticklabels(data_type, ha='center')
ax.set_yticks(np.linspace(-5., 2., 8))
ax.set_yticks(np.linspace(-5., 2., 15), minor=True)
ax.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.2)
plt.tight_layout()
fig.savefig(directory_name+"/streamfunction_ERA5_analysis_observations_trend_1980_2024_NHC_reconstructed_modified.pdf", dpi=300)

np.save(directory_name+"/streamfunction_trends_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+version+".npy", psi_NHC_trends_reconstructed)

np.save(directory_name+"/streamfunction_trends_1980_2024_NHC_max_500hPa_reconstructed_"+reanalysis_mapping+"_v"+version+".npy", psi_NHC_max_500hPa_trends_reconstructed)
np.save(directory_name+"/streamfunction_trends_1980_2024_NHC_max_reconstructed_"+reanalysis_mapping+"_v"+version+".npy", psi_NHC_max_trends_reconstructed)

np.save(directory_name+"/streamfunction_ERA5_background_trend_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+version+".npy", slope_bg_MAE)
np.save(directory_name+"/streamfunction_ERA5_background_trend_error_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+version+".npy", standard_error_bg_MAE_adj)
np.save(directory_name+"/streamfunction_ERA5_background_trend_neff_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+version+".npy", n_eff_bg_MAE)
np.save(directory_name+"/streamfunction_ERA5_analysis_increments_trend_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+version+".npy", slope_ai_MAE)
np.save(directory_name+"/streamfunction_ERA5_analysis_increments_trend_error_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+version+".npy", standard_error_ai_MAE_adj)
np.save(directory_name+"/streamfunction_ERA5_analysis_increments_trend_neff_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+version+".npy", n_eff_ai_MAE)
np.save(directory_name+"/streamfunction_ERA5_background_trend_1980_2024_NHC_max_500hPa_reconstructed_"+reanalysis_mapping+"_v"+version+".npy", slope_bg_max_500hPa_MAE)
np.save(directory_name+"/streamfunction_ERA5_background_trend_error_1980_2024_NHC_max_500hPa_reconstructed_"+reanalysis_mapping+"_v"+version+".npy", standard_error_bg_max_500hPa_MAE_adj)
np.save(directory_name+"/streamfunction_ERA5_background_trend_neff_1980_2024_NHC_max_500hPa_reconstructed_"+reanalysis_mapping+"_v"+version+".npy", n_eff_bg_max_500hPa_MAE)
np.save(directory_name+"/streamfunction_ERA5_analysis_increments_trend_1980_2024_NHC_max_500hPa_reconstructed_"+reanalysis_mapping+"_v"+version+".npy", slope_ai_max_500hPa_MAE)
np.save(directory_name+"/streamfunction_ERA5_analysis_increments_trend_error_1980_2024_NHC_max_500hPa_reconstructed_"+reanalysis_mapping+"_v"+version+".npy", standard_error_ai_max_500hPa_MAE_adj)
np.save(directory_name+"/streamfunction_ERA5_analysis_increments_trend_neff_1980_2024_NHC_max_500hPa_reconstructed_"+reanalysis_mapping+"_v"+version+".npy", n_eff_ai_max_500hPa_MAE)
np.save(directory_name+"/streamfunction_ERA5_background_trend_1980_2024_NHC_max_reconstructed_"+reanalysis_mapping+"_v"+version+".npy", slope_bg_max_MAE)
np.save(directory_name+"/streamfunction_ERA5_background_trend_error_1980_2024_NHC_max_reconstructed_"+reanalysis_mapping+"_v"+version+".npy", standard_error_bg_max_MAE_adj)
np.save(directory_name+"/streamfunction_ERA5_background_trend_neff_1980_2024_NHC_max_reconstructed_"+reanalysis_mapping+"_v"+version+".npy", n_eff_bg_max_MAE)
np.save(directory_name+"/streamfunction_ERA5_analysis_increments_trend_1980_2024_NHC_max_reconstructed_"+reanalysis_mapping+"_v"+version+".npy", slope_ai_max_MAE)
np.save(directory_name+"/streamfunction_ERA5_analysis_increments_trend_error_1980_2024_NHC_max_reconstructed_"+reanalysis_mapping+"_v"+version+".npy", standard_error_ai_max_MAE_adj)
np.save(directory_name+"/streamfunction_ERA5_analysis_increments_trend_neff_1980_2024_NHC_max_reconstructed_"+reanalysis_mapping+"_v"+version+".npy", n_eff_ai_max_MAE)

data_type = ["ERA5", "JRA-3Q", "JRA-55", "MERRA-2", "NOAA"]# 20CRv3"]

X = np.arange(len(data_type))
print(X)
width = 0.4

fig = plt.figure(figsize=fig_size_3)
ax = fig.add_subplot(1,1,1)
ax.bar(X[0], psi_NHC_trends_original[1, 0], width, yerr=stats.t.ppf(0.975, psi_NHC_trends_original[1, 2] - 2)*psi_NHC_trends_original[1, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C0', edgecolor='black')
ax.bar(X[1], psi_NHC_trends_original[3, 0], width, yerr=stats.t.ppf(0.975, psi_NHC_trends_original[3, 2] - 2)*psi_NHC_trends_original[3, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C3', edgecolor='black')
ax.bar(X[2], psi_NHC_trends_original[5, 0], width, yerr=stats.t.ppf(0.975, psi_NHC_trends_original[5, 2] - 2)*psi_NHC_trends_original[5, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C5', edgecolor='black')
ax.bar(X[3], psi_NHC_trends_original[7, 0], width, yerr=stats.t.ppf(0.975, psi_NHC_trends_original[7, 2] - 2)*psi_NHC_trends_original[7, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C6', edgecolor='black')
ax.bar(X[4], psi_NHC_trends_original[9, 0], width, yerr=stats.t.ppf(0.975, psi_NHC_trends_original[9, 2] - 2)*psi_NHC_trends_original[9, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C2', edgecolor='black')
ax.axhline(c="k")
ax.axvline(x=0.5*(X[3]+X[4]), c="k", lw=2, ls='--')
axis_x = "Year"
axis_y = r"Trend of $\overline{\tilde\psi}$ [10$^8$ kg/s/year]"
title = "original"
ax.set_xlabel(axis_x)
ax.set_ylabel(axis_y)
ax.set_xlim([-0.5, 4.5])
ax.set_ylim([-2., 3.])
ax.set_xticks(np.linspace(0, 4, 5))
ax.set_xticklabels(data_type, ha='center')
ax.set_yticks(np.linspace(-2., 3., 6))
ax.set_yticks(np.linspace(-2., 3., 11), minor=True)
ax.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.2)
plt.tight_layout()
fig.savefig(directory_name+"/streamfunction_analysis_trend_1980_2024_NHC_original_modified.pdf", dpi=300)

data_type = ["ERA5 bg.", "ERA5 an.", "ERA5 an. inc."]

X = np.arange(len(data_type))
print(X)
width = 0.4

fig = plt.figure(figsize=fig_size_3)
ax = fig.add_subplot(1,1,1)
ax.bar(X[0], (10**3)*slope_bg, width, yerr=(10**3)*stats.t.ppf(0.975, n_eff_bg - 2)*standard_error_bg_adj, error_kw=dict(lw=2., capsize=4, capthick=2.), color='C8', edgecolor='black')
ax.bar(X[1], psi_NHC_trends_original[1, 0], width, yerr=stats.t.ppf(0.975, psi_NHC_trends_original[1, 2] - 2)*psi_NHC_trends_original[1, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C0', edgecolor='black')
ax.bar(X[2], (10**3)*slope_ai, width, yerr=(10**3)*stats.t.ppf(0.975, n_eff_ai - 2)*standard_error_ai_adj, error_kw=dict(lw=2., capsize=4, capthick=2.), color='C4', edgecolor='black')
ax.axhline(c="k")
axis_x = "Year"
axis_y = r"Trend of $\overline{\tilde\psi}$ [10$^8$ kg/s/year]"
title = "original"
ax.set_xlabel(axis_x)
ax.set_ylabel(axis_y)
ax.set_xlim([-0.5, 2.5])
ax.set_ylim([-5., 2.])
ax.set_xticks(np.linspace(0, 2, 3))
ax.set_xticklabels(data_type, ha='center')
ax.set_yticks(np.linspace(-5., 2., 8))
ax.set_yticks(np.linspace(-5., 2., 15), minor=True)
ax.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.2)
plt.tight_layout()
fig.savefig(directory_name+"/streamfunction_ERA5_analysis_trend_1980_2024_NHC_original_modified.pdf", dpi=300)

data_type = ["MAE recon.", "original"]

X = np.arange(len(data_type))
print(X)
width = 0.4

fig = plt.figure(figsize=fig_size_3)
ax = fig.add_subplot(1,1,1)
ax.bar(X[0], (10**3)*slope_ai_MAE, width, yerr=(10**3)*stats.t.ppf(0.975, n_eff_ai_MAE - 2)*standard_error_ai_MAE_adj, error_kw=dict(lw=2., capsize=4, capthick=2.), color='C4', edgecolor='black')
ax.bar(X[1], (10**3)*slope_ai, width, yerr=(10**3)*stats.t.ppf(0.975, n_eff_ai - 2)*standard_error_ai_adj, error_kw=dict(lw=2., capsize=4, capthick=2.), color='C4', edgecolor='black')
ax.axhline(c="k")
axis_x = "Year"
axis_y = r"Trend of $\overline{\tilde\psi}$ [10$^8$ kg/s/year]"
title = "original"
ax.set_xlabel(axis_x)
ax.set_ylabel(axis_y)
ax.set_xlim([-0.5, 1.5])
ax.set_ylim([-2., 1.])
ax.set_xticks(np.linspace(0, 1, 2))
ax.set_xticklabels(data_type, ha='center')
ax.set_yticks(np.linspace(-2., 1., 4))
ax.set_yticks(np.linspace(-2., 1., 7), minor=True)
ax.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.2)
plt.tight_layout()
fig.savefig(directory_name+"/streamfunction_ERA5_analysis_increments_trend_1980_2024_NHC_reconstructed_original_modified.pdf", dpi=300)

data_type = ["obs.", "ERA5", "JRA-3Q", r"$^*$JRA-55", "MERRA-2", "obs.", "NOAA"]# 20CRv3"]

X = np.arange(len(data_type))
print(X)
width = 0.4

fig = plt.figure(figsize=fig_size_3)
ax = fig.add_subplot(1,1,1)
ax.bar(X[0], psi_NHC_max_500hPa_trends_reconstructed[1, 0], width, yerr=stats.t.ppf(0.975, psi_NHC_max_500hPa_trends_reconstructed[1, 2] - 2)*psi_NHC_max_500hPa_trends_reconstructed[1, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C1', edgecolor='black')
ax.bar(X[1], psi_NHC_max_500hPa_trends_reconstructed[0, 0], width, yerr=stats.t.ppf(0.975, psi_NHC_max_500hPa_trends_reconstructed[0, 2] - 2)*psi_NHC_max_500hPa_trends_reconstructed[0, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C0', edgecolor='black')
ax.bar(X[2], psi_NHC_max_500hPa_trends_reconstructed[2, 0], width, yerr=stats.t.ppf(0.975, psi_NHC_max_500hPa_trends_reconstructed[2, 2] - 2)*psi_NHC_max_500hPa_trends_reconstructed[2, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C3', edgecolor='black')
ax.bar(X[3], psi_NHC_max_500hPa_trends_reconstructed[4, 0], width, yerr=stats.t.ppf(0.975, psi_NHC_max_500hPa_trends_reconstructed[4, 2] - 2)*psi_NHC_max_500hPa_trends_reconstructed[4, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C5', edgecolor='black')
ax.bar(X[4], psi_NHC_max_500hPa_trends_reconstructed[6, 0], width, yerr=stats.t.ppf(0.975, psi_NHC_max_500hPa_trends_reconstructed[6, 2] - 2)*psi_NHC_max_500hPa_trends_reconstructed[6, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C6', edgecolor='black')
ax.bar(X[5], psi_NHC_max_500hPa_trends_reconstructed[9, 0], width, yerr=stats.t.ppf(0.975, psi_NHC_max_500hPa_trends_reconstructed[9, 2] - 2)*psi_NHC_max_500hPa_trends_reconstructed[9, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C1', edgecolor='black')
ax.bar(X[6], psi_NHC_max_500hPa_trends_reconstructed[8, 0], width, yerr=stats.t.ppf(0.975, psi_NHC_max_500hPa_trends_reconstructed[8, 2] - 2)*psi_NHC_max_500hPa_trends_reconstructed[8, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C2', edgecolor='black')
ax.axhline(c="k")
ax.axvline(x=0.5*(X[4]+X[5]), c="k", lw=2, ls='--')
axis_x = "Year"
axis_y = r"Trend of $\psi_{max}^{500 hPa}$ [10$^8$ kg/s/year]"
title = r"\frac{d$\psi_{max}^{500 hPa}$}{dt}"
ax.set_xlabel(axis_x)
ax.set_ylabel(axis_y)
ax.set_xlim([-0.5, 6.5])
ax.set_ylim([-5., 1.])
ax.set_xticks(np.linspace(0, 6, 7))
ax.set_xticklabels(data_type, ha='center')
ax.set_yticks(np.linspace(-5., 1., 7))
ax.set_yticks(np.linspace(-5., 1., 13), minor=True)
ax.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.2)
plt.tight_layout()
fig.savefig(directory_name+"/streamfunction_analysis_observations_trend_1980_2024_NHC_reconstructed_500hPa.pdf", dpi=300)

fig = plt.figure(figsize=fig_size_3)
ax = fig.add_subplot(1,1,1)
ax.bar(X[0], psi_NHC_max_trends_reconstructed[1, 0], width, yerr=stats.t.ppf(0.975, psi_NHC_max_trends_reconstructed[1, 2] - 2)*psi_NHC_max_trends_reconstructed[1, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C1', edgecolor='black')
ax.bar(X[1], psi_NHC_max_trends_reconstructed[0, 0], width, yerr=stats.t.ppf(0.975, psi_NHC_max_trends_reconstructed[0, 2] - 2)*psi_NHC_max_trends_reconstructed[0, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C0', edgecolor='black')
ax.bar(X[2], psi_NHC_max_trends_reconstructed[2, 0], width, yerr=stats.t.ppf(0.975, psi_NHC_max_trends_reconstructed[2, 2] - 2)*psi_NHC_max_trends_reconstructed[2, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C3', edgecolor='black')
ax.bar(X[3], psi_NHC_max_trends_reconstructed[4, 0], width, yerr=stats.t.ppf(0.975, psi_NHC_max_trends_reconstructed[4, 2] - 2)*psi_NHC_max_trends_reconstructed[4, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C5', edgecolor='black')
ax.bar(X[4], psi_NHC_max_trends_reconstructed[6, 0], width, yerr=stats.t.ppf(0.975, psi_NHC_max_trends_reconstructed[6, 2] - 2)*psi_NHC_max_trends_reconstructed[6, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C6', edgecolor='black')
ax.bar(X[5], psi_NHC_max_trends_reconstructed[9, 0], width, yerr=stats.t.ppf(0.975, psi_NHC_max_trends_reconstructed[9, 2] - 2)*psi_NHC_max_trends_reconstructed[9, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C1', edgecolor='black')
ax.bar(X[6], psi_NHC_max_trends_reconstructed[8, 0], width, yerr=stats.t.ppf(0.975, psi_NHC_max_trends_reconstructed[8, 2] - 2)*psi_NHC_max_trends_reconstructed[8, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C2', edgecolor='black')
ax.axhline(c="k")
ax.axvline(x=0.5*(X[4]+X[5]), c="k", lw=2, ls='--')
axis_x = "Year"
axis_y = r"Trend of $\psi_{max}$ [10$^8$ kg/s/year]"
title = r"\frac{d$\psi_{max}$}{dt}"
ax.set_xlabel(axis_x)
ax.set_ylabel(axis_y)
ax.set_xlim([-0.5, 6.5])
ax.set_ylim([-5., 1.])
ax.set_xticks(np.linspace(0, 6, 7))
ax.set_xticklabels(data_type, ha='center')
ax.set_yticks(np.linspace(-5., 1., 7))
ax.set_yticks(np.linspace(-5., 1., 13), minor=True)
ax.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.2)
plt.tight_layout()
fig.savefig(directory_name+"/streamfunction_analysis_observations_trend_1980_2024_NHC_reconstructed_max.pdf", dpi=300)

data_type = ["ERA5", "JRA-3Q", r"$^*$JRA-55", "MERRA-2", "NOAA"]# 20CRv3"]

X = np.arange(len(data_type))
print(X)
width = 0.4

fig = plt.figure(figsize=fig_size_3)
ax = fig.add_subplot(1,1,1)
ax.bar(X[0], psi_NHC_max_500hPa_trends_original[1, 0], width, yerr=psi_NHC_max_500hPa_trends_original[1, 1], error_kw=dict(lw=2.5, capsize=6, capthick=2.5), color='C0', edgecolor='black')
ax.bar(X[1], psi_NHC_max_500hPa_trends_original[3, 0], width, yerr=psi_NHC_max_500hPa_trends_original[3, 1], error_kw=dict(lw=2.5, capsize=6, capthick=2.5), color='C3', edgecolor='black')
ax.bar(X[2], psi_NHC_max_500hPa_trends_original[5, 0], width, yerr=psi_NHC_max_500hPa_trends_original[5, 1], error_kw=dict(lw=2.5, capsize=6, capthick=2.5), color='C5', edgecolor='black')
ax.bar(X[3], psi_NHC_max_500hPa_trends_original[7, 0], width, yerr=psi_NHC_max_500hPa_trends_original[7, 1], error_kw=dict(lw=2.5, capsize=6, capthick=2.5), color='C6', edgecolor='black')
ax.bar(X[4], psi_NHC_max_500hPa_trends_original[9, 0], width, yerr=psi_NHC_max_500hPa_trends_original[9, 1], error_kw=dict(lw=2.5, capsize=6, capthick=2.5), color='C2', edgecolor='black')
ax.axhline(c="k")
ax.axvline(x=0.5*(X[3]+X[4]), c="k", lw=2, ls='--')
axis_x = "Year"
axis_y = r"Trend of $\psi_{max}^{500 hPa}$ [10$^8$ kg/s/year]"
title = "original"
ax.set_xlabel(axis_x)
ax.set_ylabel(axis_y)
ax.set_xlim([-0.5, 4.5])
ax.set_ylim([-2., 3.])
ax.set_xticks(np.linspace(0, 4, 5))
ax.set_xticklabels(data_type, ha='center')
ax.set_yticks(np.linspace(-2., 3., 6))
ax.set_yticks(np.linspace(-2., 3., 11), minor=True)
ax.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.2)
plt.tight_layout()
fig.savefig(directory_name+"/streamfunction_analysis_trend_1980_2024_NHC_original_500hPa.pdf", dpi=300)

fig = plt.figure(figsize=fig_size_3)
ax = fig.add_subplot(1,1,1)
ax.bar(X[0], psi_NHC_max_trends_original[1, 0], width, yerr=psi_NHC_max_trends_original[1, 1], error_kw=dict(lw=2.5, capsize=6, capthick=2.5), color='C0', edgecolor='black')
ax.bar(X[1], psi_NHC_max_trends_original[3, 0], width, yerr=psi_NHC_max_trends_original[3, 1], error_kw=dict(lw=2.5, capsize=6, capthick=2.5), color='C3', edgecolor='black')
ax.bar(X[2], psi_NHC_max_trends_original[5, 0], width, yerr=psi_NHC_max_trends_original[5, 1], error_kw=dict(lw=2.5, capsize=6, capthick=2.5), color='C5', edgecolor='black')
ax.bar(X[3], psi_NHC_max_trends_original[7, 0], width, yerr=psi_NHC_max_trends_original[7, 1], error_kw=dict(lw=2.5, capsize=6, capthick=2.5), color='C6', edgecolor='black')
ax.bar(X[4], psi_NHC_max_trends_original[9, 0], width, yerr=psi_NHC_max_trends_original[9, 1], error_kw=dict(lw=2.5, capsize=6, capthick=2.5), color='C2', edgecolor='black')
ax.axhline(c="k")
ax.axvline(x=0.5*(X[3]+X[4]), c="k", lw=2, ls='--')
axis_x = "Year"
axis_y = r"Trend of $\psi_{max}$ [10$^8$ kg/s/year]"
title = "original"
ax.set_xlabel(axis_x)
ax.set_ylabel(axis_y)
ax.set_xlim([-0.5, 4.5])
ax.set_ylim([-2., 3.])
ax.set_xticks(np.linspace(0, 4, 5))
ax.set_xticklabels(data_type, ha='center')
ax.set_yticks(np.linspace(-2., 3., 6))
ax.set_yticks(np.linspace(-2., 3., 11), minor=True)
ax.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.2)
plt.tight_layout()
fig.savefig(directory_name+"/streamfunction_analysis_trend_1980_2024_NHC_original_max.pdf", dpi=300)

data_type = ["obs.", "ERA5 MAE", "JRA-3Q MAE", "JRA-55 MAE", "MERRA-2 MAE", "NOAA MAE", "ERA5", "JRA-3Q", "JRA-55", "MERRA-2", "NOAA"]

year_cut = 20

fig = plt.figure(figsize=(6 * 2 * 0.85, 4 * 5.5 * 0.85))
fig_axes = fig.subplots(11, 1, sharex=True)
for i, ax in enumerate(fig_axes):
    if i % 5 == 0 and i != 0:
        ax.plot(years[year_cut:-9], psi_NHC_trends[i, year_cut-1:-9, 0], color='k', linestyle='-', linewidth=1.5, marker='o', markersize=3, clip_on=False, zorder=12, label=data_type[i])
        ax.fill_between(years[year_cut:-9], psi_NHC_trends[i, year_cut-1:-9, 0]-psi_NHC_trends[i, year_cut-1:-9, 1], psi_NHC_trends[i, year_cut-1:-9, 0]+psi_NHC_trends[i, year_cut-1:-9, 1], facecolor='k', linestyle='-', linewidth=1.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.2)
        ax.fill_between(years[year_cut:-9], psi_NHC_trends[i, year_cut-1:-9, 0]-psi_NHC_trends[i, year_cut-1:-9, 1], psi_NHC_trends[i, year_cut-1:-9, 0]+psi_NHC_trends[i, year_cut-1:-9, 1], facecolor='none', hatch='..', edgecolor='k', linewidth=0.2, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.2)
        ax.axhline(c="k", zorder=-1)
        ax.axvline(c="k", zorder=-1)
        ax.legend(loc="upper right").set_zorder(100)
        ax.set_xlim([1999, 2025])
        ax.set_ylim(-9, 9)
        ax.set_xticks(np.linspace(2000, 2020, 5))
        ax.set_xticks(np.linspace(2000, 2024, 25), minor=True)
        ax.set_yticks(np.linspace(-9, 9, 3))
        ax.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    elif i % 5 == 3 and i != 0:
        ax.plot(years[year_cut:-1], psi_NHC_trends[i, year_cut-1:-1, 0], color='k', linestyle='-', linewidth=1.5, marker='o', markersize=3, clip_on=False, zorder=12, label=data_type[i])
        ax.fill_between(years[year_cut:-1], psi_NHC_trends[i, year_cut-1:-1, 0]-psi_NHC_trends[i, year_cut-1:-1, 1], psi_NHC_trends[i, year_cut-1:-1, 0]+psi_NHC_trends[i, year_cut-1:-1, 1], facecolor='k', linestyle='-', linewidth=1.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.2)
        ax.fill_between(years[year_cut:-1], psi_NHC_trends[i, year_cut-1:-1, 0]-psi_NHC_trends[i, year_cut-1:-1, 1], psi_NHC_trends[i, year_cut-1:-1, 0]+psi_NHC_trends[i, year_cut-1:-1, 1], facecolor='none', hatch='..', edgecolor='k', linewidth=0.2, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.2)
        ax.axhline(c="k", zorder=-1)
        ax.axvline(c="k", zorder=-1)
        if i == 8:
            ax.legend(loc="lower right").set_zorder(100)
        else:
            ax.legend(loc="upper right").set_zorder(100)
        ax.set_xlim([1999, 2025])
        ax.set_ylim(-9, 9)
        ax.set_xticks(np.linspace(2000, 2020, 5))
        ax.set_xticks(np.linspace(2000, 2024, 25), minor=True)
        ax.set_yticks(np.linspace(-9, 9, 3))
        ax.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    else:
        ax.plot(years[year_cut:], psi_NHC_trends[i, year_cut-1:, 0], color='k', linestyle='-', linewidth=1.5, marker='o', markersize=3, clip_on=False, zorder=12, label=data_type[i])
        ax.fill_between(years[year_cut:], psi_NHC_trends[i, year_cut-1:, 0]-psi_NHC_trends[i, year_cut-1:, 1], psi_NHC_trends[i, year_cut-1:, 0]+psi_NHC_trends[i, year_cut-1:, 1], facecolor='k', linestyle='-', linewidth=1.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.2)
        ax.fill_between(years[year_cut:], psi_NHC_trends[i, year_cut-1:, 0]-psi_NHC_trends[i, year_cut-1:, 1], psi_NHC_trends[i, year_cut-1:, 0]+psi_NHC_trends[i, year_cut-1:, 1], facecolor='none', hatch='..', edgecolor='k', linewidth=0.2, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.2)
        ax.axhline(c="k", zorder=-1)
        ax.axvline(c="k", zorder=-1)
        if i == 7 or i == 9:
            ax.legend(loc="lower right").set_zorder(100)
        else:
            ax.legend(loc="upper right").set_zorder(100)
        ax.set_xlim([1999, 2025])
        ax.set_ylim(-9, 9)
        ax.set_xticks(np.linspace(2000, 2020, 5))
        ax.set_xticks(np.linspace(2000, 2024, 25), minor=True)
        ax.set_yticks(np.linspace(-9, 9, 3))
        ax.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
axis_x = "Trend end year"
axis_y = r"Trend of $\overline{\tilde\psi}$ [10$^8$ kg/s/year]"
fig.supxlabel(axis_x)
fig.supylabel(axis_y)
fig.tight_layout()
fig.savefig(directory_name+"/streamfunction_analysis_observations_trend_1980_2024_NHC_reconstructed_original_space_modified_mod.pdf", dpi=300)
title = r"Trend of $\overline{\tilde\psi}$, NHC"
fig.suptitle(title, y=1.02)
fig.tight_layout()
fig.savefig(directory_name+"/streamfunction_analysis_observations_trend_1980_2024_NHC_reconstructed_original_space_modified.pdf", dpi=300)

np.save(directory_name+"/streamfunction_trends_1980_2024_NHC_reconstructed_original_space_"+reanalysis_mapping+"_v"+version+".npy", psi_NHC_trends)
np.save(directory_name+"/streamfunction_trends_1980_2024_NHC_max_500hPa_reconstructed_original_space_"+reanalysis_mapping+"_v"+version+".npy", psi_NHC_trends_max_500hPa)
np.save(directory_name+"/streamfunction_trends_1980_2024_NHC_max_reconstructed_original_space_"+reanalysis_mapping+"_v"+version+".npy", psi_NHC_trends_max)
np.save(directory_name+"/streamfunction_trends_1980_2024_NHC_reconstructed_original_space_mod_"+reanalysis_mapping+"_v"+version+".npy", psi_NHC_trends_mod)
np.save(directory_name+"/streamfunction_trends_1980_2024_NHC_max_500hPa_reconstructed_original_space_mod_"+reanalysis_mapping+"_v"+version+".npy", psi_NHC_trends_max_500hPa_mod)
np.save(directory_name+"/streamfunction_trends_1980_2024_NHC_max_reconstructed_original_space_mod_"+reanalysis_mapping+"_v"+version+".npy", psi_NHC_trends_max_mod)

print("preparing text file with specific data, "+ctime())

# averaged NHC meridional wind value
print("averaged NHC meridional wind value: ", sum(meridional_wind_ERA5_an_1980_2024_original_NHC_averaged), sum(meridional_wind_JRA3Q_an_1980_2024_original_NHC_averaged), sum(meridional_wind_JRA55_an_1980_2023_original_NHC_averaged), sum(meridional_wind_MERRA2_an_1980_2024_original_NHC_averaged), sum(meridional_wind_NOAA_an_1980_2015_original_NHC_averaged))

mer_wind_variation_max = max(abs(sum(meridional_wind_ERA5_an_1980_2024_original_NHC_averaged)), abs(sum(meridional_wind_JRA3Q_an_1980_2024_original_NHC_averaged)), abs(sum(meridional_wind_JRA55_an_1980_2023_original_NHC_averaged)), abs(sum(meridional_wind_MERRA2_an_1980_2024_original_NHC_averaged)), abs(sum(meridional_wind_NOAA_an_1980_2015_original_NHC_averaged)))

print(meridional_wind_ERA5_an_1980_2024_original_NHC_averaged, sum(meridional_wind_ERA5_an_1980_2024_original_NHC_averaged))
print(meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged, sum(meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged))
print(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged, sum(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged))

# averaged absolute difference of NHC meridional wind reconstruction relative to original space
meridional_wind_ERA5_an_1980_2024_original_NHC_averaged_difference_ERA5 = meridional_wind_ERA5_an_1980_2024_original_NHC_averaged - meridional_wind_ERA5_an_1980_2024_original_NHC_averaged
meridional_wind_JRA3Q_an_1980_2024_original_NHC_averaged_difference_ERA5 = meridional_wind_JRA3Q_an_1980_2024_original_NHC_averaged - meridional_wind_ERA5_an_1980_2024_original_NHC_averaged
meridional_wind_JRA55_an_1980_2023_original_NHC_averaged_difference_ERA5 = meridional_wind_JRA55_an_1980_2023_original_NHC_averaged - meridional_wind_ERA5_an_1980_2024_original_NHC_averaged
meridional_wind_MERRA2_an_1980_2024_original_NHC_averaged_difference_ERA5 = meridional_wind_MERRA2_an_1980_2024_original_NHC_averaged - meridional_wind_ERA5_an_1980_2024_original_NHC_averaged
meridional_wind_NOAA_an_1980_2015_original_NHC_averaged_difference_ERA5 = meridional_wind_NOAA_an_1980_2015_original_NHC_averaged - meridional_wind_ERA5_an_1980_2024_original_NHC_averaged

meridional_wind_ERA5_an_1980_2024_original_NHC_averaged_difference_JRA3Q = meridional_wind_ERA5_an_1980_2024_original_NHC_averaged - meridional_wind_JRA3Q_an_1980_2024_original_NHC_averaged
meridional_wind_JRA3Q_an_1980_2024_original_NHC_averaged_difference_JRA3Q = meridional_wind_JRA3Q_an_1980_2024_original_NHC_averaged - meridional_wind_JRA3Q_an_1980_2024_original_NHC_averaged
meridional_wind_JRA55_an_1980_2023_original_NHC_averaged_difference_JRA3Q = meridional_wind_JRA55_an_1980_2023_original_NHC_averaged - meridional_wind_JRA3Q_an_1980_2024_original_NHC_averaged
meridional_wind_MERRA2_an_1980_2024_original_NHC_averaged_difference_JRA3Q = meridional_wind_MERRA2_an_1980_2024_original_NHC_averaged - meridional_wind_JRA3Q_an_1980_2024_original_NHC_averaged
meridional_wind_NOAA_an_1980_2015_original_NHC_averaged_difference_JRA3Q = meridional_wind_NOAA_an_1980_2015_original_NHC_averaged - meridional_wind_JRA3Q_an_1980_2024_original_NHC_averaged

meridional_wind_ERA5_an_1980_2024_original_NHC_averaged_difference_JRA55 = meridional_wind_ERA5_an_1980_2024_original_NHC_averaged - meridional_wind_JRA55_an_1980_2023_original_NHC_averaged
meridional_wind_JRA3Q_an_1980_2024_original_NHC_averaged_difference_JRA55 = meridional_wind_JRA3Q_an_1980_2024_original_NHC_averaged - meridional_wind_JRA55_an_1980_2023_original_NHC_averaged
meridional_wind_JRA55_an_1980_2023_original_NHC_averaged_difference_JRA55 = meridional_wind_JRA55_an_1980_2023_original_NHC_averaged - meridional_wind_JRA55_an_1980_2023_original_NHC_averaged
meridional_wind_MERRA2_an_1980_2024_original_NHC_averaged_difference_JRA55 = meridional_wind_MERRA2_an_1980_2024_original_NHC_averaged - meridional_wind_JRA55_an_1980_2023_original_NHC_averaged
meridional_wind_NOAA_an_1980_2015_original_NHC_averaged_difference_JRA55 = meridional_wind_NOAA_an_1980_2015_original_NHC_averaged - meridional_wind_JRA55_an_1980_2023_original_NHC_averaged

meridional_wind_ERA5_an_1980_2024_original_NHC_averaged_difference_MERRA2 = meridional_wind_ERA5_an_1980_2024_original_NHC_averaged - meridional_wind_MERRA2_an_1980_2024_original_NHC_averaged
meridional_wind_JRA3Q_an_1980_2024_original_NHC_averaged_difference_MERRA2 = meridional_wind_JRA3Q_an_1980_2024_original_NHC_averaged - meridional_wind_MERRA2_an_1980_2024_original_NHC_averaged
meridional_wind_JRA55_an_1980_2023_original_NHC_averaged_difference_MERRA2 = meridional_wind_JRA55_an_1980_2023_original_NHC_averaged - meridional_wind_MERRA2_an_1980_2024_original_NHC_averaged
meridional_wind_MERRA2_an_1980_2024_original_NHC_averaged_difference_MERRA2 = meridional_wind_MERRA2_an_1980_2024_original_NHC_averaged - meridional_wind_MERRA2_an_1980_2024_original_NHC_averaged
meridional_wind_NOAA_an_1980_2015_original_NHC_averaged_difference_MERRA2 = meridional_wind_NOAA_an_1980_2015_original_NHC_averaged - meridional_wind_MERRA2_an_1980_2024_original_NHC_averaged

meridional_wind_ERA5_an_1980_2024_original_NHC_averaged_difference_NOAA = meridional_wind_ERA5_an_1980_2024_original_NHC_averaged - meridional_wind_NOAA_an_1980_2015_original_NHC_averaged
meridional_wind_JRA3Q_an_1980_2024_original_NHC_averaged_difference_NOAA = meridional_wind_JRA3Q_an_1980_2024_original_NHC_averaged - meridional_wind_NOAA_an_1980_2015_original_NHC_averaged
meridional_wind_JRA55_an_1980_2023_original_NHC_averaged_difference_NOAA = meridional_wind_JRA55_an_1980_2023_original_NHC_averaged - meridional_wind_NOAA_an_1980_2015_original_NHC_averaged
meridional_wind_MERRA2_an_1980_2024_original_NHC_averaged_difference_NOAA = meridional_wind_MERRA2_an_1980_2024_original_NHC_averaged - meridional_wind_NOAA_an_1980_2015_original_NHC_averaged
meridional_wind_NOAA_an_1980_2015_original_NHC_averaged_difference_NOAA = meridional_wind_NOAA_an_1980_2015_original_NHC_averaged - meridional_wind_NOAA_an_1980_2015_original_NHC_averaged

mer_wind_ERA5_an_1980_2024_NHC_averaged_orig = sum([abs(number) for number in meridional_wind_ERA5_an_1980_2024_original_NHC_averaged])
mer_wind_JRA3Q_an_1980_2024_NHC_averaged_orig = sum([abs(number) for number in meridional_wind_JRA3Q_an_1980_2024_original_NHC_averaged])
mer_wind_JRA55_an_1980_2023_NHC_averaged_orig = sum([abs(number) for number in meridional_wind_JRA55_an_1980_2023_original_NHC_averaged])
mer_wind_MERRA2_an_1980_2024_NHC_averaged_orig = sum([abs(number) for number in meridional_wind_MERRA2_an_1980_2024_original_NHC_averaged])
mer_wind_NOAA_an_1980_2015_NHC_averaged_orig = sum([abs(number) for number in meridional_wind_NOAA_an_1980_2015_original_NHC_averaged])

mer_wind_ERA5_an_1980_2024_orig_NHC_averaged_ERA5_diff = sum([abs(number) for number in meridional_wind_ERA5_an_1980_2024_original_NHC_averaged_difference_ERA5])
mer_wind_JRA3Q_an_1980_2024_orig_NHC_averaged_ERA5_diff = sum([abs(number) for number in meridional_wind_JRA3Q_an_1980_2024_original_NHC_averaged_difference_ERA5])
mer_wind_JRA55_an_1980_2023_orig_NHC_averaged_ERA5_diff = sum([abs(number) for number in meridional_wind_JRA55_an_1980_2023_original_NHC_averaged_difference_ERA5])
mer_wind_MERRA2_an_1980_2024_orig_NHC_averaged_ERA5_diff = sum([abs(number) for number in meridional_wind_MERRA2_an_1980_2024_original_NHC_averaged_difference_ERA5])
mer_wind_NOAA_an_1980_2015_orig_NHC_averaged_ERA5_diff = sum([abs(number) for number in meridional_wind_NOAA_an_1980_2015_original_NHC_averaged_difference_ERA5])

mer_wind_ERA5_an_1980_2024_orig_NHC_averaged_JRA3Q_diff = sum([abs(number) for number in meridional_wind_ERA5_an_1980_2024_original_NHC_averaged_difference_JRA3Q])
mer_wind_JRA3Q_an_1980_2024_orig_NHC_averaged_JRA3Q_diff = sum([abs(number) for number in meridional_wind_JRA3Q_an_1980_2024_original_NHC_averaged_difference_JRA3Q])
mer_wind_JRA55_an_1980_2023_orig_NHC_averaged_JRA3Q_diff = sum([abs(number) for number in meridional_wind_JRA55_an_1980_2023_original_NHC_averaged_difference_JRA3Q])
mer_wind_MERRA2_an_1980_2024_orig_NHC_averaged_JRA3Q_diff = sum([abs(number) for number in meridional_wind_MERRA2_an_1980_2024_original_NHC_averaged_difference_JRA3Q])
mer_wind_NOAA_an_1980_2015_orig_NHC_averaged_JRA3Q_diff = sum([abs(number) for number in meridional_wind_NOAA_an_1980_2015_original_NHC_averaged_difference_JRA3Q])

mer_wind_ERA5_an_1980_2024_orig_NHC_averaged_JRA55_diff = sum([abs(number) for number in meridional_wind_ERA5_an_1980_2024_original_NHC_averaged_difference_JRA55])
mer_wind_JRA3Q_an_1980_2024_orig_NHC_averaged_JRA55_diff = sum([abs(number) for number in meridional_wind_JRA3Q_an_1980_2024_original_NHC_averaged_difference_JRA55])
mer_wind_JRA55_an_1980_2023_orig_NHC_averaged_JRA55_diff = sum([abs(number) for number in meridional_wind_JRA55_an_1980_2023_original_NHC_averaged_difference_JRA55])
mer_wind_MERRA2_an_1980_2024_orig_NHC_averaged_JRA55_diff = sum([abs(number) for number in meridional_wind_MERRA2_an_1980_2024_original_NHC_averaged_difference_JRA55])
mer_wind_NOAA_an_1980_2015_orig_NHC_averaged_JRA55_diff = sum([abs(number) for number in meridional_wind_NOAA_an_1980_2015_original_NHC_averaged_difference_JRA55])

mer_wind_ERA5_an_1980_2024_orig_NHC_averaged_MERRA2_diff = sum([abs(number) for number in meridional_wind_ERA5_an_1980_2024_original_NHC_averaged_difference_MERRA2])
mer_wind_JRA3Q_an_1980_2024_orig_NHC_averaged_MERRA2_diff = sum([abs(number) for number in meridional_wind_JRA3Q_an_1980_2024_original_NHC_averaged_difference_MERRA2])
mer_wind_JRA55_an_1980_2023_orig_NHC_averaged_MERRA2_diff = sum([abs(number) for number in meridional_wind_JRA55_an_1980_2023_original_NHC_averaged_difference_MERRA2])
mer_wind_MERRA2_an_1980_2024_orig_NHC_averaged_MERRA2_diff = sum([abs(number) for number in meridional_wind_MERRA2_an_1980_2024_original_NHC_averaged_difference_MERRA2])
mer_wind_NOAA_an_1980_2015_orig_NHC_averaged_MERRA2_diff = sum([abs(number) for number in meridional_wind_NOAA_an_1980_2015_original_NHC_averaged_difference_MERRA2])

mer_wind_ERA5_an_1980_2024_orig_NHC_averaged_NOAA_diff = sum([abs(number) for number in meridional_wind_ERA5_an_1980_2024_original_NHC_averaged_difference_NOAA])
mer_wind_JRA3Q_an_1980_2024_orig_NHC_averaged_NOAA_diff = sum([abs(number) for number in meridional_wind_JRA3Q_an_1980_2024_original_NHC_averaged_difference_NOAA])
mer_wind_JRA55_an_1980_2023_orig_NHC_averaged_NOAA_diff = sum([abs(number) for number in meridional_wind_JRA55_an_1980_2023_original_NHC_averaged_difference_NOAA])
mer_wind_MERRA2_an_1980_2024_orig_NHC_averaged_NOAA_diff = sum([abs(number) for number in meridional_wind_MERRA2_an_1980_2024_original_NHC_averaged_difference_NOAA])
mer_wind_NOAA_an_1980_2015_orig_NHC_averaged_NOAA_diff = sum([abs(number) for number in meridional_wind_NOAA_an_1980_2015_original_NHC_averaged_difference_NOAA])

print("relative deviation of NHC meridional wind (ERA5): ", (mer_wind_ERA5_an_1980_2024_orig_NHC_averaged_ERA5_diff/mer_wind_ERA5_an_1980_2024_NHC_averaged_orig), (mer_wind_JRA3Q_an_1980_2024_orig_NHC_averaged_ERA5_diff/mer_wind_JRA3Q_an_1980_2024_NHC_averaged_orig), (mer_wind_JRA55_an_1980_2023_orig_NHC_averaged_ERA5_diff/mer_wind_JRA55_an_1980_2023_NHC_averaged_orig), (mer_wind_MERRA2_an_1980_2024_orig_NHC_averaged_ERA5_diff/mer_wind_MERRA2_an_1980_2024_NHC_averaged_orig), (mer_wind_NOAA_an_1980_2015_orig_NHC_averaged_ERA5_diff/mer_wind_NOAA_an_1980_2015_NHC_averaged_orig))
print("relative deviation of NHC meridional wind (JRA-3Q): ", (mer_wind_ERA5_an_1980_2024_orig_NHC_averaged_JRA3Q_diff/mer_wind_ERA5_an_1980_2024_NHC_averaged_orig), (mer_wind_JRA3Q_an_1980_2024_orig_NHC_averaged_JRA3Q_diff/mer_wind_JRA3Q_an_1980_2024_NHC_averaged_orig), (mer_wind_JRA55_an_1980_2023_orig_NHC_averaged_JRA3Q_diff/mer_wind_JRA55_an_1980_2023_NHC_averaged_orig), (mer_wind_MERRA2_an_1980_2024_orig_NHC_averaged_JRA3Q_diff/mer_wind_MERRA2_an_1980_2024_NHC_averaged_orig), (mer_wind_NOAA_an_1980_2015_orig_NHC_averaged_JRA3Q_diff/mer_wind_NOAA_an_1980_2015_NHC_averaged_orig))
print("relative deviation of NHC meridional wind (JRA-55): ", (mer_wind_ERA5_an_1980_2024_orig_NHC_averaged_JRA55_diff/mer_wind_ERA5_an_1980_2024_NHC_averaged_orig), (mer_wind_JRA3Q_an_1980_2024_orig_NHC_averaged_JRA55_diff/mer_wind_JRA3Q_an_1980_2024_NHC_averaged_orig), (mer_wind_JRA55_an_1980_2023_orig_NHC_averaged_JRA55_diff/mer_wind_JRA55_an_1980_2023_NHC_averaged_orig), (mer_wind_MERRA2_an_1980_2024_orig_NHC_averaged_JRA55_diff/mer_wind_MERRA2_an_1980_2024_NHC_averaged_orig), (mer_wind_NOAA_an_1980_2015_orig_NHC_averaged_JRA55_diff/mer_wind_NOAA_an_1980_2015_NHC_averaged_orig))
print("relative deviation of NHC meridional wind (MERRA-2): ", (mer_wind_ERA5_an_1980_2024_orig_NHC_averaged_MERRA2_diff/mer_wind_ERA5_an_1980_2024_NHC_averaged_orig), (mer_wind_JRA3Q_an_1980_2024_orig_NHC_averaged_MERRA2_diff/mer_wind_JRA3Q_an_1980_2024_NHC_averaged_orig), (mer_wind_JRA55_an_1980_2023_orig_NHC_averaged_MERRA2_diff/mer_wind_JRA55_an_1980_2023_NHC_averaged_orig), (mer_wind_MERRA2_an_1980_2024_orig_NHC_averaged_MERRA2_diff/mer_wind_MERRA2_an_1980_2024_NHC_averaged_orig), (mer_wind_NOAA_an_1980_2015_orig_NHC_averaged_MERRA2_diff/mer_wind_NOAA_an_1980_2015_NHC_averaged_orig))
print("relative deviation of NHC meridional wind (NOAA): ", (mer_wind_ERA5_an_1980_2024_orig_NHC_averaged_NOAA_diff/mer_wind_ERA5_an_1980_2024_NHC_averaged_orig), (mer_wind_JRA3Q_an_1980_2024_orig_NHC_averaged_NOAA_diff/mer_wind_JRA3Q_an_1980_2024_NHC_averaged_orig), (mer_wind_JRA55_an_1980_2023_orig_NHC_averaged_NOAA_diff/mer_wind_JRA55_an_1980_2023_NHC_averaged_orig), (mer_wind_MERRA2_an_1980_2024_orig_NHC_averaged_NOAA_diff/mer_wind_MERRA2_an_1980_2024_NHC_averaged_orig), (mer_wind_NOAA_an_1980_2015_orig_NHC_averaged_NOAA_diff/mer_wind_NOAA_an_1980_2015_NHC_averaged_orig))

print(max((mer_wind_ERA5_an_1980_2024_orig_NHC_averaged_ERA5_diff/mer_wind_ERA5_an_1980_2024_NHC_averaged_orig), (mer_wind_JRA3Q_an_1980_2024_orig_NHC_averaged_ERA5_diff/mer_wind_JRA3Q_an_1980_2024_NHC_averaged_orig), (mer_wind_JRA55_an_1980_2023_orig_NHC_averaged_ERA5_diff/mer_wind_JRA55_an_1980_2023_NHC_averaged_orig), (mer_wind_MERRA2_an_1980_2024_orig_NHC_averaged_ERA5_diff/mer_wind_MERRA2_an_1980_2024_NHC_averaged_orig), (mer_wind_NOAA_an_1980_2015_orig_NHC_averaged_ERA5_diff/mer_wind_NOAA_an_1980_2015_NHC_averaged_orig)))

print(max((mer_wind_ERA5_an_1980_2024_orig_NHC_averaged_ERA5_diff/mer_wind_ERA5_an_1980_2024_NHC_averaged_orig), (mer_wind_JRA3Q_an_1980_2024_orig_NHC_averaged_ERA5_diff/mer_wind_JRA3Q_an_1980_2024_NHC_averaged_orig), (mer_wind_JRA55_an_1980_2023_orig_NHC_averaged_ERA5_diff/mer_wind_JRA55_an_1980_2023_NHC_averaged_orig), (mer_wind_MERRA2_an_1980_2024_orig_NHC_averaged_ERA5_diff/mer_wind_MERRA2_an_1980_2024_NHC_averaged_orig), (mer_wind_NOAA_an_1980_2015_orig_NHC_averaged_ERA5_diff/mer_wind_NOAA_an_1980_2015_NHC_averaged_orig), (mer_wind_ERA5_an_1980_2024_orig_NHC_averaged_JRA3Q_diff/mer_wind_ERA5_an_1980_2024_NHC_averaged_orig), (mer_wind_JRA3Q_an_1980_2024_orig_NHC_averaged_JRA3Q_diff/mer_wind_JRA3Q_an_1980_2024_NHC_averaged_orig), (mer_wind_JRA55_an_1980_2023_orig_NHC_averaged_JRA3Q_diff/mer_wind_JRA55_an_1980_2023_NHC_averaged_orig), (mer_wind_MERRA2_an_1980_2024_orig_NHC_averaged_JRA3Q_diff/mer_wind_MERRA2_an_1980_2024_NHC_averaged_orig), (mer_wind_NOAA_an_1980_2015_orig_NHC_averaged_JRA3Q_diff/mer_wind_NOAA_an_1980_2015_NHC_averaged_orig), (mer_wind_ERA5_an_1980_2024_orig_NHC_averaged_JRA55_diff/mer_wind_ERA5_an_1980_2024_NHC_averaged_orig), (mer_wind_JRA3Q_an_1980_2024_orig_NHC_averaged_JRA55_diff/mer_wind_JRA3Q_an_1980_2024_NHC_averaged_orig), (mer_wind_JRA55_an_1980_2023_orig_NHC_averaged_JRA55_diff/mer_wind_JRA55_an_1980_2023_NHC_averaged_orig), (mer_wind_MERRA2_an_1980_2024_orig_NHC_averaged_JRA55_diff/mer_wind_MERRA2_an_1980_2024_NHC_averaged_orig), (mer_wind_NOAA_an_1980_2015_orig_NHC_averaged_JRA55_diff/mer_wind_NOAA_an_1980_2015_NHC_averaged_orig), (mer_wind_ERA5_an_1980_2024_orig_NHC_averaged_MERRA2_diff/mer_wind_ERA5_an_1980_2024_NHC_averaged_orig), (mer_wind_JRA3Q_an_1980_2024_orig_NHC_averaged_MERRA2_diff/mer_wind_JRA3Q_an_1980_2024_NHC_averaged_orig), (mer_wind_JRA55_an_1980_2023_orig_NHC_averaged_MERRA2_diff/mer_wind_JRA55_an_1980_2023_NHC_averaged_orig), (mer_wind_MERRA2_an_1980_2024_orig_NHC_averaged_MERRA2_diff/mer_wind_MERRA2_an_1980_2024_NHC_averaged_orig), (mer_wind_NOAA_an_1980_2015_orig_NHC_averaged_MERRA2_diff/mer_wind_NOAA_an_1980_2015_NHC_averaged_orig), (mer_wind_ERA5_an_1980_2024_orig_NHC_averaged_NOAA_diff/mer_wind_ERA5_an_1980_2024_NHC_averaged_orig), (mer_wind_JRA3Q_an_1980_2024_orig_NHC_averaged_NOAA_diff/mer_wind_JRA3Q_an_1980_2024_NHC_averaged_orig), (mer_wind_JRA55_an_1980_2023_orig_NHC_averaged_NOAA_diff/mer_wind_JRA55_an_1980_2023_NHC_averaged_orig), (mer_wind_MERRA2_an_1980_2024_orig_NHC_averaged_NOAA_diff/mer_wind_MERRA2_an_1980_2024_NHC_averaged_orig), (mer_wind_NOAA_an_1980_2015_orig_NHC_averaged_NOAA_diff/mer_wind_NOAA_an_1980_2015_NHC_averaged_orig)))

print(np.mean(np.array([(mer_wind_ERA5_an_1980_2024_orig_NHC_averaged_ERA5_diff/mer_wind_ERA5_an_1980_2024_NHC_averaged_orig), (mer_wind_JRA3Q_an_1980_2024_orig_NHC_averaged_ERA5_diff/mer_wind_JRA3Q_an_1980_2024_NHC_averaged_orig), (mer_wind_JRA55_an_1980_2023_orig_NHC_averaged_ERA5_diff/mer_wind_JRA55_an_1980_2023_NHC_averaged_orig), (mer_wind_MERRA2_an_1980_2024_orig_NHC_averaged_ERA5_diff/mer_wind_MERRA2_an_1980_2024_NHC_averaged_orig), (mer_wind_NOAA_an_1980_2015_orig_NHC_averaged_ERA5_diff/mer_wind_NOAA_an_1980_2015_NHC_averaged_orig), (mer_wind_ERA5_an_1980_2024_orig_NHC_averaged_JRA3Q_diff/mer_wind_ERA5_an_1980_2024_NHC_averaged_orig), (mer_wind_JRA3Q_an_1980_2024_orig_NHC_averaged_JRA3Q_diff/mer_wind_JRA3Q_an_1980_2024_NHC_averaged_orig), (mer_wind_JRA55_an_1980_2023_orig_NHC_averaged_JRA3Q_diff/mer_wind_JRA55_an_1980_2023_NHC_averaged_orig), (mer_wind_MERRA2_an_1980_2024_orig_NHC_averaged_JRA3Q_diff/mer_wind_MERRA2_an_1980_2024_NHC_averaged_orig), (mer_wind_NOAA_an_1980_2015_orig_NHC_averaged_JRA3Q_diff/mer_wind_NOAA_an_1980_2015_NHC_averaged_orig), (mer_wind_ERA5_an_1980_2024_orig_NHC_averaged_JRA55_diff/mer_wind_ERA5_an_1980_2024_NHC_averaged_orig), (mer_wind_JRA3Q_an_1980_2024_orig_NHC_averaged_JRA55_diff/mer_wind_JRA3Q_an_1980_2024_NHC_averaged_orig), (mer_wind_JRA55_an_1980_2023_orig_NHC_averaged_JRA55_diff/mer_wind_JRA55_an_1980_2023_NHC_averaged_orig), (mer_wind_MERRA2_an_1980_2024_orig_NHC_averaged_JRA55_diff/mer_wind_MERRA2_an_1980_2024_NHC_averaged_orig), (mer_wind_NOAA_an_1980_2015_orig_NHC_averaged_JRA55_diff/mer_wind_NOAA_an_1980_2015_NHC_averaged_orig), (mer_wind_ERA5_an_1980_2024_orig_NHC_averaged_MERRA2_diff/mer_wind_ERA5_an_1980_2024_NHC_averaged_orig), (mer_wind_JRA3Q_an_1980_2024_orig_NHC_averaged_MERRA2_diff/mer_wind_JRA3Q_an_1980_2024_NHC_averaged_orig), (mer_wind_JRA55_an_1980_2023_orig_NHC_averaged_MERRA2_diff/mer_wind_JRA55_an_1980_2023_NHC_averaged_orig), (mer_wind_MERRA2_an_1980_2024_orig_NHC_averaged_MERRA2_diff/mer_wind_MERRA2_an_1980_2024_NHC_averaged_orig), (mer_wind_NOAA_an_1980_2015_orig_NHC_averaged_MERRA2_diff/mer_wind_NOAA_an_1980_2015_NHC_averaged_orig), (mer_wind_ERA5_an_1980_2024_orig_NHC_averaged_NOAA_diff/mer_wind_ERA5_an_1980_2024_NHC_averaged_orig), (mer_wind_JRA3Q_an_1980_2024_orig_NHC_averaged_NOAA_diff/mer_wind_JRA3Q_an_1980_2024_NHC_averaged_orig), (mer_wind_JRA55_an_1980_2023_orig_NHC_averaged_NOAA_diff/mer_wind_JRA55_an_1980_2023_NHC_averaged_orig), (mer_wind_MERRA2_an_1980_2024_orig_NHC_averaged_NOAA_diff/mer_wind_MERRA2_an_1980_2024_NHC_averaged_orig), (mer_wind_NOAA_an_1980_2015_orig_NHC_averaged_NOAA_diff/mer_wind_NOAA_an_1980_2015_NHC_averaged_orig)])))

print(np.mean(np.array([(mer_wind_JRA3Q_an_1980_2024_orig_NHC_averaged_ERA5_diff/mer_wind_JRA3Q_an_1980_2024_NHC_averaged_orig), (mer_wind_JRA55_an_1980_2023_orig_NHC_averaged_ERA5_diff/mer_wind_JRA55_an_1980_2023_NHC_averaged_orig), (mer_wind_MERRA2_an_1980_2024_orig_NHC_averaged_ERA5_diff/mer_wind_MERRA2_an_1980_2024_NHC_averaged_orig), (mer_wind_NOAA_an_1980_2015_orig_NHC_averaged_ERA5_diff/mer_wind_NOAA_an_1980_2015_NHC_averaged_orig), (mer_wind_ERA5_an_1980_2024_orig_NHC_averaged_JRA3Q_diff/mer_wind_ERA5_an_1980_2024_NHC_averaged_orig), (mer_wind_JRA55_an_1980_2023_orig_NHC_averaged_JRA3Q_diff/mer_wind_JRA55_an_1980_2023_NHC_averaged_orig), (mer_wind_MERRA2_an_1980_2024_orig_NHC_averaged_JRA3Q_diff/mer_wind_MERRA2_an_1980_2024_NHC_averaged_orig), (mer_wind_NOAA_an_1980_2015_orig_NHC_averaged_JRA3Q_diff/mer_wind_NOAA_an_1980_2015_NHC_averaged_orig), (mer_wind_ERA5_an_1980_2024_orig_NHC_averaged_JRA55_diff/mer_wind_ERA5_an_1980_2024_NHC_averaged_orig), (mer_wind_JRA3Q_an_1980_2024_orig_NHC_averaged_JRA55_diff/mer_wind_JRA3Q_an_1980_2024_NHC_averaged_orig), (mer_wind_MERRA2_an_1980_2024_orig_NHC_averaged_JRA55_diff/mer_wind_MERRA2_an_1980_2024_NHC_averaged_orig), (mer_wind_NOAA_an_1980_2015_orig_NHC_averaged_JRA55_diff/mer_wind_NOAA_an_1980_2015_NHC_averaged_orig), (mer_wind_ERA5_an_1980_2024_orig_NHC_averaged_MERRA2_diff/mer_wind_ERA5_an_1980_2024_NHC_averaged_orig), (mer_wind_JRA3Q_an_1980_2024_orig_NHC_averaged_MERRA2_diff/mer_wind_JRA3Q_an_1980_2024_NHC_averaged_orig), (mer_wind_JRA55_an_1980_2023_orig_NHC_averaged_MERRA2_diff/mer_wind_JRA55_an_1980_2023_NHC_averaged_orig), (mer_wind_NOAA_an_1980_2015_orig_NHC_averaged_MERRA2_diff/mer_wind_NOAA_an_1980_2015_NHC_averaged_orig), (mer_wind_ERA5_an_1980_2024_orig_NHC_averaged_NOAA_diff/mer_wind_ERA5_an_1980_2024_NHC_averaged_orig), (mer_wind_JRA3Q_an_1980_2024_orig_NHC_averaged_NOAA_diff/mer_wind_JRA3Q_an_1980_2024_NHC_averaged_orig), (mer_wind_JRA55_an_1980_2023_orig_NHC_averaged_NOAA_diff/mer_wind_JRA55_an_1980_2023_NHC_averaged_orig), (mer_wind_MERRA2_an_1980_2024_orig_NHC_averaged_NOAA_diff/mer_wind_MERRA2_an_1980_2024_NHC_averaged_orig)])))

mer_wind_rel_deviation_max_mod = max((mer_wind_ERA5_an_1980_2024_orig_NHC_averaged_ERA5_diff/mer_wind_ERA5_an_1980_2024_NHC_averaged_orig), (mer_wind_JRA3Q_an_1980_2024_orig_NHC_averaged_ERA5_diff/mer_wind_JRA3Q_an_1980_2024_NHC_averaged_orig), (mer_wind_JRA55_an_1980_2023_orig_NHC_averaged_ERA5_diff/mer_wind_JRA55_an_1980_2023_NHC_averaged_orig), (mer_wind_MERRA2_an_1980_2024_orig_NHC_averaged_ERA5_diff/mer_wind_MERRA2_an_1980_2024_NHC_averaged_orig), (mer_wind_NOAA_an_1980_2015_orig_NHC_averaged_ERA5_diff/mer_wind_NOAA_an_1980_2015_NHC_averaged_orig))
mer_wind_rel_deviation_max = max((mer_wind_ERA5_an_1980_2024_orig_NHC_averaged_ERA5_diff/mer_wind_ERA5_an_1980_2024_NHC_averaged_orig), (mer_wind_JRA3Q_an_1980_2024_orig_NHC_averaged_ERA5_diff/mer_wind_JRA3Q_an_1980_2024_NHC_averaged_orig), (mer_wind_JRA55_an_1980_2023_orig_NHC_averaged_ERA5_diff/mer_wind_JRA55_an_1980_2023_NHC_averaged_orig), (mer_wind_MERRA2_an_1980_2024_orig_NHC_averaged_ERA5_diff/mer_wind_MERRA2_an_1980_2024_NHC_averaged_orig), (mer_wind_NOAA_an_1980_2015_orig_NHC_averaged_ERA5_diff/mer_wind_NOAA_an_1980_2015_NHC_averaged_orig), (mer_wind_ERA5_an_1980_2024_orig_NHC_averaged_JRA3Q_diff/mer_wind_ERA5_an_1980_2024_NHC_averaged_orig), (mer_wind_JRA3Q_an_1980_2024_orig_NHC_averaged_JRA3Q_diff/mer_wind_JRA3Q_an_1980_2024_NHC_averaged_orig), (mer_wind_JRA55_an_1980_2023_orig_NHC_averaged_JRA3Q_diff/mer_wind_JRA55_an_1980_2023_NHC_averaged_orig), (mer_wind_MERRA2_an_1980_2024_orig_NHC_averaged_JRA3Q_diff/mer_wind_MERRA2_an_1980_2024_NHC_averaged_orig), (mer_wind_NOAA_an_1980_2015_orig_NHC_averaged_JRA3Q_diff/mer_wind_NOAA_an_1980_2015_NHC_averaged_orig), (mer_wind_ERA5_an_1980_2024_orig_NHC_averaged_JRA55_diff/mer_wind_ERA5_an_1980_2024_NHC_averaged_orig), (mer_wind_JRA3Q_an_1980_2024_orig_NHC_averaged_JRA55_diff/mer_wind_JRA3Q_an_1980_2024_NHC_averaged_orig), (mer_wind_JRA55_an_1980_2023_orig_NHC_averaged_JRA55_diff/mer_wind_JRA55_an_1980_2023_NHC_averaged_orig), (mer_wind_MERRA2_an_1980_2024_orig_NHC_averaged_JRA55_diff/mer_wind_MERRA2_an_1980_2024_NHC_averaged_orig), (mer_wind_NOAA_an_1980_2015_orig_NHC_averaged_JRA55_diff/mer_wind_NOAA_an_1980_2015_NHC_averaged_orig), (mer_wind_ERA5_an_1980_2024_orig_NHC_averaged_MERRA2_diff/mer_wind_ERA5_an_1980_2024_NHC_averaged_orig), (mer_wind_JRA3Q_an_1980_2024_orig_NHC_averaged_MERRA2_diff/mer_wind_JRA3Q_an_1980_2024_NHC_averaged_orig), (mer_wind_JRA55_an_1980_2023_orig_NHC_averaged_MERRA2_diff/mer_wind_JRA55_an_1980_2023_NHC_averaged_orig), (mer_wind_MERRA2_an_1980_2024_orig_NHC_averaged_MERRA2_diff/mer_wind_MERRA2_an_1980_2024_NHC_averaged_orig), (mer_wind_NOAA_an_1980_2015_orig_NHC_averaged_MERRA2_diff/mer_wind_NOAA_an_1980_2015_NHC_averaged_orig), (mer_wind_ERA5_an_1980_2024_orig_NHC_averaged_NOAA_diff/mer_wind_ERA5_an_1980_2024_NHC_averaged_orig), (mer_wind_JRA3Q_an_1980_2024_orig_NHC_averaged_NOAA_diff/mer_wind_JRA3Q_an_1980_2024_NHC_averaged_orig), (mer_wind_JRA55_an_1980_2023_orig_NHC_averaged_NOAA_diff/mer_wind_JRA55_an_1980_2023_NHC_averaged_orig), (mer_wind_MERRA2_an_1980_2024_orig_NHC_averaged_NOAA_diff/mer_wind_MERRA2_an_1980_2024_NHC_averaged_orig), (mer_wind_NOAA_an_1980_2015_orig_NHC_averaged_NOAA_diff/mer_wind_NOAA_an_1980_2015_NHC_averaged_orig))
print(mer_wind_rel_deviation_max, mer_wind_rel_deviation_max_mod)

meridional_wind_ERA5_an_1980_2024_NHC_averaged_difference = meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged - meridional_wind_ERA5_an_1980_2024_original_NHC_averaged
meridional_wind_JRA3Q_an_1980_2024_NHC_averaged_difference = meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged - meridional_wind_JRA3Q_an_1980_2024_original_NHC_averaged
meridional_wind_JRA55_an_1980_2023_NHC_averaged_difference = meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged - meridional_wind_JRA55_an_1980_2023_original_NHC_averaged
meridional_wind_MERRA2_an_1980_2024_NHC_averaged_difference = meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged - meridional_wind_MERRA2_an_1980_2024_original_NHC_averaged
meridional_wind_NOAA_an_1980_2015_NHC_averaged_difference = meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged - meridional_wind_NOAA_an_1980_2015_original_NHC_averaged
meridional_wind_radiosondes_1980_2024_NHC_averaged_difference = meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged - meridional_wind_ERA5_an_1980_2024_original_NHC_averaged
meridional_wind_radiosondes_1980_2015_NHC_averaged_difference = meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged - meridional_wind_ERA5_an_1980_2024_original_NHC_averaged

mer_wind_ERA5_an_1980_2024_NHC_averaged_diff = sum([abs(number) for number in meridional_wind_ERA5_an_1980_2024_NHC_averaged_difference])
mer_wind_JRA3Q_an_1980_2024_NHC_averaged_diff = sum([abs(number) for number in meridional_wind_JRA3Q_an_1980_2024_NHC_averaged_difference])
mer_wind_JRA55_an_1980_2023_NHC_averaged_diff = sum([abs(number) for number in meridional_wind_JRA55_an_1980_2023_NHC_averaged_difference])
mer_wind_MERRA2_an_1980_2024_NHC_averaged_diff = sum([abs(number) for number in meridional_wind_MERRA2_an_1980_2024_NHC_averaged_difference])
mer_wind_NOAA_an_1980_2015_NHC_averaged_diff = sum([abs(number) for number in meridional_wind_NOAA_an_1980_2015_NHC_averaged_difference])
mer_wind_radiosondes_1980_2024_NHC_averaged_diff = sum([abs(number) for number in meridional_wind_radiosondes_1980_2024_NHC_averaged_difference])
mer_wind_radiosondes_1980_2015_NHC_averaged_diff = sum([abs(number) for number in meridional_wind_radiosondes_1980_2015_NHC_averaged_difference])
print(mer_wind_ERA5_an_1980_2024_NHC_averaged_diff, mer_wind_radiosondes_1980_2024_NHC_averaged_diff, mer_wind_ERA5_an_1980_2024_NHC_averaged_orig)

mer_wind_rel_deviation = []
mer_wind_rel_deviation.append((mer_wind_ERA5_an_1980_2024_NHC_averaged_diff/mer_wind_ERA5_an_1980_2024_NHC_averaged_orig))
mer_wind_rel_deviation.append((mer_wind_JRA3Q_an_1980_2024_NHC_averaged_diff/mer_wind_JRA3Q_an_1980_2024_NHC_averaged_orig))
mer_wind_rel_deviation.append((mer_wind_JRA55_an_1980_2023_NHC_averaged_diff/mer_wind_JRA55_an_1980_2023_NHC_averaged_orig))
mer_wind_rel_deviation.append((mer_wind_MERRA2_an_1980_2024_NHC_averaged_diff/mer_wind_MERRA2_an_1980_2024_NHC_averaged_orig))
mer_wind_rel_deviation.append((mer_wind_NOAA_an_1980_2015_NHC_averaged_diff/mer_wind_NOAA_an_1980_2015_NHC_averaged_orig))
mer_wind_rel_deviation.append((mer_wind_radiosondes_1980_2024_NHC_averaged_diff/mer_wind_ERA5_an_1980_2024_NHC_averaged_orig))

# circulation closure at 1000 hPa
print("circulation closure at 1000 hPa: ", np.mean(psi_NHC_an_ERA5_original[:, :], axis=0)[-1], np.mean(psi_NHC_an_JRA3Q_original[:, :], axis=0)[-1], np.mean(psi_NHC_an_JRA55_original[:, :], axis=0)[-1], np.mean(psi_NHC_an_MERRA2_original[:, :], axis=0)[-1], np.mean(psi_NHC_an_NOAA_original[:, :], axis=0)[-1])

closure_deviation_max = max(abs(np.mean(psi_NHC_an_ERA5_original[:, :], axis=0)[-1]), abs(np.mean(psi_NHC_an_JRA3Q_original[:, :], axis=0)[-1]), abs(np.mean(psi_NHC_an_JRA55_original[:, :], axis=0)[-1]), abs(np.mean(psi_NHC_an_MERRA2_original[:, :], axis=0)[-1]), abs(np.mean(psi_NHC_an_NOAA_original[:, :], axis=0)[-1]))
print(closure_deviation_max, 2.*closure_deviation_max)

closure_deviation = []
closure_deviation.append(abs(np.mean(psi_NHC_an_ERA5_reconstructed[:, :], axis=0)[-1]))
closure_deviation.append(abs(np.mean(psi_NHC_an_JRA3Q_reconstructed[:, :], axis=0)[-1]))
closure_deviation.append(abs(np.mean(psi_NHC_an_JRA55_reconstructed[:, :], axis=0)[-1]))
closure_deviation.append(abs(np.mean(psi_NHC_an_MERRA2_reconstructed[:, :], axis=0)[-1]))
closure_deviation.append(abs(np.mean(psi_NHC_an_NOAA_reconstructed[:, :], axis=0)[-1]))
closure_deviation.append(abs(np.mean(psi_NHC_radiosondes_reconstructed[:, :], axis=0)[-1]))

psi_NHC_ERA5_an_original_closure = np.mean(psi_NHC_an_ERA5_original[:, :], axis=0)[-1]
psi_NHC_ERA5_an_reconstructed_closure = np.mean(psi_NHC_an_ERA5_reconstructed[:, :], axis=0)[-1]
psi_NHC_JRA3Q_an_reconstructed_closure = np.mean(psi_NHC_an_JRA3Q_reconstructed[:, :], axis=0)[-1]
psi_NHC_JRA55_an_reconstructed_closure = np.mean(psi_NHC_an_JRA55_reconstructed[:, :], axis=0)[-1]
psi_NHC_MERRA2_an_reconstructed_closure = np.mean(psi_NHC_an_MERRA2_reconstructed[:, :], axis=0)[-1]
psi_NHC_NOAA_an_reconstructed_closure = np.mean(psi_NHC_an_NOAA_reconstructed[:, :], axis=0)[-1]
psi_NHC_radiosondes_reconstructed_closure = np.mean(psi_NHC_radiosondes_reconstructed[:, :], axis=0)[-1]
psi_NHC_radiosondes_2015_reconstructed_closure = np.mean(psi_NHC_radiosondes_2015_reconstructed[:, :], axis=0)[-1]
print(psi_NHC_ERA5_an_original_closure, psi_NHC_ERA5_an_reconstructed_closure, psi_NHC_radiosondes_reconstructed_closure)

data_file = open(directory_name+"/specific_data_meridional_wind_psi_NHC_1980_2024_"+reanalysis_mapping+"_v"+version+".txt", "w+")

data_file.write("{0:36}{1:24}{2:24}{3:28}{4:24}{5:24}\n".format("DATA_TYPE", "MER_WIND_VARIATION", "MER_WIND_REL_DEVIATION", "CLOSURE_DEVIATION*(10^11)", "PSI_TREND*(10^8)", "PSI_TREND_ERROR*(10^8)"))

data_file.write("{:<36}".format(reanalysis_mapping+"_v"+version+"_ERA5"))
data_file.write("{:<24.8f}".format(sum(meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged)))
data_file.write("{:<24.8f}".format(mer_wind_ERA5_an_1980_2024_NHC_averaged_diff/mer_wind_ERA5_an_1980_2024_NHC_averaged_orig))
data_file.write("{:<28.8f}".format(psi_NHC_ERA5_an_reconstructed_closure))
data_file.write("{:<24.8f}".format(psi_NHC_trends_reconstructed[0, 0]))
data_file.write("{:<24.8f}\n".format(psi_NHC_trends_reconstructed[0, 1]))
data_file.write("{:<36}".format(reanalysis_mapping+"_v"+version+"_JRA3Q"))
data_file.write("{:<24.8f}".format(sum(meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged)))
data_file.write("{:<24.8f}".format(mer_wind_JRA3Q_an_1980_2024_NHC_averaged_diff/mer_wind_JRA3Q_an_1980_2024_NHC_averaged_orig))
data_file.write("{:<28.8f}".format(psi_NHC_JRA3Q_an_reconstructed_closure))
data_file.write("{:<24.8f}".format(psi_NHC_trends_reconstructed[2, 0]))
data_file.write("{:<24.8f}\n".format(psi_NHC_trends_reconstructed[2, 1]))
data_file.write("{:<36}".format(reanalysis_mapping+"_v"+version+"_JRA55"))
data_file.write("{:<24.8f}".format(sum(meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged)))
data_file.write("{:<24.8f}".format(mer_wind_JRA55_an_1980_2023_NHC_averaged_diff/mer_wind_JRA55_an_1980_2023_NHC_averaged_orig))
data_file.write("{:<28.8f}".format(psi_NHC_JRA55_an_reconstructed_closure))
data_file.write("{:<24.8f}".format(psi_NHC_trends_reconstructed[4, 0]))
data_file.write("{:<24.8f}\n".format(psi_NHC_trends_reconstructed[4, 1]))
data_file.write("{:<36}".format(reanalysis_mapping+"_v"+version+"_MERRA2"))
data_file.write("{:<24.8f}".format(sum(meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged)))
data_file.write("{:<24.8f}".format(mer_wind_MERRA2_an_1980_2024_NHC_averaged_diff/mer_wind_MERRA2_an_1980_2024_NHC_averaged_orig))
data_file.write("{:<28.8f}".format(psi_NHC_MERRA2_an_reconstructed_closure))
data_file.write("{:<24.8f}".format(psi_NHC_trends_reconstructed[6, 0]))
data_file.write("{:<24.8f}\n".format(psi_NHC_trends_reconstructed[6, 1]))
data_file.write("{:<36}".format(reanalysis_mapping+"_v"+version+"_NOAA"))
data_file.write("{:<24.8f}".format(sum(meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged)))
data_file.write("{:<24.8f}".format(mer_wind_NOAA_an_1980_2015_NHC_averaged_diff/mer_wind_NOAA_an_1980_2015_NHC_averaged_orig))
data_file.write("{:<28.8f}".format(psi_NHC_NOAA_an_reconstructed_closure))
data_file.write("{:<24.8f}".format(psi_NHC_trends_reconstructed[8, 0]))
data_file.write("{:<24.8f}\n".format(psi_NHC_trends_reconstructed[8, 1]))
data_file.write("{:<36}".format(reanalysis_mapping+"_v"+version+"_radiosondes"))
data_file.write("{:<24.8f}".format(sum(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged)))
data_file.write("{:<24.8f}".format(mer_wind_radiosondes_1980_2024_NHC_averaged_diff/mer_wind_ERA5_an_1980_2024_NHC_averaged_orig))
data_file.write("{:<28.8f}".format(psi_NHC_radiosondes_reconstructed_closure))
data_file.write("{:<24.8f}".format(psi_NHC_trends_reconstructed[1, 0]))
data_file.write("{:<24.8f}\n".format(psi_NHC_trends_reconstructed[1, 1]))
data_file.write("{:<36}".format(reanalysis_mapping+"_v"+version+"_radiosondes_2015"))
data_file.write("{:<24.8f}".format(sum(meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged)))
data_file.write("{:<24.8f}".format(mer_wind_radiosondes_1980_2015_NHC_averaged_diff/mer_wind_ERA5_an_1980_2024_NHC_averaged_orig))
data_file.write("{:<28.8f}".format(psi_NHC_radiosondes_2015_reconstructed_closure))
data_file.write("{:<24.8f}".format(psi_NHC_trends_reconstructed[9, 0]))
data_file.write("{:<24.8f}\n".format(psi_NHC_trends_reconstructed[9, 1]))

if all(values <= mer_wind_rel_deviation_max for values in mer_wind_rel_deviation) and all(values <= closure_deviation_max for values in closure_deviation):
    data_file.write("{:<36}".format("LIKELY_GOOD_RECONSTRUCTION"))          #  0  0
elif all(values <= mer_wind_rel_deviation_max for values in mer_wind_rel_deviation) and all(values <= 1.5*closure_deviation_max for values in closure_deviation) and not all(values <= closure_deviation_max for values in closure_deviation):
    data_file.write("{:<36}".format("PROBABLY_GOOD_RECONSTRUCTION"))
elif all(values <= mer_wind_rel_deviation_max for values in mer_wind_rel_deviation) and all(values <= 2.*closure_deviation_max for values in closure_deviation) and not all(values <= closure_deviation_max for values in closure_deviation) and not all(values <= 1.5*closure_deviation_max for values in closure_deviation):
    data_file.write("{:<36}".format("POTENTIALLY_GOOD_RECONSTRUCTION"))
elif abs(np.mean(psi_NHC_an_ERA5_reconstructed[:, :], axis=0)[-1]) >= 0.4:
    data_file.write("{:<36}".format("VERY_LIKELY_WORST_RECONSTRUCTION"))
else:
    data_file.write("{:<36}".format("VERY_LIKELY_BAD_RECONSTRUCTION"))
data_file.close()

reanalysis = "ERA5"
reanalysis_name = "ERA5"
area = "global"

streamfunction_an_ERA5_original_averaged = np.mean(streamfunction_an_ERA5_original[:, :, :], axis=0)
streamfunction_ai_ERA5_original_averaged = np.mean(streamfunction_ai_ERA5_original[:, :, :], axis=0)

streamfunction_an_ERA5_original_averaged_1981_1990 = np.mean(streamfunction_an_ERA5_original[1:11, :, :], axis=0)
streamfunction_an_ERA5_original_averaged_1991_2000 = np.mean(streamfunction_an_ERA5_original[11:21, :, :], axis=0)
streamfunction_an_ERA5_original_averaged_2001_2010 = np.mean(streamfunction_an_ERA5_original[21:31, :, :], axis=0)
streamfunction_an_ERA5_original_averaged_2011_2020 = np.mean(streamfunction_an_ERA5_original[31:41, :, :], axis=0)
streamfunction_ai_ERA5_original_averaged_1981_1990 = np.mean(streamfunction_ai_ERA5_original[1:11, :, :], axis=0)
streamfunction_ai_ERA5_original_averaged_1991_2000 = np.mean(streamfunction_ai_ERA5_original[11:21, :, :], axis=0)
streamfunction_ai_ERA5_original_averaged_2001_2010 = np.mean(streamfunction_ai_ERA5_original[21:31, :, :], axis=0)
streamfunction_ai_ERA5_original_averaged_2011_2020 = np.mean(streamfunction_ai_ERA5_original[31:41, :, :], axis=0)

streamfunction_an_ERA5_original_averaged = streamfunction_an_ERA5_original_averaged/(10**11)
streamfunction_ai_ERA5_original_averaged = streamfunction_ai_ERA5_original_averaged/(10**11)

streamfunction_an_ERA5_original_averaged_1981_1990 = streamfunction_an_ERA5_original_averaged_1981_1990/(10**11)
streamfunction_an_ERA5_original_averaged_1991_2000 = streamfunction_an_ERA5_original_averaged_1991_2000/(10**11)
streamfunction_an_ERA5_original_averaged_2001_2010 = streamfunction_an_ERA5_original_averaged_2001_2010/(10**11)
streamfunction_an_ERA5_original_averaged_2011_2020 = streamfunction_an_ERA5_original_averaged_2011_2020/(10**11)
streamfunction_ai_ERA5_original_averaged_1981_1990 = streamfunction_ai_ERA5_original_averaged_1981_1990/(10**11)
streamfunction_ai_ERA5_original_averaged_1991_2000 = streamfunction_ai_ERA5_original_averaged_1991_2000/(10**11)
streamfunction_ai_ERA5_original_averaged_2001_2010 = streamfunction_ai_ERA5_original_averaged_2001_2010/(10**11)
streamfunction_ai_ERA5_original_averaged_2011_2020 = streamfunction_ai_ERA5_original_averaged_2011_2020/(10**11)

cmap_two_way = cm.get_cmap('RdBu_r')

boundary_major = 45
ticks_major = 7
boundary_minor = 50
ticks_minor = 21

colors_averaged = ('b', 'b', 'b', 'b', 'b', 'b', 'b', 'r', 'r', 'r', 'r', 'r', 'r', 'r')

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = np.nanmin(streamfunction_ai_ERA5_original_averaged[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1])
_max = np.nanmax(streamfunction_ai_ERA5_original_averaged[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1])
plt_range = [-1.5, -1., -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1., 1.5]
plt_range = [0.1*plt_range[k] for k in range(len(plt_range))]
contour_range_averaged = [-2.5, -2., -1.5, -1., -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1., 1.5, 2., 2.5]
plt_ticks = plt_range
plot = plt.contourf(unique_lats[(np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], grid_levels_mod, streamfunction_ai_ERA5_original_averaged[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], plt_range, cmap=cmap_two_way, extend='both', levels=plt_range)
plt.contour(unique_lats[(np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], grid_levels_mod, streamfunction_an_ERA5_original_averaged[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], contour_range_averaged, colors=colors_averaged, linewidths=2.5, linestyles='solid', extend='both')
cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.03)
cbar.set_label("["r"$10^{11}$ kg/s]")
axis_x = "Latitude ["r"$\degree$]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(-50, 50)
sub_plot.set_ylim(1000, 50)
sub_plot.set_xticks(np.linspace(-boundary_major, boundary_major, ticks_major))
sub_plot.set_xticks(np.linspace(-boundary_minor, boundary_minor, ticks_minor), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_{0}_analysis_increments_average_{1}_{2}_year_{3}_without_caption.pdf".format(reanalysis, int(years[0]), int(years[-1]), area), dpi=300)
title = r"$\psi^{inc}$"+", {0} original".format(reanalysis_name)
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_{0}_analysis_increments_average_{1}_{2}_year_{3}.pdf".format(reanalysis, int(years[0]), int(years[-1]), area), dpi=300)

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = np.nanmin(streamfunction_ai_ERA5_original_averaged_1981_1990[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1])
_max = np.nanmax(streamfunction_ai_ERA5_original_averaged_1981_1990[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1])
plt_range = [-1.5, -1., -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1., 1.5]
plt_range = [0.1*plt_range[k] for k in range(len(plt_range))]
contour_range_averaged = [-2.5, -2., -1.5, -1., -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1., 1.5, 2., 2.5]
plt_ticks = plt_range
plot = plt.contourf(unique_lats[(np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], grid_levels_mod, streamfunction_ai_ERA5_original_averaged_1981_1990[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], plt_range, cmap=cmap_two_way, extend='both', levels=plt_range)
plt.contour(unique_lats[(np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], grid_levels_mod, streamfunction_an_ERA5_original_averaged_1981_1990[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], contour_range_averaged, colors=colors_averaged, linewidths=2.5, linestyles='solid', extend='both')
cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.03)
cbar.set_label("["r"$10^{11}$ kg/s]")
axis_x = "Latitude ["r"$\degree$]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(-50, 50)
sub_plot.set_ylim(1000, 50)
sub_plot.set_xticks(np.linspace(-boundary_major, boundary_major, ticks_major))
sub_plot.set_xticks(np.linspace(-boundary_minor, boundary_minor, ticks_minor), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_{0}_analysis_increments_average_{1}_{2}_year_{3}_without_caption.pdf".format(reanalysis, int(years[1]), int(years[10]), area), dpi=300)
title = r"$\psi_{"+str(int(years[1]))+"-"+str(int(years[10]))+"}^{inc}$"+", {0} original".format(reanalysis_name)
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_{0}_analysis_increments_average_{1}_{2}_year_{3}.pdf".format(reanalysis, int(years[1]), int(years[10]), area), dpi=300)

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = np.nanmin(streamfunction_ai_ERA5_original_averaged_1991_2000[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1])
_max = np.nanmax(streamfunction_ai_ERA5_original_averaged_1991_2000[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1])
plt_range = [-1.5, -1., -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1., 1.5]
plt_range = [0.1*plt_range[k] for k in range(len(plt_range))]
contour_range_averaged = [-2.5, -2., -1.5, -1., -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1., 1.5, 2., 2.5]
plt_ticks = plt_range
plot = plt.contourf(unique_lats[(np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], grid_levels_mod, streamfunction_ai_ERA5_original_averaged_1991_2000[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], plt_range, cmap=cmap_two_way, extend='both', levels=plt_range)
plt.contour(unique_lats[(np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], grid_levels_mod, streamfunction_an_ERA5_original_averaged_1991_2000[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], contour_range_averaged, colors=colors_averaged, linewidths=2.5, linestyles='solid', extend='both')
cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.03)
cbar.set_label("["r"$10^{11}$ kg/s]")
axis_x = "Latitude ["r"$\degree$]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(-50, 50)
sub_plot.set_ylim(1000, 50)
sub_plot.set_xticks(np.linspace(-boundary_major, boundary_major, ticks_major))
sub_plot.set_xticks(np.linspace(-boundary_minor, boundary_minor, ticks_minor), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_{0}_analysis_increments_average_{1}_{2}_year_{3}_without_caption.pdf".format(reanalysis, int(years[11]), int(years[20]), area), dpi=300)
title = r"$\psi_{"+str(int(years[11]))+"-"+str(int(years[20]))+"}^{inc}$"+", {0} original".format(reanalysis_name)
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_{0}_analysis_increments_average_{1}_{2}_year_{3}.pdf".format(reanalysis, int(years[11]), int(years[20]), area), dpi=300)

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = np.nanmin(streamfunction_ai_ERA5_original_averaged_2001_2010[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1])
_max = np.nanmax(streamfunction_ai_ERA5_original_averaged_2001_2010[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1])
plt_range = [-1.5, -1., -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1., 1.5]
plt_range = [0.1*plt_range[k] for k in range(len(plt_range))]
contour_range_averaged = [-2.5, -2., -1.5, -1., -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1., 1.5, 2., 2.5]
plt_ticks = plt_range
plot = plt.contourf(unique_lats[(np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], grid_levels_mod, streamfunction_ai_ERA5_original_averaged_2001_2010[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], plt_range, cmap=cmap_two_way, extend='both', levels=plt_range)
plt.contour(unique_lats[(np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], grid_levels_mod, streamfunction_an_ERA5_original_averaged_2001_2010[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], contour_range_averaged, colors=colors_averaged, linewidths=2.5, linestyles='solid', extend='both')
cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.03)
cbar.set_label("["r"$10^{11}$ kg/s]")
axis_x = "Latitude ["r"$\degree$]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(-50, 50)
sub_plot.set_ylim(1000, 50)
sub_plot.set_xticks(np.linspace(-boundary_major, boundary_major, ticks_major))
sub_plot.set_xticks(np.linspace(-boundary_minor, boundary_minor, ticks_minor), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_{0}_analysis_increments_average_{1}_{2}_year_{3}_without_caption.pdf".format(reanalysis, int(years[21]), int(years[30]), area), dpi=300)
title = r"$\psi_{"+str(int(years[21]))+"-"+str(int(years[30]))+"}^{inc}$"+", {0} original".format(reanalysis_name)
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_{0}_analysis_increments_average_{1}_{2}_year_{3}.pdf".format(reanalysis, int(years[21]), int(years[30]), area), dpi=300)

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = np.nanmin(streamfunction_ai_ERA5_original_averaged_2011_2020[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1])
_max = np.nanmax(streamfunction_ai_ERA5_original_averaged_2011_2020[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1])
plt_range = [-1.5, -1., -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1., 1.5]
plt_range = [0.1*plt_range[k] for k in range(len(plt_range))]
contour_range_averaged = [-2.5, -2., -1.5, -1., -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1., 1.5, 2., 2.5]
plt_ticks = plt_range
plot = plt.contourf(unique_lats[(np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], grid_levels_mod, streamfunction_ai_ERA5_original_averaged_2011_2020[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], plt_range, cmap=cmap_two_way, extend='both', levels=plt_range)
plt.contour(unique_lats[(np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], grid_levels_mod, streamfunction_an_ERA5_original_averaged_2011_2020[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], contour_range_averaged, colors=colors_averaged, linewidths=2.5, linestyles='solid', extend='both')
cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.03)
cbar.set_label("["r"$10^{11}$ kg/s]")
axis_x = "Latitude ["r"$\degree$]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(-50, 50)
sub_plot.set_ylim(1000, 50)
sub_plot.set_xticks(np.linspace(-boundary_major, boundary_major, ticks_major))
sub_plot.set_xticks(np.linspace(-boundary_minor, boundary_minor, ticks_minor), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_{0}_analysis_increments_average_{1}_{2}_year_{3}_without_caption.pdf".format(reanalysis, int(years[31]), int(years[40]), area), dpi=300)
title = r"$\psi_{"+str(int(years[31]))+"-"+str(int(years[40]))+"}^{inc}$"+", {0} original".format(reanalysis_name)
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_{0}_analysis_increments_average_{1}_{2}_year_{3}.pdf".format(reanalysis, int(years[31]), int(years[40]), area), dpi=300)

meridional_wind_ERA5_an_1980_2024_original_mod = np.zeros((len(years), len(grid_levels_mod), len(unique_lats)), dtype=np.float32)

meridional_wind_ERA5_an_1980_2024_reconstructed_mod = np.zeros((len(years), len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
meridional_wind_ERA5_fg_1980_2024_reconstructed_mod = np.zeros((len(years), len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
meridional_wind_ERA5_fgdep_1980_2024_reconstructed_mod = np.zeros((len(years), len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
meridional_wind_ERA5_ai_1980_2024_reconstructed_mod = np.zeros((len(years), len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
meridional_wind_JRA3Q_an_1980_2024_reconstructed_mod = np.zeros((len(years), len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
meridional_wind_JRA55_an_1980_2023_reconstructed_mod = np.zeros((len(years)-1, len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
meridional_wind_MERRA2_an_1980_2024_reconstructed_mod = np.zeros((len(years), len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
meridional_wind_NOAA_an_1980_2015_reconstructed_mod = np.zeros((len(years)-9, len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
meridional_wind_radiosondes_1980_2024_reconstructed_mod = np.zeros((len(years), len(grid_levels_mod), len(unique_lats)), dtype=np.float32)

for lat_index, lat in enumerate(unique_lats):
    lat_mask_2d = (grid_lats == lat)
    if np.sum(lat_mask_2d) == 0:
        continue
    meridional_wind_ERA5_an_1980_2024_original_mod[:, :, lat_index] = np.nanmean(meridional_wind_ERA5_an_1980_2024_original[:, ::-1, lat_mask_2d], axis=2)
    
    meridional_wind_ERA5_an_1980_2024_reconstructed_mod[:, :, lat_index] = np.nanmean(meridional_wind_ERA5_an_1980_2024_reconstructed[:, ::-1, lat_mask_2d], axis=2)
    meridional_wind_ERA5_fg_1980_2024_reconstructed_mod[:, :, lat_index] = np.nanmean(meridional_wind_ERA5_fg_1980_2024_reconstructed[:, ::-1, lat_mask_2d], axis=2)
    meridional_wind_ERA5_fgdep_1980_2024_reconstructed_mod[:, :, lat_index] = np.nanmean(meridional_wind_ERA5_fgdep_1980_2024_reconstructed[:, ::-1, lat_mask_2d], axis=2)
    meridional_wind_ERA5_ai_1980_2024_reconstructed_mod[:, :, lat_index] = np.nanmean(meridional_wind_ERA5_ai_1980_2024_reconstructed[:, ::-1, lat_mask_2d], axis=2)
    meridional_wind_JRA3Q_an_1980_2024_reconstructed_mod[:, :, lat_index] = np.nanmean(meridional_wind_JRA3Q_an_1980_2024_reconstructed[:, ::-1, lat_mask_2d], axis=2)
    meridional_wind_JRA55_an_1980_2023_reconstructed_mod[:, :, lat_index] = np.nanmean(meridional_wind_JRA55_an_1980_2023_reconstructed[:, ::-1, lat_mask_2d], axis=2)
    meridional_wind_MERRA2_an_1980_2024_reconstructed_mod[:, :, lat_index] = np.nanmean(meridional_wind_MERRA2_an_1980_2024_reconstructed[:, ::-1, lat_mask_2d], axis=2)
    meridional_wind_NOAA_an_1980_2015_reconstructed_mod[:, :, lat_index] = np.nanmean(meridional_wind_NOAA_an_1980_2015_reconstructed[:, ::-1, lat_mask_2d], axis=2)
    meridional_wind_radiosondes_1980_2024_reconstructed_mod[:, :, lat_index] = np.nanmean(meridional_wind_radiosondes_1980_2024_reconstructed[:, ::-1, lat_mask_2d], axis=2)
    
angle_constant = np.pi/180.
cos_lat, year_num = np.meshgrid(np.cos(angle_constant*np.array(unique_lats)[:]), years)

integral_an_original = np.zeros((len(meridional_wind_ERA5_an_1980_2024_original_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
streamfunction_an_original = np.zeros((len(meridional_wind_ERA5_an_1980_2024_original_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
integral_ai_reconstructed = np.zeros((len(meridional_wind_ERA5_ai_1980_2024_reconstructed_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
streamfunction_ai_reconstructed = np.zeros((len(meridional_wind_ERA5_ai_1980_2024_reconstructed_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
integral_fg_reconstructed = np.zeros((len(meridional_wind_ERA5_fg_1980_2024_reconstructed_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
streamfunction_fg_reconstructed = np.zeros((len(meridional_wind_ERA5_fg_1980_2024_reconstructed_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
integral_an_reconstructed = np.zeros((len(meridional_wind_ERA5_an_1980_2024_reconstructed_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
streamfunction_an_reconstructed = np.zeros((len(meridional_wind_ERA5_an_1980_2024_reconstructed_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
integral_radiosondes_reconstructed = np.zeros((len(meridional_wind_radiosondes_1980_2024_reconstructed_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
streamfunction_radiosondes_reconstructed = np.zeros((len(meridional_wind_radiosondes_1980_2024_reconstructed_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)

for k in range(len(grid_levels_mod)):
    if k == 0:
        integral_an_original[:, k, :] = 0.5*meridional_wind_ERA5_an_1980_2024_original_mod[:, k, :]*100*grid_levels_mod[k]
        streamfunction_an_original[:, k, :] = constant*cos_lat*integral_an_original[:, k, :]
        integral_ai_reconstructed[:, k, :] = 0.5*meridional_wind_ERA5_ai_1980_2024_reconstructed_mod[:, k, :]*100*grid_levels_mod[k]
        streamfunction_ai_reconstructed[:, k, :] = constant*cos_lat*integral_ai_reconstructed[:, k, :]
        integral_fg_reconstructed[:, k, :] = 0.5*meridional_wind_ERA5_fg_1980_2024_reconstructed_mod[:, k, :]*100*grid_levels_mod[k]
        streamfunction_fg_reconstructed[:, k, :] = constant*cos_lat*integral_fg_reconstructed[:, k, :]
        integral_an_reconstructed[:, k, :] = 0.5*meridional_wind_ERA5_an_1980_2024_reconstructed_mod[:, k, :]*100*grid_levels_mod[k]
        streamfunction_an_reconstructed[:, k, :] = constant*cos_lat*integral_an_reconstructed[:, k, :]
        integral_radiosondes_reconstructed[:, k, :] = 0.5*meridional_wind_radiosondes_1980_2024_reconstructed_mod[:, k, :]*100*grid_levels_mod[k]
        streamfunction_radiosondes_reconstructed[:, k, :] = constant*cos_lat*integral_radiosondes_reconstructed[:, k, :]
    else:
        integral_an_original[:, k, :] = integral_an_original[:, k-1, :] + 0.5*np.nansum(meridional_wind_ERA5_an_1980_2024_original_mod[:, k-1:k+1, :], axis=1)*100*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
        streamfunction_an_original[:, k, :] = constant*cos_lat*integral_an_original[:, k, :]
        integral_ai_reconstructed[:, k, :] = integral_ai_reconstructed[:, k-1, :] + 0.5*np.nansum(meridional_wind_ERA5_ai_1980_2024_reconstructed_mod[:, k-1:k+1, :], axis=1)*100*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
        streamfunction_ai_reconstructed[:, k, :] = constant*cos_lat*integral_ai_reconstructed[:, k, :]
        integral_fg_reconstructed[:, k, :] = integral_fg_reconstructed[:, k-1, :] + 0.5*np.nansum(meridional_wind_ERA5_fg_1980_2024_reconstructed_mod[:, k-1:k+1, :], axis=1)*100*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
        streamfunction_fg_reconstructed[:, k, :] = constant*cos_lat*integral_fg_reconstructed[:, k, :]
        integral_an_reconstructed[:, k, :] = integral_an_reconstructed[:, k-1, :] + 0.5*np.nansum(meridional_wind_ERA5_an_1980_2024_reconstructed_mod[:, k-1:k+1, :], axis=1)*100*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
        streamfunction_an_reconstructed[:, k, :] = constant*cos_lat*integral_an_reconstructed[:, k, :]
        integral_radiosondes_reconstructed[:, k, :] = integral_radiosondes_reconstructed[:, k-1, :] + 0.5*np.nansum(meridional_wind_radiosondes_1980_2024_reconstructed_mod[:, k-1:k+1, :], axis=1)*100*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
        streamfunction_radiosondes_reconstructed[:, k, :] = constant*cos_lat*integral_radiosondes_reconstructed[:, k, :]

integral_ERA5_an_reconstructed = np.zeros((len(meridional_wind_ERA5_an_1980_2024_reconstructed_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
streamfunction_ERA5_an_reconstructed = np.zeros((len(meridional_wind_ERA5_an_1980_2024_reconstructed_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
integral_ERA5_fg_reconstructed = np.zeros((len(meridional_wind_ERA5_fg_1980_2024_reconstructed_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
streamfunction_ERA5_fg_reconstructed = np.zeros((len(meridional_wind_ERA5_fg_1980_2024_reconstructed_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
integral_ERA5_fgdep_reconstructed = np.zeros((len(meridional_wind_ERA5_fgdep_1980_2024_reconstructed_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
streamfunction_ERA5_fgdep_reconstructed = np.zeros((len(meridional_wind_ERA5_fgdep_1980_2024_reconstructed_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
integral_ERA5_ai_reconstructed = np.zeros((len(meridional_wind_ERA5_ai_1980_2024_reconstructed_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
streamfunction_ERA5_ai_reconstructed = np.zeros((len(meridional_wind_ERA5_ai_1980_2024_reconstructed_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
integral_JRA3Q_an_reconstructed = np.zeros((len(meridional_wind_JRA3Q_an_1980_2024_reconstructed_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
streamfunction_JRA3Q_an_reconstructed = np.zeros((len(meridional_wind_JRA3Q_an_1980_2024_reconstructed_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
integral_JRA55_an_reconstructed = np.zeros((len(meridional_wind_JRA55_an_1980_2023_reconstructed_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
streamfunction_JRA55_an_reconstructed = np.zeros((len(meridional_wind_JRA55_an_1980_2023_reconstructed_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
integral_MERRA2_an_reconstructed = np.zeros((len(meridional_wind_MERRA2_an_1980_2024_reconstructed_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
streamfunction_MERRA2_an_reconstructed = np.zeros((len(meridional_wind_MERRA2_an_1980_2024_reconstructed_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
integral_NOAA_an_reconstructed = np.zeros((len(meridional_wind_NOAA_an_1980_2015_reconstructed_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
streamfunction_NOAA_an_reconstructed = np.zeros((len(meridional_wind_NOAA_an_1980_2015_reconstructed_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
integral_radiosondes_reconstructed = np.zeros((len(meridional_wind_radiosondes_1980_2024_reconstructed_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
streamfunction_radiosondes_reconstructed = np.zeros((len(meridional_wind_radiosondes_1980_2024_reconstructed_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)

cos_lat = np.cos(angle_constant*np.array(unique_lats)[:])

for m in range(len(years)):
    for k in range(len(grid_levels_mod)):
        if k == 0:
            integral_ERA5_an_reconstructed[m, k, :] = 0.5*meridional_wind_ERA5_an_1980_2024_reconstructed_mod[m, k, :]*100*grid_levels_mod[k]
            streamfunction_ERA5_an_reconstructed[m, k, :] = constant*cos_lat*integral_ERA5_an_reconstructed[m, k, :]
            integral_ERA5_fg_reconstructed[m, k, :] = 0.5*meridional_wind_ERA5_fg_1980_2024_reconstructed_mod[m, k, :]*100*grid_levels_mod[k]
            streamfunction_ERA5_fg_reconstructed[m, k, :] = constant*cos_lat*integral_ERA5_fg_reconstructed[m, k, :]
            integral_ERA5_fgdep_reconstructed[m, k, :] = 0.5*meridional_wind_ERA5_fgdep_1980_2024_reconstructed_mod[m, k, :]*100*grid_levels_mod[k]
            streamfunction_ERA5_fgdep_reconstructed[m, k, :] = constant*cos_lat*integral_ERA5_fgdep_reconstructed[m, k, :]
            integral_ERA5_ai_reconstructed[m, k, :] = 0.5*meridional_wind_ERA5_ai_1980_2024_reconstructed_mod[m, k, :]*100*grid_levels_mod[k]
            streamfunction_ERA5_ai_reconstructed[m, k, :] = constant*cos_lat*integral_ERA5_ai_reconstructed[m, k, :]
            integral_JRA3Q_an_reconstructed[m, k, :] = 0.5*meridional_wind_JRA3Q_an_1980_2024_reconstructed_mod[m, k, :]*100*grid_levels_mod[k]
            streamfunction_JRA3Q_an_reconstructed[m, k, :] = constant*cos_lat*integral_JRA3Q_an_reconstructed[m, k, :]
            if years[m] <= 2023:
                integral_JRA55_an_reconstructed[m, k, :] = 0.5*meridional_wind_JRA55_an_1980_2023_reconstructed_mod[m, k, :]*100*grid_levels_mod[k]
                streamfunction_JRA55_an_reconstructed[m, k, :] = constant*cos_lat*integral_JRA55_an_reconstructed[m, k, :]
            integral_MERRA2_an_reconstructed[m, k, :] = 0.5*meridional_wind_MERRA2_an_1980_2024_reconstructed_mod[m, k, :]*100*grid_levels_mod[k]
            streamfunction_MERRA2_an_reconstructed[m, k, :] = constant*cos_lat*integral_MERRA2_an_reconstructed[m, k, :]
            if years[m] <= 2015:
                integral_NOAA_an_reconstructed[m, k, :] = 0.5*meridional_wind_NOAA_an_1980_2015_reconstructed_mod[m, k, :]*100*grid_levels_mod[k]
                streamfunction_NOAA_an_reconstructed[m, k, :] = constant*cos_lat*integral_NOAA_an_reconstructed[m, k, :]
            integral_radiosondes_reconstructed[m, k, :] = 0.5*meridional_wind_radiosondes_1980_2024_reconstructed_mod[m, k, :]*100*grid_levels_mod[k]
            streamfunction_radiosondes_reconstructed[m, k, :] = constant*cos_lat*integral_radiosondes_reconstructed[m, k, :]
        else:
            integral_ERA5_an_reconstructed[m, k, :] = integral_ERA5_an_reconstructed[m, k-1, :] + 0.5*np.nansum(meridional_wind_ERA5_an_1980_2024_reconstructed_mod[m, k-1:k+1, :], axis=0)*100*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
            streamfunction_ERA5_an_reconstructed[m, k, :] = constant*cos_lat*integral_ERA5_an_reconstructed[m, k, :]
            integral_ERA5_fg_reconstructed[m, k, :] = integral_ERA5_fg_reconstructed[m, k-1, :] + 0.5*np.nansum(meridional_wind_ERA5_fg_1980_2024_reconstructed_mod[m, k-1:k+1, :], axis=0)*100*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
            streamfunction_ERA5_fg_reconstructed[m, k, :] = constant*cos_lat*integral_ERA5_fg_reconstructed[m, k, :]
            integral_ERA5_fgdep_reconstructed[m, k, :] = integral_ERA5_fgdep_reconstructed[m, k-1, :] + 0.5*np.nansum(meridional_wind_ERA5_fgdep_1980_2024_reconstructed_mod[m, k-1:k+1, :], axis=0)*100*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
            streamfunction_ERA5_fgdep_reconstructed[m, k, :] = constant*cos_lat*integral_ERA5_fgdep_reconstructed[m, k, :]
            integral_ERA5_ai_reconstructed[m, k, :] = integral_ERA5_ai_reconstructed[m, k-1, :] + 0.5*np.nansum(meridional_wind_ERA5_ai_1980_2024_reconstructed_mod[m, k-1:k+1, :], axis=0)*100*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
            streamfunction_ERA5_ai_reconstructed[m, k, :] = constant*cos_lat*integral_ERA5_ai_reconstructed[m, k, :]
            integral_JRA3Q_an_reconstructed[m, k, :] = integral_JRA3Q_an_reconstructed[m, k-1, :] + 0.5*np.nansum(meridional_wind_JRA3Q_an_1980_2024_reconstructed_mod[m, k-1:k+1, :], axis=0)*100*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
            streamfunction_JRA3Q_an_reconstructed[m, k, :] = constant*cos_lat*integral_JRA3Q_an_reconstructed[m, k, :]
            if years[m] <= 2023:
                integral_JRA55_an_reconstructed[m, k, :] = integral_JRA55_an_reconstructed[m, k-1, :] + 0.5*np.nansum(meridional_wind_JRA55_an_1980_2023_reconstructed_mod[m, k-1:k+1, :], axis=0)*100*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
                streamfunction_JRA55_an_reconstructed[m, k, :] = constant*cos_lat*integral_JRA55_an_reconstructed[m, k, :]
            integral_MERRA2_an_reconstructed[m, k, :] = integral_MERRA2_an_reconstructed[m, k-1, :] + 0.5*np.nansum(meridional_wind_MERRA2_an_1980_2024_reconstructed_mod[m, k-1:k+1, :], axis=0)*100*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
            streamfunction_MERRA2_an_reconstructed[m, k, :] = constant*cos_lat*integral_MERRA2_an_reconstructed[m, k, :]
            if years[m] <= 2015:
                integral_NOAA_an_reconstructed[m, k, :] = integral_NOAA_an_reconstructed[m, k-1, :] + 0.5*np.nansum(meridional_wind_NOAA_an_1980_2015_reconstructed_mod[m, k-1:k+1, :], axis=0)*100*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
                streamfunction_NOAA_an_reconstructed[m, k, :] = constant*cos_lat*integral_NOAA_an_reconstructed[m, k, :]
            integral_radiosondes_reconstructed[m, k, :] = integral_radiosondes_reconstructed[m, k-1, :] + 0.5*np.nansum(meridional_wind_radiosondes_1980_2024_reconstructed_mod[m, k-1:k+1, :], axis=0)*100*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
            streamfunction_radiosondes_reconstructed[m, k, :] = constant*cos_lat*integral_radiosondes_reconstructed[m, k, :]

streamfunction_NHC_average_ERA5_an_reconstructed = np.zeros(len(years), dtype=np.float32)
streamfunction_NHC_average_ERA5_fg_reconstructed = np.zeros(len(years), dtype=np.float32)
streamfunction_NHC_average_ERA5_fgdep_reconstructed = np.zeros(len(years), dtype=np.float32)
streamfunction_NHC_average_ERA5_ai_reconstructed = np.zeros(len(years), dtype=np.float32)
streamfunction_NHC_average_JRA3Q_an_reconstructed = np.zeros(len(years), dtype=np.float32)
streamfunction_NHC_average_JRA55_an_reconstructed = np.zeros(len(years)-1, dtype=np.float32)
streamfunction_NHC_average_MERRA2_an_reconstructed = np.zeros(len(years), dtype=np.float32)
streamfunction_NHC_average_NOAA_an_reconstructed = np.zeros(len(years)-9, dtype=np.float32)
streamfunction_NHC_average_radiosondes_reconstructed = np.zeros(len(years), dtype=np.float32)
streamfunction_NHC_average_radiosondes_2015_reconstructed = np.zeros(len(years)-9, dtype=np.float32)

streamfunction_NHC_average_ERA5_an_reconstructed_mod = np.zeros(len(years), dtype=np.float32)
streamfunction_NHC_average_ERA5_fg_reconstructed_mod = np.zeros(len(years), dtype=np.float32)
streamfunction_NHC_average_ERA5_fgdep_reconstructed_mod = np.zeros(len(years), dtype=np.float32)
streamfunction_NHC_average_ERA5_ai_reconstructed_mod = np.zeros(len(years), dtype=np.float32)
streamfunction_NHC_average_JRA3Q_an_reconstructed_mod = np.zeros(len(years), dtype=np.float32)
streamfunction_NHC_average_JRA55_an_reconstructed_mod = np.zeros(len(years)-1, dtype=np.float32)
streamfunction_NHC_average_MERRA2_an_reconstructed_mod = np.zeros(len(years), dtype=np.float32)
streamfunction_NHC_average_NOAA_an_reconstructed_mod = np.zeros(len(years)-9, dtype=np.float32)
streamfunction_NHC_average_radiosondes_reconstructed_mod = np.zeros(len(years), dtype=np.float32)
streamfunction_NHC_average_radiosondes_2015_reconstructed_mod = np.zeros(len(years)-9, dtype=np.float32)

streamfunction_NHC_average_ERA5_an_reconstructed_points = np.zeros((2, len(years)), dtype=np.float32)
streamfunction_NHC_average_ERA5_fg_reconstructed_points = np.zeros((2, len(years)), dtype=np.float32)
streamfunction_NHC_average_ERA5_fgdep_reconstructed_points = np.zeros((2, len(years)), dtype=np.float32)
streamfunction_NHC_average_ERA5_ai_reconstructed_points = np.zeros((2, len(years)), dtype=np.float32)
streamfunction_NHC_average_JRA3Q_an_reconstructed_points = np.zeros((2, len(years)), dtype=np.float32)
streamfunction_NHC_average_JRA55_an_reconstructed_points = np.zeros((2, len(years)-1), dtype=np.float32)
streamfunction_NHC_average_MERRA2_an_reconstructed_points = np.zeros((2, len(years)), dtype=np.float32)
streamfunction_NHC_average_NOAA_an_reconstructed_points = np.zeros((2, len(years)-9), dtype=np.float32)
streamfunction_NHC_average_radiosondes_reconstructed_points = np.zeros((2, len(years)), dtype=np.float32)
streamfunction_NHC_average_radiosondes_2015_reconstructed_points = np.zeros((2, len(years)-9), dtype=np.float32)

for m in range(len(years)):
    sum_ERA5_an_recon = 0
    sum_ERA5_fg_recon = 0
    sum_ERA5_fgdep_recon = 0
    sum_ERA5_ai_recon = 0
    sum_JRA3Q_an_recon = 0
    sum_JRA55_an_recon = 0
    sum_MERRA2_an_recon = 0
    sum_NOAA_an_recon = 0
    sum_radiosondes_recon = 0
    
    index_ERA5_an_recon = 0
    index_ERA5_fg_recon = 0
    index_ERA5_fgdep_recon = 0
    index_ERA5_ai_recon = 0
    index_JRA3Q_an_recon = 0
    index_JRA55_an_recon = 0
    index_MERRA2_an_recon = 0
    index_NOAA_an_recon = 0
    index_radiosondes_recon = 0
    
    sum_ERA5_an_recon_mod = 0
    sum_ERA5_fg_recon_mod = 0
    sum_ERA5_fgdep_recon_mod = 0
    sum_ERA5_ai_recon_mod = 0
    sum_JRA3Q_an_recon_mod = 0
    sum_JRA55_an_recon_mod = 0
    sum_MERRA2_an_recon_mod = 0
    sum_NOAA_an_recon_mod = 0
    sum_radiosondes_recon_mod = 0
    
    index_ERA5_an_recon_mod = 0
    index_ERA5_fg_recon_mod = 0
    index_ERA5_fgdep_recon_mod = 0
    index_ERA5_ai_recon_mod = 0
    index_JRA3Q_an_recon_mod = 0
    index_JRA55_an_recon_mod = 0
    index_MERRA2_an_recon_mod = 0
    index_NOAA_an_recon_mod = 0
    index_radiosondes_recon_mod = 0
    
    for k in range(len(grid_levels_mod)):
        if grid_levels_mod[k] >= 100. and grid_levels_mod[k] % 50 == 0:
            sum_ERA5_an_recon = sum_ERA5_an_recon + sum([streamfunction_ERA5_an_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_ERA5_an_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
            index_ERA5_an_recon = index_ERA5_an_recon + len([streamfunction_ERA5_an_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_ERA5_an_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
            sum_ERA5_fg_recon = sum_ERA5_fg_recon + sum([streamfunction_ERA5_fg_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_ERA5_fg_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
            index_ERA5_fg_recon = index_ERA5_fg_recon + len([streamfunction_ERA5_fg_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_ERA5_fg_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
            sum_ERA5_fgdep_recon = sum_ERA5_fgdep_recon + sum([streamfunction_ERA5_fgdep_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_ERA5_fgdep_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
            index_ERA5_fgdep_recon = index_ERA5_fgdep_recon + len([streamfunction_ERA5_fgdep_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_ERA5_fgdep_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
            sum_ERA5_ai_recon = sum_ERA5_ai_recon + sum([streamfunction_ERA5_ai_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_ERA5_ai_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
            index_ERA5_ai_recon = index_ERA5_ai_recon + len([streamfunction_ERA5_ai_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_ERA5_ai_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
            sum_JRA3Q_an_recon = sum_JRA3Q_an_recon + sum([streamfunction_JRA3Q_an_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_JRA3Q_an_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
            index_JRA3Q_an_recon = index_JRA3Q_an_recon + len([streamfunction_JRA3Q_an_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_JRA3Q_an_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
            if years[m] <= 2023:
                sum_JRA55_an_recon = sum_JRA55_an_recon + sum([streamfunction_JRA55_an_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_JRA55_an_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
                index_JRA55_an_recon = index_JRA55_an_recon + len([streamfunction_JRA55_an_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_JRA55_an_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
            sum_MERRA2_an_recon = sum_MERRA2_an_recon + sum([streamfunction_MERRA2_an_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_MERRA2_an_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
            index_MERRA2_an_recon = index_MERRA2_an_recon + len([streamfunction_MERRA2_an_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_MERRA2_an_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
            if years[m] <= 2015:
                sum_NOAA_an_recon = sum_NOAA_an_recon + sum([streamfunction_NOAA_an_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_NOAA_an_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
                index_NOAA_an_recon = index_NOAA_an_recon + len([streamfunction_NOAA_an_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_NOAA_an_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
            sum_radiosondes_recon = sum_radiosondes_recon + sum([streamfunction_radiosondes_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_radiosondes_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
            index_radiosondes_recon = index_radiosondes_recon + len([streamfunction_radiosondes_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_radiosondes_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
        
        if (grid_levels_mod[k] >= 100. and grid_levels_mod[k] % 50 == 0) or grid_levels_mod[k] == 70.:
            sum_ERA5_an_recon_mod = sum_ERA5_an_recon_mod + sum([streamfunction_ERA5_an_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_ERA5_an_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
            index_ERA5_an_recon_mod = index_ERA5_an_recon_mod + len([streamfunction_ERA5_an_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_ERA5_an_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
            sum_ERA5_fg_recon_mod = sum_ERA5_fg_recon_mod + sum([streamfunction_ERA5_fg_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_ERA5_fg_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
            index_ERA5_fg_recon_mod = index_ERA5_fg_recon_mod + len([streamfunction_ERA5_fg_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_ERA5_fg_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
            sum_ERA5_fgdep_recon_mod = sum_ERA5_fgdep_recon_mod + sum([streamfunction_ERA5_fgdep_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_ERA5_fgdep_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
            index_ERA5_fgdep_recon_mod = index_ERA5_fgdep_recon_mod + len([streamfunction_ERA5_fgdep_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_ERA5_fgdep_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
            sum_ERA5_ai_recon_mod = sum_ERA5_ai_recon_mod + sum([streamfunction_ERA5_ai_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_ERA5_ai_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
            index_ERA5_ai_recon_mod = index_ERA5_ai_recon_mod + len([streamfunction_ERA5_ai_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_ERA5_ai_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
            sum_JRA3Q_an_recon_mod = sum_JRA3Q_an_recon_mod + sum([streamfunction_JRA3Q_an_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_JRA3Q_an_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
            index_JRA3Q_an_recon_mod = index_JRA3Q_an_recon_mod + len([streamfunction_JRA3Q_an_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_JRA3Q_an_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
            if years[m] <= 2023:
                sum_JRA55_an_recon_mod = sum_JRA55_an_recon_mod + sum([streamfunction_JRA55_an_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_JRA55_an_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
                index_JRA55_an_recon_mod = index_JRA55_an_recon_mod + len([streamfunction_JRA55_an_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_JRA55_an_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
            sum_MERRA2_an_recon_mod = sum_MERRA2_an_recon_mod + sum([streamfunction_MERRA2_an_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_MERRA2_an_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
            index_MERRA2_an_recon_mod = index_MERRA2_an_recon_mod + len([streamfunction_MERRA2_an_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_MERRA2_an_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
            if years[m] <= 2015:
                sum_NOAA_an_recon_mod = sum_NOAA_an_recon_mod + sum([streamfunction_NOAA_an_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_NOAA_an_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
                index_NOAA_an_recon_mod = index_NOAA_an_recon_mod + len([streamfunction_NOAA_an_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_NOAA_an_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
            sum_radiosondes_recon_mod = sum_radiosondes_recon_mod + sum([streamfunction_radiosondes_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_radiosondes_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
            index_radiosondes_recon_mod = index_radiosondes_recon_mod + len([streamfunction_radiosondes_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_radiosondes_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
    
    streamfunction_NHC_average_ERA5_an_reconstructed[m] = sum_ERA5_an_recon/index_ERA5_an_recon
    streamfunction_NHC_average_ERA5_fg_reconstructed[m] = sum_ERA5_fg_recon/index_ERA5_fg_recon
    if index_ERA5_fgdep_recon != 0.:
        streamfunction_NHC_average_ERA5_fgdep_reconstructed[m] = sum_ERA5_fgdep_recon/index_ERA5_fgdep_recon
    streamfunction_NHC_average_ERA5_ai_reconstructed[m] = sum_ERA5_ai_recon/index_ERA5_ai_recon
    streamfunction_NHC_average_JRA3Q_an_reconstructed[m] = sum_JRA3Q_an_recon/index_JRA3Q_an_recon
    if years[m] <= 2023:
        streamfunction_NHC_average_JRA55_an_reconstructed[m] = sum_JRA55_an_recon/index_JRA55_an_recon
    streamfunction_NHC_average_MERRA2_an_reconstructed[m] = sum_MERRA2_an_recon/index_MERRA2_an_recon
    if years[m] <= 2015:
        streamfunction_NHC_average_NOAA_an_reconstructed[m] = sum_NOAA_an_recon/index_NOAA_an_recon
    streamfunction_NHC_average_radiosondes_reconstructed[m] = sum_radiosondes_recon/index_radiosondes_recon
    
    streamfunction_NHC_average_ERA5_an_reconstructed_mod[m] = sum_ERA5_an_recon_mod/index_ERA5_an_recon_mod
    streamfunction_NHC_average_ERA5_fg_reconstructed_mod[m] = sum_ERA5_fg_recon_mod/index_ERA5_fg_recon_mod
    if index_ERA5_fgdep_recon_mod != 0.:
        streamfunction_NHC_average_ERA5_fgdep_reconstructed_mod[m] = sum_ERA5_fgdep_recon_mod/index_ERA5_fgdep_recon_mod
    streamfunction_NHC_average_ERA5_ai_reconstructed_mod[m] = sum_ERA5_ai_recon_mod/index_ERA5_ai_recon_mod
    streamfunction_NHC_average_JRA3Q_an_reconstructed_mod[m] = sum_JRA3Q_an_recon_mod/index_JRA3Q_an_recon_mod
    if years[m] <= 2023:
        streamfunction_NHC_average_JRA55_an_reconstructed_mod[m] = sum_JRA55_an_recon_mod/index_JRA55_an_recon_mod
    streamfunction_NHC_average_MERRA2_an_reconstructed_mod[m] = sum_MERRA2_an_recon_mod/index_MERRA2_an_recon_mod
    if years[m] <= 2015:
        streamfunction_NHC_average_NOAA_an_reconstructed_mod[m] = sum_NOAA_an_recon_mod/index_NOAA_an_recon_mod
    streamfunction_NHC_average_radiosondes_reconstructed_mod[m] = sum_radiosondes_recon_mod/index_radiosondes_recon_mod
    
    streamfunction_NHC_average_ERA5_an_reconstructed_points[0, m] = index_ERA5_an_recon
    streamfunction_NHC_average_ERA5_fg_reconstructed_points[0, m] = index_ERA5_fg_recon
    streamfunction_NHC_average_ERA5_fgdep_reconstructed_points[0, m] = index_ERA5_fgdep_recon
    streamfunction_NHC_average_ERA5_ai_reconstructed_points[0, m] = index_ERA5_ai_recon
    streamfunction_NHC_average_JRA3Q_an_reconstructed_points[0, m] = index_JRA3Q_an_recon
    if years[m] <= 2023:
        streamfunction_NHC_average_JRA55_an_reconstructed_points[0, m] = index_JRA55_an_recon
    streamfunction_NHC_average_MERRA2_an_reconstructed_points[0, m] = index_MERRA2_an_recon
    if years[m] <= 2015:
        streamfunction_NHC_average_NOAA_an_reconstructed_points[0, m] = index_NOAA_an_recon
    streamfunction_NHC_average_radiosondes_reconstructed_points[0, m] = index_radiosondes_recon
    
    streamfunction_NHC_average_ERA5_an_reconstructed_points[1, m] = index_ERA5_an_recon_mod
    streamfunction_NHC_average_ERA5_fg_reconstructed_points[1, m] = index_ERA5_fg_recon_mod
    streamfunction_NHC_average_ERA5_fgdep_reconstructed_points[1, m] = index_ERA5_fgdep_recon_mod
    streamfunction_NHC_average_ERA5_ai_reconstructed_points[1, m] = index_ERA5_ai_recon_mod
    streamfunction_NHC_average_JRA3Q_an_reconstructed_points[1, m] = index_JRA3Q_an_recon_mod
    if years[m] <= 2023:
        streamfunction_NHC_average_JRA55_an_reconstructed_points[1, m] = index_JRA55_an_recon_mod
    streamfunction_NHC_average_MERRA2_an_reconstructed_points[1, m] = index_MERRA2_an_recon_mod
    if years[m] <= 2015:
        streamfunction_NHC_average_NOAA_an_reconstructed_points[1, m] = index_NOAA_an_recon_mod
    streamfunction_NHC_average_radiosondes_reconstructed_points[1, m] = index_radiosondes_recon_mod
    print(years[m], sum_ERA5_an_recon, index_ERA5_an_recon, len(grid_levels_mod)*len(unique_lats))
plt.figure(figsize=fig_size_4)
sub_plot = plt.subplot()
_min = min(np.nanmin(streamfunction_NHC_average_radiosondes_reconstructed_points), np.nanmin(streamfunction_NHC_average_ERA5_an_reconstructed_points), np.nanmin(streamfunction_NHC_average_JRA3Q_an_reconstructed_points), np.nanmin(streamfunction_NHC_average_JRA55_an_reconstructed_points), np.nanmin(streamfunction_NHC_average_MERRA2_an_reconstructed_points), np.nanmin(streamfunction_NHC_average_NOAA_an_reconstructed_points))
_max = max(np.nanmax(streamfunction_NHC_average_radiosondes_reconstructed_points), np.nanmax(streamfunction_NHC_average_ERA5_an_reconstructed_points), np.nanmax(streamfunction_NHC_average_JRA3Q_an_reconstructed_points), np.nanmax(streamfunction_NHC_average_JRA55_an_reconstructed_points), np.nanmax(streamfunction_NHC_average_MERRA2_an_reconstructed_points), np.nanmax(streamfunction_NHC_average_NOAA_an_reconstructed_points))
print("(min, max) for number of grid points with psi >= 0: ", _min, _max)
plt.plot(years[:-9], streamfunction_NHC_average_NOAA_an_reconstructed_points[0], color='C2', linestyle=':', linewidth=2, marker='o', markersize=6, label='NOAA')
plt.plot(years, streamfunction_NHC_average_MERRA2_an_reconstructed_points[0], color='C6', linestyle=':', linewidth=2, marker='o', markersize=6, label='MERRA-2')
plt.plot(years[:-1], streamfunction_NHC_average_JRA55_an_reconstructed_points[0], color='C5', linestyle='--', linewidth=2, marker='o', markersize=6, label='JRA-55')
plt.plot(years, streamfunction_NHC_average_JRA3Q_an_reconstructed_points[0], color='C3', linestyle='--', linewidth=2, marker='o', markersize=6, label='JRA-3Q')
plt.plot(years, streamfunction_NHC_average_ERA5_an_reconstructed_points[0], color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, label='ERA5')
plt.plot(years, streamfunction_NHC_average_radiosondes_reconstructed_points[0], color='C1', linestyle='-', linewidth=2, marker='o', markersize=6, label='obs.')
plt.plot(years[:-9], streamfunction_NHC_average_NOAA_an_reconstructed_points[1], color='C2', linestyle=':', linewidth=1.5, marker='o', markersize=4, markeredgecolor='black', markeredgewidth=1, label='NOAA mod')
plt.plot(years, streamfunction_NHC_average_MERRA2_an_reconstructed_points[1], color='C6', linestyle=':', linewidth=1.5, marker='o', markersize=4, markeredgecolor='black', markeredgewidth=1, label='MERRA-2 mod')
plt.plot(years[:-1], streamfunction_NHC_average_JRA55_an_reconstructed_points[1], color='C5', linestyle='--', linewidth=1.5, marker='o', markersize=4, markeredgecolor='black', markeredgewidth=1, label='JRA-55 mod')
plt.plot(years, streamfunction_NHC_average_JRA3Q_an_reconstructed_points[1], color='C3', linestyle='--', linewidth=1.5, marker='o', markersize=4, markeredgecolor='black', markeredgewidth=1, label='JRA-3Q mod')
plt.plot(years, streamfunction_NHC_average_ERA5_an_reconstructed_points[1], color='C0', linestyle='-', linewidth=1.5, marker='o', markersize=4, markeredgecolor='black', markeredgewidth=1, label='ERA5 mod')
plt.plot(years, streamfunction_NHC_average_radiosondes_reconstructed_points[1], color='C1', linestyle='-', linewidth=1.5, marker='o', markersize=4, markeredgecolor='black', markeredgewidth=1, label='obs. mod')
sub_plot.axhline(c="k", zorder=-1)
sub_plot.axvline(c="k", zorder=-1)
sub_plot.legend(ncol=4, loc="best", framealpha=0.95)
axis_x = "Year"
axis_y = "Time series of total NHC grid points"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim([1979, 2025])
sub_plot.set_xticks(np.linspace(1980, 2020, 9))
sub_plot.set_xticks(np.linspace(1980, 2024, 45), minor=True)
sub_plot.set_ylim(140., 380.)
sub_plot.set_yticks(np.linspace(140., 380., 7))
sub_plot.set_yticks(np.linspace(140., 380., 13), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_analysis_observations_time_series_1980_2024_NHC_reconstructed_points_mod.pdf", dpi=300)
title = "Number of NHC grid points, 1980-2024"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_analysis_observations_time_series_1980_2024_NHC_reconstructed_points.pdf", dpi=300)

streamfunction_NHC_average_ERA5_an_reconstructed = streamfunction_NHC_average_ERA5_an_reconstructed/(10**11)
streamfunction_NHC_average_ERA5_fg_reconstructed = streamfunction_NHC_average_ERA5_fg_reconstructed/(10**11)
streamfunction_NHC_average_ERA5_fgdep_reconstructed = streamfunction_NHC_average_ERA5_fgdep_reconstructed/(10**11)
streamfunction_NHC_average_ERA5_ai_reconstructed = streamfunction_NHC_average_ERA5_ai_reconstructed/(10**11)
streamfunction_NHC_average_JRA3Q_an_reconstructed = streamfunction_NHC_average_JRA3Q_an_reconstructed/(10**11)
streamfunction_NHC_average_JRA55_an_reconstructed = streamfunction_NHC_average_JRA55_an_reconstructed/(10**11)
streamfunction_NHC_average_MERRA2_an_reconstructed = streamfunction_NHC_average_MERRA2_an_reconstructed/(10**11)
streamfunction_NHC_average_NOAA_an_reconstructed = streamfunction_NHC_average_NOAA_an_reconstructed/(10**11)
streamfunction_NHC_average_radiosondes_reconstructed = streamfunction_NHC_average_radiosondes_reconstructed/(10**11)

streamfunction_NHC_average_ERA5_an_reconstructed_mod = streamfunction_NHC_average_ERA5_an_reconstructed_mod/(10**11)
streamfunction_NHC_average_ERA5_fg_reconstructed_mod = streamfunction_NHC_average_ERA5_fg_reconstructed_mod/(10**11)
streamfunction_NHC_average_ERA5_fgdep_reconstructed_mod = streamfunction_NHC_average_ERA5_fgdep_reconstructed_mod/(10**11)
streamfunction_NHC_average_ERA5_ai_reconstructed_mod = streamfunction_NHC_average_ERA5_ai_reconstructed_mod/(10**11)
streamfunction_NHC_average_JRA3Q_an_reconstructed_mod = streamfunction_NHC_average_JRA3Q_an_reconstructed_mod/(10**11)
streamfunction_NHC_average_JRA55_an_reconstructed_mod = streamfunction_NHC_average_JRA55_an_reconstructed_mod/(10**11)
streamfunction_NHC_average_MERRA2_an_reconstructed_mod = streamfunction_NHC_average_MERRA2_an_reconstructed_mod/(10**11)
streamfunction_NHC_average_NOAA_an_reconstructed_mod = streamfunction_NHC_average_NOAA_an_reconstructed_mod/(10**11)
streamfunction_NHC_average_radiosondes_reconstructed_mod = streamfunction_NHC_average_radiosondes_reconstructed_mod/(10**11)

plt.figure(figsize=fig_size_4)
sub_plot = plt.subplot()
_min = min(np.nanmin(streamfunction_NHC_average_radiosondes_reconstructed), np.nanmin(streamfunction_NHC_average_ERA5_an_reconstructed), np.nanmin(streamfunction_NHC_average_JRA3Q_an_reconstructed), np.nanmin(streamfunction_NHC_average_JRA55_an_reconstructed), np.nanmin(streamfunction_NHC_average_MERRA2_an_reconstructed), np.nanmin(streamfunction_NHC_average_NOAA_an_reconstructed), np.nanmin(streamfunction_NHC_average_radiosondes_reconstructed_mod), np.nanmin(streamfunction_NHC_average_ERA5_an_reconstructed_mod), np.nanmin(streamfunction_NHC_average_JRA3Q_an_reconstructed_mod), np.nanmin(streamfunction_NHC_average_JRA55_an_reconstructed_mod), np.nanmin(streamfunction_NHC_average_MERRA2_an_reconstructed_mod), np.nanmin(streamfunction_NHC_average_NOAA_an_reconstructed_mod))
_max = max(np.nanmax(streamfunction_NHC_average_radiosondes_reconstructed), np.nanmax(streamfunction_NHC_average_ERA5_an_reconstructed), np.nanmax(streamfunction_NHC_average_JRA3Q_an_reconstructed), np.nanmax(streamfunction_NHC_average_JRA55_an_reconstructed), np.nanmax(streamfunction_NHC_average_MERRA2_an_reconstructed), np.nanmax(streamfunction_NHC_average_NOAA_an_reconstructed), np.nanmax(streamfunction_NHC_average_radiosondes_reconstructed_mod), np.nanmax(streamfunction_NHC_average_ERA5_an_reconstructed_mod), np.nanmax(streamfunction_NHC_average_JRA3Q_an_reconstructed_mod), np.nanmax(streamfunction_NHC_average_JRA55_an_reconstructed_mod), np.nanmax(streamfunction_NHC_average_MERRA2_an_reconstructed_mod), np.nanmax(streamfunction_NHC_average_NOAA_an_reconstructed_mod))
print("(min, max) for psi_NHC_average: ", _min, _max)
plt.plot(years[:-9], streamfunction_NHC_average_NOAA_an_reconstructed, color='C2', linestyle=':', linewidth=2, marker='o', markersize=6, label='NOAA')
plt.plot(years, streamfunction_NHC_average_MERRA2_an_reconstructed, color='C6', linestyle=':', linewidth=2, marker='o', markersize=6, label='MERRA-2')
plt.plot(years[:-1], streamfunction_NHC_average_JRA55_an_reconstructed, color='C5', linestyle='--', linewidth=2, marker='o', markersize=6, label='JRA-55')
plt.plot(years, streamfunction_NHC_average_JRA3Q_an_reconstructed, color='C3', linestyle='--', linewidth=2, marker='o', markersize=6, label='JRA-3Q')
plt.plot(years, streamfunction_NHC_average_ERA5_an_reconstructed, color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, label='ERA5')
plt.plot(years, streamfunction_NHC_average_radiosondes_reconstructed, color='C1', linestyle='-', linewidth=2, marker='o', markersize=6, label='obs.')
plt.plot(years[:-9], streamfunction_NHC_average_NOAA_an_reconstructed_mod, color='C2', linestyle=':', linewidth=1.5, marker='o', markersize=4, markeredgecolor='black', markeredgewidth=1, label='NOAA mod')
plt.plot(years, streamfunction_NHC_average_MERRA2_an_reconstructed_mod, color='C6', linestyle=':', linewidth=1.5, marker='o', markersize=4, markeredgecolor='black', markeredgewidth=1, label='MERRA-2 mod')
plt.plot(years[:-1], streamfunction_NHC_average_JRA55_an_reconstructed_mod, color='C5', linestyle='--', linewidth=1.5, marker='o', markersize=4, markeredgecolor='black', markeredgewidth=1, label='JRA-55 mod')
plt.plot(years, streamfunction_NHC_average_JRA3Q_an_reconstructed_mod, color='C3', linestyle='--', linewidth=1.5, marker='o', markersize=4, markeredgecolor='black', markeredgewidth=1, label='JRA-3Q mod')
plt.plot(years, streamfunction_NHC_average_ERA5_an_reconstructed_mod, color='C0', linestyle='-', linewidth=1.5, marker='o', markersize=4, markeredgecolor='black', markeredgewidth=1, label='ERA5 mod')
plt.plot(years, streamfunction_NHC_average_radiosondes_reconstructed_mod, color='C1', linestyle='-', linewidth=1.5, marker='o', markersize=4, markeredgecolor='black', markeredgewidth=1, label='obs. mod')
sub_plot.axhline(c="k", zorder=-1)
sub_plot.axvline(c="k", zorder=-1)
sub_plot.legend(ncol=4, loc="best", framealpha=0.95)
axis_x = "Year"
axis_y = r"Time series of $\overline{\psi}$ [10$^{11}$ kg/s]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim([1979, 2025])
sub_plot.set_xticks(np.linspace(1980, 2020, 9))
sub_plot.set_xticks(np.linspace(1980, 2024, 45), minor=True)
sub_plot.set_ylim(0.1, 0.45)
sub_plot.set_yticks(np.linspace(0.1, 0.4, 4))
sub_plot.set_yticks(np.linspace(0.1, 0.4, 7), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_analysis_observations_time_series_1980_2024_NHC_reconstructed_average_mod.pdf", dpi=300)
title = r"$\overline{\psi}$(t), 1980-2024, NHC"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_analysis_observations_time_series_1980_2024_NHC_reconstructed_average.pdf", dpi=300)

print("NHC streamfunction average, ERA5 analysis MAE: ", streamfunction_NHC_average_ERA5_an_reconstructed)
print("NHC streamfunction average, ERA5 analysis MAE mod: ", streamfunction_NHC_average_ERA5_an_reconstructed_mod)

np.save(directory_name+"/streamfunction_average_ERA5_analysis_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+version+".npy", streamfunction_NHC_average_ERA5_an_reconstructed)
np.save(directory_name+"/streamfunction_average_ERA5_background_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+version+".npy", streamfunction_NHC_average_ERA5_fg_reconstructed)
np.save(directory_name+"/streamfunction_average_ERA5_background_departures_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+version+".npy", streamfunction_NHC_average_ERA5_fgdep_reconstructed)
np.save(directory_name+"/streamfunction_average_ERA5_analysis_increments_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+version+".npy", streamfunction_NHC_average_ERA5_ai_reconstructed)
np.save(directory_name+"/streamfunction_average_JRA3Q_analysis_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+version+".npy", streamfunction_NHC_average_JRA3Q_an_reconstructed)
np.save(directory_name+"/streamfunction_average_JRA55_analysis_1980_2023_NHC_reconstructed_"+reanalysis_mapping+"_v"+version+".npy", streamfunction_NHC_average_JRA55_an_reconstructed)
np.save(directory_name+"/streamfunction_average_MERRA2_analysis_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+version+".npy", streamfunction_NHC_average_MERRA2_an_reconstructed)
np.save(directory_name+"/streamfunction_average_NOAA_20CRv3_analysis_1980_2015_NHC_reconstructed_"+reanalysis_mapping+"_v"+version+".npy", streamfunction_NHC_average_NOAA_an_reconstructed)
np.save(directory_name+"/streamfunction_average_radiosondes_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+version+".npy", streamfunction_NHC_average_radiosondes_reconstructed)

np.save(directory_name+"/streamfunction_average_ERA5_analysis_1980_2024_NHC_reconstructed_mod_"+reanalysis_mapping+"_v"+version+".npy", streamfunction_NHC_average_ERA5_an_reconstructed_mod)
np.save(directory_name+"/streamfunction_average_ERA5_background_1980_2024_NHC_reconstructed_mod_"+reanalysis_mapping+"_v"+version+".npy", streamfunction_NHC_average_ERA5_fg_reconstructed_mod)
np.save(directory_name+"/streamfunction_average_ERA5_background_departures_1980_2024_NHC_reconstructed_mod_"+reanalysis_mapping+"_v"+version+".npy", streamfunction_NHC_average_ERA5_fgdep_reconstructed_mod)
np.save(directory_name+"/streamfunction_average_ERA5_analysis_increments_1980_2024_NHC_reconstructed_mod_"+reanalysis_mapping+"_v"+version+".npy", streamfunction_NHC_average_ERA5_ai_reconstructed_mod)
np.save(directory_name+"/streamfunction_average_JRA3Q_analysis_1980_2024_NHC_reconstructed_mod_"+reanalysis_mapping+"_v"+version+".npy", streamfunction_NHC_average_JRA3Q_an_reconstructed_mod)
np.save(directory_name+"/streamfunction_average_JRA55_analysis_1980_2023_NHC_reconstructed_mod_"+reanalysis_mapping+"_v"+version+".npy", streamfunction_NHC_average_JRA55_an_reconstructed_mod)
np.save(directory_name+"/streamfunction_average_MERRA2_analysis_1980_2024_NHC_reconstructed_mod_"+reanalysis_mapping+"_v"+version+".npy", streamfunction_NHC_average_MERRA2_an_reconstructed_mod)
np.save(directory_name+"/streamfunction_average_NOAA_20CRv3_analysis_1980_2015_NHC_reconstructed_mod_"+reanalysis_mapping+"_v"+version+".npy", streamfunction_NHC_average_NOAA_an_reconstructed_mod)
np.save(directory_name+"/streamfunction_average_radiosondes_1980_2024_NHC_reconstructed_mod_"+reanalysis_mapping+"_v"+version+".npy", streamfunction_NHC_average_radiosondes_reconstructed_mod)

psi_NHC_average_trends_reconstructed = np.zeros((10, 3), dtype=np.float32)

psi_NHC_average_trends_reconstructed_mod = np.zeros((10, 3), dtype=np.float32)

slope, intercept, r_value, p_value, standard_error = stats.linregress(years, streamfunction_NHC_average_ERA5_an_reconstructed)
residuals = streamfunction_NHC_average_ERA5_an_reconstructed - (intercept + slope * np.asarray(years))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_average_trends_reconstructed[0, 0] = (10**3)*slope
psi_NHC_average_trends_reconstructed[0, 1] = (10**3)*standard_error_adj
psi_NHC_average_trends_reconstructed[0, 2] = n_eff
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, streamfunction_NHC_average_radiosondes_reconstructed)
residuals = streamfunction_NHC_average_radiosondes_reconstructed - (intercept + slope * np.asarray(years))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_average_trends_reconstructed[1, 0] = (10**3)*slope
psi_NHC_average_trends_reconstructed[1, 1] = (10**3)*standard_error_adj
psi_NHC_average_trends_reconstructed[1, 2] = n_eff
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, streamfunction_NHC_average_ERA5_fg_reconstructed)
residuals = streamfunction_NHC_average_ERA5_fg_reconstructed - (intercept + slope * np.asarray(years))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_average_trends_reconstructed[2, 0] = (10**3)*slope
psi_NHC_average_trends_reconstructed[2, 1] = (10**3)*standard_error_adj
psi_NHC_average_trends_reconstructed[2, 2] = n_eff
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, streamfunction_NHC_average_ERA5_fgdep_reconstructed)
residuals = streamfunction_NHC_average_ERA5_fgdep_reconstructed - (intercept + slope * np.asarray(years))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_average_trends_reconstructed[3, 0] = (10**3)*slope
psi_NHC_average_trends_reconstructed[3, 1] = (10**3)*standard_error_adj
psi_NHC_average_trends_reconstructed[3, 2] = n_eff
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, streamfunction_NHC_average_ERA5_ai_reconstructed)
residuals = streamfunction_NHC_average_ERA5_ai_reconstructed - (intercept + slope * np.asarray(years))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_average_trends_reconstructed[4, 0] = (10**3)*slope
psi_NHC_average_trends_reconstructed[4, 1] = (10**3)*standard_error_adj
psi_NHC_average_trends_reconstructed[4, 2] = n_eff
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, streamfunction_NHC_average_JRA3Q_an_reconstructed)
residuals = streamfunction_NHC_average_JRA3Q_an_reconstructed - (intercept + slope * np.asarray(years))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_average_trends_reconstructed[5, 0] = (10**3)*slope
psi_NHC_average_trends_reconstructed[5, 1] = (10**3)*standard_error_adj
psi_NHC_average_trends_reconstructed[5, 2] = n_eff
slope, intercept, r_value, p_value, standard_error = stats.linregress(years[:-1], streamfunction_NHC_average_JRA55_an_reconstructed)
residuals = streamfunction_NHC_average_JRA55_an_reconstructed - (intercept + slope * np.asarray(years[:-1]))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_average_trends_reconstructed[6, 0] = (10**3)*slope
psi_NHC_average_trends_reconstructed[6, 1] = (10**3)*standard_error_adj
psi_NHC_average_trends_reconstructed[6, 2] = n_eff
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, streamfunction_NHC_average_MERRA2_an_reconstructed)
residuals = streamfunction_NHC_average_MERRA2_an_reconstructed - (intercept + slope * np.asarray(years))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_average_trends_reconstructed[7, 0] = (10**3)*slope
psi_NHC_average_trends_reconstructed[7, 1] = (10**3)*standard_error_adj
psi_NHC_average_trends_reconstructed[7, 2] = n_eff
slope, intercept, r_value, p_value, standard_error = stats.linregress(years[:-9], streamfunction_NHC_average_NOAA_an_reconstructed)
residuals = streamfunction_NHC_average_NOAA_an_reconstructed - (intercept + slope * np.asarray(years[:-9]))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_average_trends_reconstructed[8, 0] = (10**3)*slope
psi_NHC_average_trends_reconstructed[8, 1] = (10**3)*standard_error_adj
psi_NHC_average_trends_reconstructed[8, 2] = n_eff
slope, intercept, r_value, p_value, standard_error = stats.linregress(years[:-9], streamfunction_NHC_average_radiosondes_reconstructed[:-9])
residuals = streamfunction_NHC_average_radiosondes_reconstructed[:-9] - (intercept + slope * np.asarray(years[:-9]))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_average_trends_reconstructed[9, 0] = (10**3)*slope
psi_NHC_average_trends_reconstructed[9, 1] = (10**3)*standard_error_adj
psi_NHC_average_trends_reconstructed[9, 2] = n_eff

slope, intercept, r_value, p_value, standard_error = stats.linregress(years, streamfunction_NHC_average_ERA5_an_reconstructed_mod)
residuals = streamfunction_NHC_average_ERA5_an_reconstructed_mod - (intercept + slope * np.asarray(years))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_average_trends_reconstructed_mod[0, 0] = (10**3)*slope
psi_NHC_average_trends_reconstructed_mod[0, 1] = (10**3)*standard_error_adj
psi_NHC_average_trends_reconstructed_mod[0, 2] = n_eff
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, streamfunction_NHC_average_radiosondes_reconstructed_mod)
residuals = streamfunction_NHC_average_radiosondes_reconstructed_mod - (intercept + slope * np.asarray(years))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_average_trends_reconstructed_mod[1, 0] = (10**3)*slope
psi_NHC_average_trends_reconstructed_mod[1, 1] = (10**3)*standard_error_adj
psi_NHC_average_trends_reconstructed_mod[1, 2] = n_eff
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, streamfunction_NHC_average_ERA5_fg_reconstructed_mod)
residuals = streamfunction_NHC_average_ERA5_fg_reconstructed_mod - (intercept + slope * np.asarray(years))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_average_trends_reconstructed_mod[2, 0] = (10**3)*slope
psi_NHC_average_trends_reconstructed_mod[2, 1] = (10**3)*standard_error_adj
psi_NHC_average_trends_reconstructed_mod[2, 2] = n_eff
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, streamfunction_NHC_average_ERA5_fgdep_reconstructed_mod)
residuals = streamfunction_NHC_average_ERA5_fgdep_reconstructed_mod - (intercept + slope * np.asarray(years))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_average_trends_reconstructed_mod[3, 0] = (10**3)*slope
psi_NHC_average_trends_reconstructed_mod[3, 1] = (10**3)*standard_error_adj
psi_NHC_average_trends_reconstructed_mod[3, 2] = n_eff
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, streamfunction_NHC_average_ERA5_ai_reconstructed_mod)
residuals = streamfunction_NHC_average_ERA5_ai_reconstructed_mod - (intercept + slope * np.asarray(years))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_average_trends_reconstructed_mod[4, 0] = (10**3)*slope
psi_NHC_average_trends_reconstructed_mod[4, 1] = (10**3)*standard_error_adj
psi_NHC_average_trends_reconstructed_mod[4, 2] = n_eff
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, streamfunction_NHC_average_JRA3Q_an_reconstructed_mod)
residuals = streamfunction_NHC_average_JRA3Q_an_reconstructed_mod - (intercept + slope * np.asarray(years))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_average_trends_reconstructed_mod[5, 0] = (10**3)*slope
psi_NHC_average_trends_reconstructed_mod[5, 1] = (10**3)*standard_error_adj
psi_NHC_average_trends_reconstructed_mod[5, 2] = n_eff
slope, intercept, r_value, p_value, standard_error = stats.linregress(years[:-1], streamfunction_NHC_average_JRA55_an_reconstructed_mod)
residuals = streamfunction_NHC_average_JRA55_an_reconstructed_mod - (intercept + slope * np.asarray(years[:-1]))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_average_trends_reconstructed_mod[6, 0] = (10**3)*slope
psi_NHC_average_trends_reconstructed_mod[6, 1] = (10**3)*standard_error_adj
psi_NHC_average_trends_reconstructed_mod[6, 2] = n_eff
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, streamfunction_NHC_average_MERRA2_an_reconstructed_mod)
residuals = streamfunction_NHC_average_MERRA2_an_reconstructed_mod - (intercept + slope * np.asarray(years))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_average_trends_reconstructed_mod[7, 0] = (10**3)*slope
psi_NHC_average_trends_reconstructed_mod[7, 1] = (10**3)*standard_error_adj
psi_NHC_average_trends_reconstructed_mod[7, 2] = n_eff
slope, intercept, r_value, p_value, standard_error = stats.linregress(years[:-9], streamfunction_NHC_average_NOAA_an_reconstructed_mod)
residuals = streamfunction_NHC_average_NOAA_an_reconstructed_mod - (intercept + slope * np.asarray(years[:-9]))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_average_trends_reconstructed_mod[8, 0] = (10**3)*slope
psi_NHC_average_trends_reconstructed_mod[8, 1] = (10**3)*standard_error_adj
psi_NHC_average_trends_reconstructed_mod[8, 2] = n_eff
slope, intercept, r_value, p_value, standard_error = stats.linregress(years[:-9], streamfunction_NHC_average_radiosondes_reconstructed_mod[:-9])
residuals = streamfunction_NHC_average_radiosondes_reconstructed_mod[:-9] - (intercept + slope * np.asarray(years[:-9]))
r1 = max(np.corrcoef(residuals[:-1], residuals[1:])[0, 1], 0.0)
n_t = len(residuals)
n_eff = max(n_t * (1 - r1) / (1 + r1), 3.0)
standard_error_adj = standard_error * np.sqrt((n_t - 2) / (n_eff - 2))
psi_NHC_average_trends_reconstructed_mod[9, 0] = (10**3)*slope
psi_NHC_average_trends_reconstructed_mod[9, 1] = (10**3)*standard_error_adj
psi_NHC_average_trends_reconstructed_mod[9, 2] = n_eff

data_type = ["obs.", "ERA5", "JRA-3Q", "JRA-55", "MERRA-2", "obs.", "NOAA"]# 20CRv3"]

X = np.arange(len(data_type))
print(X)
width = 0.4

fig = plt.figure(figsize=fig_size_3)
ax = fig.add_subplot(1,1,1)
ax.bar(X[0], psi_NHC_average_trends_reconstructed[1, 0], width, yerr=stats.t.ppf(0.975, psi_NHC_average_trends_reconstructed[1, 2] - 2)*psi_NHC_average_trends_reconstructed[1, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C1', edgecolor='black')
ax.bar(X[1], psi_NHC_average_trends_reconstructed[0, 0], width, yerr=stats.t.ppf(0.975, psi_NHC_average_trends_reconstructed[0, 2] - 2)*psi_NHC_average_trends_reconstructed[0, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C0', edgecolor='black')
ax.bar(X[2], psi_NHC_average_trends_reconstructed[5, 0], width, yerr=stats.t.ppf(0.975, psi_NHC_average_trends_reconstructed[5, 2] - 2)*psi_NHC_average_trends_reconstructed[5, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C3', edgecolor='black')
ax.bar(X[3], psi_NHC_average_trends_reconstructed[6, 0], width, yerr=stats.t.ppf(0.975, psi_NHC_average_trends_reconstructed[6, 2] - 2)*psi_NHC_average_trends_reconstructed[6, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C5', edgecolor='black')
ax.bar(X[4], psi_NHC_average_trends_reconstructed[7, 0], width, yerr=stats.t.ppf(0.975, psi_NHC_average_trends_reconstructed[7, 2] - 2)*psi_NHC_average_trends_reconstructed[7, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C6', edgecolor='black')
ax.bar(X[5], psi_NHC_average_trends_reconstructed[9, 0], width, yerr=stats.t.ppf(0.975, psi_NHC_average_trends_reconstructed[9, 2] - 2)*psi_NHC_average_trends_reconstructed[9, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C1', edgecolor='black')
ax.bar(X[6], psi_NHC_average_trends_reconstructed[8, 0], width, yerr=stats.t.ppf(0.975, psi_NHC_average_trends_reconstructed[8, 2] - 2)*psi_NHC_average_trends_reconstructed[8, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C2', edgecolor='black')
ax.axhline(c="k")
ax.axvline(x=0.5*(X[4]+X[5]), c="k", lw=2, ls='--')
axis_x = "Year"
axis_y = r"Trend of $\overline{\psi}$ [10$^8$ kg/s/year]"
title = r"\frac{d$\overline{\psi}$}{dt}"
ax.set_xlabel(axis_x)
ax.set_ylabel(axis_y)
ax.set_xlim([-0.5, 6.5])
ax.set_ylim([-5., 2.])
ax.set_xticks(np.linspace(0, 6, 7))
ax.set_xticklabels(data_type, ha='center')
ax.set_yticks(np.linspace(-5., 2., 8))
ax.set_yticks(np.linspace(-5., 2., 15), minor=True)
ax.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.2)
plt.tight_layout()
fig.savefig(directory_name+"/streamfunction_analysis_observations_trend_1980_2024_NHC_reconstructed_average.pdf", dpi=300)

fig = plt.figure(figsize=fig_size_3)
ax = fig.add_subplot(1,1,1)
ax.bar(X[0], psi_NHC_average_trends_reconstructed_mod[1, 0], width, yerr=stats.t.ppf(0.975, psi_NHC_average_trends_reconstructed_mod[1, 2] - 2)*psi_NHC_average_trends_reconstructed_mod[1, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C1', edgecolor='black')
ax.bar(X[1], psi_NHC_average_trends_reconstructed_mod[0, 0], width, yerr=stats.t.ppf(0.975, psi_NHC_average_trends_reconstructed_mod[0, 2] - 2)*psi_NHC_average_trends_reconstructed_mod[0, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C0', edgecolor='black')
ax.bar(X[2], psi_NHC_average_trends_reconstructed_mod[5, 0], width, yerr=stats.t.ppf(0.975, psi_NHC_average_trends_reconstructed_mod[5, 2] - 2)*psi_NHC_average_trends_reconstructed_mod[5, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C3', edgecolor='black')
ax.bar(X[3], psi_NHC_average_trends_reconstructed_mod[6, 0], width, yerr=stats.t.ppf(0.975, psi_NHC_average_trends_reconstructed_mod[6, 2] - 2)*psi_NHC_average_trends_reconstructed_mod[6, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C5', edgecolor='black')
ax.bar(X[4], psi_NHC_average_trends_reconstructed_mod[7, 0], width, yerr=stats.t.ppf(0.975, psi_NHC_average_trends_reconstructed_mod[7, 2] - 2)*psi_NHC_average_trends_reconstructed_mod[7, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C6', edgecolor='black')
ax.bar(X[5], psi_NHC_average_trends_reconstructed_mod[9, 0], width, yerr=stats.t.ppf(0.975, psi_NHC_average_trends_reconstructed_mod[9, 2] - 2)*psi_NHC_average_trends_reconstructed_mod[9, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C1', edgecolor='black')
ax.bar(X[6], psi_NHC_average_trends_reconstructed_mod[8, 0], width, yerr=stats.t.ppf(0.975, psi_NHC_average_trends_reconstructed_mod[8, 2] - 2)*psi_NHC_average_trends_reconstructed_mod[8, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C2', edgecolor='black')
ax.axhline(c="k")
ax.axvline(x=0.5*(X[4]+X[5]), c="k", lw=2, ls='--')
axis_x = "Year"
axis_y = r"Trend of $\overline{\psi}$ [10$^8$ kg/s/year]"
title = r"\frac{d$\overline{\psi}$}{dt}"
ax.set_xlabel(axis_x)
ax.set_ylabel(axis_y)
ax.set_xlim([-0.5, 6.5])
ax.set_ylim([-5., 2.])
ax.set_xticks(np.linspace(0, 6, 7))
ax.set_xticklabels(data_type, ha='center')
ax.set_yticks(np.linspace(-5., 2., 8))
ax.set_yticks(np.linspace(-5., 2., 15), minor=True)
ax.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.2)
plt.tight_layout()
fig.savefig(directory_name+"/streamfunction_analysis_observations_trend_1980_2024_NHC_reconstructed_average_mod.pdf", dpi=300)

data_type = ["obs.", "ERA5 bg.", "ERA5 an.", "ERA5 an. inc."]

X = np.arange(len(data_type))
print(X)
width = 0.4

fig = plt.figure(figsize=fig_size_3)
ax = fig.add_subplot(1,1,1)
ax.bar(X[0], psi_NHC_average_trends_reconstructed[1, 0], width, yerr=stats.t.ppf(0.975, psi_NHC_average_trends_reconstructed[1, 2] - 2)*psi_NHC_average_trends_reconstructed[1, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C1', edgecolor='black')
ax.bar(X[1], psi_NHC_average_trends_reconstructed[2, 0], width, yerr=stats.t.ppf(0.975, psi_NHC_average_trends_reconstructed[2, 2] - 2)*psi_NHC_average_trends_reconstructed[2, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C8', edgecolor='black')
ax.bar(X[2], psi_NHC_average_trends_reconstructed[0, 0], width, yerr=stats.t.ppf(0.975, psi_NHC_average_trends_reconstructed[0, 2] - 2)*psi_NHC_average_trends_reconstructed[0, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C0', edgecolor='black')
ax.bar(X[3], psi_NHC_average_trends_reconstructed[4, 0], width, yerr=stats.t.ppf(0.975, psi_NHC_average_trends_reconstructed[4, 2] - 2)*psi_NHC_average_trends_reconstructed[4, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C4', edgecolor='black')
ax.axhline(c="k")
axis_x = "Year"
axis_y = r"Trend of $\overline{\psi}$ [10$^8$ kg/s/year]"
title = "ERA5"
ax.set_xlabel(axis_x)
ax.set_ylabel(axis_y)
ax.set_xlim([-0.5, 3.5])
ax.set_ylim([-5., 2.])
ax.set_xticks(np.linspace(0, 3, 4))
ax.set_xticklabels(data_type, ha='center')
ax.set_yticks(np.linspace(-5., 2., 8))
ax.set_yticks(np.linspace(-5., 2., 15), minor=True)
ax.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.2)
plt.tight_layout()
fig.savefig(directory_name+"/streamfunction_ERA5_analysis_observations_trend_1980_2024_NHC_reconstructed_average.pdf", dpi=300)

np.save(directory_name+"/streamfunction_average_trends_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+version+".npy", psi_NHC_average_trends_reconstructed)

np.save(directory_name+"/streamfunction_average_trends_1980_2024_NHC_reconstructed_mod_"+reanalysis_mapping+"_v"+version+".npy", psi_NHC_average_trends_reconstructed_mod)

averaged_streamfunction_an_original = np.nanmean(streamfunction_an_original[:, :, :], axis=0)
averaged_streamfunction_ai_reconstructed = np.nanmean(streamfunction_ai_reconstructed[:, :, :], axis=0)
averaged_streamfunction_fg_reconstructed = np.nanmean(streamfunction_fg_reconstructed[:, :, :], axis=0)
averaged_streamfunction_an_reconstructed = np.nanmean(streamfunction_an_reconstructed[:, :, :], axis=0)
averaged_streamfunction_radiosondes_reconstructed = np.nanmean(streamfunction_radiosondes_reconstructed[:, :, :], axis=0)

streamfunction_an_original_trend = np.zeros((len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
streamfunction_ai_reconstructed_trend = np.zeros((len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
streamfunction_fg_reconstructed_trend = np.zeros((len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
streamfunction_an_reconstructed_trend = np.zeros((len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
streamfunction_radiosondes_reconstructed_trend = np.zeros((len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
an_original_trend = np.zeros((len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
ai_reconstructed_trend = np.zeros((len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
fg_reconstructed_trend = np.zeros((len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
an_reconstructed_trend = np.zeros((len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
radiosondes_reconstructed_trend = np.zeros((len(grid_levels_mod), len(unique_lats)), dtype=np.float32)

for k in range(len(grid_levels_mod)):
    for i in range(len(unique_lats)):
        psi_an_year_orig = np.zeros(len(years), dtype=np.float32)
        psi_ai_year = np.zeros(len(years), dtype=np.float32)
        psi_fg_year = np.zeros(len(years), dtype=np.float32)
        psi_an_year = np.zeros(len(years), dtype=np.float32)
        psi_radiosondes_year = np.zeros(len(years), dtype=np.float32)
        psi_an_year_orig[:] = streamfunction_an_original[:, k, i]
        psi_ai_year[:] = streamfunction_ai_reconstructed[:, k, i]
        psi_fg_year[:] = streamfunction_fg_reconstructed[:, k, i]
        psi_an_year[:] = streamfunction_an_reconstructed[:, k, i]
        psi_radiosondes_year[:] = streamfunction_radiosondes_reconstructed[:, k, i]
        
        slope_an_year_orig, intercept_an_year_orig, r_value_an_year_orig, p_value_an_year_orig, standard_error_an_year_orig = stats.linregress(years, psi_an_year_orig)
        slope_ai_year, intercept_ai_year, r_value_ai_year, p_value_ai_year, standard_error_ai_year = stats.linregress(years, psi_ai_year)
        slope_fg_year, intercept_fg_year, r_value_fg_year, p_value_fg_year, standard_error_fg_year = stats.linregress(years, psi_fg_year)
        slope_an_year, intercept_an_year, r_value_an_year, p_value_an_year, standard_error_an_year = stats.linregress(years, psi_an_year)
        slope_rad_year, intercept_rad_year, r_value_rad_year, p_value_rad_year, standard_error_rad_year = stats.linregress(years, psi_radiosondes_year)
        
        streamfunction_an_original_trend[k, i] = slope_an_year_orig/(10**8)
        streamfunction_ai_reconstructed_trend[k, i] = slope_ai_year/(10**8)
        streamfunction_fg_reconstructed_trend[k, i] = slope_fg_year/(10**8)
        streamfunction_an_reconstructed_trend[k, i] = slope_an_year/(10**8)
        streamfunction_radiosondes_reconstructed_trend[k, i] = slope_rad_year/(10**8)
        
        trend_an_orig, h_an_orig, p_an_orig, z_an_orig, tau_an_orig, s_an_orig, var_s_an_orig, slope_an_orig, intercept_an_orig = mk.trend_free_pre_whitening_modification_test(psi_an_year_orig, alpha=0.05)
        trend_ai, h_ai, p_ai, z_ai, tau_ai, s_ai, var_s_ai, slope_ai, intercept_ai = mk.trend_free_pre_whitening_modification_test(psi_ai_year, alpha=0.05)
        trend_fg, h_fg, p_fg, z_fg, tau_fg, s_fg, var_s_fg, slope_fg, intercept_fg = mk.trend_free_pre_whitening_modification_test(psi_fg_year, alpha=0.05)
        trend_an, h_an, p_an, z_an, tau_an, s_an, var_s_an, slope_an, intercept_an = mk.trend_free_pre_whitening_modification_test(psi_an_year, alpha=0.05)
        trend_rad, h_rad, p_rad, z_rad, tau_rad, s_rad, var_s_rad, slope_rad, intercept_rad = mk.trend_free_pre_whitening_modification_test(psi_radiosondes_year, alpha=0.05)
        
        if (averaged_streamfunction_an_original[k, i] > 0 and trend_an_orig == 'increasing' and h_an_orig == True) or (averaged_streamfunction_an_original[k, i] < 0 and trend_an_orig == 'decreasing' and h_an_orig == True):
            an_original_trend[k, i] = 1
        elif (averaged_streamfunction_an_original[k, i] > 0 and trend_an_orig == 'decreasing' and h_an_orig == True) or (averaged_streamfunction_an_original[k, i] < 0 and trend_an_orig == 'increasing' and h_an_orig == True):
            an_original_trend[k, i] = -1
        if (averaged_streamfunction_ai_reconstructed[k, i] > 0 and trend_ai == 'increasing' and h_ai == True) or (averaged_streamfunction_ai_reconstructed[k, i] < 0 and trend_ai == 'decreasing' and h_ai == True):
            ai_reconstructed_trend[k, i] = 1
        elif (averaged_streamfunction_ai_reconstructed[k, i] > 0 and trend_ai == 'decreasing' and h_ai == True) or (averaged_streamfunction_ai_reconstructed[k, i] < 0 and trend_ai == 'increasing' and h_ai == True):
            ai_reconstructed_trend[k, i] = -1
        if (averaged_streamfunction_fg_reconstructed[k, i] > 0 and trend_fg == 'increasing' and h_fg == True) or (averaged_streamfunction_fg_reconstructed[k, i] < 0 and trend_fg == 'decreasing' and h_fg == True):
            fg_reconstructed_trend[k, i] = 1
        elif (averaged_streamfunction_fg_reconstructed[k, i] > 0 and trend_fg == 'decreasing' and h_fg == True) or (averaged_streamfunction_fg_reconstructed[k, i] < 0 and trend_fg == 'increasing' and h_fg == True):
            fg_reconstructed_trend[k, i] = -1
        if (averaged_streamfunction_an_reconstructed[k, i] > 0 and trend_an == 'increasing' and h_an == True) or (averaged_streamfunction_an_reconstructed[k, i] < 0 and trend_an == 'decreasing' and h_an == True):
            an_reconstructed_trend[k, i] = 1
        elif (averaged_streamfunction_an_reconstructed[k, i] > 0 and trend_an == 'decreasing' and h_an == True) or (averaged_streamfunction_an_reconstructed[k, i] < 0 and trend_an == 'increasing' and h_an == True):
            an_reconstructed_trend[k, i] = -1
        if (averaged_streamfunction_radiosondes_reconstructed[k, i] > 0 and trend_rad == 'increasing' and h_rad == True) or (averaged_streamfunction_radiosondes_reconstructed[k, i] < 0 and trend_rad == 'decreasing' and h_rad == True):
            radiosondes_reconstructed_trend[k, i] = 1
        elif (averaged_streamfunction_radiosondes_reconstructed[k, i] > 0 and trend_rad == 'decreasing' and h_rad == True) or (averaged_streamfunction_radiosondes_reconstructed[k, i] < 0 and trend_rad == 'increasing' and h_rad == True):
            radiosondes_reconstructed_trend[k, i] = -1

    print(str(k)+", trend, time: "+ctime())

averaged_streamfunction_ai_reconstructed_1981_1990 = np.nanmean(streamfunction_ai_reconstructed[1:11, :, :], axis=0)
averaged_streamfunction_ai_reconstructed_1991_2000 = np.nanmean(streamfunction_ai_reconstructed[11:21, :, :], axis=0)
averaged_streamfunction_ai_reconstructed_2001_2010 = np.nanmean(streamfunction_ai_reconstructed[21:31, :, :], axis=0)
averaged_streamfunction_ai_reconstructed_2011_2020 = np.nanmean(streamfunction_ai_reconstructed[31:41, :, :], axis=0)
averaged_streamfunction_an_reconstructed_1981_1990 = np.nanmean(streamfunction_an_reconstructed[1:11, :, :], axis=0)
averaged_streamfunction_an_reconstructed_1991_2000 = np.nanmean(streamfunction_an_reconstructed[11:21, :, :], axis=0)
averaged_streamfunction_an_reconstructed_2001_2010 = np.nanmean(streamfunction_an_reconstructed[21:31, :, :], axis=0)
averaged_streamfunction_an_reconstructed_2011_2020 = np.nanmean(streamfunction_an_reconstructed[31:41, :, :], axis=0)

averaged_streamfunction_an_original = averaged_streamfunction_an_original/(10**11)
averaged_streamfunction_ai_reconstructed = averaged_streamfunction_ai_reconstructed/(10**11)
averaged_streamfunction_fg_reconstructed = averaged_streamfunction_fg_reconstructed/(10**11)
averaged_streamfunction_an_reconstructed = averaged_streamfunction_an_reconstructed/(10**11)
averaged_streamfunction_radiosondes_reconstructed = averaged_streamfunction_radiosondes_reconstructed/(10**11)

averaged_streamfunction_ai_reconstructed_1981_1990 = averaged_streamfunction_ai_reconstructed_1981_1990/(10**11)
averaged_streamfunction_ai_reconstructed_1991_2000 = averaged_streamfunction_ai_reconstructed_1991_2000/(10**11)
averaged_streamfunction_ai_reconstructed_2001_2010 = averaged_streamfunction_ai_reconstructed_2001_2010/(10**11)
averaged_streamfunction_ai_reconstructed_2011_2020 = averaged_streamfunction_ai_reconstructed_2011_2020/(10**11)
averaged_streamfunction_an_reconstructed_1981_1990 = averaged_streamfunction_an_reconstructed_1981_1990/(10**11)
averaged_streamfunction_an_reconstructed_1991_2000 = averaged_streamfunction_an_reconstructed_1991_2000/(10**11)
averaged_streamfunction_an_reconstructed_2001_2010 = averaged_streamfunction_an_reconstructed_2001_2010/(10**11)
averaged_streamfunction_an_reconstructed_2011_2020 = averaged_streamfunction_an_reconstructed_2011_2020/(10**11)

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = np.nanmin(averaged_streamfunction_ai_reconstructed)
_max = np.nanmax(averaged_streamfunction_ai_reconstructed)
plt_range = [-1.5, -1., -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1., 1.5]
plt_range = [0.1*plt_range[k] for k in range(len(plt_range))]
contour_range_averaged = [-2.5, -2., -1.5, -1., -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1., 1.5, 2., 2.5]
plt_ticks = plt_range
plot = plt.contourf(unique_lats[(np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], grid_levels_mod, averaged_streamfunction_ai_reconstructed[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], plt_range, cmap=cmap_two_way, extend='both', levels=plt_range)
plt.contour(unique_lats[(np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], grid_levels_mod, averaged_streamfunction_an_reconstructed[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], contour_range_averaged, colors=colors_averaged, linewidths=2.5, linestyles='solid', extend='both')
cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.03)
cbar.set_label("["r"$10^{11}$ kg/s]")
axis_x = "Latitude ["r"$\degree$]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(-50, 50)
sub_plot.set_ylim(1000, 50)
sub_plot.set_xticks(np.linspace(-boundary_major, boundary_major, ticks_major))
sub_plot.set_xticks(np.linspace(-boundary_minor, boundary_minor, ticks_minor), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_{0}_analysis_increments_reconstruction_average_{1}_{2}_year_{3}_without_caption.pdf".format(reanalysis, int(years[0]), int(years[-1]), area), dpi=300)
title = r"$\psi^{inc}$"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_{0}_analysis_increments_reconstruction_average_{1}_{2}_year_{3}.pdf".format(reanalysis, int(years[0]), int(years[-1]), area), dpi=300)

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = np.nanmin(averaged_streamfunction_ai_reconstructed_1981_1990)
_max = np.nanmax(averaged_streamfunction_ai_reconstructed_1981_1990)
plt_range = [-1.5, -1., -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1., 1.5]
plt_range = [0.1*plt_range[k] for k in range(len(plt_range))]
contour_range_averaged = [-2.5, -2., -1.5, -1., -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1., 1.5, 2., 2.5]
plt_ticks = plt_range
plot = plt.contourf(unique_lats[(np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], grid_levels_mod, averaged_streamfunction_ai_reconstructed_1981_1990[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], plt_range, cmap=cmap_two_way, extend='both', levels=plt_range)
plt.contour(unique_lats[(np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], grid_levels_mod, averaged_streamfunction_an_reconstructed_1981_1990[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], contour_range_averaged, colors=colors_averaged, linewidths=2.5, linestyles='solid', extend='both')
cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.03)
cbar.set_label("["r"$10^{11}$ kg/s]")
axis_x = "Latitude ["r"$\degree$]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(-50, 50)
sub_plot.set_ylim(1000, 50)
sub_plot.set_xticks(np.linspace(-boundary_major, boundary_major, ticks_major))
sub_plot.set_xticks(np.linspace(-boundary_minor, boundary_minor, ticks_minor), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_{0}_analysis_increments_reconstruction_average_{1}_{2}_year_{3}_without_caption.pdf".format(reanalysis, int(years[1]), int(years[10]), area), dpi=300)
title = r"$\psi_{"+str(int(years[1]))+"-"+str(int(years[10]))+"}^{inc}$"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_{0}_analysis_increments_reconstruction_average_{1}_{2}_year_{3}.pdf".format(reanalysis, int(years[1]), int(years[10]), area), dpi=300)

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = np.nanmin(averaged_streamfunction_ai_reconstructed_1991_2000)
_max = np.nanmax(averaged_streamfunction_ai_reconstructed_1991_2000)
plt_range = [-1.5, -1., -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1., 1.5]
plt_range = [0.1*plt_range[k] for k in range(len(plt_range))]
contour_range_averaged = [-2.5, -2., -1.5, -1., -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1., 1.5, 2., 2.5]
plt_ticks = plt_range
plot = plt.contourf(unique_lats[(np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], grid_levels_mod, averaged_streamfunction_ai_reconstructed_1991_2000[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], plt_range, cmap=cmap_two_way, extend='both', levels=plt_range)
plt.contour(unique_lats[(np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], grid_levels_mod, averaged_streamfunction_an_reconstructed_1991_2000[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], contour_range_averaged, colors=colors_averaged, linewidths=2.5, linestyles='solid', extend='both')
cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.03)
cbar.set_label("["r"$10^{11}$ kg/s]")
axis_x = "Latitude ["r"$\degree$]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(-50, 50)
sub_plot.set_ylim(1000, 50)
sub_plot.set_xticks(np.linspace(-boundary_major, boundary_major, ticks_major))
sub_plot.set_xticks(np.linspace(-boundary_minor, boundary_minor, ticks_minor), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_{0}_analysis_increments_reconstruction_average_{1}_{2}_year_{3}_without_caption.pdf".format(reanalysis, int(years[11]), int(years[20]), area), dpi=300)
title = r"$\psi_{"+str(int(years[11]))+"-"+str(int(years[20]))+"}^{inc}$"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_{0}_analysis_increments_reconstruction_average_{1}_{2}_year_{3}.pdf".format(reanalysis, int(years[11]), int(years[20]), area), dpi=300)

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = np.nanmin(averaged_streamfunction_ai_reconstructed_2001_2010)
_max = np.nanmax(averaged_streamfunction_ai_reconstructed_2001_2010)
plt_range = [-1.5, -1., -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1., 1.5]
plt_range = [0.1*plt_range[k] for k in range(len(plt_range))]
contour_range_averaged = [-2.5, -2., -1.5, -1., -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1., 1.5, 2., 2.5]
plt_ticks = plt_range
plot = plt.contourf(unique_lats[(np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], grid_levels_mod, averaged_streamfunction_ai_reconstructed_2001_2010[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], plt_range, cmap=cmap_two_way, extend='both', levels=plt_range)
plt.contour(unique_lats[(np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], grid_levels_mod, averaged_streamfunction_an_reconstructed_2001_2010[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], contour_range_averaged, colors=colors_averaged, linewidths=2.5, linestyles='solid', extend='both')
cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.03)
cbar.set_label("["r"$10^{11}$ kg/s]")
axis_x = "Latitude ["r"$\degree$]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(-50, 50)
sub_plot.set_ylim(1000, 50)
sub_plot.set_xticks(np.linspace(-boundary_major, boundary_major, ticks_major))
sub_plot.set_xticks(np.linspace(-boundary_minor, boundary_minor, ticks_minor), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_{0}_analysis_increments_reconstruction_average_{1}_{2}_year_{3}_without_caption.pdf".format(reanalysis, int(years[21]), int(years[30]), area), dpi=300)
title = r"$\psi_{"+str(int(years[21]))+"-"+str(int(years[30]))+"}^{inc}$"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_{0}_analysis_increments_reconstruction_average_{1}_{2}_year_{3}.pdf".format(reanalysis, int(years[21]), int(years[30]), area), dpi=300)

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = np.nanmin(averaged_streamfunction_ai_reconstructed_2011_2020)
_max = np.nanmax(averaged_streamfunction_ai_reconstructed_2011_2020)
plt_range = [-1.5, -1., -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1., 1.5]
plt_range = [0.1*plt_range[k] for k in range(len(plt_range))]
contour_range_averaged = [-2.5, -2., -1.5, -1., -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1., 1.5, 2., 2.5]
plt_ticks = plt_range
plot = plt.contourf(unique_lats[(np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], grid_levels_mod, averaged_streamfunction_ai_reconstructed_2011_2020[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], plt_range, cmap=cmap_two_way, extend='both', levels=plt_range)
plt.contour(unique_lats[(np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], grid_levels_mod, averaged_streamfunction_an_reconstructed_2011_2020[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], contour_range_averaged, colors=colors_averaged, linewidths=2.5, linestyles='solid', extend='both')
cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.03)
cbar.set_label("["r"$10^{11}$ kg/s]")
axis_x = "Latitude ["r"$\degree$]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(-50, 50)
sub_plot.set_ylim(1000, 50)
sub_plot.set_xticks(np.linspace(-boundary_major, boundary_major, ticks_major))
sub_plot.set_xticks(np.linspace(-boundary_minor, boundary_minor, ticks_minor), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_{0}_analysis_increments_reconstruction_average_{1}_{2}_year_{3}_without_caption.pdf".format(reanalysis, int(years[31]), int(years[40]), area), dpi=300)
title = r"$\psi_{"+str(int(years[31]))+"-"+str(int(years[40]))+"}^{inc}$"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_{0}_analysis_increments_reconstruction_average_{1}_{2}_year_{3}.pdf".format(reanalysis, int(years[31]), int(years[40]), area), dpi=300)

X_an_year_orig = []
Y_an_year_orig = []
    
for k in range(len(grid_levels_mod)):
    for i in range(len(np.argwhere(an_original_trend!=0)[:, 0])):
        if ((grid_levels_mod[k] % 25 == 0 or grid_levels_mod[k] % 50 == 1) and k == np.argwhere(an_original_trend!=0)[i, 0] and (np.argwhere(an_original_trend!=0)[i, 1] % 2 == 0)):
            X_an_year_orig.append(unique_lats[np.argwhere(an_original_trend!=0)[i, 1]])
            Y_an_year_orig.append(grid_levels_mod[np.argwhere(an_original_trend!=0)[i, 0]])

print(X_an_year_orig)
print(Y_an_year_orig)

X_ai_year = []
Y_ai_year = []
    
for k in range(len(grid_levels_mod)):
    for i in range(len(np.argwhere(ai_reconstructed_trend!=0)[:, 0])):
        if ((grid_levels_mod[k] % 25 == 0 or grid_levels_mod[k] % 50 == 1) and k == np.argwhere(ai_reconstructed_trend!=0)[i, 0] and (np.argwhere(ai_reconstructed_trend!=0)[i, 1] % 2 == 0)):
            X_ai_year.append(unique_lats[np.argwhere(ai_reconstructed_trend!=0)[i, 1]])
            Y_ai_year.append(grid_levels_mod[np.argwhere(ai_reconstructed_trend!=0)[i, 0]])

print(X_ai_year)
print(Y_ai_year)

X_fg_year = []
Y_fg_year = []
    
for k in range(len(grid_levels_mod)):
    for i in range(len(np.argwhere(fg_reconstructed_trend!=0)[:, 0])):
        if ((grid_levels_mod[k] % 25 == 0 or grid_levels_mod[k] % 50 == 1) and k == np.argwhere(fg_reconstructed_trend!=0)[i, 0] and (np.argwhere(fg_reconstructed_trend!=0)[i, 1] % 2 == 0)):
            X_fg_year.append(unique_lats[np.argwhere(fg_reconstructed_trend!=0)[i, 1]])
            Y_fg_year.append(grid_levels_mod[np.argwhere(fg_reconstructed_trend!=0)[i, 0]])

print(X_fg_year)
print(Y_fg_year)

X_an_year = []
Y_an_year = []
    
for k in range(len(grid_levels_mod)):
    for i in range(len(np.argwhere(an_reconstructed_trend!=0)[:, 0])):
        if ((grid_levels_mod[k] % 25 == 0 or grid_levels_mod[k] % 50 == 1) and k == np.argwhere(an_reconstructed_trend!=0)[i, 0] and (np.argwhere(an_reconstructed_trend!=0)[i, 1] % 2 == 0)):
            X_an_year.append(unique_lats[np.argwhere(an_reconstructed_trend!=0)[i, 1]])
            Y_an_year.append(grid_levels_mod[np.argwhere(an_reconstructed_trend!=0)[i, 0]])

print(X_an_year)
print(Y_an_year)

X_rad_year = []
Y_rad_year = []
    
for k in range(len(grid_levels_mod)):
    for i in range(len(np.argwhere(radiosondes_reconstructed_trend!=0)[:, 0])):
        if ((grid_levels_mod[k] % 25 == 0 or grid_levels_mod[k] % 50 == 1) and k == np.argwhere(radiosondes_reconstructed_trend!=0)[i, 0] and (np.argwhere(radiosondes_reconstructed_trend!=0)[i, 1] % 2 == 0)):
            X_rad_year.append(unique_lats[np.argwhere(radiosondes_reconstructed_trend!=0)[i, 1]])
            Y_rad_year.append(grid_levels_mod[np.argwhere(radiosondes_reconstructed_trend!=0)[i, 0]])

print(X_rad_year)
print(Y_rad_year)

colors_averaged = ('b', 'b', 'b', 'b', 'b', 'b', 'b', 'r', 'r', 'r', 'r', 'r', 'r', 'r')
    
plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = np.nanmin(streamfunction_an_original_trend)
_max = np.nanmax(streamfunction_an_original_trend)
plt_range = [-7.5, -5., -3., -1.5, -0.5, 0.5, 1.5, 3., 5., 7.5]
contour_range_averaged = [-2.5, -2., -1.5, -1., -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1., 1.5, 2., 2.5]
plt_ticks = plt_range
plot = plt.contourf(unique_lats[(np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], grid_levels_mod, streamfunction_an_original_trend[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], plt_range, cmap=cmap_two_way, extend='both', levels=plt_range)
plt.plot(X_an_year_orig, Y_an_year_orig, "kx", markersize=6)
plt.contour(unique_lats[(np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], grid_levels_mod, averaged_streamfunction_an_original[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], contour_range_averaged, colors=colors_averaged, linewidths=2.5, linestyles='solid', extend='both')
cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.03)
cbar.set_label("["r"$10^{8}$ kg/s/year]")
axis_x = u"Latitude ["r"$\degree$]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(-50, 50)
sub_plot.set_ylim(1000, 50)
sub_plot.set_xticks(np.linspace(-boundary_major, boundary_major, ticks_major))
sub_plot.set_xticks(np.linspace(-boundary_minor, boundary_minor, ticks_minor), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_{0}_trend_MK_{1}_{2}_analysis_year_{3}_original_without_caption.pdf".format(reanalysis, int(years[0]), int(years[-1]), area), dpi=300)
title = "Analysis, ERA5 original"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_{0}_trend_MK_{1}_{2}_analysis_year_{3}_original.pdf".format(reanalysis, int(years[0]), int(years[-1]), area), dpi=300)

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = np.nanmin(streamfunction_ai_reconstructed_trend)
_max = np.nanmax(streamfunction_ai_reconstructed_trend)
plt_range = [-7.5, -5., -3., -1.5, -0.5, 0.5, 1.5, 3., 5., 7.5]
contour_range_averaged = [-2.5, -2., -1.5, -1., -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1., 1.5, 2., 2.5]
plt_ticks = plt_range
plot = plt.contourf(unique_lats[(np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], grid_levels_mod, streamfunction_ai_reconstructed_trend[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], plt_range, cmap=cmap_two_way, extend='both', levels=plt_range)
plt.plot(X_ai_year, Y_ai_year, "kx", markersize=6)
plt.contour(unique_lats[(np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], grid_levels_mod, averaged_streamfunction_an_reconstructed[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], contour_range_averaged, colors=colors_averaged, linewidths=2.5, linestyles='solid', extend='both')
cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.03)
cbar.set_label("["r"$10^{8}$ kg/s/year]")
axis_x = u"Latitude ["r"$\degree$]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(-50, 50)
sub_plot.set_ylim(1000, 50)
sub_plot.set_xticks(np.linspace(-boundary_major, boundary_major, ticks_major))
sub_plot.set_xticks(np.linspace(-boundary_minor, boundary_minor, ticks_minor), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_{0}_trend_MK_{1}_{2}_analysis_increments_year_{3}_reconstructed_mod_without_caption.pdf".format(reanalysis, int(years[0]), int(years[-1]), area), dpi=300)
title = "Analysis increments"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_{0}_trend_MK_{1}_{2}_analysis_increments_year_{3}_reconstructed_mod.pdf".format(reanalysis, int(years[0]), int(years[-1]), area), dpi=300)

plt.figure(figsize=fig_size_4)
sub_plot = plt.subplot()
_min = np.nanmin(streamfunction_ai_reconstructed_trend)
_max = np.nanmax(streamfunction_ai_reconstructed_trend)
plt_range = [-7.5, -5., -3., -1.5, -0.5, 0.5, 1.5, 3., 5., 7.5]
contour_range_averaged = [-2.5, -2., -1.5, -1., -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1., 1.5, 2., 2.5]
plt_ticks = plt_range
plot = plt.contourf(unique_lats[(np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], grid_levels_mod, streamfunction_ai_reconstructed_trend[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], plt_range, cmap=cmap_two_way, extend='both', levels=plt_range)
plt.plot(X_ai_year, Y_ai_year, "kx", markersize=6)
plt.contour(unique_lats[(np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], grid_levels_mod, averaged_streamfunction_an_reconstructed[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], contour_range_averaged, colors=colors_averaged, linewidths=2.5, linestyles='solid', extend='both')
cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.03)
cbar.set_label("["r"$10^{8}$ kg/s/year]")
axis_x = u"Latitude ["r"$\degree$]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(-50, 50)
sub_plot.set_ylim(1000, 50)
sub_plot.set_xticks(np.linspace(-boundary_major, boundary_major, ticks_major))
sub_plot.set_xticks(np.linspace(-boundary_minor, boundary_minor, ticks_minor), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_{0}_trend_MK_{1}_{2}_analysis_increments_year_{3}_reconstructed_without_caption.pdf".format(reanalysis, int(years[0]), int(years[-1]), area), dpi=300)
title = "Analysis increments"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_{0}_trend_MK_{1}_{2}_analysis_increments_year_{3}_reconstructed.pdf".format(reanalysis, int(years[0]), int(years[-1]), area), dpi=300)

plt.figure(figsize=fig_size_4)
sub_plot = plt.subplot()
_min = np.nanmin(streamfunction_fg_reconstructed_trend)
_max = np.nanmax(streamfunction_fg_reconstructed_trend)
plt_range = [-7.5, -5., -3., -1.5, -0.5, 0.5, 1.5, 3., 5., 7.5]
contour_range_averaged = [-2.5, -2., -1.5, -1., -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1., 1.5, 2., 2.5]
plt_ticks = plt_range
plot = plt.contourf(unique_lats[(np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], grid_levels_mod, streamfunction_fg_reconstructed_trend[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], plt_range, cmap=cmap_two_way, extend='both', levels=plt_range)
plt.plot(X_fg_year, Y_fg_year, "kx", markersize=6)
plt.contour(unique_lats[(np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], grid_levels_mod, averaged_streamfunction_an_reconstructed[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], contour_range_averaged, colors=colors_averaged, linewidths=2.5, linestyles='solid', extend='both')
cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.03)
cbar.set_label("["r"$10^{8}$ kg/s/year]")
axis_x = u"Latitude ["r"$\degree$]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(-50, 50)
sub_plot.set_ylim(1000, 50)
sub_plot.set_xticks(np.linspace(-boundary_major, boundary_major, ticks_major))
sub_plot.set_xticks(np.linspace(-boundary_minor, boundary_minor, ticks_minor), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_{0}_trend_MK_{1}_{2}_background_year_{3}_reconstructed_without_caption.pdf".format(reanalysis, int(years[0]), int(years[-1]), area), dpi=300)
title = "Background"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_{0}_trend_MK_{1}_{2}_background_year_{3}_reconstructed.pdf".format(reanalysis, int(years[0]), int(years[-1]), area), dpi=300)

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = np.nanmin(streamfunction_an_reconstructed_trend)
_max = np.nanmax(streamfunction_an_reconstructed_trend)
plt_range = [-7.5, -5., -3., -1.5, -0.5, 0.5, 1.5, 3., 5., 7.5]
contour_range_averaged = [-2.5, -2., -1.5, -1., -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1., 1.5, 2., 2.5]
plt_ticks = plt_range
plot = plt.contourf(unique_lats[(np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], grid_levels_mod, streamfunction_an_reconstructed_trend[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], plt_range, cmap=cmap_two_way, extend='both', levels=plt_range)
plt.plot(X_an_year, Y_an_year, "kx", markersize=6)
plt.contour(unique_lats[(np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], grid_levels_mod, averaged_streamfunction_an_reconstructed[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], contour_range_averaged, colors=colors_averaged, linewidths=2.5, linestyles='solid', extend='both')
cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.03)
cbar.set_label("["r"$10^{8}$ kg/s/year]")
axis_x = u"Latitude ["r"$\degree$]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(-50, 50)
sub_plot.set_ylim(1000, 50)
sub_plot.set_xticks(np.linspace(-boundary_major, boundary_major, ticks_major))
sub_plot.set_xticks(np.linspace(-boundary_minor, boundary_minor, ticks_minor), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_"+reanalysis+"_trend_MK_"+str(int(years[0]))+"_"+str(int(years[-1]))+"_analysis_year_"+area+"_reconstructed_"+reanalysis_mapping+"_v"+version+"_without_caption.pdf", dpi=300)
title = "ERA5 analysis"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_"+reanalysis+"_trend_MK_"+str(int(years[0]))+"_"+str(int(years[-1]))+"_analysis_year_"+area+"_reconstructed_"+reanalysis_mapping+"_v"+version+".pdf", dpi=300)

plt.figure(figsize=fig_size_4)
sub_plot = plt.subplot()
_min = np.nanmin(streamfunction_an_reconstructed_trend)
_max = np.nanmax(streamfunction_an_reconstructed_trend)
plt_range = [-7.5, -5., -3., -1.5, -0.5, 0.5, 1.5, 3., 5., 7.5]
contour_range_averaged = [-2.5, -2., -1.5, -1., -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1., 1.5, 2., 2.5]
plt_ticks = plt_range
plot = plt.contourf(unique_lats[(np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], grid_levels_mod, streamfunction_an_reconstructed_trend[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], plt_range, cmap=cmap_two_way, extend='both', levels=plt_range)
plt.plot(X_an_year, Y_an_year, "kx", markersize=6)
plt.contour(unique_lats[(np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], grid_levels_mod, averaged_streamfunction_an_reconstructed[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], contour_range_averaged, colors=colors_averaged, linewidths=2.5, linestyles='solid', extend='both')
cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.03)
cbar.set_label("["r"$10^{8}$ kg/s/year]")
axis_x = u"Latitude ["r"$\degree$]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(-50, 50)
sub_plot.set_ylim(1000, 50)
sub_plot.set_xticks(np.linspace(-boundary_major, boundary_major, ticks_major))
sub_plot.set_xticks(np.linspace(-boundary_minor, boundary_minor, ticks_minor), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_{0}_trend_MK_{1}_{2}_analysis_year_{3}_reconstructed_without_caption.pdf".format(reanalysis, int(years[0]), int(years[-1]), area), dpi=300)
title = "Analysis"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_{0}_trend_MK_{1}_{2}_analysis_year_{3}_reconstructed.pdf".format(reanalysis, int(years[0]), int(years[-1]), area), dpi=300)

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = np.nanmin(streamfunction_radiosondes_reconstructed_trend)
_max = np.nanmax(streamfunction_radiosondes_reconstructed_trend)
plt_range = [-7.5, -5., -3., -1.5, -0.5, 0.5, 1.5, 3., 5., 7.5]
contour_range_averaged = [-2.5, -2., -1.5, -1., -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1., 1.5, 2., 2.5]
plt_ticks = plt_range
plot = plt.contourf(unique_lats[(np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], grid_levels_mod, streamfunction_radiosondes_reconstructed_trend[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], plt_range, cmap=cmap_two_way, extend='both', levels=plt_range)
plt.plot(X_rad_year, Y_rad_year, "kx", markersize=6)
plt.contour(unique_lats[(np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], grid_levels_mod, averaged_streamfunction_radiosondes_reconstructed[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], contour_range_averaged, colors=colors_averaged, linewidths=2.5, linestyles='solid', extend='both')
cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.03)
cbar.set_label("["r"$10^{8}$ kg/s/year]")
axis_x = u"Latitude ["r"$\degree$]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(-50, 50)
sub_plot.set_ylim(1000, 50)
sub_plot.set_xticks(np.linspace(-boundary_major, boundary_major, ticks_major))
sub_plot.set_xticks(np.linspace(-boundary_minor, boundary_minor, ticks_minor), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_observations_trend_MK_"+str(int(years[0]))+"_"+str(int(years[-1]))+"_analysis_year_"+area+"_reconstructed_"+reanalysis_mapping+"_v"+version+"_without_caption.pdf", dpi=300)
title = "Observations"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_observations_trend_MK_"+str(int(years[0]))+"_"+str(int(years[-1]))+"_analysis_year_"+area+"_reconstructed_"+reanalysis_mapping+"_v"+version+".pdf", dpi=300)

plt.figure(figsize=fig_size_4)
sub_plot = plt.subplot()
_min = np.nanmin(streamfunction_radiosondes_reconstructed_trend)
_max = np.nanmax(streamfunction_radiosondes_reconstructed_trend)
plt_range = [-7.5, -5., -3., -1.5, -0.5, 0.5, 1.5, 3., 5., 7.5]
contour_range_averaged = [-2.5, -2., -1.5, -1., -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1., 1.5, 2., 2.5]
plt_ticks = plt_range
plot = plt.contourf(unique_lats[(np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], grid_levels_mod, streamfunction_radiosondes_reconstructed_trend[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], plt_range, cmap=cmap_two_way, extend='both', levels=plt_range)
plt.plot(X_rad_year, Y_rad_year, "kx", markersize=6)
plt.contour(unique_lats[(np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], grid_levels_mod, averaged_streamfunction_radiosondes_reconstructed[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], contour_range_averaged, colors=colors_averaged, linewidths=2.5, linestyles='solid', extend='both')
cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.03)
cbar.set_label("["r"$10^{8}$ kg/s/year]")
axis_x = u"Latitude ["r"$\degree$]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(-50, 50)
sub_plot.set_ylim(1000, 50)
sub_plot.set_xticks(np.linspace(-boundary_major, boundary_major, ticks_major))
sub_plot.set_xticks(np.linspace(-boundary_minor, boundary_minor, ticks_minor), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_observations_trend_MK_{0}_{1}_year_{2}_reconstructed_without_caption.pdf".format(int(years[0]), int(years[-1]), area), dpi=300)
title = "Observations"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_observations_trend_MK_{0}_{1}_year_{2}_reconstructed.pdf".format(int(years[0]), int(years[-1]), area), dpi=300)

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = np.nanmin(10.*(averaged_streamfunction_an_reconstructed - averaged_streamfunction_an_original))
_max = np.nanmax(10.*(averaged_streamfunction_an_reconstructed - averaged_streamfunction_an_original))
plt_range = [-7.5, -5., -3., -1.5, -0.5, 0.5, 1.5, 3., 5., 7.5]
contour_range_averaged = [-2.5, -2., -1.5, -1., -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1., 1.5, 2., 2.5]
plt_ticks = plt_range
plot = plt.contourf(unique_lats[(np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], grid_levels_mod, 10.*(averaged_streamfunction_an_reconstructed[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1]-averaged_streamfunction_an_original[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1]), plt_range, cmap=cmap_two_way, extend='both', levels=plt_range)
plt.contour(unique_lats[(np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], grid_levels_mod, averaged_streamfunction_an_original[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], contour_range_averaged, colors=colors_averaged, linewidths=2.5, linestyles='solid', extend='both')
cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.03)
cbar.set_label("["r"$10^{10}$ kg/s]")
axis_x = u"Latitude ["r"$\degree$]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(-50, 50)
sub_plot.set_ylim(1000, 50)
sub_plot.set_xticks(np.linspace(-boundary_major, boundary_major, ticks_major))
sub_plot.set_xticks(np.linspace(-boundary_minor, boundary_minor, ticks_minor), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_"+reanalysis+"_trend_MK_"+str(int(years[0]))+"_"+str(int(years[-1]))+"_analysis_difference_year_"+area+"_reconstructed_"+reanalysis_mapping+"_v"+version+"_without_caption.pdf", dpi=300)
title = "ERA5 reconstruction - ERA5 original"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_"+reanalysis+"_trend_MK_"+str(int(years[0]))+"_"+str(int(years[-1]))+"_analysis_difference_year_"+area+"_reconstructed_"+reanalysis_mapping+"_v"+version+".pdf", dpi=300)

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = np.nanmin(10.*(averaged_streamfunction_radiosondes_reconstructed - averaged_streamfunction_an_original))
_max = np.nanmax(10.*(averaged_streamfunction_radiosondes_reconstructed - averaged_streamfunction_an_original))
plt_range = [-7.5, -5., -3., -1.5, -0.5, 0.5, 1.5, 3., 5., 7.5]
contour_range_averaged = [-2.5, -2., -1.5, -1., -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1., 1.5, 2., 2.5]
plt_ticks = plt_range
plot = plt.contourf(unique_lats[(np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], grid_levels_mod, 10.*(averaged_streamfunction_radiosondes_reconstructed[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1]-averaged_streamfunction_an_original[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1]), plt_range, cmap=cmap_two_way, extend='both', levels=plt_range)
plt.contour(unique_lats[(np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], grid_levels_mod, averaged_streamfunction_an_original[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], contour_range_averaged, colors=colors_averaged, linewidths=2.5, linestyles='solid', extend='both')
cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.03)
cbar.set_label("["r"$10^{10}$ kg/s]")
axis_x = u"Latitude ["r"$\degree$]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim(-50, 50)
sub_plot.set_ylim(1000, 50)
sub_plot.set_xticks(np.linspace(-boundary_major, boundary_major, ticks_major))
sub_plot.set_xticks(np.linspace(-boundary_minor, boundary_minor, ticks_minor), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_"+reanalysis+"_trend_MK_"+str(int(years[0]))+"_"+str(int(years[-1]))+"_observations_difference_year_"+area+"_reconstructed_"+reanalysis_mapping+"_v"+version+"_without_caption.pdf", dpi=300)
title = "Reconstruction from obs. - ERA5 original"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_"+reanalysis+"_trend_MK_"+str(int(years[0]))+"_"+str(int(years[-1]))+"_observations_difference_year_"+area+"_reconstructed_"+reanalysis_mapping+"_v"+version+".pdf", dpi=300)

average_NHC = np.load("ERA5_average_NHC_1980_2024_global_year_12hours.npy")
average_SHC = np.load("ERA5_average_SHC_1980_2024_global_year_12hours.npy")

average_NHC = average_NHC/(10**11)
average_SHC = average_SHC/(10**11)

plt.figure(figsize=fig_size_4)
sub_plot = plt.subplot()
_min = min(min(average_NHC), min(average_SHC))
_max = max(max(average_NHC), max(average_SHC))
print(_min, _max)
plt.plot(years, average_SHC, color='blue', linestyle='-', linewidth=2, marker='o', markersize=6, label=r'$\psi^{SHC}$')
plt.plot(years, average_NHC, color='red', linestyle='-', linewidth=2, marker='o', markersize=6, label=r'$\psi^{NHC}$')
sub_plot.axhline(c="k")
sub_plot.axvline(c="k")
sub_plot.legend(loc="best")
axis_x = "Year"
axis_y = r"$\psi$ [10$^{11}$ kg/s]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim([1979, 2025])
sub_plot.set_xticks(np.linspace(1980, 2020, 9))
sub_plot.set_xticks(np.linspace(1980, 2024, 45), minor=True)
sub_plot.set_ylim(-0.6, 0.6)
sub_plot.set_yticks(np.linspace(-0.6, 0.6, 7))
sub_plot.set_yticks(np.linspace(-0.6, 0.6, 13), minor=True)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.5)
title = r"$\psi$(t)"+", {0}, {1}-{2}, {3}".format(reanalysis, int(years[0]), int(years[-1]), area)
sub_plot.set_title(title, y=1.01)
plt.savefig(directory_name+"/streamfunction_{0}_time_series_NHC_SHC_{1}_{2}_{3}_original_space.pdf".format(reanalysis, int(years[0]), int(years[-1]), area), dpi=300)

print("End of computation and plotting: "+ctime())

t2 = time.time()
t = t2 - t1
print("It lasted "+str(t)+" seconds or "+str(int(t/3600))+" h, "+str(int((t-3600*int(t/3600))/60))+" min and "+str(t-3600*int(t/3600)-60*int((t-3600*int(t/3600))/60))+" s.")