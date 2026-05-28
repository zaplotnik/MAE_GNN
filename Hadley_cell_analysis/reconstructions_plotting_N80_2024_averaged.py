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

t1 = time.time()

print("Start of reading, computation and plotting data: "+ctime())

variable = "meridional_wind"
distribution = True
land_sea_mask = True
extended_statistics = True
#reanalysis_mapping = sys.argv[1]
#version = sys.argv[2]
reanalysis_mapping = "ERA5" # "JRA3Q", "JRA55", "MERRA2", "NOAA_20CRv3"
#version = "33"
version_start = "VERSION_START"
if reanalysis_mapping == "ERA5":
    version_end = "VERSION_END"
else:
    version_end = "VERSION_END"

source = "/PATH/TO/SOURCE/"
inputs = "/PATH/TO/INPUTS/"
outputs = "/PATH/TO/OUTPUTS/"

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

good_reconstructions = []
solid_reconstructions = []

for version in range(int(version_start), int(version_end)+1):
    directory_name = reanalysis_mapping+"_trained_v"+str(version)
    print(directory_name)
    df = pd.read_fwf(directory_name+"/specific_data_meridional_wind_psi_NHC_1980_2024_"+reanalysis_mapping+"_v"+str(version)+".txt")
    print(df)

    if df['DATA_TYPE'][7] == "LIKELY_GOOD_RECONSTRUCTION":
        print("LIKELY GOOD RECONSTRUCTION: "+directory_name)
        good_reconstructions.append(str(version))
    
    elif df['DATA_TYPE'][7] == "POTENTIALLY_GOOD_RECONSTRUCTION":
        print("POTENTIALLY GOOD RECONSTRUCTION: "+directory_name)
        solid_reconstructions.append(str(version))
    
print("Versions with likely good reconstructions: ", good_reconstructions)
print("Versions with potentially good reconstructions: ", solid_reconstructions)

years = [1979+i for i in range(46)]
num_months = 12
samples_per_month = 2
levels = len(grid_levels)

if extended_statistics == True:
    data_an_ERA5 = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(years)*num_months*samples_per_month, len(grid_levels), len(grid_lats)), dtype=np.float32)
    data_fg_ERA5 = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(years)*num_months*samples_per_month, len(grid_levels), len(grid_lats)), dtype=np.float32)
    data_fgdep_ERA5 = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(years)*num_months*samples_per_month, len(grid_levels), len(grid_lats)), dtype=np.float32)
    data_ai_ERA5 = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(years)*num_months*samples_per_month, len(grid_levels), len(grid_lats)), dtype=np.float32)
    data_an_JRA3Q = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(years)*num_months*samples_per_month, len(grid_levels), len(grid_lats)), dtype=np.float32)
    data_an_JRA55 = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(years)*num_months*samples_per_month, len(grid_levels), len(grid_lats)), dtype=np.float32)
    data_an_MERRA2 = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(years)*num_months*samples_per_month, len(grid_levels), len(grid_lats)), dtype=np.float32)
    data_an_NOAA = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(years)*num_months*samples_per_month, len(grid_levels), len(grid_lats)), dtype=np.float32)
    data_radiosondes = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(years)*num_months*samples_per_month, len(grid_levels), len(grid_lats)), dtype=np.float32)
else:
    data_an_ERA5 = np.zeros((len(good_reconstructions), len(years)*num_months*samples_per_month, len(grid_levels), len(grid_lats)), dtype=np.float32)
    data_fg_ERA5 = np.zeros((len(good_reconstructions), len(years)*num_months*samples_per_month, len(grid_levels), len(grid_lats)), dtype=np.float32)
    data_fgdep_ERA5 = np.zeros((len(good_reconstructions), len(years)*num_months*samples_per_month, len(grid_levels), len(grid_lats)), dtype=np.float32)
    data_ai_ERA5 = np.zeros((len(good_reconstructions), len(years)*num_months*samples_per_month, len(grid_levels), len(grid_lats)), dtype=np.float32)
    data_an_JRA3Q = np.zeros((len(good_reconstructions), len(years)*num_months*samples_per_month, len(grid_levels), len(grid_lats)), dtype=np.float32)
    data_an_JRA55 = np.zeros((len(good_reconstructions), len(years)*num_months*samples_per_month, len(grid_levels), len(grid_lats)), dtype=np.float32)
    data_an_MERRA2 = np.zeros((len(good_reconstructions), len(years)*num_months*samples_per_month, len(grid_levels), len(grid_lats)), dtype=np.float32)
    data_an_NOAA = np.zeros((len(good_reconstructions), len(years)*num_months*samples_per_month, len(grid_levels), len(grid_lats)), dtype=np.float32)
    data_radiosondes = np.zeros((len(good_reconstructions), len(years)*num_months*samples_per_month, len(grid_levels), len(grid_lats)), dtype=np.float32)

for rec in range(len(good_reconstructions)):
    print(good_reconstructions[rec])
    data_recon_ERA5 = np.load(source+outputs+"/"+reanalysis_mapping+"_v"+good_reconstructions[rec]+"/ERA5_vwind_reconstructed_basedon_"+reanalysis_mapping+"_mapping.npy")
    data_recon_ERA5_fg = np.load(source+outputs+"/"+reanalysis_mapping+"_v"+good_reconstructions[rec]+"/ERA5_fg_vwind_reconstructed_basedon_"+reanalysis_mapping+"_mapping.npy")
    data_recon_ERA5_fgdep = np.load(source+outputs+"/"+reanalysis_mapping+"_v"+good_reconstructions[rec]+"/ERA5_fgdep_vwind_reconstructed_basedon_"+reanalysis_mapping+"_mapping.npy")
    data_recon_ERA5_ai = np.load(source+outputs+"/"+reanalysis_mapping+"_v"+good_reconstructions[rec]+"/ERA5_ai_vwind_reconstructed_basedon_"+reanalysis_mapping+"_mapping.npy")
    data_recon_JRA3Q = np.load(source+outputs+"/"+reanalysis_mapping+"_v"+good_reconstructions[rec]+"/JRA3Q_vwind_reconstructed_basedon_"+reanalysis_mapping+"_mapping.npy")
    data_recon_JRA55 = np.load(source+outputs+"/"+reanalysis_mapping+"_v"+good_reconstructions[rec]+"/JRA55_vwind_reconstructed_basedon_"+reanalysis_mapping+"_mapping.npy")
    data_recon_MERRA2 = np.load(source+outputs+"/"+reanalysis_mapping+"_v"+good_reconstructions[rec]+"/MERRA2_vwind_reconstructed_basedon_"+reanalysis_mapping+"_mapping.npy")
    data_recon_NOAA = np.load(source+outputs+"/"+reanalysis_mapping+"_v"+good_reconstructions[rec]+"/NOAA_20CRv3_vwind_reconstructed_basedon_"+reanalysis_mapping+"_mapping.npy")
    data_recon_radiosondes = np.load(source+outputs+"/"+reanalysis_mapping+"_v"+good_reconstructions[rec]+"/radiosonde_vwind_reconstructed_basedon_"+reanalysis_mapping+"_mapping.npy")

    data_an_ERA5[rec, :, :, :] = data_recon_ERA5
    data_fg_ERA5[rec, :, :, :] = data_recon_ERA5_fg
    data_fgdep_ERA5[rec, :, :, :] = data_recon_ERA5_fgdep
    data_ai_ERA5[rec, :, :, :] = data_recon_ERA5_ai
    data_an_JRA3Q[rec, :, :, :] = data_recon_JRA3Q
    data_an_JRA55[rec, :, :, :] = data_recon_JRA55
    data_an_MERRA2[rec, :, :, :] = data_recon_MERRA2
    data_an_NOAA[rec, :, :, :] = data_recon_NOAA
    data_radiosondes[rec, :, :, :] = data_recon_radiosondes

if extended_statistics == True:
    for rec in range(len(solid_reconstructions)):
        print(solid_reconstructions[rec])
        data_recon_ERA5 = np.load(source+outputs+"/"+reanalysis_mapping+"_v"+solid_reconstructions[rec]+"/ERA5_vwind_reconstructed_basedon_"+reanalysis_mapping+"_mapping.npy")
        data_recon_ERA5_fg = np.load(source+outputs+"/"+reanalysis_mapping+"_v"+solid_reconstructions[rec]+"/ERA5_fg_vwind_reconstructed_basedon_"+reanalysis_mapping+"_mapping.npy")
        data_recon_ERA5_fgdep = np.load(source+outputs+"/"+reanalysis_mapping+"_v"+solid_reconstructions[rec]+"/ERA5_fgdep_vwind_reconstructed_basedon_"+reanalysis_mapping+"_mapping.npy")
        data_recon_ERA5_ai = np.load(source+outputs+"/"+reanalysis_mapping+"_v"+solid_reconstructions[rec]+"/ERA5_ai_vwind_reconstructed_basedon_"+reanalysis_mapping+"_mapping.npy")
        data_recon_JRA3Q = np.load(source+outputs+"/"+reanalysis_mapping+"_v"+solid_reconstructions[rec]+"/JRA3Q_vwind_reconstructed_basedon_"+reanalysis_mapping+"_mapping.npy")
        data_recon_JRA55 = np.load(source+outputs+"/"+reanalysis_mapping+"_v"+solid_reconstructions[rec]+"/JRA55_vwind_reconstructed_basedon_"+reanalysis_mapping+"_mapping.npy")
        data_recon_MERRA2 = np.load(source+outputs+"/"+reanalysis_mapping+"_v"+solid_reconstructions[rec]+"/MERRA2_vwind_reconstructed_basedon_"+reanalysis_mapping+"_mapping.npy")
        data_recon_NOAA = np.load(source+outputs+"/"+reanalysis_mapping+"_v"+solid_reconstructions[rec]+"/NOAA_20CRv3_vwind_reconstructed_basedon_"+reanalysis_mapping+"_mapping.npy")
        data_recon_radiosondes = np.load(source+outputs+"/"+reanalysis_mapping+"_v"+solid_reconstructions[rec]+"/radiosonde_vwind_reconstructed_basedon_"+reanalysis_mapping+"_mapping.npy")

        data_an_ERA5[len(good_reconstructions)+rec, :, :, :] = data_recon_ERA5
        data_fg_ERA5[len(good_reconstructions)+rec, :, :, :] = data_recon_ERA5_fg
        data_fgdep_ERA5[len(good_reconstructions)+rec, :, :, :] = data_recon_ERA5_fgdep
        data_ai_ERA5[len(good_reconstructions)+rec, :, :, :] = data_recon_ERA5_ai
        data_an_JRA3Q[len(good_reconstructions)+rec, :, :, :] = data_recon_JRA3Q
        data_an_JRA55[len(good_reconstructions)+rec, :, :, :] = data_recon_JRA55
        data_an_MERRA2[len(good_reconstructions)+rec, :, :, :] = data_recon_MERRA2
        data_an_NOAA[len(good_reconstructions)+rec, :, :, :] = data_recon_NOAA
        data_radiosondes[len(good_reconstructions)+rec, :, :, :] = data_recon_radiosondes

# Shape: (1104, 13, 35718)
data_an_recon_ERA5 = np.nanmean(data_an_ERA5[:, :, :, :], axis=0)
data_fg_recon_ERA5 = np.nanmean(data_fg_ERA5[:, :, :, :], axis=0)
data_fgdep_recon_ERA5 = np.nanmean(data_fgdep_ERA5[:, :, :, :], axis=0)
data_ai_recon_ERA5 = np.nanmean(data_ai_ERA5[:, :, :, :], axis=0)
data_an_recon_JRA3Q = np.nanmean(data_an_JRA3Q[:, :, :, :], axis=0)
data_an_recon_JRA55 = np.nanmean(data_an_JRA55[:, :, :, :], axis=0)
data_an_recon_MERRA2 = np.nanmean(data_an_MERRA2[:, :, :, :], axis=0)
data_an_recon_NOAA = np.nanmean(data_an_NOAA[:, :, :, :], axis=0)
data_an_recon_radiosondes = np.nanmean(data_radiosondes[:, :, :, :], axis=0)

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

# mean_vwind_ERA5 = np.load(source+inputs+"/mean_vwind_3d_ERA5.npy")
# mean_vwind_JRA3Q = np.load(source+inputs+"/mean_vwind_3d_JRA3Q.npy")
# mean_vwind_JRA55 = np.load(source+inputs+"/mean_vwind_3d_JRA55.npy")
# mean_vwind_MERRA2 = np.load(source+inputs+"/mean_vwind_3d_MERRA2.npy")
# mean_vwind_NOAA = np.load(source+inputs+"/mean_vwind_3d_NOAA_20CRv3.npy")
# std_vwind_ERA5 = np.load(source+inputs+"/std_vwind_3d_ERA5.npy")
# std_vwind_JRA3Q = np.load(source+inputs+"/std_vwind_3d_JRA3Q.npy")
# std_vwind_JRA55 = np.load(source+inputs+"/std_vwind_3d_JRA55.npy")
# std_vwind_MERRA2 = np.load(source+inputs+"/std_vwind_3d_MERRA2.npy")
# std_vwind_NOAA = np.load(source+inputs+"/std_vwind_3d_NOAA_20CRv3.npy")

# Specify the directory name
source_versions = reanalysis_mapping+"_trained_v"
directory_name = reanalysis_mapping+"_trained_averaged"

# Create the directory
if not os.path.exists(directory_name):
    try:
        os.mkdir(directory_name)
        print(f"Directory '{directory_name}' created successfully.")
    except PermissionError:
        print(f"Permission denied: Unable to create '{directory_name}'.")
    except Exception as e:
        print(f"An error occurred: {e}")
else:
    print(f"Directory '{directory_name}' already exists.")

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

        if reanalysis_mapping == "MERRA2":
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

meridional_wind_ERA5_an_Jan_1980_200hPa_reconstructed = np.nanmean(mer_wind_an_recon_ERA5[1, 0, :, 8, :], axis=0)
meridional_wind_ERA5_an_Jan_2024_200hPa_reconstructed = np.nanmean(mer_wind_an_recon_ERA5[-1, 0, :, 8, :], axis=0)
meridional_wind_ERA5_an_Jul_2024_200hPa_reconstructed = np.nanmean(mer_wind_an_recon_ERA5[-1, 6, :, 8, :], axis=0)

del mer_wind_an_orig_ERA5, mer_wind_an_orig_JRA3Q, mer_wind_an_orig_JRA55, mer_wind_an_orig_MERRA2, mer_wind_an_orig_NOAA
del mer_wind_an_recon_ERA5, mer_wind_fg_recon_ERA5, mer_wind_fgdep_recon_ERA5, mer_wind_ai_recon_ERA5, mer_wind_an_recon_JRA3Q, mer_wind_an_recon_JRA55, mer_wind_an_recon_MERRA2, mer_wind_an_recon_NOAA, mer_wind_an_recon_radiosondes
gc.collect()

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

matplotlib.rcParams.update({"font.size": 16})
fig_size_1 = (6 * 3 * 0.85, 4 * 1.5 * 0.85)     # en stolpec s slikami
fig_size_2 = (6 * 1.5 * 0.85, 4 * 1.5 * 0.85)   # dva stolpca s slikami
fig_size_3 = (6 * 0.85, 4 * 1.5 * 0.85)         # trije stolpci s slikami
fig_size_4 = (6 * 2 * 0.85, 4 * 1.5 * 0.85)     # dve tretjini

pressure_levels = [1000, 925, 850, 700, 500, 400, 300, 250, 200, 150, 100, 70, 50, 30, 20, 10, 7, 5, 3, 2, 1]
latitude = [(-90.+k) for k in range(181)]

meridional_wind_values = np.load("meridional_wind_ERA5_number_of_values_time_series_1979_2024_global_observation_space.npy")
print(meridional_wind_values.shape)
meridional_wind_values_sum = np.nansum(meridional_wind_values[1:, :, :], axis=0)
meridional_wind_values_sum_mod = np.nansum(meridional_wind_values[:, :, :], axis=0)

cmap_one_way = cm.get_cmap('Blues')

plt.figure(figsize=fig_size_4)
sub_plot = plt.subplot()
_min = np.nanmin(meridional_wind_values_sum)
_max = np.nanmax(meridional_wind_values_sum)
print(_min, _max)
plt_range = [0, 100, 300, 600, 1000, 1500, 2100, 2800, 3600, 4500, 5500, 6600, 7800, 9100, 10500, 12000, 13600, 15300, 17100]
plt_ticks = [0, 300, 1000, 2100, 3600, 5500, 7800, 10500, 13600, 17100]
norm = matplotlib.colors.BoundaryNorm(plt_range, cmap_one_way.N, extend='max')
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
plt.savefig(directory_name+"/meridional_wind_ERA5_number_of_values_1980_2024_zonally_averaged_observation_space_without_caption.pdf", dpi=300)
title = "Number of radiosonde observations of meridional wind"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_number_of_values_1980_2024_zonally_averaged_observation_space.pdf", dpi=300)

plt.figure(figsize=fig_size_4)
sub_plot = plt.subplot()
_min = np.nanmin(meridional_wind_values_sum_mod)
_max = np.nanmax(meridional_wind_values_sum_mod)
print(_min, _max)
plt_range = [0, 200, 600, 1200, 2000, 3000, 4200, 5600, 7200, 9000, 11000, 13200, 15600, 18200]
plt_ticks = plt_range
norm = matplotlib.colors.BoundaryNorm(plt_range, cmap_one_way.N, extend='max')
X, Y = np.meshgrid(latitude, pressure_levels)
plt.gca().set_facecolor('black')  
plot = plt.pcolormesh(X, Y, meridional_wind_values_sum_mod, cmap=cmap_one_way, norm=norm, alpha=0.99)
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

data = "observations_departures_increments_ERA5_meridional_wind_monthly_1979_2024.txt"

df = pd.read_fwf(data)
print(df)
filtered_df = df[(df['YEAR'] >= 1980) & (df['YEAR'] <= 2024) & (df['ANALYSIS_INTERPOLATED_[m/s]'] < 10000.)]
df_mod = filtered_df.reset_index(drop=True)
print(df_mod)
df_new = df_mod.drop_duplicates(subset=['LATITUDE', 'LONGITUDE'], keep='first', inplace=False, ignore_index=True)
print(df_new)
if not filtered_df.empty:
    lat_all_stations = np.array([df_new['LATITUDE'][k] for k in range(len(df_new['LATITUDE']))])
    lon_all_stations = np.array([df_new['LONGITUDE'][k] for k in range(len(df_new['LONGITUDE']))])

np.save(directory_name+"/meridional_wind_all_locations_latitude_radiosonde_observations_1980_2024.npy", lat_all_stations)
np.save(directory_name+"/meridional_wind_all_locations_longitude_radiosonde_observations_1980_2024.npy", lon_all_stations)

lat_all_stations = np.load(directory_name+"/meridional_wind_all_locations_latitude_radiosonde_observations_1980_2024.npy")
lon_all_stations = np.load(directory_name+"/meridional_wind_all_locations_longitude_radiosonde_observations_1980_2024.npy")

precipitation_ERA5 = np.load("precipitation_ERA5_1980_2024_N80_monthly.npy")

precipitation_ERA5_1980_2024 = np.nanmean(precipitation_ERA5[:, :], axis=0)

precipitation_ERA5_1980_2024 = 1000.*precipitation_ERA5_1980_2024

cmap_one_way = cm.get_cmap('YlGnBu')

plt.figure(figsize=fig_size_4)
sub_plot = plt.axes(projection=ccrs.PlateCarree())
#sub_plot.set_global()
sub_plot.set_extent([-180, 180, -50, 50])
sub_plot.coastlines(linewidth=0.5)
#gl = sub_plot.gridlines(color='black', alpha=0.5, linewidth=0.2, draw_labels=False)
_min = np.nanmin(precipitation_ERA5_1980_2024)
_max = np.nanmax(precipitation_ERA5_1980_2024)
print(_min, _max)
plt_range = [0., 0.25, 0.5, 0.75, 1., 1.5, 2., 2.5, 3., 3.75, 4.5, 5.25, 6., 7., 8., 9., 10., 11.25, 12.5, 13.75, 15.]
#plt_range = [0., 0.5, 1., 2., 3., 4.5, 6., 8., 10., 12.5, 15.]
plt_ticks = [0., 0.5, 1., 2., 3., 4.5, 6., 8., 10., 12.5, 15.]
#plt_ticks = plt_range
norm = matplotlib.colors.BoundaryNorm(plt_range, cmap_one_way.N, extend='max')
plot = plt.tricontourf(grid_lons_0, grid_lats, precipitation_ERA5_1980_2024, plt_range, cmap=cmap_one_way, norm=norm, extend='max', levels=plt_range)
cbar = plt.colorbar(plot, ticks=plt_ticks, extend='max', spacing='uniform', fraction=0.05, pad=0.03, shrink=0.75)
cbar.set_label("[mm/day]")
#plt.plot(station_lon, station_lat, "x", color='darkgrey', markersize=2)
plt.plot(lon_all_stations, lat_all_stations, "o", color='black', markersize=2, transform=ccrs.PlateCarree())
axis_x = u"Longitude ["r"$\degree$]"
axis_y = u"Latitude ["r"$\degree$]"
title = "Annual-mean daily precipitation, ERA5, 1980-2024"
#gl.xlabels_top = False
#gl.ylabels_right = False
#sub_plot.axhspan(6., 31., alpha=0.25, color='darkgrey')
#sub_plot.axhline(y=6., linewidth=2, linestyle='--', color='fuchsia')
#sub_plot.axhline(y=31., linewidth=2, linestyle='--', color='fuchsia')
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xticks(np.linspace(-180, 180, 7), crs=ccrs.PlateCarree())
sub_plot.set_xticks(np.linspace(-180, 180, 13), minor=True, crs=ccrs.PlateCarree())
#sub_plot.set_yticks(np.linspace(-90, 90, 7), crs=ccrs.PlateCarree())
sub_plot.set_yticks(np.linspace(-30, 30, 3), crs=ccrs.PlateCarree())
#sub_plot.set_yticks(np.linspace(-90, 90, 13), minor=True, crs=ccrs.PlateCarree())
sub_plot.set_yticks(np.linspace(-45, 45, 7), minor=True, crs=ccrs.PlateCarree())
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.xaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.5)
#sub_plot.yaxis.set_label_position('right')
#sub_plot.yaxis.tick_right()
plt.savefig(directory_name+"/precipitation_ERA5_1980_2024_cartopy_mod.pdf", dpi=300)
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/precipitation_ERA5_1980_2024_cartopy.pdf", dpi=300)

cmap_two_way = cm.get_cmap('BrBG')
cmap_two_way_mod = cm.get_cmap('PiYG')

plt.figure(figsize=fig_size_4)
sub_plot = plt.axes(projection=ccrs.PlateCarree())
sub_plot.set_global()
sub_plot.coastlines(linewidth=0.5)
#gl = sub_plot.gridlines(color='black', alpha=0.5, linewidth=0.2, draw_labels=False)
_min = np.nanmin(meridional_wind_ERA5_upper_1980_2024)
_max = np.nanmax(meridional_wind_ERA5_upper_1980_2024)
print(_min, _max)
plt_range = [-7.5, -5., -3., -1.5, -0.5, 0.5, 1.5, 3., 5., 7.5]
plt_ticks = plt_range
plot = plt.tricontourf(grid_lons_0, grid_lats, meridional_wind_ERA5_upper_1980_2024, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range)
cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.12, shrink=0.85)
cbar.set_label("[m/s]")
#plt.plot(station_lon, station_lat, "x", color='darkgrey', markersize=2)
plt.plot(lon_1980_2024_upper, lat_1980_2024_upper, "o", color='black', markersize=2, transform=ccrs.PlateCarree())
axis_x = u"Longitude ["r"$\degree$]"
axis_y = u"Latitude ["r"$\degree$]"
title = "Annual-mean meridional wind at 200-300 hPa, ERA5"
#gl.xlabels_top = False
#gl.ylabels_right = False
sub_plot.axhspan(6., 31., alpha=0.25, color='darkgrey')
sub_plot.axhline(y=6., linewidth=2, linestyle='--', color='fuchsia')
sub_plot.axhline(y=31., linewidth=2, linestyle='--', color='fuchsia')
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xticks(np.linspace(-180, 180, 7), crs=ccrs.PlateCarree())
sub_plot.set_xticks(np.linspace(-180, 180, 13), minor=True, crs=ccrs.PlateCarree())
sub_plot.set_yticks(np.linspace(-90, 90, 7), crs=ccrs.PlateCarree())
#sub_plot.set_yticks(np.linspace(-45, 45, 7), crs=ccrs.PlateCarree())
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

#data = "observations_departures_increments_ERA5_meridional_wind_monthly_1979_2024.txt"

df = pd.read_fwf(data)
print(df)
filtered_df = df[(df['YEAR'] == 1980) & (df['MONTH'] == 1) & (df['PRESSURE_LEVEL_[hPa]'] == 200.) & (df['ANALYSIS_INTERPOLATED_[m/s]'] < 10000.)]
df_mod = filtered_df.reset_index(drop=True)
print(df_mod)
if not filtered_df.empty:
    lat_Jan_1980_upper = np.array([df_mod['LATITUDE'][k] for k in range(len(df_mod['LATITUDE']))])
    lon_Jan_1980_upper = np.array([df_mod['LONGITUDE'][k] for k in range(len(df_mod['LONGITUDE']))])
    meridional_wind_ERA5_obs_Jan_1980_200hPa_reconstructed = np.array([df_mod['ANALYSIS_INTERPOLATED_[m/s]'][k] for k in range(len(df_mod['ANALYSIS_INTERPOLATED_[m/s]']))])

filtered_df = df[(df['YEAR'] == 2024) & (df['MONTH'] == 1) & (df['PRESSURE_LEVEL_[hPa]'] == 200.) & (df['ANALYSIS_INTERPOLATED_[m/s]'] < 10000.)]
df_mod = filtered_df.reset_index(drop=True)
print(df_mod)
if not filtered_df.empty:
    lat_Jan_2024_upper = np.array([df_mod['LATITUDE'][k] for k in range(len(df_mod['LATITUDE']))])
    lon_Jan_2024_upper = np.array([df_mod['LONGITUDE'][k] for k in range(len(df_mod['LONGITUDE']))])
    meridional_wind_ERA5_obs_Jan_2024_200hPa_reconstructed = np.array([df_mod['ANALYSIS_INTERPOLATED_[m/s]'][k] for k in range(len(df_mod['ANALYSIS_INTERPOLATED_[m/s]']))])

filtered_df = df[(df['YEAR'] == 2024) & (df['MONTH'] == 7) & (df['PRESSURE_LEVEL_[hPa]'] == 200.) & (df['ANALYSIS_INTERPOLATED_[m/s]'] < 10000.)]
df_mod = filtered_df.reset_index(drop=True)
print(df_mod)
if not filtered_df.empty:
    lat_Jul_2024_upper = np.array([df_mod['LATITUDE'][k] for k in range(len(df_mod['LATITUDE']))])
    lon_Jul_2024_upper = np.array([df_mod['LONGITUDE'][k] for k in range(len(df_mod['LONGITUDE']))])
    meridional_wind_ERA5_obs_Jul_2024_200hPa_reconstructed = np.array([df_mod['ANALYSIS_INTERPOLATED_[m/s]'][k] for k in range(len(df_mod['ANALYSIS_INTERPOLATED_[m/s]']))])

np.save(directory_name+"/meridional_wind_location_latitude_radiosonde_observations_Jan_1980_200hPa.npy", lat_Jan_1980_upper)
np.save(directory_name+"/meridional_wind_location_longitude_radiosonde_observations_Jan_1980_200hPa.npy", lon_Jan_1980_upper)
np.save(directory_name+"/meridional_wind_ERA5_location_radiosonde_observations_Jan_1980_200hPa_reconstructed.npy", meridional_wind_ERA5_obs_Jan_1980_200hPa_reconstructed)

np.save(directory_name+"/meridional_wind_location_latitude_radiosonde_observations_Jan_2024_200hPa.npy", lat_Jan_2024_upper)
np.save(directory_name+"/meridional_wind_location_longitude_radiosonde_observations_Jan_2024_200hPa.npy", lon_Jan_2024_upper)
np.save(directory_name+"/meridional_wind_ERA5_location_radiosonde_observations_Jan_2024_200hPa_reconstructed.npy", meridional_wind_ERA5_obs_Jan_2024_200hPa_reconstructed)

np.save(directory_name+"/meridional_wind_location_latitude_radiosonde_observations_Jul_2024_200hPa.npy", lat_Jul_2024_upper)
np.save(directory_name+"/meridional_wind_location_longitude_radiosonde_observations_Jul_2024_200hPa.npy", lon_Jul_2024_upper)
np.save(directory_name+"/meridional_wind_ERA5_location_radiosonde_observations_Jul_2024_200hPa_reconstructed.npy", meridional_wind_ERA5_obs_Jul_2024_200hPa_reconstructed)

lat_Jan_1980_upper = np.load(directory_name+"/meridional_wind_location_latitude_radiosonde_observations_Jan_1980_200hPa.npy")
lon_Jan_1980_upper = np.load(directory_name+"/meridional_wind_location_longitude_radiosonde_observations_Jan_1980_200hPa.npy")
meridional_wind_ERA5_obs_Jan_1980_200hPa_reconstructed = np.load(directory_name+"/meridional_wind_ERA5_location_radiosonde_observations_Jan_1980_200hPa_reconstructed.npy")

lat_Jan_2024_upper = np.load(directory_name+"/meridional_wind_location_latitude_radiosonde_observations_Jan_2024_200hPa.npy")
lon_Jan_2024_upper = np.load(directory_name+"/meridional_wind_location_longitude_radiosonde_observations_Jan_2024_200hPa.npy")
meridional_wind_ERA5_obs_Jan_2024_200hPa_reconstructed = np.load(directory_name+"/meridional_wind_ERA5_location_radiosonde_observations_Jan_2024_200hPa_reconstructed.npy")

lat_Jul_2024_upper = np.load(directory_name+"/meridional_wind_location_latitude_radiosonde_observations_Jul_2024_200hPa.npy")
lon_Jul_2024_upper = np.load(directory_name+"/meridional_wind_location_longitude_radiosonde_observations_Jul_2024_200hPa.npy")
meridional_wind_ERA5_obs_Jul_2024_200hPa_reconstructed = np.load(directory_name+"/meridional_wind_ERA5_location_radiosonde_observations_Jul_2024_200hPa_reconstructed.npy")

plt.figure(figsize=(6 * 1.8 * 0.85, 4 * 1.5 * 0.85))
sub_plot = plt.axes(projection=ccrs.Robinson())
sub_plot.set_global()
sub_plot.coastlines(linewidth=0.5)
gl = sub_plot.gridlines(color='grey', alpha=0.5, linewidth=0.5, draw_labels=True)
sub_plot.add_feature(cartopy.feature.LAND, facecolor='lightgrey', alpha=0.2)
#sub_plot.add_feature(cartopy.feature.OCEAN, facecolor='white')
#gl.xlocator = matplotlib.ticker.FixedLocator([-180, 0, 180])
#gl.ylocator = matplotlib.ticker.FixedLocator([-60, 0, 60])
_min = np.nanmin(meridional_wind_ERA5_obs_Jan_1980_200hPa_reconstructed)
_max = np.nanmax(meridional_wind_ERA5_obs_Jan_1980_200hPa_reconstructed)
print(_min, _max)
plt_range = [-12., -10., -8., -6., -4., -2., 0., 2., 4., 6., 8., 10., 12.]
plt_ticks = [-12., -8., -4., 0., 4., 8., 12.]
norm = matplotlib.colors.BoundaryNorm(plt_range, cmap_two_way.N, extend='both')
plot = plt.scatter(lon_Jan_1980_upper, lat_Jan_1980_upper, c=meridional_wind_ERA5_obs_Jan_1980_200hPa_reconstructed, s=25, marker="o", cmap=cmap_two_way, norm=norm, linewidths=0.05, edgecolors='lightgrey', transform=ccrs.PlateCarree())
cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.05, shrink=0.8)
cbar.set_label("[m/s]")
#plt.plot(station_lon, station_lat, "x", color='darkgrey', markersize=2)
#plt.plot(lon_Jan_1980_upper, lat_Jan_1980_upper, "o", color='black', markersize=1, transform=ccrs.PlateCarree())
title = "200 hPa v-winds, ERA5 values at obs. points"
gl.top_labels = False
gl.bottom_labels = False
gl.right_labels = False
gl.left_labels = False
plt.savefig(directory_name+"/meridional_wind_ERA5_200hPa_Jan_1980_observation_points_reconstructed_cartopy_mod.pdf", dpi=300)
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_200hPa_Jan_1980_observation_points_reconstructed_cartopy.pdf", dpi=300)

plt.figure(figsize=fig_size_2)
sub_plot = plt.axes(projection=ccrs.Robinson())
sub_plot.set_global()
sub_plot.coastlines(linewidth=0.5)
gl = sub_plot.gridlines(color='grey', alpha=0.5, linewidth=0.5, draw_labels=True)
sub_plot.add_feature(cartopy.feature.LAND, facecolor='lightgrey', alpha=0.2)
#sub_plot.add_feature(cartopy.feature.OCEAN, facecolor='white')
#gl.xlocator = matplotlib.ticker.FixedLocator([-180, 0, 180])
#gl.ylocator = matplotlib.ticker.FixedLocator([-60, 0, 60])
_min = np.nanmin(meridional_wind_ERA5_obs_Jan_2024_200hPa_reconstructed)
_max = np.nanmax(meridional_wind_ERA5_obs_Jan_2024_200hPa_reconstructed)
print(_min, _max)
#plt_range = [-12., -10., -8., -6., -4., -2., 0., 2., 4., 6., 8., 10., 12.]
plt_range = [-15., -12.5, -10., -7.5, -5., -2.5, 0., 2.5, 5., 7.5, 10., 12.5, 15.]
#plt_ticks = [-12., -8., -4., 0., 4., 8., 12.]
plt_ticks = [-15., -10., -5., 0., 5., 10., 15.]
norm = matplotlib.colors.BoundaryNorm(plt_range, cmap_two_way_mod.N, extend='both')
plot = plt.scatter(lon_Jan_2024_upper, lat_Jan_2024_upper, c=meridional_wind_ERA5_obs_Jan_2024_200hPa_reconstructed, s=25, marker="o", cmap=cmap_two_way_mod, norm=norm, linewidths=0.05, edgecolors='lightgrey', transform=ccrs.PlateCarree())
cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.05, shrink=0.8)
cbar.set_label("[m/s]")
#plt.plot(station_lon, station_lat, "x", color='darkgrey', markersize=2)
#plt.plot(lon_Jan_2024_upper, lat_Jan_2024_upper, "o", color='black', markersize=1, transform=ccrs.PlateCarree())
title = "Meridionalni veter na 200 hPa,\nERA5 vrednosti na lokacijah opazovanj"
gl.top_labels = False
gl.bottom_labels = False
gl.right_labels = False
gl.left_labels = False
plt.savefig(directory_name+"/meridional_wind_ERA5_200hPa_Jan_2024_observation_points_reconstructed_cartopy_slo_mod.pdf", dpi=300)
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_200hPa_Jan_2024_observation_points_reconstructed_cartopy_slo.pdf", dpi=300)

plt.figure(figsize=fig_size_2)
sub_plot = plt.axes(projection=ccrs.Robinson())
sub_plot.set_global()
sub_plot.coastlines(linewidth=0.5)
gl = sub_plot.gridlines(color='grey', alpha=0.5, linewidth=0.5, draw_labels=True)
sub_plot.add_feature(cartopy.feature.LAND, facecolor='lightgrey', alpha=0.2)
#sub_plot.add_feature(cartopy.feature.OCEAN, facecolor='white')
#gl.xlocator = matplotlib.ticker.FixedLocator([-180, 0, 180])
#gl.ylocator = matplotlib.ticker.FixedLocator([-60, 0, 60])
_min = np.nanmin(meridional_wind_ERA5_obs_Jan_2024_200hPa_reconstructed)
_max = np.nanmax(meridional_wind_ERA5_obs_Jan_2024_200hPa_reconstructed)
print(_min, _max)
#plt_range = [-12., -10., -8., -6., -4., -2., 0., 2., 4., 6., 8., 10., 12.]
plt_range = [-15., -12.5, -10., -7.5, -5., -2.5, 0., 2.5, 5., 7.5, 10., 12.5, 15.]
#plt_ticks = [-12., -8., -4., 0., 4., 8., 12.]
plt_ticks = [-15., -10., -5., 0., 5., 10., 15.]
norm = matplotlib.colors.BoundaryNorm(plt_range, cmap_two_way_mod.N, extend='both')
plot = plt.scatter(lon_Jan_2024_upper, lat_Jan_2024_upper, c=meridional_wind_ERA5_obs_Jan_2024_200hPa_reconstructed, s=25, marker="o", cmap=cmap_two_way_mod, norm=norm, linewidths=0.05, edgecolors='lightgrey', transform=ccrs.PlateCarree())
cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.05, shrink=0.8)
cbar.set_label("[m/s]")
#plt.plot(station_lon, station_lat, "x", color='darkgrey', markersize=2)
#plt.plot(lon_Jan_2024_upper, lat_Jan_2024_upper, "o", color='black', markersize=1, transform=ccrs.PlateCarree())
title = "Meridional wind at 200 hPa,\nERA5 values at obs. points"
gl.top_labels = False
gl.bottom_labels = False
gl.right_labels = False
gl.left_labels = False
plt.savefig(directory_name+"/meridional_wind_ERA5_200hPa_Jan_2024_observation_points_reconstructed_cartopy_mod.pdf", dpi=300)
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_200hPa_Jan_2024_observation_points_reconstructed_cartopy.pdf", dpi=300)

plt.figure(figsize=(6 * 1.8 * 0.85, 4 * 1.5 * 0.85))
sub_plot = plt.axes(projection=ccrs.Robinson())
sub_plot.set_global()
sub_plot.coastlines(linewidth=0.5)
gl = sub_plot.gridlines(color='grey', alpha=0.5, linewidth=0.5, draw_labels=True)
sub_plot.add_feature(cartopy.feature.LAND, facecolor='lightgrey', alpha=0.2)
#sub_plot.add_feature(cartopy.feature.OCEAN, facecolor='white')
#gl.xlocator = matplotlib.ticker.FixedLocator([-180, 0, 180])
#gl.ylocator = matplotlib.ticker.FixedLocator([-60, 0, 60])
_min = np.nanmin(meridional_wind_ERA5_obs_Jul_2024_200hPa_reconstructed)
_max = np.nanmax(meridional_wind_ERA5_obs_Jul_2024_200hPa_reconstructed)
print(_min, _max)
plt_range = [-12., -10., -8., -6., -4., -2., 0., 2., 4., 6., 8., 10., 12.]
plt_ticks = [-12., -8., -4., 0., 4., 8., 12.]
norm = matplotlib.colors.BoundaryNorm(plt_range, cmap_two_way.N, extend='both')
plot = plt.scatter(lon_Jul_2024_upper, lat_Jul_2024_upper, c=meridional_wind_ERA5_obs_Jul_2024_200hPa_reconstructed, s=25, marker="o", cmap=cmap_two_way, norm=norm, linewidths=0.05, edgecolors='lightgrey', transform=ccrs.PlateCarree())
cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.05, shrink=0.8)
cbar.set_label("[m/s]")
#plt.plot(station_lon, station_lat, "x", color='darkgrey', markersize=2)
#plt.plot(lon_Jul_2024_upper, lat_Jul_2024_upper, "o", color='black', markersize=1, transform=ccrs.PlateCarree())
title = "200 hPa v-winds, ERA5 values at obs. points"
gl.top_labels = False
gl.bottom_labels = False
gl.right_labels = False
gl.left_labels = False
plt.savefig(directory_name+"/meridional_wind_ERA5_200hPa_Jul_2024_observation_points_reconstructed_cartopy_mod.pdf", dpi=300)
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_200hPa_Jul_2024_observation_points_reconstructed_cartopy.pdf", dpi=300)

west_mask = (grid_lons_0 > -179) & (grid_lons_0 <= 0)
east_mask = (grid_lons_0 >= 0) & (grid_lons_0 < 179)

lon_west, lat_west, data_west = grid_lons_0[west_mask], grid_lats[west_mask], meridional_wind_ERA5_an_Jan_1980_200hPa_reconstructed[west_mask]
lon_east, lat_east, data_east = grid_lons_0[east_mask], grid_lats[east_mask], meridional_wind_ERA5_an_Jan_1980_200hPa_reconstructed[east_mask]

west_polar_mask = (np.abs(lat_west) < 88.)
lat_west_polar = lat_west[west_polar_mask]
lon_west_polar = lon_west[west_polar_mask]
data_west = data_west[west_polar_mask]

east_polar_mask = (np.abs(lat_east) < 88.)
lat_east_polar = lat_east[east_polar_mask]
lon_east_polar = lon_east[east_polar_mask]
data_east = data_east[east_polar_mask]

plt.figure(figsize=(6 * 1.8 * 0.85, 4 * 1.5 * 0.85))
sub_plot = plt.axes(projection=ccrs.Robinson())
sub_plot.set_global()
sub_plot.coastlines(linewidth=0.5)
gl = sub_plot.gridlines(color='grey', alpha=0.5, linewidth=0.5, draw_labels=True)
#gl.xlocator = matplotlib.ticker.FixedLocator([-180, 0, 180])
#gl.ylocator = matplotlib.ticker.FixedLocator([-60, 0, 60])
_min = np.nanmin(meridional_wind_ERA5_an_Jan_1980_200hPa_reconstructed)
_max = np.nanmax(meridional_wind_ERA5_an_Jan_1980_200hPa_reconstructed)
print(_min, _max)
plt_range = [-12., -10., -8., -6., -4., -2., 0., 2., 4., 6., 8., 10., 12.]
plt_ticks = [-12., -8., -4., 0., 4., 8., 12.]
norm = matplotlib.colors.BoundaryNorm(plt_range, cmap_two_way.N, extend='both')
plot_1 = plt.tricontourf(lon_west_polar, lat_west_polar, data_west, plt_range, cmap=cmap_two_way, extend='both', norm=norm, levels=plt_range, transform=ccrs.PlateCarree())
plot_2 = plt.tricontourf(lon_east_polar, lat_east_polar, data_east, plt_range, cmap=cmap_two_way, extend='both', norm=norm, levels=plt_range, transform=ccrs.PlateCarree())
cbar = plt.colorbar(plot_1, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.05, shrink=0.8)
cbar.set_label("[m/s]")
#plt.plot(station_lon, station_lat, "x", color='darkgrey', markersize=2)
plt.plot(lon_Jan_1980_upper, lat_Jan_1980_upper, "o", color='black', markersize=2, transform=ccrs.PlateCarree())
title = "200 hPa v-winds, reconstructed from (a)"
gl.top_labels = False
gl.bottom_labels = False
gl.right_labels = False
gl.left_labels = False
plt.savefig(directory_name+"/meridional_wind_ERA5_200hPa_Jan_1980_reconstructed_cartopy_mod.pdf", dpi=300)
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_200hPa_Jan_1980_reconstructed_cartopy.pdf", dpi=300)

west_mask = (grid_lons_0 > -179) & (grid_lons_0 <= 0)
east_mask = (grid_lons_0 >= 0) & (grid_lons_0 < 179)

lon_west, lat_west, data_west = grid_lons_0[west_mask], grid_lats[west_mask], meridional_wind_ERA5_an_Jan_2024_200hPa_reconstructed[west_mask]
lon_east, lat_east, data_east = grid_lons_0[east_mask], grid_lats[east_mask], meridional_wind_ERA5_an_Jan_2024_200hPa_reconstructed[east_mask]

west_polar_mask = (np.abs(lat_west) < 88.)
lat_west_polar = lat_west[west_polar_mask]
lon_west_polar = lon_west[west_polar_mask]
data_west = data_west[west_polar_mask]

east_polar_mask = (np.abs(lat_east) < 88.)
lat_east_polar = lat_east[east_polar_mask]
lon_east_polar = lon_east[east_polar_mask]
data_east = data_east[east_polar_mask]

plt.figure(figsize=fig_size_2)
sub_plot = plt.axes(projection=ccrs.Robinson())
sub_plot.set_global()
sub_plot.coastlines(linewidth=0.5)
gl = sub_plot.gridlines(color='grey', alpha=0.5, linewidth=0.5, draw_labels=True)
#gl.xlocator = matplotlib.ticker.FixedLocator([-180, 0, 180])
#gl.ylocator = matplotlib.ticker.FixedLocator([-60, 0, 60])
_min = np.nanmin(meridional_wind_ERA5_an_Jan_2024_200hPa_reconstructed)
_max = np.nanmax(meridional_wind_ERA5_an_Jan_2024_200hPa_reconstructed)
print(_min, _max)
#plt_range = [-12., -10., -8., -6., -4., -2., 0., 2., 4., 6., 8., 10., 12.]
plt_range = [-15., -12.5, -10., -7.5, -5., -2.5, 0., 2.5, 5., 7.5, 10., 12.5, 15.]
#plt_ticks = [-12., -8., -4., 0., 4., 8., 12.]
plt_ticks = [-15., -10., -5., 0., 5., 10., 15.]
norm = matplotlib.colors.BoundaryNorm(plt_range, cmap_two_way_mod.N, extend='both')
plot_1 = plt.tricontourf(lon_west_polar, lat_west_polar, data_west, plt_range, cmap=cmap_two_way_mod, extend='both', norm=norm, levels=plt_range, transform=ccrs.PlateCarree())
plot_2 = plt.tricontourf(lon_east_polar, lat_east_polar, data_east, plt_range, cmap=cmap_two_way_mod, extend='both', norm=norm, levels=plt_range, transform=ccrs.PlateCarree())
cbar = plt.colorbar(plot_1, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.05, shrink=0.8)
cbar.set_label("[m/s]")
#plt.plot(station_lon, station_lat, "x", color='darkgrey', markersize=2)
plt.plot(lon_Jan_2024_upper, lat_Jan_2024_upper, "o", color='black', markersize=2, transform=ccrs.PlateCarree())
title = "Meridionalni veter na 200 hPa,\nrekonstrukcija iz (a)"
gl.top_labels = False
gl.bottom_labels = False
gl.right_labels = False
gl.left_labels = False
plt.savefig(directory_name+"/meridional_wind_ERA5_200hPa_Jan_2024_reconstructed_cartopy_slo_mod.pdf", dpi=300)
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_200hPa_Jan_2024_reconstructed_cartopy_slo.pdf", dpi=300)

plt.figure(figsize=fig_size_2)
sub_plot = plt.axes(projection=ccrs.Robinson())
sub_plot.set_global()
sub_plot.coastlines(linewidth=0.5)
gl = sub_plot.gridlines(color='grey', alpha=0.5, linewidth=0.5, draw_labels=True)
#gl.xlocator = matplotlib.ticker.FixedLocator([-180, 0, 180])
#gl.ylocator = matplotlib.ticker.FixedLocator([-60, 0, 60])
_min = np.nanmin(meridional_wind_ERA5_an_Jan_2024_200hPa_reconstructed)
_max = np.nanmax(meridional_wind_ERA5_an_Jan_2024_200hPa_reconstructed)
print(_min, _max)
#plt_range = [-12., -10., -8., -6., -4., -2., 0., 2., 4., 6., 8., 10., 12.]
plt_range = [-15., -12.5, -10., -7.5, -5., -2.5, 0., 2.5, 5., 7.5, 10., 12.5, 15.]
#plt_ticks = [-12., -8., -4., 0., 4., 8., 12.]
plt_ticks = [-15., -10., -5., 0., 5., 10., 15.]
norm = matplotlib.colors.BoundaryNorm(plt_range, cmap_two_way_mod.N, extend='both')
plot_1 = plt.tricontourf(lon_west_polar, lat_west_polar, data_west, plt_range, cmap=cmap_two_way_mod, extend='both', norm=norm, levels=plt_range, transform=ccrs.PlateCarree())
plot_2 = plt.tricontourf(lon_east_polar, lat_east_polar, data_east, plt_range, cmap=cmap_two_way_mod, extend='both', norm=norm, levels=plt_range, transform=ccrs.PlateCarree())
cbar = plt.colorbar(plot_1, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.05, shrink=0.8)
cbar.set_label("[m/s]")
#plt.plot(station_lon, station_lat, "x", color='darkgrey', markersize=2)
plt.plot(lon_Jan_2024_upper, lat_Jan_2024_upper, "o", color='black', markersize=2, transform=ccrs.PlateCarree())
title = "Meridional wind at 200 hPa,\nreconstructed from (a)"
gl.top_labels = False
gl.bottom_labels = False
gl.right_labels = False
gl.left_labels = False
plt.savefig(directory_name+"/meridional_wind_ERA5_200hPa_Jan_2024_reconstructed_cartopy_mod.pdf", dpi=300)
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_200hPa_Jan_2024_reconstructed_cartopy.pdf", dpi=300)

west_mask = (grid_lons_0 > -179) & (grid_lons_0 <= 0)
east_mask = (grid_lons_0 >= 0) & (grid_lons_0 < 179)

lon_west, lat_west, data_west = grid_lons_0[west_mask], grid_lats[west_mask], meridional_wind_ERA5_an_Jul_2024_200hPa_reconstructed[west_mask]
lon_east, lat_east, data_east = grid_lons_0[east_mask], grid_lats[east_mask], meridional_wind_ERA5_an_Jul_2024_200hPa_reconstructed[east_mask]

west_polar_mask = (np.abs(lat_west) < 88.)
lat_west_polar = lat_west[west_polar_mask]
lon_west_polar = lon_west[west_polar_mask]
data_west = data_west[west_polar_mask]

east_polar_mask = (np.abs(lat_east) < 88.)
lat_east_polar = lat_east[east_polar_mask]
lon_east_polar = lon_east[east_polar_mask]
data_east = data_east[east_polar_mask]

plt.figure(figsize=(6 * 1.8 * 0.85, 4 * 1.5 * 0.85))
sub_plot = plt.axes(projection=ccrs.Robinson())
sub_plot.set_global()
sub_plot.coastlines(linewidth=0.5)
gl = sub_plot.gridlines(color='grey', alpha=0.5, linewidth=0.5, draw_labels=True)
#gl.xlocator = matplotlib.ticker.FixedLocator([-180, 0, 180])
#gl.ylocator = matplotlib.ticker.FixedLocator([-60, 0, 60])
_min = np.nanmin(meridional_wind_ERA5_an_Jul_2024_200hPa_reconstructed)
_max = np.nanmax(meridional_wind_ERA5_an_Jul_2024_200hPa_reconstructed)
print(_min, _max)
plt_range = [-12., -10., -8., -6., -4., -2., 0., 2., 4., 6., 8., 10., 12.]
plt_ticks = [-12., -8., -4., 0., 4., 8., 12.]
norm = matplotlib.colors.BoundaryNorm(plt_range, cmap_two_way.N, extend='both')
plot_1 = plt.tricontourf(lon_west_polar, lat_west_polar, data_west, plt_range, cmap=cmap_two_way, extend='both', norm=norm, levels=plt_range, transform=ccrs.PlateCarree())
plot_2 = plt.tricontourf(lon_east_polar, lat_east_polar, data_east, plt_range, cmap=cmap_two_way, extend='both', norm=norm, levels=plt_range, transform=ccrs.PlateCarree())
cbar = plt.colorbar(plot_1, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.05, shrink=0.8)
cbar.set_label("[m/s]")
#plt.plot(station_lon, station_lat, "x", color='darkgrey', markersize=2)
plt.plot(lon_Jul_2024_upper, lat_Jul_2024_upper, "o", color='black', markersize=2, transform=ccrs.PlateCarree())
title = "200 hPa v-winds, reconstructed from (a)"
gl.top_labels = False
gl.bottom_labels = False
gl.right_labels = False
gl.left_labels = False
plt.savefig(directory_name+"/meridional_wind_ERA5_200hPa_Jul_2024_reconstructed_cartopy_mod.pdf", dpi=300)
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_200hPa_Jul_2024_reconstructed_cartopy.pdf", dpi=300)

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
#gl.xlocator = matplotlib.ticker.FixedLocator([-180, 0, 180])
#gl.ylocator = matplotlib.ticker.FixedLocator([-60, 0, 60])
_min = np.nanmin(meridional_wind_ERA5_upper_1980_2024)
_max = np.nanmax(meridional_wind_ERA5_upper_1980_2024)
print(_min, _max)
plt_range = [-7.5, -5., -3., -1.5, -0.5, 0.5, 1.5, 3., 5., 7.5]
plt_ticks = plt_range
plot_1 = plt.tricontourf(lon_west_polar, lat_west_polar, data_west, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range, transform=ccrs.PlateCarree())
plot_2 = plt.tricontourf(lon_east_polar, lat_east_polar, data_east, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range, transform=ccrs.PlateCarree())
#cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.05, shrink=0.4)
#cbar.set_label("[m/s]")
#plt.plot(station_lon, station_lat, "x", color='darkgrey', markersize=2)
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

plot = plt.tricontourf(grid_lons_0, grid_lats, meridional_wind_ERA5_upper_1980_2024, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range)
plt.figure(figsize=(8, 4))
plt_range = [-7.5, -5., -3., -1.5, -0.5, 0.5, 1.5, 3., 5., 7.5]
plt_ticks = plt_range
cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', orientation='horizontal')
cbar.set_label("[m/s]")
label_size = matplotlib.rcParams['axes.labelsize'] # Could be a number or string like 'medium'
#plt.title(cbar, fontsize=label_size)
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
#gl.xlocator = matplotlib.ticker.FixedLocator([-180, 0, 180])
#gl.ylocator = matplotlib.ticker.FixedLocator([-60, 0, 60])
_min = np.nanmin(meridional_wind_an_ERA5_1980_2024_averaged_upper)
_max = np.nanmax(meridional_wind_an_ERA5_1980_2024_averaged_upper)
print(_min, _max)
plt_range = [-7.5, -5., -3., -1.5, -0.5, 0.5, 1.5, 3., 5., 7.5]
plt_ticks = plt_range
plot_1 = plt.tricontourf(lon_west_polar, lat_west_polar, data_west, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range, transform=ccrs.PlateCarree())
plot_2 = plt.tricontourf(lon_east_polar, lat_east_polar, data_east, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range, transform=ccrs.PlateCarree())
#cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.05, shrink=0.4)
#cbar.set_label("[m/s]")
#plt.plot(station_lon, station_lat, "x", color='darkgrey', markersize=2)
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
#gl.xlocator = matplotlib.ticker.FixedLocator([-180, 0, 180])
#gl.ylocator = matplotlib.ticker.FixedLocator([-60, 0, 60])
_min = np.nanmin(meridional_wind_obs_ERA5_1980_2024_averaged_upper)
_max = np.nanmax(meridional_wind_obs_ERA5_1980_2024_averaged_upper)
print(_min, _max)
plt_range = [-7.5, -5., -3., -1.5, -0.5, 0.5, 1.5, 3., 5., 7.5]
plt_ticks = plt_range
plot_1 = plt.tricontourf(lon_west_polar, lat_west_polar, data_west, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range, transform=ccrs.PlateCarree())
plot_2 = plt.tricontourf(lon_east_polar, lat_east_polar, data_east, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range, transform=ccrs.PlateCarree())
#cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.05, shrink=0.4)
#cbar.set_label("[m/s]")
#plt.plot(station_lon, station_lat, "x", color='darkgrey', markersize=2)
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

plt.figure(figsize=fig_size_4)
sub_plot = plt.axes(projection=ccrs.PlateCarree())
sub_plot.set_global()
sub_plot.coastlines(linewidth=0.5)
#gl = sub_plot.gridlines(color='black', alpha=0.5, linewidth=0.2, draw_labels=False)
_min = np.nanmin(meridional_wind_ERA5_lower_1980_2024)
_max = np.nanmax(meridional_wind_ERA5_lower_1980_2024)
print(_min, _max)
plt_range = [-7.5, -5., -3., -1.5, -0.5, 0.5, 1.5, 3., 5., 7.5]
plt_ticks = plt_range
plot = plt.tricontourf(grid_lons_0, grid_lats, meridional_wind_ERA5_lower_1980_2024, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range)
cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.12, shrink=0.85)
cbar.set_label("[m/s]")
#plt.plot(station_lon, station_lat, "x", color='darkgrey', markersize=2)
plt.plot(lon_1980_2024_lower, lat_1980_2024_lower, "o", color='black', markersize=2, transform=ccrs.PlateCarree())
axis_x = u"Longitude ["r"$\degree$]"
axis_y = u"Latitude ["r"$\degree$]"
title = "Annual-mean meridional wind at 700-850 hPa, ERA5"
#gl.xlabels_top = False
#gl.ylabels_right = False
sub_plot.axhspan(6., 31., alpha=0.25, color='darkgrey')
sub_plot.axhline(y=6., linewidth=2, linestyle='--', color='fuchsia')
sub_plot.axhline(y=31., linewidth=2, linestyle='--', color='fuchsia')
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xticks(np.linspace(-180, 180, 7), crs=ccrs.PlateCarree())
sub_plot.set_xticks(np.linspace(-180, 180, 13), minor=True, crs=ccrs.PlateCarree())
sub_plot.set_yticks(np.linspace(-90, 90, 7), crs=ccrs.PlateCarree())
#sub_plot.set_yticks(np.linspace(-45, 45, 7), crs=ccrs.PlateCarree())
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
#gl.xlocator = matplotlib.ticker.FixedLocator([-180, 0, 180])
#gl.ylocator = matplotlib.ticker.FixedLocator([-60, 0, 60])
_min = np.nanmin(meridional_wind_ERA5_lower_1980_2024)
_max = np.nanmax(meridional_wind_ERA5_lower_1980_2024)
print(_min, _max)
plt_range = [-7.5, -5., -3., -1.5, -0.5, 0.5, 1.5, 3., 5., 7.5]
plt_ticks = plt_range
plot_1 = plt.tricontourf(lon_west_polar, lat_west_polar, data_west, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range, transform=ccrs.PlateCarree())
plot_2 = plt.tricontourf(lon_east_polar, lat_east_polar, data_east, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range, transform=ccrs.PlateCarree())
#cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.05, shrink=0.4)
#cbar.set_label("[m/s]")
#plt.plot(station_lon, station_lat, "x", color='darkgrey', markersize=2)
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

if reanalysis_mapping == "MERRA2":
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
#gl.xlocator = matplotlib.ticker.FixedLocator([-180, 0, 180])
#gl.ylocator = matplotlib.ticker.FixedLocator([-60, 0, 60])
_min = np.nanmin(meridional_wind_an_ERA5_1980_2024_averaged_lower_mod)
_max = np.nanmax(meridional_wind_an_ERA5_1980_2024_averaged_lower_mod)
print(_min, _max)
plt_range = [-7.5, -5., -3., -1.5, -0.5, 0.5, 1.5, 3., 5., 7.5]
plt_ticks = plt_range
plot_1 = plt.tricontourf(lon_west_polar, lat_west_polar, data_west, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range, transform=ccrs.PlateCarree())
plot_2 = plt.tricontourf(lon_east_polar, lat_east_polar, data_east, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range, transform=ccrs.PlateCarree())
#cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.05, shrink=0.4)
#cbar.set_label("[m/s]")
#plt.plot(station_lon, station_lat, "x", color='darkgrey', markersize=2)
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

if reanalysis_mapping == "MERRA2":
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
#gl.xlocator = matplotlib.ticker.FixedLocator([-180, 0, 180])
#gl.ylocator = matplotlib.ticker.FixedLocator([-60, 0, 60])
_min = np.nanmin(meridional_wind_obs_ERA5_1980_2024_averaged_lower_mod)
_max = np.nanmax(meridional_wind_obs_ERA5_1980_2024_averaged_lower_mod)
print(_min, _max)
plt_range = [-7.5, -5., -3., -1.5, -0.5, 0.5, 1.5, 3., 5., 7.5]
plt_ticks = plt_range
plot_1 = plt.tricontourf(lon_west_polar, lat_west_polar, data_west, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range, transform=ccrs.PlateCarree())
plot_2 = plt.tricontourf(lon_east_polar, lat_east_polar, data_east, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range, transform=ccrs.PlateCarree())
#cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.05, shrink=0.4)
#cbar.set_label("[m/s]")
#plt.plot(station_lon, station_lat, "x", color='darkgrey', markersize=2)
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
#gl.xlocator = matplotlib.ticker.FixedLocator([-180, 0, 180])
#gl.ylocator = matplotlib.ticker.FixedLocator([-60, 0, 60])
_min = np.nanmin(ERA5_analysis_upper_difference)
_max = np.nanmax(ERA5_analysis_upper_difference)
print(_min, _max)
plt_range = [-150., -100., -60., -30., -10., 10., 30., 60., 100., 150.]
plt_ticks = plt_range
plot_1 = plt.tricontourf(lon_west_polar, lat_west_polar, data_west, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range, transform=ccrs.PlateCarree())
plot_2 = plt.tricontourf(lon_east_polar, lat_east_polar, data_east, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range, transform=ccrs.PlateCarree())
#cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.05, shrink=0.4)
#cbar.set_label("[m/s]")
#plt.plot(station_lon, station_lat, "x", color='darkgrey', markersize=2)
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

plot = plt.tricontourf(grid_lons_0, grid_lats, ERA5_analysis_upper_difference, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range)
plt.figure(figsize=(8, 4))
plt_range = [-150., -100., -60., -30., -10., 10., 30., 60., 100., 150.]
plt_ticks = plt_range
cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', orientation='horizontal')
cbar.set_label("[%]")
label_size = matplotlib.rcParams['axes.labelsize'] # Could be a number or string like 'medium'
#plt.title(cbar, fontsize=label_size)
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
#gl.xlocator = matplotlib.ticker.FixedLocator([-180, 0, 180])
#gl.ylocator = matplotlib.ticker.FixedLocator([-60, 0, 60])
_min = np.nanmin(ERA5_observations_upper_difference)
_max = np.nanmax(ERA5_observations_upper_difference)
print(_min, _max)
plt_range = [-150., -100., -60., -30., -10., 10., 30., 60., 100., 150.]
plt_ticks = plt_range
plot_1 = plt.tricontourf(lon_west_polar, lat_west_polar, data_west, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range, transform=ccrs.PlateCarree())
plot_2 = plt.tricontourf(lon_east_polar, lat_east_polar, data_east, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range, transform=ccrs.PlateCarree())
#cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.05, shrink=0.4)
#cbar.set_label("[m/s]")
#plt.plot(station_lon, station_lat, "x", color='darkgrey', markersize=2)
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

if reanalysis_mapping == "MERRA2":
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
#gl.xlocator = matplotlib.ticker.FixedLocator([-180, 0, 180])
#gl.ylocator = matplotlib.ticker.FixedLocator([-60, 0, 60])
_min = np.nanmin(ERA5_analysis_lower_difference_mod)
_max = np.nanmax(ERA5_analysis_lower_difference_mod)
print(_min, _max)
plt_range = [-150., -100., -60., -30., -10., 10., 30., 60., 100., 150.]
plt_ticks = plt_range
plot_1 = plt.tricontourf(lon_west_polar, lat_west_polar, data_west, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range, transform=ccrs.PlateCarree())
plot_2 = plt.tricontourf(lon_east_polar, lat_east_polar, data_east, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range, transform=ccrs.PlateCarree())
#cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.05, shrink=0.4)
#cbar.set_label("[m/s]")
#plt.plot(station_lon, station_lat, "x", color='darkgrey', markersize=2)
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

if reanalysis_mapping == "MERRA2":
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
#gl.xlocator = matplotlib.ticker.FixedLocator([-180, 0, 180])
#gl.ylocator = matplotlib.ticker.FixedLocator([-60, 0, 60])
_min = np.nanmin(ERA5_observations_lower_difference_mod)
_max = np.nanmax(ERA5_observations_lower_difference_mod)
print(_min, _max)
plt_range = [-150., -100., -60., -30., -10., 10., 30., 60., 100., 150.]
plt_ticks = plt_range
plot_1 = plt.tricontourf(lon_west_polar, lat_west_polar, data_west, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range, transform=ccrs.PlateCarree())
plot_2 = plt.tricontourf(lon_east_polar, lat_east_polar, data_east, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range, transform=ccrs.PlateCarree())
#cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.05, shrink=0.4)
#cbar.set_label("[m/s]")
#plt.plot(station_lon, station_lat, "x", color='darkgrey', markersize=2)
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
#gl.xlocator = matplotlib.ticker.FixedLocator([-180, 0, 180])
#gl.ylocator = matplotlib.ticker.FixedLocator([-60, 0, 60])
_min = np.nanmin(ERA5_analysis_difference_upper)
_max = np.nanmax(ERA5_analysis_difference_upper)
print(_min, _max)
plt_range = [0., 0.1, 0.2, 0.4, 0.6, 0.9, 1.2, 1.6, 2., 2.5, 3.]
plt_ticks = plt_range
plot_1 = plt.tricontourf(lon_west_polar, lat_west_polar, data_west, plt_range, cmap=cmap_one_way, extend='max', levels=plt_range, transform=ccrs.PlateCarree())
plot_2 = plt.tricontourf(lon_east_polar, lat_east_polar, data_east, plt_range, cmap=cmap_one_way, extend='max', levels=plt_range, transform=ccrs.PlateCarree())
#cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.05, shrink=0.4)
#cbar.set_label("[m/s]")
#plt.plot(station_lon, station_lat, "x", color='darkgrey', markersize=2)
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

plot = plt.tricontourf(grid_lons_0, grid_lats, ERA5_analysis_difference_upper, plt_range, cmap=cmap_one_way, extend='max', levels=plt_range)
plt.figure(figsize=(8, 4))
plt_range = [0., 0.1, 0.2, 0.4, 0.6, 0.9, 1.2, 1.6, 2., 2.5, 3.]
plt_ticks = plt_range
cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', orientation='horizontal')#, extend='max')
cbar.set_label("[m/s]")
label_size = matplotlib.rcParams['axes.labelsize'] # Could be a number or string like 'medium'
#plt.title(cbar, fontsize=label_size)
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
#gl.xlocator = matplotlib.ticker.FixedLocator([-180, 0, 180])
#gl.ylocator = matplotlib.ticker.FixedLocator([-60, 0, 60])
_min = np.nanmin(ERA5_observations_difference_upper)
_max = np.nanmax(ERA5_observations_difference_upper)
print(_min, _max)
plt_range = [0., 0.1, 0.2, 0.4, 0.6, 0.9, 1.2, 1.6, 2., 2.5, 3.]
plt_ticks = plt_range
plot_1 = plt.tricontourf(lon_west_polar, lat_west_polar, data_west, plt_range, cmap=cmap_one_way, extend='max', levels=plt_range, transform=ccrs.PlateCarree())
plot_2 = plt.tricontourf(lon_east_polar, lat_east_polar, data_east, plt_range, cmap=cmap_one_way, extend='max', levels=plt_range, transform=ccrs.PlateCarree())
#cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.05, shrink=0.4)
#cbar.set_label("[m/s]")
#plt.plot(station_lon, station_lat, "x", color='darkgrey', markersize=2)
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

if reanalysis_mapping == "MERRA2":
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
#gl.xlocator = matplotlib.ticker.FixedLocator([-180, 0, 180])
#gl.ylocator = matplotlib.ticker.FixedLocator([-60, 0, 60])
_min = np.nanmin(ERA5_analysis_difference_lower_mod)
_max = np.nanmax(ERA5_analysis_difference_lower_mod)
print(_min, _max)
plt_range = [0., 0.1, 0.2, 0.4, 0.6, 0.9, 1.2, 1.6, 2., 2.5, 3.]
plt_ticks = plt_range
plot_1 = plt.tricontourf(lon_west_polar, lat_west_polar, data_west, plt_range, cmap=cmap_one_way, extend='max', levels=plt_range, transform=ccrs.PlateCarree())
plot_2 = plt.tricontourf(lon_east_polar, lat_east_polar, data_east, plt_range, cmap=cmap_one_way, extend='max', levels=plt_range, transform=ccrs.PlateCarree())
#cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.05, shrink=0.4)
#cbar.set_label("[m/s]")
#plt.plot(station_lon, station_lat, "x", color='darkgrey', markersize=2)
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

if reanalysis_mapping == "MERRA2":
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
#gl.xlocator = matplotlib.ticker.FixedLocator([-180, 0, 180])
#gl.ylocator = matplotlib.ticker.FixedLocator([-60, 0, 60])
_min = np.nanmin(ERA5_observations_difference_lower_mod)
_max = np.nanmax(ERA5_observations_difference_lower_mod)
print(_min, _max)
plt_range = [0., 0.1, 0.2, 0.4, 0.6, 0.9, 1.2, 1.6, 2., 2.5, 3.]
plt_ticks = plt_range
plot_1 = plt.tricontourf(lon_west_polar, lat_west_polar, data_west, plt_range, cmap=cmap_one_way, extend='max', levels=plt_range, transform=ccrs.PlateCarree())
plot_2 = plt.tricontourf(lon_east_polar, lat_east_polar, data_east, plt_range, cmap=cmap_one_way, extend='max', levels=plt_range, transform=ccrs.PlateCarree())
#cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.05, shrink=0.4)
#cbar.set_label("[m/s]")
#plt.plot(station_lon, station_lat, "x", color='darkgrey', markersize=2)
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
sub_plot.set_ylim(0., 1.6)
sub_plot.set_xticks(np.linspace(1980, 2020, 5))
sub_plot.set_xticks(np.linspace(1980, 2024, 45), minor=True)
sub_plot.set_yticks(np.linspace(0., 1.6, 5))
sub_plot.set_yticks(np.linspace(0., 1.6, 17), minor=True)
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
sub_plot.set_ylim(0., 1.6)
sub_plot.set_xticks(np.linspace(1980, 2020, 5))
sub_plot.set_xticks(np.linspace(1980, 2024, 45), minor=True)
sub_plot.set_yticks(np.linspace(0., 1.6, 5))
sub_plot.set_yticks(np.linspace(0., 1.6, 17), minor=True)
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
sub_plot.set_ylim(0., 1.6)
sub_plot.set_xticks(np.linspace(1980, 2020, 5))
sub_plot.set_xticks(np.linspace(1980, 2024, 45), minor=True)
sub_plot.set_yticks(np.linspace(0., 1.6, 5))
sub_plot.set_yticks(np.linspace(0., 1.6, 17), minor=True)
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
sub_plot.set_ylim(0., 1.6)
sub_plot.set_xticks(np.linspace(1980, 2020, 5))
sub_plot.set_xticks(np.linspace(1980, 2024, 45), minor=True)
sub_plot.set_yticks(np.linspace(0., 1.6, 5))
sub_plot.set_yticks(np.linspace(0., 1.6, 17), minor=True)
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
sub_plot.set_ylim(0., 1.6)
sub_plot.set_xticks(np.linspace(1980, 2020, 5))
sub_plot.set_xticks(np.linspace(1980, 2024, 45), minor=True)
sub_plot.set_yticks(np.linspace(0., 1.6, 5))
sub_plot.set_yticks(np.linspace(0., 1.6, 17), minor=True)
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
sub_plot.set_ylim(0., 1.6)
sub_plot.set_xticks(np.linspace(1980, 2020, 5))
sub_plot.set_xticks(np.linspace(1980, 2024, 45), minor=True)
sub_plot.set_yticks(np.linspace(0., 1.6, 5))
sub_plot.set_yticks(np.linspace(0., 1.6, 17), minor=True)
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
sub_plot.set_ylim(0., 1.)
sub_plot.set_xticks(np.linspace(1980, 2020, 5))
sub_plot.set_xticks(np.linspace(1980, 2024, 45), minor=True)
sub_plot.set_yticks(np.linspace(0., 1., 6))
sub_plot.set_yticks(np.linspace(0., 1., 21), minor=True)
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
sub_plot.set_ylim(0., 1.)
sub_plot.set_xticks(np.linspace(1980, 2020, 5))
sub_plot.set_xticks(np.linspace(1980, 2024, 45), minor=True)
sub_plot.set_yticks(np.linspace(0., 1., 6))
sub_plot.set_yticks(np.linspace(0., 1., 21), minor=True)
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
sub_plot.set_ylim(0., 1.)
sub_plot.set_xticks(np.linspace(1980, 2020, 5))
sub_plot.set_xticks(np.linspace(1980, 2024, 45), minor=True)
sub_plot.set_yticks(np.linspace(0., 1., 6))
sub_plot.set_yticks(np.linspace(0., 1., 21), minor=True)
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
sub_plot.set_ylim(0., 1.)
sub_plot.set_xticks(np.linspace(1980, 2020, 5))
sub_plot.set_xticks(np.linspace(1980, 2024, 45), minor=True)
sub_plot.set_yticks(np.linspace(0., 1., 6))
sub_plot.set_yticks(np.linspace(0., 1., 21), minor=True)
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
sub_plot.set_ylim(0., 1.)
sub_plot.set_xticks(np.linspace(1980, 2020, 5))
sub_plot.set_xticks(np.linspace(1980, 2024, 45), minor=True)
sub_plot.set_yticks(np.linspace(0., 1., 6))
sub_plot.set_yticks(np.linspace(0., 1., 21), minor=True)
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
sub_plot.set_ylim(0., 1.)
sub_plot.set_xticks(np.linspace(1980, 2020, 5))
sub_plot.set_xticks(np.linspace(1980, 2024, 45), minor=True)
sub_plot.set_yticks(np.linspace(0., 1., 6))
sub_plot.set_yticks(np.linspace(0., 1., 21), minor=True)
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
    #sub_plot.axhline(c='k')
    sub_plot.axvline(c='k')
    #sub_plot.legend(loc="best")
    axis_x = u"Number of observations"
    axis_y = u"Pressure [hPa]"
    sub_plot.set_xlabel(axis_x)
    sub_plot.set_ylabel(axis_y)
    sub_plot.set_xlim([0., 450000.])
    #sub_plot.set_xlim([10**(-9), 10**2])
    #sub_plot.set_xyscale('log')
    #sub_plot.set_xlim([_min, _max])
    sub_plot.set_ylim([1., 22.])
    #sub_plot.set_ylim([-10., 10.])
    #sub_plot.set_xticks([10**(-9+k) for k in range(12)])
    sub_plot.set_xticks(np.linspace(0., 450000., 10))
    #sub_plot.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    #sub_plot.xaxis.set_minor_locator(matplotlib.ticker.LogLocator(numticks=999, subs=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.]))
    sub_plot.set_yticks(np.linspace(1.5, 21.5, 21))
    #sub_plot.set_yticks(np.linspace(0.5, 21.5, 22), minor=True)
    #sub_plot.set_yticks(np.linspace(-10., 10., 11))
    #sub_plot.set_yticks(np.linspace(-10., 10., 21), minor=True)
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
    #sub_plot.axhline(c='k')
    sub_plot.axvline(c='k')
    #sub_plot.legend(loc="best")
    axis_x = u"Number of observations"
    axis_y = u"Pressure [hPa]"
    sub_plot.set_xlabel(axis_x)
    sub_plot.set_ylabel(axis_y)
    sub_plot.set_xlim([0., 450000.])
    #sub_plot.set_xlim([10**(-9), 10**2])
    #sub_plot.set_xyscale('log')
    #sub_plot.set_xlim([_min, _max])
    sub_plot.set_ylim([1., 22.])
    #sub_plot.set_ylim([-10., 10.])
    #sub_plot.set_xticks([10**(-9+k) for k in range(12)])
    sub_plot.set_xticks(np.linspace(0., 450000., 10))
    #sub_plot.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    #sub_plot.xaxis.set_minor_locator(matplotlib.ticker.LogLocator(numticks=999, subs=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.]))
    sub_plot.set_yticks(np.linspace(1.5, 21.5, 21))
    #sub_plot.set_yticks(np.linspace(0.5, 21.5, 22), minor=True)
    #sub_plot.set_yticks(np.linspace(-10., 10., 11))
    #sub_plot.set_yticks(np.linspace(-10., 10., 21), minor=True)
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
    plt.bar(bin_values, number_of_obs_years_NHC, width=0.8, align='center', color='fuchsia', linewidth=1., edgecolor='fuchsia')
    sub_plot.axhline(c='k')
    #sub_plot.axvline(c='k')
    #sub_plot.legend(loc="best")
    axis_x = u"Year"
    axis_y = u"Number of observations"
    sub_plot.set_xlabel(axis_x)
    sub_plot.set_ylabel(axis_y)
    sub_plot.set_xlim([-0.5, 44.5])
    sub_plot.set_ylim([0., 250000.])
    #sub_plot.set_ylim([10**(-9), 10**2])
    #sub_plot.set_yscale('log')
    #sub_plot.set_ylim([_min, _max])
    sub_plot.set_xticks(np.linspace(0., 40., 9))
    sub_plot.set_xticks(np.linspace(0., 44., 45), minor=True)
    #sub_plot.set_xticks(np.linspace(-10., 10., 11))
    #sub_plot.set_xticks(np.linspace(-10., 10., 21), minor=True)
    sub_plot.set_xticklabels(bin_labels)
    #sub_plot.set_yticks([10**(-9+k) for k in range(12)])
    sub_plot.set_yticks(np.linspace(0., 250000., 6))
    #sub_plot.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    #sub_plot.yaxis.set_minor_locator(matplotlib.ticker.LogLocator(numticks=999, subs=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.]))
    sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.2)
    #sub_plot.ticklabel_format(style='sci', axis='y', scilimits=(0,0))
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
    #sub_plot.axvline(c='k')
    #sub_plot.legend(loc="best")
    axis_x = u"Year"
    axis_y = u"Number of observations"
    sub_plot.set_xlabel(axis_x)
    sub_plot.set_ylabel(axis_y)
    sub_plot.set_xlim([-0.5, 44.5])
    sub_plot.set_ylim([0., 60000.])
    #sub_plot.set_ylim([10**(-9), 10**2])
    #sub_plot.set_yscale('log')
    #sub_plot.set_ylim([_min, _max])
    sub_plot.set_xticks(np.linspace(0., 40., 9))
    sub_plot.set_xticks(np.linspace(0., 44., 45), minor=True)
    #sub_plot.set_xticks(np.linspace(-10., 10., 11))
    #sub_plot.set_xticks(np.linspace(-10., 10., 21), minor=True)
    sub_plot.set_xticklabels(bin_labels)
    #sub_plot.set_yticks([10**(-9+k) for k in range(12)])
    sub_plot.set_yticks(np.linspace(0., 60000., 7))
    #sub_plot.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    #sub_plot.yaxis.set_minor_locator(matplotlib.ticker.LogLocator(numticks=999, subs=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.]))
    sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.2)
    #sub_plot.ticklabel_format(style='sci', axis='y', scilimits=(0,0))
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
    plt.bar(bin_values, number_of_obs_months_NHC, width=0.8, align='center', color='fuchsia', linewidth=2., edgecolor='fuchsia')
    sub_plot.axhline(c='k')
    #sub_plot.axvline(c='k')
    #sub_plot.legend(loc="best")
    axis_x = u"Month"
    axis_y = u"Number of observations"
    sub_plot.set_xlabel(axis_x)
    sub_plot.set_ylabel(axis_y)
    sub_plot.set_xlim([-0.5, 11.5])
    sub_plot.set_ylim([0., 900000.])
    #sub_plot.set_ylim([10**(-9), 10**2])
    #sub_plot.set_yscale('log')
    #sub_plot.set_ylim([_min, _max])
    sub_plot.set_xticks(np.linspace(0., 11., 12))
    #sub_plot.set_xticks(np.linspace(0., 43., 44), minor=True)
    #sub_plot.set_xticks(np.linspace(-10., 10., 11))
    #sub_plot.set_xticks(np.linspace(-10., 10., 21), minor=True)
    sub_plot.set_xticklabels(bin_labels)
    #sub_plot.set_yticks([10**(-9+k) for k in range(12)])
    sub_plot.set_yticks(np.linspace(0., 900000., 7))
    #sub_plot.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    #sub_plot.yaxis.set_minor_locator(matplotlib.ticker.LogLocator(numticks=999, subs=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.]))
    sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.2)
    #sub_plot.ticklabel_format(style='sci', axis='y', scilimits=(0,0))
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
    #sub_plot.axvline(c='k')
    #sub_plot.legend(loc="best")
    axis_x = u"Month"
    axis_y = u"Number of observations"
    sub_plot.set_xlabel(axis_x)
    sub_plot.set_ylabel(axis_y)
    sub_plot.set_xlim([-0.5, 11.5])
    sub_plot.set_ylim([0., 175000.])
    #sub_plot.set_ylim([10**(-9), 10**2])
    #sub_plot.set_yscale('log')
    #sub_plot.set_ylim([_min, _max])
    sub_plot.set_xticks(np.linspace(0., 11., 12))
    #sub_plot.set_xticks(np.linspace(0., 43., 44), minor=True)
    #sub_plot.set_xticks(np.linspace(-10., 10., 11))
    #sub_plot.set_xticks(np.linspace(-10., 10., 21), minor=True)
    sub_plot.set_xticklabels(bin_labels)
    #sub_plot.set_yticks([10**(-9+k) for k in range(12)])
    sub_plot.set_yticks(np.linspace(0., 175000., 8))
    #sub_plot.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    #sub_plot.yaxis.set_minor_locator(matplotlib.ticker.LogLocator(numticks=999, subs=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.]))
    sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.2)
    #sub_plot.ticklabel_format(style='sci', axis='y', scilimits=(0,0))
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
    #sub_plot.axvline(c='k')
    #sub_plot.legend(loc="best")
    axis_x = u"Pressure [hPa]"
    axis_y = u"Number of observations"
    sub_plot.set_xlabel(axis_x)
    sub_plot.set_ylabel(axis_y)
    sub_plot.set_xlim([-0.5, 20.5])
    sub_plot.set_ylim([0., 900000.])
    #sub_plot.set_ylim([10**(-9), 10**2])
    #sub_plot.set_yscale('log')
    #sub_plot.set_ylim([_min, _max])
    sub_plot.set_xticks(np.linspace(0., 20., 21))
    #sub_plot.set_xticks(np.linspace(0., 43., 44), minor=True)
    #sub_plot.set_xticks(np.linspace(-10., 10., 11))
    #sub_plot.set_xticks(np.linspace(-10., 10., 21), minor=True)
    sub_plot.set_xticklabels(bin_labels)
    #sub_plot.set_yticks([10**(-9+k) for k in range(12)])
    sub_plot.set_yticks(np.linspace(0., 900000., 11))
    #sub_plot.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    #sub_plot.yaxis.set_minor_locator(matplotlib.ticker.LogLocator(numticks=999, subs=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.]))
    sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.2)
    #sub_plot.ticklabel_format(style='sci', axis='y', scilimits=(0,0))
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
    #sub_plot.axvline(c='k')
    #sub_plot.legend(loc="best")
    axis_x = u"Year"
    axis_y = u"Number of observations"
    sub_plot.set_xlabel(axis_x)
    sub_plot.set_ylabel(axis_y)
    sub_plot.set_xlim([0., 540.])
    sub_plot.set_ylim([0., 22000.])
    #sub_plot.set_ylim([10**(-9), 10**2])
    #sub_plot.set_yscale('log')
    #sub_plot.set_ylim([_min, _max])
    sub_plot.set_xticks(np.linspace(0., 480., 9))
    sub_plot.set_xticks(np.linspace(0., 528., 45), minor=True)
    #sub_plot.set_xticks(np.linspace(-10., 10., 11))
    #sub_plot.set_xticks(np.linspace(-10., 10., 21), minor=True)
    sub_plot.set_xticklabels(bin_labels)
    #sub_plot.set_yticks([10**(-9+k) for k in range(12)])
    sub_plot.set_yticks(np.linspace(0., 22000., 12))
    #sub_plot.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    #sub_plot.yaxis.set_minor_locator(matplotlib.ticker.LogLocator(numticks=999, subs=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.]))
    sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.2)
    #sub_plot.ticklabel_format(style='sci', axis='y', scilimits=(0,0))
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
    #sub_plot.axvline(c='k')
    sub_plot.legend(bbox_to_anchor=(1., 0.5), loc="center left")
    #sub_plot.legend(loc="best")
    axis_x = u"Year"
    axis_y = u"Number of observations"
    sub_plot.set_xlabel(axis_x)
    sub_plot.set_ylabel(axis_y)
    sub_plot.set_xlim([-0.5, 44.5])
    sub_plot.set_ylim([0., 250000.])
    #sub_plot.set_ylim([10**(-9), 10**2])
    #sub_plot.set_yscale('log')
    #sub_plot.set_ylim([_min, _max])
    sub_plot.set_xticks(np.linspace(0., 40., 9))
    sub_plot.set_xticks(np.linspace(0., 44., 45), minor=True)
    #sub_plot.set_xticks(np.linspace(-10., 10., 11))
    #sub_plot.set_xticks(np.linspace(-10., 10., 21), minor=True)
    sub_plot.set_xticklabels(bin_labels)
    #sub_plot.set_yticks([10**(-9+k) for k in range(12)])
    sub_plot.set_yticks(np.linspace(0., 250000., 11))
    #sub_plot.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    #sub_plot.yaxis.set_minor_locator(matplotlib.ticker.LogLocator(numticks=999, subs=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.]))
    sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.2)
    #sub_plot.ticklabel_format(style='sci', axis='y', scilimits=(0,0))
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
    #sub_plot.axvline(c='k')
    #sub_plot.legend(loc="best")
    axis_x = u"Year"
    axis_y = u"Number of observations"
    sub_plot.set_xlabel(axis_x)
    sub_plot.set_ylabel(axis_y)
    sub_plot.set_xlim([0., 945.])
    sub_plot.set_ylim([0., 24000.])
    #sub_plot.set_ylim([10**(-9), 10**2])
    #sub_plot.set_yscale('log')
    #sub_plot.set_ylim([_min, _max])
    sub_plot.set_xticks(np.linspace(0., 840., 9))
    sub_plot.set_xticks(np.linspace(0., 924., 45), minor=True)
    #sub_plot.set_xticks(np.linspace(-10., 10., 11))
    #sub_plot.set_xticks(np.linspace(-10., 10., 21), minor=True)
    sub_plot.set_xticklabels(bin_labels)
    #sub_plot.set_yticks([10**(-9+k) for k in range(12)])
    sub_plot.set_yticks(np.linspace(0., 24000., 13))
    #sub_plot.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    #sub_plot.yaxis.set_minor_locator(matplotlib.ticker.LogLocator(numticks=999, subs=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.]))
    sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.2)
    #sub_plot.ticklabel_format(style='sci', axis='y', scilimits=(0,0))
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
    #sub_plot.axvline(c='k')
    sub_plot.legend(bbox_to_anchor=(1., 0.5), loc="center left", fontsize=9, handlelength=1.5, handletextpad=0.2)
    #sub_plot.legend(loc="best")
    axis_x = u"Year"
    axis_y = u"Number of observations"
    sub_plot.set_xlabel(axis_x)
    sub_plot.set_ylabel(axis_y)
    sub_plot.set_xlim([-0.5, 44.5])
    sub_plot.set_ylim([0., 250000.])
    #sub_plot.set_ylim([10**(-9), 10**2])
    #sub_plot.set_yscale('log')
    #sub_plot.set_ylim([_min, _max])
    sub_plot.set_xticks(np.linspace(0., 40., 9))
    sub_plot.set_xticks(np.linspace(0., 44., 45), minor=True)
    #sub_plot.set_xticks(np.linspace(-10., 10., 11))
    #sub_plot.set_xticks(np.linspace(-10., 10., 21), minor=True)
    sub_plot.set_xticklabels(bin_labels)
    #sub_plot.set_yticks([10**(-9+k) for k in range(12)])
    sub_plot.set_yticks(np.linspace(0., 250000., 6))
    #sub_plot.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    #sub_plot.yaxis.set_minor_locator(matplotlib.ticker.LogLocator(numticks=999, subs=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.]))
    sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.2)
    #sub_plot.ticklabel_format(style='sci', axis='y', scilimits=(0,0))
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
    #sub_plot.axvline(c='k')
    #sub_plot.legend(loc="best")
    axis_x = u"Year"
    axis_y = u"Number of observations"
    sub_plot.set_xlabel(axis_x)
    sub_plot.set_ylabel(axis_y)
    sub_plot.set_xlim([0., 11340.])
    sub_plot.set_ylim([0., 2000.])
    #sub_plot.set_ylim([10**(-9), 10**2])
    #sub_plot.set_yscale('log')
    #sub_plot.set_ylim([_min, _max])
    sub_plot.set_xticks(np.linspace(0., 10080., 9))
    sub_plot.set_xticks(np.linspace(0., 11088., 45), minor=True)
    #sub_plot.set_xticks(np.linspace(-10., 10., 11))
    #sub_plot.set_xticks(np.linspace(-10., 10., 21), minor=True)
    sub_plot.set_xticklabels(bin_labels)
    #sub_plot.set_yticks([10**(-9+k) for k in range(12)])
    sub_plot.set_yticks(np.linspace(0., 2000., 11))
    #sub_plot.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    #sub_plot.yaxis.set_minor_locator(matplotlib.ticker.LogLocator(numticks=999, subs=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.]))
    sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.2)
    #sub_plot.ticklabel_format(style='sci', axis='y', scilimits=(0,0))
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
    #bin_edges_lon = [-180., -165., -150., -135., -120., -105., -90., -75., -60., -45., -30., -15., 0., 15., 30., 45., 60., 75., 90., 105., 120., 135., 150., 165., 180.]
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
    #sub_plot.axvline(c='k')
    #sub_plot.legend(loc="best")
    #axis_x = u"latitude [$\degree$]"
    axis_y = u"Number of observations"
    #sub_plot.set_xlabel(axis_x)
    sub_plot.set_ylabel(axis_y, rotation=270, labelpad=28)
    sub_plot.set_xlim([0., 12.])
    #sub_plot.set_xlim([-10., 10.])
    sub_plot.set_ylim([0., 600000.])
    #sub_plot.set_ylim([10**(-9), 10**2])
    #sub_plot.set_yscale('log')
    #sub_plot.set_ylim([_min, _max])
    sub_plot.set_xticks(np.linspace(0., 12., 13))
    #sub_plot.set_xticks(np.linspace(0.5, 21.5, 22), minor=True)
    #sub_plot.set_xticks(np.linspace(-10., 10., 11))
    #sub_plot.set_xticks(np.linspace(-10., 10., 21), minor=True)
    #sub_plot.set_xticklabels(bin_labels_lat)
    sub_plot.set_xticklabels([])
    #sub_plot.set_yticks([10**(-9+k) for k in range(12)])
    sub_plot.set_yticks(np.linspace(0., 600000., 7))
    #sub_plot.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    #sub_plot.yaxis.set_minor_locator(matplotlib.ticker.LogLocator(numticks=999, subs=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.]))
    sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.2)
    sub_plot.ticklabel_format(style='sci', axis='y', scilimits=(0,0))
    #sub_plot.yaxis.get_offset_text().set_fontsize(26)
    sub_plot.yaxis.get_offset_text().set_rotation(270)
    sub_plot.tick_params(labelrotation=270)#labelsize=26, labelrotation=270)
    plt.tight_layout()
    plt.savefig(directory_name+"/"+variable+"_observations_distribution_latitudes_1980_2024_200hPa_300hPa_modified.pdf", dpi=300)
    title = u"Distribution of meridional wind observations on latitude, 1980-2024, 200-300 hPa"
    sub_plot.set_title(title, y=1.02)
    plt.tight_layout()
    plt.savefig(directory_name+"/"+variable+"_observations_distribution_latitudes_1980_2024_200hPa_300hPa_alternate.pdf", dpi=300)

    plt.figure(figsize=fig_size_4)
    sub_plot = plt.subplot()
    _min = np.nanmin(counts_lon)
    _max = np.nanmax(counts_lon)
    plt.bar(bin_values_lon, counts_lon, width=1., align='edge', color='darkgrey', linewidth=1., edgecolor='grey', alpha=0.8)
    plt.bar(bin_values_lon_NHC, counts_lon_NHC, width=1., align='edge', color='fuchsia', linewidth=1., edgecolor='fuchsia')
    sub_plot.axhline(c='k')
    #sub_plot.axvline(c='k')
    #sub_plot.legend(loc="best")
    #axis_x = u"longitude [$\degree$]"
    axis_y = u"Number of observations"
    #sub_plot.set_xlabel(axis_x)
    sub_plot.set_ylabel(axis_y)
    sub_plot.set_xlim([0., 12.])
    #sub_plot.set_xlim([-10., 10.])
    sub_plot.set_ylim([0., 500000.])
    #sub_plot.set_ylim([10**(-9), 10**2])
    #sub_plot.set_yscale('log')
    #sub_plot.set_ylim([_min, _max])
    sub_plot.set_xticks(np.linspace(0., 12., 13))
    #sub_plot.set_xticks(np.linspace(0.5, 21.5, 22), minor=True)
    #sub_plot.set_xticks(np.linspace(-10., 10., 11))
    #sub_plot.set_xticks(np.linspace(-10., 10., 21), minor=True)
    #sub_plot.set_xticklabels(bin_labels_lon)
    sub_plot.set_xticklabels([])
    #sub_plot.set_yticks([10**(-9+k) for k in range(12)])
    sub_plot.set_yticks(np.linspace(0., 500000., 6))
    #sub_plot.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    #sub_plot.yaxis.set_minor_locator(matplotlib.ticker.LogLocator(numticks=999, subs=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.]))
    sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.2)
    sub_plot.ticklabel_format(style='sci', axis='y', scilimits=(0,0))
    sub_plot.yaxis.get_offset_text().set_fontsize(13)
    plt.tight_layout()
    plt.savefig(directory_name+"/"+variable+"_observations_distribution_longitudes_1980_2024_200hPa_300hPa_mod.pdf", dpi=300)
    title = u"Distribution of meridional wind observations on longitude, 1980-2024, 200-300 hPa"
    sub_plot.set_title(title, y=1.02)
    plt.tight_layout()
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
    #sub_plot.axvline(c='k')
    #sub_plot.legend(loc="best")
    #axis_x = u"latitude [$\degree$]"
    axis_y = u"Number of observations"
    #sub_plot.set_xlabel(axis_x)
    sub_plot.set_ylabel(axis_y, rotation=270, labelpad=28)
    sub_plot.set_xlim([0., 12.])
    #sub_plot.set_xlim([-10., 10.])
    sub_plot.set_ylim([0., 600000.])
    #sub_plot.set_ylim([10**(-9), 10**2])
    #sub_plot.set_yscale('log')
    #sub_plot.set_ylim([_min, _max])
    sub_plot.set_xticks(np.linspace(0., 12., 13))
    #sub_plot.set_xticks(np.linspace(0.5, 21.5, 22), minor=True)
    #sub_plot.set_xticks(np.linspace(-10., 10., 11))
    #sub_plot.set_xticks(np.linspace(-10., 10., 21), minor=True)
    #sub_plot.set_xticklabels(bin_labels_lat)
    sub_plot.set_xticklabels([])
    #sub_plot.set_yticks([10**(-9+k) for k in range(12)])
    sub_plot.set_yticks(np.linspace(0., 600000., 7))
    #sub_plot.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    #sub_plot.yaxis.set_minor_locator(matplotlib.ticker.LogLocator(numticks=999, subs=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.]))
    sub_plot.xaxis.grid(which='major', color='grey', linestyle='--', linewidth=0.5)
    sub_plot.yaxis.grid(which='major', color='grey', linestyle='--', linewidth=0.5)
    sub_plot.yaxis.grid(which='minor', color='grey', linestyle='--', linewidth=0.2)
    sub_plot.ticklabel_format(style='sci', axis='y', scilimits=(0,0))
    #sub_plot.yaxis.get_offset_text().set_fontsize(26)
    sub_plot.yaxis.get_offset_text().set_rotation(270)
    sub_plot.tick_params(labelrotation=270)#labelsize=26, labelrotation=270)
    plt.tight_layout()
    plt.savefig(directory_name+"/"+variable+"_observations_distribution_latitudes_1980_2024_700hPa_850hPa_modified.pdf", dpi=300)
    title = u"Distribution of meridional wind observations on latitude, 1980-2024, 700-850 hPa"
    sub_plot.set_title(title, y=1.02)
    plt.tight_layout()
    plt.savefig(directory_name+"/"+variable+"_observations_distribution_latitudes_1980_2024_700hPa_850hPa_alternate.pdf", dpi=300)

    plt.figure(figsize=fig_size_4)
    sub_plot = plt.subplot()
    _min = np.nanmin(counts_lon)
    _max = np.nanmax(counts_lon)
    plt.bar(bin_values_lon, counts_lon, width=1., align='edge', color='darkgrey', linewidth=1., edgecolor='grey', alpha=0.8)
    plt.bar(bin_values_lon_NHC, counts_lon_NHC, width=1., align='edge', color='fuchsia', linewidth=1., edgecolor='fuchsia')
    sub_plot.axhline(c='k')
    #sub_plot.axvline(c='k')
    #sub_plot.legend(loc="best")
    #axis_x = u"longitude [$\degree$]"
    axis_y = u"Number of observations"
    #sub_plot.set_xlabel(axis_x)
    sub_plot.set_ylabel(axis_y)
    sub_plot.set_xlim([0., 12.])
    #sub_plot.set_xlim([-10., 10.])
    sub_plot.set_ylim([0., 500000.])
    #sub_plot.set_ylim([10**(-9), 10**2])
    #sub_plot.set_yscale('log')
    #sub_plot.set_ylim([_min, _max])
    sub_plot.set_xticks(np.linspace(0., 12., 13))
    #sub_plot.set_xticks(np.linspace(0.5, 21.5, 22), minor=True)
    #sub_plot.set_xticks(np.linspace(-10., 10., 11))
    #sub_plot.set_xticks(np.linspace(-10., 10., 21), minor=True)
    #sub_plot.set_xticklabels(bin_labels_lon)
    sub_plot.set_xticklabels([])
    #sub_plot.set_yticks([10**(-9+k) for k in range(12)])
    sub_plot.set_yticks(np.linspace(0., 500000., 6))
    #sub_plot.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    #sub_plot.yaxis.set_minor_locator(matplotlib.ticker.LogLocator(numticks=999, subs=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.]))
    sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.2)
    sub_plot.ticklabel_format(style='sci', axis='y', scilimits=(0,0))
    sub_plot.yaxis.get_offset_text().set_fontsize(13)
    plt.tight_layout()
    plt.savefig(directory_name+"/"+variable+"_observations_distribution_longitudes_1980_2024_700hPa_850hPa_mod.pdf", dpi=300)
    title = u"Distribution of meridional wind observations on longitude, 1980-2024, 700-850 hPa"
    sub_plot.set_title(title, y=1.02)
    plt.tight_layout()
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
#plt.savefig(directory_name+"/meridional_wind_ERA5_analysis_1980_2024_zonally_averaged_original_space_mod.pdf", dpi=300)

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = np.nanmin(meridional_wind_ERA5_an_1980_2024_original_averaged)
_max = np.nanmax(meridional_wind_ERA5_an_1980_2024_original_averaged)
print(_min, _max)
plt_range = [-1.2, -0.8, -0.4, 0.4, 0.8, 1.2]
plt_ticks = plt_range
plt.contour(unique_lats, grid_levels, meridional_wind_ERA5_an_1980_2024_original_averaged, levels=plt_range, colors='C7', linewidths=2)
#plt.contour(unique_lats, grid_levels, meridional_wind_ERA5_an_1980_2024_original_averaged, levels=[i for i in plt_range if i > 0], colors=green_color, linestyles='-', linewidths=lw_1)
plt.contour(unique_lats, grid_levels, meridional_wind_ERA5_an_1980_2024_reconstructed_averaged, levels=plt_range, colors='C0', linewidths=2)
#plt.contour(unique_lats, grid_levels, meridional_wind_ERA5_an_1980_2024_reconstructed_averaged, levels=[i for i in plt_range if i > 0], colors=green_color, linestyles='--', linewidths=lw_2)
plt.contour(unique_lats, grid_levels, meridional_wind_radiosondes_1980_2024_reconstructed_averaged, levels=plt_range, colors='C1', linewidths=2)
#plt.contour(unique_lats, grid_levels, meridional_wind_radiosondes_1980_2024_reconstructed_averaged, levels=[i for i in plt_range if i > 0], colors=green_color, linestyles=':', linewidths=lw_3)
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
#plt.savefig(directory_name+"/meridional_wind_ERA5_analysis_1980_2024_zonally_averaged_original_space_mod.pdf", dpi=300)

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
#title = r"[v$^{inc}$], ERA5, original"
title = "Zonally averaged meridional wind analysis increments"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_analysis_increments_1980_2024_zonally_averaged_original_space_reconstruction_mod.pdf", dpi=300)
#plt.savefig(directory_name+"/meridional_wind_ERA5_analysis_1980_2024_zonally_averaged_original_space_mod.pdf", dpi=300)

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = np.nanmin(meridional_wind_ERA5_ai_1980_2024_reconstructed_averaged)
_max = np.nanmax(meridional_wind_ERA5_ai_1980_2024_reconstructed_averaged)
print(_min, _max)
plt_range = [-0.25, -0.2, -0.15, -0.1, -0.05, 0.05, 0.1, 0.15, 0.2, 0.25]
#plt_range = [-0.24, -0.2, -0.16, -0.12, -0.08, -0.04, 0.04, 0.08, 0.12, 0.16, 0.2, 0.24]
plt_ticks = plt_range
plt.contour(unique_lats, grid_levels, meridional_wind_ERA5_ai_1980_2024_original_averaged, levels=plt_range, colors='C7', linewidths=2)
#plt.contour(unique_lats, grid_levels, meridional_wind_ERA5_ai_1980_2024_original_averaged, levels=[i for i in plt_range if i > 0], colors='C7', linestyles='-', linewidths=lw_1)
plt.contour(unique_lats, grid_levels, meridional_wind_ERA5_ai_1980_2024_reconstructed_averaged, levels=plt_range, colors='C0', linewidths=2)
#plt.contour(unique_lats, grid_levels, meridional_wind_ERA5_ai_1980_2024_reconstructed_averaged, levels=[i for i in plt_range if i > 0], colors=green_color, linestyles='--', linewidths=lw_2)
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
#title = r"[$\delta v$]"
title = "Zonally averaged meridional wind analysis increments"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_analysis_increments_1980_2024_zonally_averaged_original_space_reconstruction_mod_v2.pdf", dpi=300)
#plt.savefig(directory_name+"/meridional_wind_ERA5_analysis_1980_2024_zonally_averaged_original_space_mod.pdf", dpi=300)

cmap_two_way = cm.get_cmap('BrBG')

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = np.nanmin(meridional_wind_ERA5_ai_1980_2024_original_averaged)
_max = np.nanmax(meridional_wind_ERA5_ai_1980_2024_original_averaged)
print(_min, _max)
#plt_range = [-0.2, -0.16, -0.12, -0.08, -0.04, 0.04, 0.08, 0.12, 0.16, 0.2]
plt_range = [-0.2, -0.175, -0.15, -0.125, -0.1, -0.075, -0.05, -0.025, 0.025, 0.05, 0.075, 0.1, 0.125, 0.15, 0.175, 0.2]
#plt_range = [-0.2, -0.15, -0.1, -0.05, 0.05, 0.1, 0.15, 0.2]
#plt_range = np.linspace(_min, _max, 11)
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
#plt_range = [-0.2, -0.16, -0.12, -0.08, -0.04, 0.04, 0.08, 0.12, 0.16, 0.2]
plt_range = [-0.2, -0.175, -0.15, -0.125, -0.1, -0.075, -0.05, -0.025, 0.025, 0.05, 0.075, 0.1, 0.125, 0.15, 0.175, 0.2]
#plt_range = [-0.2, -0.15, -0.1, -0.05, 0.05, 0.1, 0.15, 0.2]
#plt_range = np.linspace(_min, _max, 11)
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
#title = u"A\n"r"$[v^{inc}]$, MAE reconstruction from ERA5"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_analysis_increments_1980_2024_observation_space_reconstructed.pdf", dpi=300)

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = np.nanmin(meridional_wind_ERA5_fgdep_1980_2024_reconstructed_averaged)
_max = np.nanmax(meridional_wind_ERA5_fgdep_1980_2024_reconstructed_averaged)
print(_min, _max)
print(_min, _max)
#plt_range = [-0.2, -0.16, -0.12, -0.08, -0.04, 0.04, 0.08, 0.12, 0.16, 0.2]
plt_range = [-0.2, -0.175, -0.15, -0.125, -0.1, -0.075, -0.05, -0.025, 0.025, 0.05, 0.075, 0.1, 0.125, 0.15, 0.175, 0.2]
#plt_range = [-0.2, -0.15, -0.1, -0.05, 0.05, 0.1, 0.15, 0.2]
#plt_range = np.linspace(_min, _max, 11)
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
#title = u"Meridional wind background departures,\nMAE reconstruction from ERA5"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_background_departures_1980_2024_observation_space_reconstructed.pdf", dpi=300)

if land_sea_mask == True:
    data_landmask = NetCDFFile("era5_N80_land_sea_mask.nc", "r")
    landmask = data_landmask.variables['lsm'][:,:]
    #_lons_ = data_landmask.dimensions['longitude']                # 35718
    #_lats_ = data_landmask.dimensions['latitude']                 # 35718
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
    meridional_wind_ERA5_an_1980_2024_reconstructed_land = np.zeros((len(meridional_wind_ERA5_an_1980_2024_reconstructed), len(meridional_wind_ERA5_an_1980_2024_reconstructed[0]), len(grid_lats)), dtype=np.float32)
    meridional_wind_ERA5_an_1980_2024_reconstructed_ocean = np.zeros((len(meridional_wind_ERA5_an_1980_2024_reconstructed), len(meridional_wind_ERA5_an_1980_2024_reconstructed[0]), len(grid_lats)), dtype=np.float32)
    meridional_wind_radiosondes_1980_2024_reconstructed_land = np.zeros((len(meridional_wind_radiosondes_1980_2024_reconstructed), len(meridional_wind_radiosondes_1980_2024_reconstructed[0]), len(grid_lats)), dtype=np.float32)
    meridional_wind_radiosondes_1980_2024_reconstructed_ocean = np.zeros((len(meridional_wind_radiosondes_1980_2024_reconstructed), len(meridional_wind_radiosondes_1980_2024_reconstructed[0]), len(grid_lats)), dtype=np.float32)

    for m in range(len(years)):
        for k in range(len(grid_levels)):
            meridional_wind_ERA5_an_1980_2024_original_land[m, k, :] = land_mask[:]*meridional_wind_ERA5_an_1980_2024_original[m, k, :]
            meridional_wind_ERA5_an_1980_2024_original_ocean[m, k, :] = sea_mask[:]*meridional_wind_ERA5_an_1980_2024_original[m, k, :]
            meridional_wind_ERA5_an_1980_2024_reconstructed_land[m, k, :] = land_mask[:]*meridional_wind_ERA5_an_1980_2024_reconstructed[m, k, :]
            meridional_wind_ERA5_an_1980_2024_reconstructed_ocean[m, k, :] = sea_mask[:]*meridional_wind_ERA5_an_1980_2024_reconstructed[m, k, :]
            meridional_wind_radiosondes_1980_2024_reconstructed_land[m, k, :] = land_mask[:]*meridional_wind_radiosondes_1980_2024_reconstructed[m, k, :]
            meridional_wind_radiosondes_1980_2024_reconstructed_ocean[m, k, :] = sea_mask[:]*meridional_wind_radiosondes_1980_2024_reconstructed[m, k, :]

    meridional_wind_ERA5_an_1980_2024_original_land_averaged = np.zeros((len(meridional_wind_ERA5_an_1980_2024_original_land), len(meridional_wind_ERA5_an_1980_2024_original_land[0]), len(unique_lats)), dtype=np.float32)
    meridional_wind_ERA5_an_1980_2024_original_ocean_averaged = np.zeros((len(meridional_wind_ERA5_an_1980_2024_original_ocean), len(meridional_wind_ERA5_an_1980_2024_original_ocean[0]), len(unique_lats)), dtype=np.float32)
    meridional_wind_ERA5_an_1980_2024_reconstructed_land_averaged = np.zeros((len(meridional_wind_ERA5_an_1980_2024_reconstructed_land), len(meridional_wind_ERA5_an_1980_2024_reconstructed_land[0]), len(unique_lats)), dtype=np.float32)
    meridional_wind_ERA5_an_1980_2024_reconstructed_ocean_averaged = np.zeros((len(meridional_wind_ERA5_an_1980_2024_reconstructed_ocean), len(meridional_wind_ERA5_an_1980_2024_reconstructed_ocean[0]), len(unique_lats)), dtype=np.float32)
    meridional_wind_radiosondes_1980_2024_reconstructed_land_averaged = np.zeros((len(meridional_wind_radiosondes_1980_2024_reconstructed_land), len(meridional_wind_radiosondes_1980_2024_reconstructed_land[0]), len(unique_lats)), dtype=np.float32)
    meridional_wind_radiosondes_1980_2024_reconstructed_ocean_averaged = np.zeros((len(meridional_wind_radiosondes_1980_2024_reconstructed_ocean), len(meridional_wind_radiosondes_1980_2024_reconstructed_ocean[0]), len(unique_lats)), dtype=np.float32)

    for m in range(len(years)):
        for k in range(len(grid_levels)):
            for lat_index, lat in enumerate(unique_lats):
                print(m+1980, grid_levels[k], lat_index, lat)
                #land_index = np.array([i for i in range(len(grid_lats)) if grid_lats[i] == lat and meridional_wind_ERA5_an_1980_2024_original_land[m, k, i] != 0.])
                #ocean_index = np.array([i for i in range(len(grid_lats)) if grid_lats[i] == lat and meridional_wind_ERA5_an_1980_2024_original_ocean[m, k, i] != 0.])
                meridional_wind_ERA5_an_1980_2024_original_land_mod = np.array([meridional_wind_ERA5_an_1980_2024_original_land[m, k, i] for i in range(len(grid_lats)) if grid_lats[i] == lat and meridional_wind_ERA5_an_1980_2024_original_land[m, k, i] != 0.])
                meridional_wind_ERA5_an_1980_2024_original_ocean_mod = np.array([meridional_wind_ERA5_an_1980_2024_original_ocean[m, k, i] for i in range(len(grid_lats)) if grid_lats[i] == lat and meridional_wind_ERA5_an_1980_2024_original_ocean[m, k, i] != 0.])
                meridional_wind_ERA5_an_1980_2024_reconstructed_land_mod = np.array([meridional_wind_ERA5_an_1980_2024_reconstructed_land[m, k, i] for i in range(len(grid_lats)) if grid_lats[i] == lat and meridional_wind_ERA5_an_1980_2024_reconstructed_land[m, k, i] != 0.])
                meridional_wind_ERA5_an_1980_2024_reconstructed_ocean_mod = np.array([meridional_wind_ERA5_an_1980_2024_reconstructed_ocean[m, k, i] for i in range(len(grid_lats)) if grid_lats[i] == lat and meridional_wind_ERA5_an_1980_2024_reconstructed_ocean[m, k, i] != 0.])
                meridional_wind_radiosondes_1980_2024_reconstructed_land_mod = np.array([meridional_wind_radiosondes_1980_2024_reconstructed_land[m, k, i] for i in range(len(grid_lats)) if grid_lats[i] == lat and meridional_wind_radiosondes_1980_2024_reconstructed_land[m, k, i] != 0.])
                meridional_wind_radiosondes_1980_2024_reconstructed_ocean_mod = np.array([meridional_wind_radiosondes_1980_2024_reconstructed_ocean[m, k, i] for i in range(len(grid_lats)) if grid_lats[i] == lat and meridional_wind_radiosondes_1980_2024_reconstructed_ocean[m, k, i] != 0.])
                if len(meridional_wind_ERA5_an_1980_2024_original_land_mod) != 0:
                    meridional_wind_ERA5_an_1980_2024_original_land_averaged[m, k, lat_index] = np.sum(meridional_wind_ERA5_an_1980_2024_original_land_mod)/len(meridional_wind_ERA5_an_1980_2024_original_land_mod)
                if len(meridional_wind_ERA5_an_1980_2024_original_ocean_mod) != 0:
                    meridional_wind_ERA5_an_1980_2024_original_ocean_averaged[m, k, lat_index] = np.sum(meridional_wind_ERA5_an_1980_2024_original_ocean_mod)/len(meridional_wind_ERA5_an_1980_2024_original_ocean_mod)
                if len(meridional_wind_ERA5_an_1980_2024_reconstructed_land_mod) != 0:
                    meridional_wind_ERA5_an_1980_2024_reconstructed_land_averaged[m, k, lat_index] = np.sum(meridional_wind_ERA5_an_1980_2024_reconstructed_land_mod)/len(meridional_wind_ERA5_an_1980_2024_reconstructed_land_mod)
                if len(meridional_wind_ERA5_an_1980_2024_reconstructed_ocean_mod) != 0:
                    meridional_wind_ERA5_an_1980_2024_reconstructed_ocean_averaged[m, k, lat_index] = np.sum(meridional_wind_ERA5_an_1980_2024_reconstructed_ocean_mod)/len(meridional_wind_ERA5_an_1980_2024_reconstructed_ocean_mod)
                if len(meridional_wind_radiosondes_1980_2024_reconstructed_land_mod) != 0:
                    meridional_wind_radiosondes_1980_2024_reconstructed_land_averaged[m, k, lat_index] = np.sum(meridional_wind_radiosondes_1980_2024_reconstructed_land_mod)/len(meridional_wind_radiosondes_1980_2024_reconstructed_land_mod)
                if len(meridional_wind_radiosondes_1980_2024_reconstructed_ocean_mod) != 0:
                    meridional_wind_radiosondes_1980_2024_reconstructed_ocean_averaged[m, k, lat_index] = np.sum(meridional_wind_radiosondes_1980_2024_reconstructed_ocean_mod)/len(meridional_wind_radiosondes_1980_2024_reconstructed_ocean_mod)

    meridional_wind_ERA5_an_1980_2024_original_land_averaged = np.nanmean(meridional_wind_ERA5_an_1980_2024_original_land_averaged[:, :, :], axis=0)
    meridional_wind_ERA5_an_1980_2024_original_ocean_averaged = np.nanmean(meridional_wind_ERA5_an_1980_2024_original_ocean_averaged[:, :, :], axis=0)
    meridional_wind_ERA5_an_1980_2024_reconstructed_land_averaged = np.nanmean(meridional_wind_ERA5_an_1980_2024_reconstructed_land_averaged[:, :, :], axis=0)
    meridional_wind_ERA5_an_1980_2024_reconstructed_ocean_averaged = np.nanmean(meridional_wind_ERA5_an_1980_2024_reconstructed_ocean_averaged[:, :, :], axis=0)
    meridional_wind_radiosondes_1980_2024_reconstructed_land_averaged = np.nanmean(meridional_wind_radiosondes_1980_2024_reconstructed_land_averaged[:, :, :], axis=0)
    meridional_wind_radiosondes_1980_2024_reconstructed_ocean_averaged = np.nanmean(meridional_wind_radiosondes_1980_2024_reconstructed_ocean_averaged[:, :, :], axis=0)

    plt.figure(figsize=fig_size_2)
    sub_plot = plt.subplot()
    _min = np.nanmin(meridional_wind_ERA5_an_1980_2024_original_land_averaged)
    _max = np.nanmax(meridional_wind_ERA5_an_1980_2024_original_land_averaged)
    print(_min, _max)
    #plt_range = [-1.2, -0.8, -0.4, 0.4, 0.8, 1.2]
    plt_range = [-2.4, -2., -1.6, -1.2, -0.8, -0.4, 0.4, 0.8, 1.2, 1.6, 2., 2.4]
    #plt_range = np.linspace(_min, _max, 11)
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
    #title = "Zonally averaged meridional wind from analysis, ERA5, 1980-2024,\noriginal, land"
    title = r"$[v]$, ERA5 original, land"
    sub_plot.set_title(title, y=1.02)
    plt.tight_layout()
    plt.savefig(directory_name+"/meridional_wind_ERA5_analysis_1980_2024_zonally_averaged_land_original_space.pdf", dpi=300)

    plt.figure(figsize=fig_size_2)
    sub_plot = plt.subplot()
    _min = np.nanmin(meridional_wind_ERA5_an_1980_2024_original_ocean_averaged)
    _max = np.nanmax(meridional_wind_ERA5_an_1980_2024_original_ocean_averaged)
    print(_min, _max)
    #plt_range = [-1.2, -0.8, -0.4, 0.4, 0.8, 1.2]
    plt_range = [-2.4, -2., -1.6, -1.2, -0.8, -0.4, 0.4, 0.8, 1.2, 1.6, 2., 2.4]
    #plt_range = np.linspace(_min, _max, 11)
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
    #title = "Zonally averaged meridional wind from analysis, ERA5, 1980-2024,\noriginal, ocean"
    title = r"$[v]$, ERA5 original, ocean"
    sub_plot.set_title(title, y=1.02)
    plt.tight_layout()
    plt.savefig(directory_name+"/meridional_wind_ERA5_analysis_1980_2024_zonally_averaged_ocean_original_space.pdf", dpi=300)

    plt.figure(figsize=fig_size_2)
    sub_plot = plt.subplot()
    _min = np.nanmin(meridional_wind_radiosondes_1980_2024_reconstructed_land_averaged)
    _max = np.nanmax(meridional_wind_radiosondes_1980_2024_reconstructed_land_averaged)
    print(_min, _max)
    #plt_range = [-1.2, -0.8, -0.4, 0.4, 0.8, 1.2]
    plt_range = [-2.4, -2., -1.6, -1.2, -0.8, -0.4, 0.4, 0.8, 1.2, 1.6, 2., 2.4]
    #plt_range = np.linspace(_min, _max, 11)
    plt_ticks = plt_range
    plot = plt.contourf(unique_lats, grid_levels, meridional_wind_radiosondes_1980_2024_reconstructed_land_averaged, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range)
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
    plt.savefig(directory_name+"/meridional_wind_radiosondes_1980_2024_zonally_averaged_land_reconstructed_without_caption.pdf", dpi=300)
    #title = "Zonally averaged meridional wind from observations, 1980-2024,\nland"
    title = r"$[v]$, reconstruction from obs., land"
    sub_plot.set_title(title, y=1.02)
    plt.tight_layout()
    plt.savefig(directory_name+"/meridional_wind_radiosondes_1980_2024_zonally_averaged_land_reconstructed.pdf", dpi=300)

    plt.figure(figsize=fig_size_2)
    sub_plot = plt.subplot()
    _min = np.nanmin(meridional_wind_radiosondes_1980_2024_reconstructed_ocean_averaged)
    _max = np.nanmax(meridional_wind_radiosondes_1980_2024_reconstructed_ocean_averaged)
    print(_min, _max)
    #plt_range = [-1.2, -0.8, -0.4, 0.4, 0.8, 1.2]
    plt_range = [-2.4, -2., -1.6, -1.2, -0.8, -0.4, 0.4, 0.8, 1.2, 1.6, 2., 2.4]
    #plt_range = np.linspace(_min, _max, 11)
    plt_ticks = plt_range
    plot = plt.contourf(unique_lats, grid_levels, meridional_wind_radiosondes_1980_2024_reconstructed_ocean_averaged, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range)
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
    plt.savefig(directory_name+"/meridional_wind_radiosondes_1980_2024_zonally_averaged_ocean_reconstructed_without_caption.pdf", dpi=300)
    #title = "Zonally averaged meridional wind from observations, 1980-2024,\nocean"
    title = r"$[v]$, reconstruction from obs., ocean"
    sub_plot.set_title(title, y=1.02)
    plt.tight_layout()
    plt.savefig(directory_name+"/meridional_wind_radiosondes_1980_2024_zonally_averaged_ocean_reconstructed.pdf", dpi=300)

    plt.figure(figsize=fig_size_2)
    sub_plot = plt.subplot()
    _min = np.nanmin(meridional_wind_ERA5_an_1980_2024_reconstructed_land_averaged)
    _max = np.nanmax(meridional_wind_ERA5_an_1980_2024_reconstructed_land_averaged)
    print(_min, _max)
    #plt_range = [-1.2, -0.8, -0.4, 0.4, 0.8, 1.2]
    plt_range = [-2.4, -2., -1.6, -1.2, -0.8, -0.4, 0.4, 0.8, 1.2, 1.6, 2., 2.4]
    #plt_range = np.linspace(_min, _max, 11)
    plt_ticks = plt_range
    plot = plt.contourf(unique_lats, grid_levels, meridional_wind_ERA5_an_1980_2024_reconstructed_land_averaged, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range)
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
    plt.savefig(directory_name+"/meridional_wind_ERA5_analysis_1980_2024_zonally_averaged_land_reconstructed_without_caption.pdf", dpi=300)
    #title = "Zonally averaged meridional wind from ERA5, 1980-2024,\nland"
    title = r"$[v]$, reconstruction from ERA5, land"
    sub_plot.set_title(title, y=1.02)
    plt.tight_layout()
    plt.savefig(directory_name+"/meridional_wind_ERA5_analysis_1980_2024_zonally_averaged_land_reconstructed.pdf", dpi=300)

    plt.figure(figsize=fig_size_2)
    sub_plot = plt.subplot()
    _min = np.nanmin(meridional_wind_ERA5_an_1980_2024_reconstructed_ocean_averaged)
    _max = np.nanmax(meridional_wind_ERA5_an_1980_2024_reconstructed_ocean_averaged)
    print(_min, _max)
    #plt_range = [-1.2, -0.8, -0.4, 0.4, 0.8, 1.2]
    plt_range = [-2.4, -2., -1.6, -1.2, -0.8, -0.4, 0.4, 0.8, 1.2, 1.6, 2., 2.4]
    #plt_range = np.linspace(_min, _max, 11)
    plt_ticks = plt_range
    plot = plt.contourf(unique_lats, grid_levels, meridional_wind_ERA5_an_1980_2024_reconstructed_ocean_averaged, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range)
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
    plt.savefig(directory_name+"/meridional_wind_ERA5_analysis_1980_2024_zonally_averaged_ocean_reconstructed_without_caption.pdf", dpi=300)
    #title = "Zonally averaged meridional wind from ERA5, 1980-2024,\nocean"
    title = r"$[v]$, reconstruction from ERA5, ocean"
    sub_plot.set_title(title, y=1.02)
    plt.tight_layout()
    plt.savefig(directory_name+"/meridional_wind_ERA5_analysis_1980_2024_zonally_averaged_ocean_reconstructed.pdf", dpi=300)

    plt.figure(figsize=fig_size_2)
    sub_plot = plt.subplot()
    _min = np.nanmin(meridional_wind_radiosondes_1980_2024_reconstructed_land_averaged-meridional_wind_ERA5_an_1980_2024_reconstructed_land_averaged)
    _max = np.nanmax(meridional_wind_radiosondes_1980_2024_reconstructed_land_averaged-meridional_wind_ERA5_an_1980_2024_reconstructed_land_averaged)
    print(_min, _max)
    #plt_range = [-2.4, -2., -1.6, -1.2, -0.8, -0.4, 0.4, 0.8, 1.2, 1.6, 2., 2.4]
    plt_range = [-0.2, -0.15, -0.1, -0.06, -0.03, -0.01, 0.01, 0.03, 0.06, 0.1, 0.15, 0.2]
    #plt_range = np.linspace(_min, _max, 11)
    plt_ticks = plt_range
    plot = plt.contourf(unique_lats, grid_levels, meridional_wind_radiosondes_1980_2024_reconstructed_land_averaged-meridional_wind_ERA5_an_1980_2024_reconstructed_land_averaged, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range)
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
    plt.savefig(directory_name+"/meridional_wind_radiosondes_ERA5_difference_1980_2024_zonally_averaged_land_reconstructed_without_caption.pdf", dpi=300)
    #title = "Zonally averaged meridional wind difference between observations and ERA5, 1980-2024,\nland"
    title = r"$[v]_{obs}$ - $[v]_{ERA5}$, land"
    sub_plot.set_title(title, y=1.02)
    plt.tight_layout()
    plt.savefig(directory_name+"/meridional_wind_radiosondes_ERA5_difference_1980_2024_zonally_averaged_land_reconstructed.pdf", dpi=300)

    plt.figure(figsize=fig_size_2)
    sub_plot = plt.subplot()
    _min = np.nanmin(meridional_wind_radiosondes_1980_2024_reconstructed_ocean_averaged-meridional_wind_ERA5_an_1980_2024_reconstructed_ocean_averaged)
    _max = np.nanmax(meridional_wind_radiosondes_1980_2024_reconstructed_ocean_averaged-meridional_wind_ERA5_an_1980_2024_reconstructed_ocean_averaged)
    print(_min, _max)
    #plt_range = [-2.4, -2., -1.6, -1.2, -0.8, -0.4, 0.4, 0.8, 1.2, 1.6, 2., 2.4]
    plt_range = [-0.2, -0.15, -0.1, -0.06, -0.03, -0.01, 0.01, 0.03, 0.06, 0.1, 0.15, 0.2]
    #plt_range = np.linspace(_min, _max, 11)
    plt_ticks = plt_range
    plot = plt.contourf(unique_lats, grid_levels, meridional_wind_radiosondes_1980_2024_reconstructed_ocean_averaged-meridional_wind_ERA5_an_1980_2024_reconstructed_ocean_averaged, plt_range, cmap=cmap_two_way, extend='both', levels=plt_range)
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
    plt.savefig(directory_name+"/meridional_wind_radiosondes_ERA5_difference_1980_2024_zonally_averaged_ocean_reconstructed_without_caption.pdf", dpi=300)
    #title = "Zonally averaged meridional wind difference between observations and ERA5, 1980-2024,\nocean"
    title = r"$[v]_{obs}$ - $[v]_{ERA5}$, ocean"
    sub_plot.set_title(title, y=1.02)
    plt.tight_layout()
    plt.savefig(directory_name+"/meridional_wind_radiosondes_ERA5_difference_1980_2024_zonally_averaged_ocean_reconstructed.pdf", dpi=300)

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = np.nanmin(meridional_wind_ERA5_an_1980_2024_reconstructed_averaged)
_max = np.nanmax(meridional_wind_ERA5_an_1980_2024_reconstructed_averaged)
print(_min, _max)
plt_range = [-1.2, -1., -0.8, -0.6, -0.4, -0.2, 0.2, 0.4, 0.6, 0.8, 1., 1.2]
#plt_range = np.linspace(_min, _max, 11)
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
#plt_range = np.linspace(_min, _max, 11)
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
#plt_range = np.linspace(_min, _max, 11)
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
#plt_range = np.linspace(_min, _max, 11)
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
#plt_range = np.linspace(_min, _max, 11)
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
#plt_range = np.linspace(_min, _max, 11)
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
#plt_range = np.linspace(_min, _max, 11)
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
#plt_range = np.linspace(_min, _max, 11)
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
#plt_range = np.linspace(_min, _max, 11)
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
#plt_range = np.linspace(_min, _max, 11)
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

if extended_statistics == True:
    ERA5_an_mer_wind = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(grid_levels)), dtype=np.float32)
    ERA5_fg_mer_wind = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(grid_levels)), dtype=np.float32)
    JRA3Q_an_mer_wind = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(grid_levels)), dtype=np.float32)
    JRA55_an_mer_wind = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(grid_levels)), dtype=np.float32)
    MERRA2_an_mer_wind = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(grid_levels)), dtype=np.float32)
    NOAA_an_mer_wind = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(grid_levels)), dtype=np.float32)
    radiosondes_mer_wind = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(grid_levels)), dtype=np.float32)
    radiosondes_2015_mer_wind = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(grid_levels)), dtype=np.float32)

    ERA5_an_mer_wind_NHC_years = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(years), len(grid_levels)), dtype=np.float32)
    ERA5_fg_mer_wind_NHC_years = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(years), len(grid_levels)), dtype=np.float32)
    JRA3Q_an_mer_wind_NHC_years = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(years), len(grid_levels)), dtype=np.float32)
    JRA55_an_mer_wind_NHC_years = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(years)-1, len(grid_levels)), dtype=np.float32)
    MERRA2_an_mer_wind_NHC_years = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(years), len(grid_levels)), dtype=np.float32)
    NOAA_an_mer_wind_NHC_years = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(years)-9, len(grid_levels)), dtype=np.float32)
    radiosondes_mer_wind_NHC_years = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(years), len(grid_levels)), dtype=np.float32)
else:
    ERA5_an_mer_wind = np.zeros((len(good_reconstructions), len(grid_levels)), dtype=np.float32)
    ERA5_fg_mer_wind = np.zeros((len(good_reconstructions), len(grid_levels)), dtype=np.float32)
    JRA3Q_an_mer_wind = np.zeros((len(good_reconstructions), len(grid_levels)), dtype=np.float32)
    JRA55_an_mer_wind = np.zeros((len(good_reconstructions), len(grid_levels)), dtype=np.float32)
    MERRA2_an_mer_wind = np.zeros((len(good_reconstructions), len(grid_levels)), dtype=np.float32)
    NOAA_an_mer_wind = np.zeros((len(good_reconstructions), len(grid_levels)), dtype=np.float32)
    radiosondes_mer_wind = np.zeros((len(good_reconstructions), len(grid_levels)), dtype=np.float32)
    radiosondes_2015_mer_wind = np.zeros((len(good_reconstructions), len(grid_levels)), dtype=np.float32)

    ERA5_an_mer_wind_NHC_years = np.zeros((len(good_reconstructions), len(years), len(grid_levels)), dtype=np.float32)
    ERA5_fg_mer_wind_NHC_years = np.zeros((len(good_reconstructions), len(years), len(grid_levels)), dtype=np.float32)
    JRA3Q_an_mer_wind_NHC_years = np.zeros((len(good_reconstructions), len(years), len(grid_levels)), dtype=np.float32)
    JRA55_an_mer_wind_NHC_years = np.zeros((len(good_reconstructions), len(years)-1, len(grid_levels)), dtype=np.float32)
    MERRA2_an_mer_wind_NHC_years = np.zeros((len(good_reconstructions), len(years), len(grid_levels)), dtype=np.float32)
    NOAA_an_mer_wind_NHC_years = np.zeros((len(good_reconstructions), len(years)-9, len(grid_levels)), dtype=np.float32)
    radiosondes_mer_wind_NHC_years = np.zeros((len(good_reconstructions), len(years), len(grid_levels)), dtype=np.float32)

for rec in range(len(good_reconstructions)):
    print(good_reconstructions[rec])
    mer_wind_ERA5_an = np.load(source_versions+good_reconstructions[rec]+"/meridional_wind_ERA5_analysis_1980_2024_NHC_reconstructed_averaged_"+reanalysis_mapping+"_v"+good_reconstructions[rec]+".npy")
    mer_wind_ERA5_fg = np.load(source_versions+good_reconstructions[rec]+"/meridional_wind_ERA5_background_1980_2024_NHC_reconstructed_averaged_"+reanalysis_mapping+"_v"+good_reconstructions[rec]+".npy")
    mer_wind_JRA3Q_an = np.load(source_versions+good_reconstructions[rec]+"/meridional_wind_JRA3Q_analysis_1980_2024_NHC_reconstructed_averaged_"+reanalysis_mapping+"_v"+good_reconstructions[rec]+".npy")
    mer_wind_JRA55_an = np.load(source_versions+good_reconstructions[rec]+"/meridional_wind_JRA55_analysis_1980_2023_NHC_reconstructed_averaged_"+reanalysis_mapping+"_v"+good_reconstructions[rec]+".npy")
    mer_wind_MERRA2_an = np.load(source_versions+good_reconstructions[rec]+"/meridional_wind_MERRA2_analysis_1980_2024_NHC_reconstructed_averaged_"+reanalysis_mapping+"_v"+good_reconstructions[rec]+".npy")
    mer_wind_NOAA_an = np.load(source_versions+good_reconstructions[rec]+"/meridional_wind_NOAA_20CRv3_analysis_1980_2015_NHC_reconstructed_averaged_"+reanalysis_mapping+"_v"+good_reconstructions[rec]+".npy")
    mer_wind_radiosondes = np.load(source_versions+good_reconstructions[rec]+"/meridional_wind_radiosondes_1980_2024_NHC_reconstructed_averaged_"+reanalysis_mapping+"_v"+good_reconstructions[rec]+".npy")
    mer_wind_radiosondes_2015 = np.load(source_versions+good_reconstructions[rec]+"/meridional_wind_radiosondes_1980_2015_NHC_reconstructed_averaged_"+reanalysis_mapping+"_v"+good_reconstructions[rec]+".npy")

    ERA5_an_mer_wind[rec, :] = mer_wind_ERA5_an
    ERA5_fg_mer_wind[rec, :] = mer_wind_ERA5_fg
    JRA3Q_an_mer_wind[rec, :] = mer_wind_JRA3Q_an
    JRA55_an_mer_wind[rec, :] = mer_wind_JRA55_an
    MERRA2_an_mer_wind[rec, :] = mer_wind_MERRA2_an
    NOAA_an_mer_wind[rec, :] = mer_wind_NOAA_an
    radiosondes_mer_wind[rec, :] = mer_wind_radiosondes
    radiosondes_2015_mer_wind[rec, :] = mer_wind_radiosondes_2015

    mer_wind_NHC_ERA5_an = np.load(source_versions+good_reconstructions[rec]+"/meridional_wind_ERA5_analysis_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+good_reconstructions[rec]+".npy")
    mer_wind_NHC_ERA5_fg = np.load(source_versions+good_reconstructions[rec]+"/meridional_wind_ERA5_background_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+good_reconstructions[rec]+".npy")
    mer_wind_NHC_JRA3Q_an = np.load(source_versions+good_reconstructions[rec]+"/meridional_wind_JRA3Q_analysis_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+good_reconstructions[rec]+".npy")
    mer_wind_NHC_JRA55_an = np.load(source_versions+good_reconstructions[rec]+"/meridional_wind_JRA55_analysis_1980_2023_NHC_reconstructed_"+reanalysis_mapping+"_v"+good_reconstructions[rec]+".npy")
    mer_wind_NHC_MERRA2_an = np.load(source_versions+good_reconstructions[rec]+"/meridional_wind_MERRA2_analysis_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+good_reconstructions[rec]+".npy")
    mer_wind_NHC_NOAA_an = np.load(source_versions+good_reconstructions[rec]+"/meridional_wind_NOAA_20CRv3_analysis_1980_2015_NHC_reconstructed_"+reanalysis_mapping+"_v"+good_reconstructions[rec]+".npy")
    mer_wind_NHC_radiosondes = np.load(source_versions+good_reconstructions[rec]+"/meridional_wind_radiosondes_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+good_reconstructions[rec]+".npy")
    
    ERA5_an_mer_wind_NHC_years[rec, :, :] = mer_wind_NHC_ERA5_an[:, :]
    ERA5_fg_mer_wind_NHC_years[rec, :, :] = mer_wind_NHC_ERA5_fg[:, :]
    JRA3Q_an_mer_wind_NHC_years[rec, :, :] = mer_wind_NHC_JRA3Q_an[:, :]
    JRA55_an_mer_wind_NHC_years[rec, :, :] = mer_wind_NHC_JRA55_an[:, :]
    MERRA2_an_mer_wind_NHC_years[rec, :, :] = mer_wind_NHC_MERRA2_an[:, :]
    NOAA_an_mer_wind_NHC_years[rec, :, :] = mer_wind_NHC_NOAA_an[:, :]
    radiosondes_mer_wind_NHC_years[rec, :, :] = mer_wind_NHC_radiosondes[:, :]

if extended_statistics == True:
    for rec in range(len(solid_reconstructions)):
        print(solid_reconstructions[rec])
        mer_wind_ERA5_an = np.load(source_versions+solid_reconstructions[rec]+"/meridional_wind_ERA5_analysis_1980_2024_NHC_reconstructed_averaged_"+reanalysis_mapping+"_v"+solid_reconstructions[rec]+".npy")
        mer_wind_ERA5_fg = np.load(source_versions+solid_reconstructions[rec]+"/meridional_wind_ERA5_background_1980_2024_NHC_reconstructed_averaged_"+reanalysis_mapping+"_v"+solid_reconstructions[rec]+".npy")
        mer_wind_JRA3Q_an = np.load(source_versions+solid_reconstructions[rec]+"/meridional_wind_JRA3Q_analysis_1980_2024_NHC_reconstructed_averaged_"+reanalysis_mapping+"_v"+solid_reconstructions[rec]+".npy")
        mer_wind_JRA55_an = np.load(source_versions+solid_reconstructions[rec]+"/meridional_wind_JRA55_analysis_1980_2023_NHC_reconstructed_averaged_"+reanalysis_mapping+"_v"+solid_reconstructions[rec]+".npy")
        mer_wind_MERRA2_an = np.load(source_versions+solid_reconstructions[rec]+"/meridional_wind_MERRA2_analysis_1980_2024_NHC_reconstructed_averaged_"+reanalysis_mapping+"_v"+solid_reconstructions[rec]+".npy")
        mer_wind_NOAA_an = np.load(source_versions+solid_reconstructions[rec]+"/meridional_wind_NOAA_20CRv3_analysis_1980_2015_NHC_reconstructed_averaged_"+reanalysis_mapping+"_v"+solid_reconstructions[rec]+".npy")
        mer_wind_radiosondes = np.load(source_versions+solid_reconstructions[rec]+"/meridional_wind_radiosondes_1980_2024_NHC_reconstructed_averaged_"+reanalysis_mapping+"_v"+solid_reconstructions[rec]+".npy")
        mer_wind_radiosondes_2015 = np.load(source_versions+solid_reconstructions[rec]+"/meridional_wind_radiosondes_1980_2015_NHC_reconstructed_averaged_"+reanalysis_mapping+"_v"+solid_reconstructions[rec]+".npy")

        ERA5_an_mer_wind[len(good_reconstructions)+rec, :] = mer_wind_ERA5_an
        ERA5_fg_mer_wind[len(good_reconstructions)+rec, :] = mer_wind_ERA5_fg
        JRA3Q_an_mer_wind[len(good_reconstructions)+rec, :] = mer_wind_JRA3Q_an
        JRA55_an_mer_wind[len(good_reconstructions)+rec, :] = mer_wind_JRA55_an
        MERRA2_an_mer_wind[len(good_reconstructions)+rec, :] = mer_wind_MERRA2_an
        NOAA_an_mer_wind[len(good_reconstructions)+rec, :] = mer_wind_NOAA_an
        radiosondes_mer_wind[len(good_reconstructions)+rec, :] = mer_wind_radiosondes
        radiosondes_2015_mer_wind[len(good_reconstructions)+rec, :] = mer_wind_radiosondes_2015

        mer_wind_NHC_ERA5_an = np.load(source_versions+solid_reconstructions[rec]+"/meridional_wind_ERA5_analysis_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+solid_reconstructions[rec]+".npy")
        mer_wind_NHC_ERA5_fg = np.load(source_versions+solid_reconstructions[rec]+"/meridional_wind_ERA5_background_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+solid_reconstructions[rec]+".npy")
        mer_wind_NHC_JRA3Q_an = np.load(source_versions+solid_reconstructions[rec]+"/meridional_wind_JRA3Q_analysis_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+solid_reconstructions[rec]+".npy")
        mer_wind_NHC_JRA55_an = np.load(source_versions+solid_reconstructions[rec]+"/meridional_wind_JRA55_analysis_1980_2023_NHC_reconstructed_"+reanalysis_mapping+"_v"+solid_reconstructions[rec]+".npy")
        mer_wind_NHC_MERRA2_an = np.load(source_versions+solid_reconstructions[rec]+"/meridional_wind_MERRA2_analysis_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+solid_reconstructions[rec]+".npy")
        mer_wind_NHC_NOAA_an = np.load(source_versions+solid_reconstructions[rec]+"/meridional_wind_NOAA_20CRv3_analysis_1980_2015_NHC_reconstructed_"+reanalysis_mapping+"_v"+solid_reconstructions[rec]+".npy")
        mer_wind_NHC_radiosondes = np.load(source_versions+solid_reconstructions[rec]+"/meridional_wind_radiosondes_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+solid_reconstructions[rec]+".npy")
        
        ERA5_an_mer_wind_NHC_years[len(good_reconstructions)+rec, :, :] = mer_wind_NHC_ERA5_an[:, :]
        ERA5_fg_mer_wind_NHC_years[len(good_reconstructions)+rec, :, :] = mer_wind_NHC_ERA5_fg[:, :]
        JRA3Q_an_mer_wind_NHC_years[len(good_reconstructions)+rec, :, :] = mer_wind_NHC_JRA3Q_an[:, :]
        JRA55_an_mer_wind_NHC_years[len(good_reconstructions)+rec, :, :] = mer_wind_NHC_JRA55_an[:, :]
        MERRA2_an_mer_wind_NHC_years[len(good_reconstructions)+rec, :, :] = mer_wind_NHC_MERRA2_an[:, :]
        NOAA_an_mer_wind_NHC_years[len(good_reconstructions)+rec, :, :] = mer_wind_NHC_NOAA_an[:, :]
        radiosondes_mer_wind_NHC_years[len(good_reconstructions)+rec, :, :] = mer_wind_NHC_radiosondes[:, :]

meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged = np.mean(ERA5_an_mer_wind[:, :], axis=0)
meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged = np.mean(ERA5_fg_mer_wind[:, :], axis=0)
meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged = np.mean(JRA3Q_an_mer_wind[:, :], axis=0)
meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged = np.mean(JRA55_an_mer_wind[:, :], axis=0)
meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged = np.mean(MERRA2_an_mer_wind[:, :], axis=0)
meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged = np.mean(NOAA_an_mer_wind[:, :], axis=0)
meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged = np.mean(radiosondes_mer_wind[:, :], axis=0)
meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged = np.mean(radiosondes_2015_mer_wind[:, :], axis=0)

meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_std = np.std(ERA5_an_mer_wind[:, :], axis=0)
meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_std = np.std(ERA5_fg_mer_wind[:, :], axis=0)
meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_std = np.std(JRA3Q_an_mer_wind[:, :], axis=0)
meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_std = np.std(JRA55_an_mer_wind[:, :], axis=0)
meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_std = np.std(MERRA2_an_mer_wind[:, :], axis=0)
meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_std = np.std(NOAA_an_mer_wind[:, :], axis=0)
meridional_wind_radiosondes_1980_2024_reconstructed_NHC_std = np.std(radiosondes_mer_wind[:, :], axis=0)
meridional_wind_radiosondes_1980_2015_reconstructed_NHC_std = np.std(radiosondes_2015_mer_wind[:, :], axis=0)

meridional_wind_ERA5_fgdep_1980_2024_reconstructed_NHC_mean = np.mean(radiosondes_mer_wind[:, :]-ERA5_fg_mer_wind[:, :], axis=0)
meridional_wind_ERA5_andep_1980_2024_reconstructed_NHC_mean = np.mean(radiosondes_mer_wind[:, :]-ERA5_an_mer_wind[:, :], axis=0)
meridional_wind_ERA5_ai_1980_2024_reconstructed_NHC_mean = np.mean(ERA5_an_mer_wind[:, :]-ERA5_fg_mer_wind[:, :], axis=0)

meridional_wind_ERA5_fgdep_1980_2024_reconstructed_NHC_std = np.std(radiosondes_mer_wind[:, :]-ERA5_fg_mer_wind[:, :], axis=0)
meridional_wind_ERA5_andep_1980_2024_reconstructed_NHC_std = np.std(radiosondes_mer_wind[:, :]-ERA5_an_mer_wind[:, :], axis=0)
meridional_wind_ERA5_ai_1980_2024_reconstructed_NHC_std = np.std(ERA5_an_mer_wind[:, :]-ERA5_fg_mer_wind[:, :], axis=0)

meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_diff = np.mean(abs(ERA5_fg_mer_wind[:, :])-abs(radiosondes_mer_wind[:, :]), axis=0)
meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_diff = np.mean(abs(ERA5_an_mer_wind[:, :])-abs(radiosondes_mer_wind[:, :]), axis=0)
meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_diff = np.mean(abs(JRA3Q_an_mer_wind[:, :])-abs(radiosondes_mer_wind[:, :]), axis=0)
meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_diff = np.mean(abs(JRA55_an_mer_wind[:, :])-abs(radiosondes_mer_wind[:, :]), axis=0)
meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_diff = np.mean(abs(MERRA2_an_mer_wind[:, :])-abs(radiosondes_mer_wind[:, :]), axis=0)
meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_diff = np.mean(abs(NOAA_an_mer_wind[:, :])-abs(radiosondes_2015_mer_wind[:, :]), axis=0)

meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_diff_std = np.std(ERA5_fg_mer_wind[:, :]-radiosondes_mer_wind[:, :], axis=0)
meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_diff_std = np.std(ERA5_an_mer_wind[:, :]-radiosondes_mer_wind[:, :], axis=0)
meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_diff_std = np.std(JRA3Q_an_mer_wind[:, :]-radiosondes_mer_wind[:, :], axis=0)
meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_diff_std = np.std(JRA55_an_mer_wind[:, :]-radiosondes_mer_wind[:, :], axis=0)
meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_diff_std = np.std(MERRA2_an_mer_wind[:, :]-radiosondes_mer_wind[:, :], axis=0)
meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_diff_std = np.std(NOAA_an_mer_wind[:, :]-radiosondes_2015_mer_wind[:, :], axis=0)

meridional_wind_NHC_fg_ERA5_reconstructed_difference = np.zeros(len(grid_levels), dtype=np.float32)
meridional_wind_NHC_an_ERA5_reconstructed_difference = np.zeros(len(grid_levels), dtype=np.float32)
meridional_wind_NHC_an_JRA3Q_reconstructed_difference = np.zeros(len(grid_levels), dtype=np.float32)
meridional_wind_NHC_an_JRA55_reconstructed_difference = np.zeros(len(grid_levels), dtype=np.float32)
meridional_wind_NHC_an_MERRA2_reconstructed_difference = np.zeros(len(grid_levels), dtype=np.float32)
meridional_wind_NHC_an_NOAA_reconstructed_difference = np.zeros(len(grid_levels), dtype=np.float32)

meridional_wind_NHC_fg_ERA5_recon_test = np.zeros(len(grid_levels), dtype=np.float32)
meridional_wind_NHC_an_ERA5_recon_test = np.zeros(len(grid_levels), dtype=np.float32)
meridional_wind_NHC_an_JRA3Q_recon_test = np.zeros(len(grid_levels), dtype=np.float32)
meridional_wind_NHC_an_JRA55_recon_test = np.zeros(len(grid_levels), dtype=np.float32)
meridional_wind_NHC_an_MERRA2_recon_test = np.zeros(len(grid_levels), dtype=np.float32)
meridional_wind_NHC_an_NOAA_recon_test = np.zeros(len(grid_levels), dtype=np.float32)

print("Calculating significance of NHC meridional wind differences...")

for k in range(len(grid_levels_mod)):
    print(grid_levels_mod[k])
    # 1. Calculate ensemble means across the member axis
    mean_ERA5_an_mer_wind_NHC = np.mean(ERA5_an_mer_wind_NHC_years[:, :, k], axis=0)
    mean_ERA5_fg_mer_wind_NHC = np.mean(ERA5_fg_mer_wind_NHC_years[:, :, k], axis=0)
    mean_JRA3Q_an_mer_wind_NHC = np.mean(JRA3Q_an_mer_wind_NHC_years[:, :, k], axis=0)
    mean_JRA55_an_mer_wind_NHC = np.mean(JRA55_an_mer_wind_NHC_years[:, :, k], axis=0)
    mean_MERRA2_an_mer_wind_NHC = np.mean(MERRA2_an_mer_wind_NHC_years[:, :, k], axis=0)
    mean_NOAA_an_mer_wind_NHC = np.mean(NOAA_an_mer_wind_NHC_years[:, :, k], axis=0)
    mean_radiosondes_mer_wind_NHC = np.mean(radiosondes_mer_wind_NHC_years[:, :, k], axis=0)

    print(mean_ERA5_an_mer_wind_NHC.shape, mean_JRA55_an_mer_wind_NHC.shape, mean_NOAA_an_mer_wind_NHC.shape, mean_radiosondes_mer_wind_NHC.shape)

    # 2. Run the paired t-test
    t_stat_ERA5_an, p_val_ERA5_an = stats.ttest_rel(mean_ERA5_an_mer_wind_NHC, mean_radiosondes_mer_wind_NHC)
    t_stat_ERA5_fg, p_val_ERA5_fg = stats.ttest_rel(mean_ERA5_fg_mer_wind_NHC, mean_radiosondes_mer_wind_NHC)
    t_stat_JRA3Q_an, p_val_JRA3Q_an = stats.ttest_rel(mean_JRA3Q_an_mer_wind_NHC, mean_radiosondes_mer_wind_NHC)
    t_stat_JRA55_an, p_val_JRA55_an = stats.ttest_rel(mean_JRA55_an_mer_wind_NHC, mean_radiosondes_mer_wind_NHC[:-1])
    t_stat_MERRA2_an, p_val_MERRA2_an = stats.ttest_rel(mean_MERRA2_an_mer_wind_NHC, mean_radiosondes_mer_wind_NHC)
    t_stat_NOAA_an, p_val_NOAA_an = stats.ttest_rel(mean_NOAA_an_mer_wind_NHC, mean_radiosondes_mer_wind_NHC[:-9])

    lag1_ERA5_an = np.corrcoef((abs(mean_ERA5_an_mer_wind_NHC)-abs(mean_radiosondes_mer_wind_NHC))[:-1], (abs(mean_ERA5_an_mer_wind_NHC)-abs(mean_radiosondes_mer_wind_NHC))[1:])[0, 1]
    lag1_ERA5_fg = np.corrcoef((abs(mean_ERA5_fg_mer_wind_NHC)-abs(mean_radiosondes_mer_wind_NHC))[:-1], (abs(mean_ERA5_fg_mer_wind_NHC)-abs(mean_radiosondes_mer_wind_NHC))[1:])[0, 1]
    lag1_JRA3Q_an = np.corrcoef((abs(mean_JRA3Q_an_mer_wind_NHC)-abs(mean_radiosondes_mer_wind_NHC))[:-1], (abs(mean_JRA3Q_an_mer_wind_NHC)-abs(mean_radiosondes_mer_wind_NHC))[1:])[0, 1]
    lag1_JRA55_an = np.corrcoef((abs(mean_JRA55_an_mer_wind_NHC)-abs(mean_radiosondes_mer_wind_NHC[:-1]))[:-1], (abs(mean_JRA55_an_mer_wind_NHC)-abs(mean_radiosondes_mer_wind_NHC[:-1]))[1:])[0, 1]
    lag1_MERRA2_an = np.corrcoef((abs(mean_MERRA2_an_mer_wind_NHC)-abs(mean_radiosondes_mer_wind_NHC))[:-1], (abs(mean_MERRA2_an_mer_wind_NHC)-abs(mean_radiosondes_mer_wind_NHC))[1:])[0, 1]
    lag1_NOAA_an = np.corrcoef((abs(mean_NOAA_an_mer_wind_NHC)-abs(mean_radiosondes_mer_wind_NHC[:-9]))[:-1], (abs(mean_NOAA_an_mer_wind_NHC)-abs(mean_radiosondes_mer_wind_NHC[:-9]))[1:])[0, 1]

    n_eff_ERA5_an = len(years) * (1 - lag1_ERA5_an) / (1 + lag1_ERA5_an)
    n_eff_ERA5_fg = len(years) * (1 - lag1_ERA5_fg) / (1 + lag1_ERA5_fg)
    n_eff_JRA3Q_an = len(years) * (1 - lag1_JRA3Q_an) / (1 + lag1_JRA3Q_an)
    n_eff_JRA55_an = (len(years)-1) * (1 - lag1_JRA55_an) / (1 + lag1_JRA55_an)
    n_eff_MERRA2_an = len(years) * (1 - lag1_MERRA2_an) / (1 + lag1_MERRA2_an)
    n_eff_NOAA_an = (len(years)-9) * (1 - lag1_NOAA_an) / (1 + lag1_NOAA_an)

    print("ERA5 analysis: (T-statistic) "+str(t_stat_ERA5_an)+", (P-value) "+str(p_val_ERA5_an)+", (Lag1 autocorrelation) "+str(lag1_ERA5_an)+", (Effective sample size) "+str(n_eff_ERA5_an))
    print("ERA5 background: (T-statistic) "+str(t_stat_ERA5_fg)+", (P-value) "+str(p_val_ERA5_fg)+", (Lag1 autocorrelation) "+str(lag1_ERA5_fg)+", (Effective sample size) "+str(n_eff_ERA5_fg))
    print("JRA-3Q analysis: (T-statistic) "+str(t_stat_JRA3Q_an)+", (P-value) "+str(p_val_JRA3Q_an)+", (Lag1 autocorrelation) "+str(lag1_JRA3Q_an)+", (Effective sample size) "+str(n_eff_JRA3Q_an))
    print("JRA-55 analysis: (T-statistic) "+str(t_stat_JRA55_an)+", (P-value) "+str(p_val_JRA55_an)+", (Lag1 autocorrelation) "+str(lag1_JRA55_an)+", (Effective sample size) "+str(n_eff_JRA55_an))
    print("MERRA-2 analysis: (T-statistic) "+str(t_stat_MERRA2_an)+", (P-value) "+str(p_val_MERRA2_an)+", (Lag1 autocorrelation) "+str(lag1_MERRA2_an)+", (Effective sample size) "+str(n_eff_MERRA2_an))
    print("NOAA 20CRv3 analysis: (T-statistic) "+str(t_stat_NOAA_an)+", (P-value) "+str(p_val_NOAA_an)+", (Lag1 autocorrelation) "+str(lag1_NOAA_an)+", (Effective sample size) "+str(n_eff_NOAA_an))

    mer_wind_NHC_fg_ERA5_recon_diff = np.mean(abs(mean_ERA5_fg_mer_wind_NHC)-abs(mean_radiosondes_mer_wind_NHC))
    mer_wind_NHC_an_ERA5_recon_diff = np.mean(abs(mean_ERA5_an_mer_wind_NHC)-abs(mean_radiosondes_mer_wind_NHC))
    mer_wind_NHC_an_JRA3Q_recon_diff = np.mean(abs(mean_JRA3Q_an_mer_wind_NHC)-abs(mean_radiosondes_mer_wind_NHC))
    mer_wind_NHC_an_JRA55_recon_diff = np.mean(abs(mean_JRA55_an_mer_wind_NHC)-abs(mean_radiosondes_mer_wind_NHC[:-1]))
    mer_wind_NHC_an_MERRA2_recon_diff = np.mean(abs(mean_MERRA2_an_mer_wind_NHC)-abs(mean_radiosondes_mer_wind_NHC))
    mer_wind_NHC_an_NOAA_recon_diff = np.mean(abs(mean_NOAA_an_mer_wind_NHC)-abs(mean_radiosondes_mer_wind_NHC[:-9]))

    meridional_wind_NHC_fg_ERA5_reconstructed_difference[k] = mer_wind_NHC_fg_ERA5_recon_diff
    meridional_wind_NHC_an_ERA5_reconstructed_difference[k] = mer_wind_NHC_an_ERA5_recon_diff
    meridional_wind_NHC_an_JRA3Q_reconstructed_difference[k] = mer_wind_NHC_an_JRA3Q_recon_diff
    meridional_wind_NHC_an_JRA55_reconstructed_difference[k] = mer_wind_NHC_an_JRA55_recon_diff
    meridional_wind_NHC_an_MERRA2_reconstructed_difference[k] = mer_wind_NHC_an_MERRA2_recon_diff
    meridional_wind_NHC_an_NOAA_reconstructed_difference[k] = mer_wind_NHC_an_NOAA_recon_diff

    mer_wind_NHC_fg_ERA5_recon_se_diff = np.std(mean_ERA5_fg_mer_wind_NHC-mean_radiosondes_mer_wind_NHC, ddof=1) / np.sqrt(len(years))
    mer_wind_NHC_an_ERA5_recon_se_diff = np.std(mean_ERA5_an_mer_wind_NHC-mean_radiosondes_mer_wind_NHC, ddof=1) / np.sqrt(len(years))
    mer_wind_NHC_an_JRA3Q_recon_se_diff = np.std(mean_JRA3Q_an_mer_wind_NHC-mean_radiosondes_mer_wind_NHC, ddof=1) / np.sqrt(len(years))
    mer_wind_NHC_an_JRA55_recon_se_diff = np.std(mean_JRA55_an_mer_wind_NHC-mean_radiosondes_mer_wind_NHC[:-1], ddof=1) / np.sqrt(len(years)-1)
    mer_wind_NHC_an_MERRA2_recon_se_diff = np.std(mean_MERRA2_an_mer_wind_NHC-mean_radiosondes_mer_wind_NHC, ddof=1) / np.sqrt(len(years))
    mer_wind_NHC_an_NOAA_recon_se_diff = np.std(mean_NOAA_an_mer_wind_NHC-mean_radiosondes_mer_wind_NHC[:-9], ddof=1) / np.sqrt(len(years)-9)

    t_value_ERA5_fg = stats.t.ppf(0.975, (len(years) - 1))
    t_value_ERA5_an = stats.t.ppf(0.975, (len(years) - 1))
    t_value_JRA3Q_an = stats.t.ppf(0.975, (len(years) - 1))
    t_value_JRA55_an = stats.t.ppf(0.975, (len(years)-1 - 1))
    t_value_MERRA2_an = stats.t.ppf(0.975, (len(years) - 1))
    t_value_NOAA_an = stats.t.ppf(0.975, (len(years)-9 - 1))

    meridional_wind_NHC_fg_ERA5_recon_test[k] = t_value_ERA5_fg*mer_wind_NHC_fg_ERA5_recon_se_diff
    meridional_wind_NHC_an_ERA5_recon_test[k] = t_value_ERA5_an*mer_wind_NHC_an_ERA5_recon_se_diff
    meridional_wind_NHC_an_JRA3Q_recon_test[k] = t_value_JRA3Q_an*mer_wind_NHC_an_JRA3Q_recon_se_diff
    meridional_wind_NHC_an_JRA55_recon_test[k] = t_value_JRA55_an*mer_wind_NHC_an_JRA55_recon_se_diff
    meridional_wind_NHC_an_MERRA2_recon_test[k] = t_value_MERRA2_an*mer_wind_NHC_an_MERRA2_recon_se_diff
    meridional_wind_NHC_an_NOAA_recon_test[k] = t_value_NOAA_an*mer_wind_NHC_an_NOAA_recon_se_diff

    print(meridional_wind_NHC_an_ERA5_reconstructed_difference[k], t_value_ERA5_an, mer_wind_NHC_an_ERA5_recon_se_diff, meridional_wind_NHC_an_ERA5_recon_test[k])

mer_wind_NHC_fg_ERA5_reconstructed_difference_test = [meridional_wind_NHC_fg_ERA5_reconstructed_difference - (meridional_wind_NHC_fg_ERA5_reconstructed_difference - meridional_wind_NHC_fg_ERA5_recon_test), (meridional_wind_NHC_fg_ERA5_reconstructed_difference + meridional_wind_NHC_fg_ERA5_recon_test) - meridional_wind_NHC_fg_ERA5_reconstructed_difference]
mer_wind_NHC_an_ERA5_reconstructed_difference_test = [meridional_wind_NHC_an_ERA5_reconstructed_difference - (meridional_wind_NHC_an_ERA5_reconstructed_difference - meridional_wind_NHC_an_ERA5_recon_test), (meridional_wind_NHC_an_ERA5_reconstructed_difference + meridional_wind_NHC_an_ERA5_recon_test) - meridional_wind_NHC_an_ERA5_reconstructed_difference]
mer_wind_NHC_an_JRA3Q_reconstructed_difference_test = [meridional_wind_NHC_an_JRA3Q_reconstructed_difference - (meridional_wind_NHC_an_JRA3Q_reconstructed_difference - meridional_wind_NHC_an_JRA3Q_recon_test), (meridional_wind_NHC_an_JRA3Q_reconstructed_difference + meridional_wind_NHC_an_JRA3Q_recon_test) - meridional_wind_NHC_an_JRA3Q_reconstructed_difference]
mer_wind_NHC_an_JRA55_reconstructed_difference_test = [meridional_wind_NHC_an_JRA55_reconstructed_difference - (meridional_wind_NHC_an_JRA55_reconstructed_difference - meridional_wind_NHC_an_JRA55_recon_test), (meridional_wind_NHC_an_JRA55_reconstructed_difference + meridional_wind_NHC_an_JRA55_recon_test) - meridional_wind_NHC_an_JRA55_reconstructed_difference]
mer_wind_NHC_an_MERRA2_reconstructed_difference_test = [meridional_wind_NHC_an_MERRA2_reconstructed_difference - (meridional_wind_NHC_an_MERRA2_reconstructed_difference - meridional_wind_NHC_an_MERRA2_recon_test), (meridional_wind_NHC_an_MERRA2_reconstructed_difference + meridional_wind_NHC_an_MERRA2_recon_test) - meridional_wind_NHC_an_MERRA2_reconstructed_difference]
mer_wind_NHC_an_NOAA_reconstructed_difference_test = [meridional_wind_NHC_an_NOAA_reconstructed_difference - (meridional_wind_NHC_an_NOAA_reconstructed_difference - meridional_wind_NHC_an_NOAA_recon_test), (meridional_wind_NHC_an_NOAA_reconstructed_difference + meridional_wind_NHC_an_NOAA_recon_test) - meridional_wind_NHC_an_NOAA_reconstructed_difference]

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
sub_plot.legend(loc="best", framealpha=0.95)
axis_x = "Meridional wind [m/s]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
#sub_plot.set_xlim(round(_min-0.7, 0), round(_max+0.7, 0))
sub_plot.set_xlim(-1.4, 0.8)
sub_plot.set_ylim(1000, 50)
#sub_plot.set_yscale('log')
#sub_plot.set_ylim([_min, _max])
#sub_plot.set_xticks(np.linspace(round(_min-0.7, 0), round(_max+0.7, 0), int(round(_max+0.7, 0)-round(_min-0.7, 0))+1))
#sub_plot.set_xticks(np.linspace(round(_min-0.7, 0), round(_max+0.7, 0), int(5.*(round(_max+0.7, 0)-round(_min-0.7, 0)))+1), minor=True)
sub_plot.set_xticks(np.linspace(-1.2, 0.8, 6))
sub_plot.set_xticks(np.linspace(-1.4, 0.8, 23), minor=True)
#sub_plot.set_xticks(np.linspace(_min, _max, 11))
#sub_plot.set_xticks(np.linspace(_min, _max, 21), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
#sub_plot.set_yticks(np.linspace(_min, _max, 11))
#sub_plot.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
#sub_plot.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
#sub_plot.set_yticklabels([1000, ' ', ' ', 700, ' ', ' ', 400, ' ', ' ', 100])
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
title = r"NHC-averaged $[v]$"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_analysis_1980_2024_NHC_original_space.pdf", dpi=300)

plt.figure(figsize=fig_size_3)
sub_plot = plt.subplot()
_min = min(np.nanmin(meridional_wind_ERA5_fg_1980_2024_original_NHC_averaged), np.nanmin(meridional_wind_ERA5_an_1980_2024_original_NHC_averaged))
_max = max(np.nanmax(meridional_wind_ERA5_fg_1980_2024_original_NHC_averaged), np.nanmax(meridional_wind_ERA5_an_1980_2024_original_NHC_averaged))
print(_min, _max)
plt.plot(meridional_wind_ERA5_fg_1980_2024_original_NHC_averaged, grid_levels, color='C9', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='ERA5 bg.')
plt.plot(meridional_wind_ERA5_an_1980_2024_original_NHC_averaged, grid_levels, color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='ERA5 an.')
sub_plot.axvline(c='k', zorder=-1)
sub_plot.legend(loc="best", framealpha=0.95)
axis_x = "Meridional wind [m/s]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
#sub_plot.set_xlim(round(_min-0.7, 0), round(_max+0.7, 0))
sub_plot.set_xlim(-1.4, 0.8)
sub_plot.set_ylim(1000, 50)
#sub_plot.set_yscale('log')
#sub_plot.set_ylim([_min, _max])
#sub_plot.set_xticks(np.linspace(round(_min-0.7, 0), round(_max+0.7, 0), int(round(_max+0.7, 0)-round(_min-0.7, 0))+1))
#sub_plot.set_xticks(np.linspace(round(_min-0.7, 0), round(_max+0.7, 0), int(5.*(round(_max+0.7, 0)-round(_min-0.7, 0)))+1), minor=True)
sub_plot.set_xticks(np.linspace(-1.2, 0.8, 6))
sub_plot.set_xticks(np.linspace(-1.4, 0.8, 23), minor=True)
#sub_plot.set_xticks(np.linspace(_min, _max, 11))
#sub_plot.set_xticks(np.linspace(_min, _max, 21), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
#sub_plot.set_yticks(np.linspace(_min, _max, 11))
#sub_plot.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
#sub_plot.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
#sub_plot.set_yticklabels([1000, ' ', ' ', 700, ' ', ' ', 400, ' ', ' ', 100])
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
title = r"NHC-averaged $[v]$"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_analysis_1980_2024_NHC_original_space.pdf", dpi=300)

grid_levels_NOAA = np.array([grid_levels[k]+12.5 if grid_levels[k] > 100. else grid_levels[k]+7.5 for k in range(len(grid_levels))])
grid_levels_MERRA2 = np.array([grid_levels[k]+7.5 if grid_levels[k] > 100. else grid_levels[k]+4.5 for k in range(len(grid_levels))])
grid_levels_JRA55 = np.array([grid_levels[k]-12.5 if grid_levels[k] > 100. else grid_levels[k]-7.5 for k in range(len(grid_levels))])
grid_levels_JRA3Q = np.array([grid_levels[k]-7.5 if grid_levels[k] > 100. else grid_levels[k]-4.5 for k in range(len(grid_levels))])
grid_levels_ERA5 = np.array([grid_levels[k]-2.5 if grid_levels[k] > 100. else grid_levels[k]-1.5 for k in range(len(grid_levels))])
grid_levels_radiosondes = np.array([grid_levels[k]+2.5 if grid_levels[k] > 100. else grid_levels[k]+1.5 for k in range(len(grid_levels))])
grid_levels_ERA5_fg = np.array([grid_levels[k]-7.5 if grid_levels[k] > 100. else grid_levels[k]-4.5 for k in range(len(grid_levels))])
grid_levels_ERA5_fgdep = np.array([grid_levels[k]-7.5 if grid_levels[k] > 100. else grid_levels[k]-4.5 for k in range(len(grid_levels))])
grid_levels_ERA5_andep = np.array([grid_levels[k]-2.5 if grid_levels[k] > 100. else grid_levels[k]-1.5 for k in range(len(grid_levels))])
grid_levels_ERA5_ai = np.array([grid_levels[k]-2.5 if grid_levels[k] > 100. else grid_levels[k]-1.5 for k in range(len(grid_levels))])

mer_wind_NHC_NOAA_min = np.array([meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged[k]-meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_std[k] for k in range(len(grid_levels))])
mer_wind_NHC_MERRA2_min = np.array([meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged[k]-meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_std[k] for k in range(len(grid_levels))])
mer_wind_NHC_JRA55_min = np.array([meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged[k]-meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_std[k] for k in range(len(grid_levels))])
mer_wind_NHC_JRA3Q_min = np.array([meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged[k]-meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_std[k] for k in range(len(grid_levels))])
mer_wind_NHC_ERA5_min = np.array([meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged[k]-meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_std[k] for k in range(len(grid_levels))])
mer_wind_NHC_radiosondes_min = np.array([meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged[k]-meridional_wind_radiosondes_1980_2024_reconstructed_NHC_std[k] for k in range(len(grid_levels))])
mer_wind_NHC_radiosondes_2015_min = np.array([meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged[k]-meridional_wind_radiosondes_1980_2015_reconstructed_NHC_std[k] for k in range(len(grid_levels))])
mer_wind_NHC_ERA5_fg_min = np.array([meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged[k]-meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_std[k] for k in range(len(grid_levels))])
mer_wind_NHC_ERA5_fgdep_min = np.array([meridional_wind_ERA5_fgdep_1980_2024_reconstructed_NHC_mean[k]-meridional_wind_ERA5_fgdep_1980_2024_reconstructed_NHC_std[k] for k in range(len(grid_levels))])
mer_wind_NHC_ERA5_andep_min = np.array([meridional_wind_ERA5_andep_1980_2024_reconstructed_NHC_mean[k]-meridional_wind_ERA5_andep_1980_2024_reconstructed_NHC_std[k] for k in range(len(grid_levels))])
mer_wind_NHC_ERA5_ai_min = np.array([meridional_wind_ERA5_ai_1980_2024_reconstructed_NHC_mean[k]-meridional_wind_ERA5_ai_1980_2024_reconstructed_NHC_std[k] for k in range(len(grid_levels))])

mer_wind_NHC_NOAA_max = np.array([meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged[k]+meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_std[k] for k in range(len(grid_levels))])
mer_wind_NHC_MERRA2_max = np.array([meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged[k]+meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_std[k] for k in range(len(grid_levels))])
mer_wind_NHC_JRA55_max = np.array([meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged[k]+meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_std[k] for k in range(len(grid_levels))])
mer_wind_NHC_JRA3Q_max = np.array([meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged[k]+meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_std[k] for k in range(len(grid_levels))])
mer_wind_NHC_ERA5_max = np.array([meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged[k]+meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_std[k] for k in range(len(grid_levels))])
mer_wind_NHC_radiosondes_max = np.array([meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged[k]+meridional_wind_radiosondes_1980_2024_reconstructed_NHC_std[k] for k in range(len(grid_levels))])
mer_wind_NHC_radiosondes_2015_max = np.array([meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged[k]+meridional_wind_radiosondes_1980_2015_reconstructed_NHC_std[k] for k in range(len(grid_levels))])
mer_wind_NHC_ERA5_fg_max = np.array([meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged[k]+meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_std[k] for k in range(len(grid_levels))])
mer_wind_NHC_ERA5_fgdep_max = np.array([meridional_wind_ERA5_fgdep_1980_2024_reconstructed_NHC_mean[k]+meridional_wind_ERA5_fgdep_1980_2024_reconstructed_NHC_std[k] for k in range(len(grid_levels))])
mer_wind_NHC_ERA5_andep_max = np.array([meridional_wind_ERA5_andep_1980_2024_reconstructed_NHC_mean[k]+meridional_wind_ERA5_andep_1980_2024_reconstructed_NHC_std[k] for k in range(len(grid_levels))])
mer_wind_NHC_ERA5_ai_max = np.array([meridional_wind_ERA5_ai_1980_2024_reconstructed_NHC_mean[k]+meridional_wind_ERA5_ai_1980_2024_reconstructed_NHC_std[k] for k in range(len(grid_levels))])

intervals_NOAA = list(zip(grid_levels_NOAA, mer_wind_NHC_NOAA_min, mer_wind_NHC_NOAA_max))
intervals_MERRA2 = list(zip(grid_levels_MERRA2, mer_wind_NHC_MERRA2_min, mer_wind_NHC_MERRA2_max))
intervals_JRA55 = list(zip(grid_levels_JRA55, mer_wind_NHC_JRA55_min, mer_wind_NHC_JRA55_max))
intervals_JRA3Q = list(zip(grid_levels_JRA3Q, mer_wind_NHC_JRA3Q_min, mer_wind_NHC_JRA3Q_max))
intervals_ERA5 = list(zip(grid_levels_ERA5, mer_wind_NHC_ERA5_min, mer_wind_NHC_ERA5_max))
intervals_radiosondes = list(zip(grid_levels_radiosondes, mer_wind_NHC_radiosondes_min, mer_wind_NHC_radiosondes_max))
intervals_radiosondes_2015 = list(zip(grid_levels_radiosondes, mer_wind_NHC_radiosondes_2015_min, mer_wind_NHC_radiosondes_2015_max))
intervals_ERA5_fg = list(zip(grid_levels_ERA5_fg, mer_wind_NHC_ERA5_fg_min, mer_wind_NHC_ERA5_fg_max))
intervals_ERA5_fgdep = list(zip(grid_levels_ERA5_fgdep, mer_wind_NHC_ERA5_fgdep_min, mer_wind_NHC_ERA5_fgdep_max))
intervals_ERA5_andep = list(zip(grid_levels_ERA5_andep, mer_wind_NHC_ERA5_andep_min, mer_wind_NHC_ERA5_andep_max))
intervals_ERA5_ai = list(zip(grid_levels_ERA5_ai, mer_wind_NHC_ERA5_ai_min, mer_wind_NHC_ERA5_ai_max))

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = min(np.nanmin(meridional_wind_ERA5_an_1980_2024_original_NHC_averaged), np.nanmin(meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged), np.nanmin(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged))
_max = max(np.nanmax(meridional_wind_ERA5_an_1980_2024_original_NHC_averaged), np.nanmax(meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged), np.nanmax(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged))
print(_min, _max)
#plt.plot(meridional_wind_ERA5_an_1980_2024_original_NHC_averaged, grid_levels, color='C7', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='ERA5 original')
plt.errorbar(meridional_wind_ERA5_an_1980_2024_original_NHC_averaged, grid_levels, xerr=None, fmt='o', color='C7', linestyle='-', linewidth=2, markersize=6, alpha=0.95, barsabove=True, clip_on=False, zorder=10, label='ERA5 original')
#plt.plot(meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged, grid_levels, color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label=u'MAE reconstruction\nfrom ERA5')
#for y, x1, x2 in intervals_ERA5:
#    plt.hlines(y, x1, x2, color='k', linestyle='-', linewidth=1., alpha=0.95, clip_on=False, zorder=11)
#    plt.hlines(y, x1, x2, color='C0', linestyle='-', linewidth=0.5, alpha=0.95, clip_on=False, zorder=11)
plt.errorbar(meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged, grid_levels, xerr=meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_std, fmt='o', color='C0', linestyle='-', linewidth=2, markersize=6, elinewidth=1, capsize=4, capthick=1.5, alpha=0.95, ecolor='C0', barsabove=True, clip_on=False, zorder=10, label=u'MAE reconstruction\nfrom ERA5')
#plt.plot(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged, grid_levels, color='C1', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label=u'MAE reconstruction\nfrom observations')
#for y, x1, x2 in intervals_radiosondes:
#    plt.hlines(y, x1, x2, color='k', linestyle='-', linewidth=1., alpha=0.95, clip_on=False, zorder=11)
#    plt.hlines(y, x1, x2, color='C1', linestyle='-', linewidth=0.5, alpha=0.95, clip_on=False, zorder=11)
plt.errorbar(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged, grid_levels, xerr=meridional_wind_radiosondes_1980_2024_reconstructed_NHC_std, fmt='o', color='C1', linestyle='-', linewidth=2, markersize=6, elinewidth=1, capsize=4, capthick=1.5, alpha=0.95, ecolor='C1', barsabove=True, clip_on=False, zorder=10, label=u'MAE reconstruction\nfrom observations')
sub_plot.axvline(c='k', zorder=-1)
sub_plot.legend(loc="best", framealpha=0.95)
axis_x = "Meridional wind [m/s]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
#sub_plot.set_xlim(round(_min-0.7, 0), round(_max+0.7, 0))
sub_plot.set_xlim(-1.4, 0.8)
sub_plot.set_ylim(1000, 50)
#sub_plot.set_yscale('log')
#sub_plot.set_ylim([_min, _max])
#sub_plot.set_xticks(np.linspace(round(_min-0.7, 0), round(_max+0.7, 0), int(round(_max+0.7, 0)-round(_min-0.7, 0))+1))
#sub_plot.set_xticks(np.linspace(round(_min-0.7, 0), round(_max+0.7, 0), int(5.*(round(_max+0.7, 0)-round(_min-0.7, 0)))+1), minor=True)
sub_plot.set_xticks(np.linspace(-1.2, 0.8, 6))
sub_plot.set_xticks(np.linspace(-1.4, 0.8, 23), minor=True)
#sub_plot.set_xticks(np.linspace(_min, _max, 11))
#sub_plot.set_xticks(np.linspace(_min, _max, 21), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
#sub_plot.set_yticks(np.linspace(_min, _max, 11))
#sub_plot.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
#sub_plot.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
#sub_plot.set_yticklabels([1000, ' ', ' ', 700, ' ', ' ', 400, ' ', ' ', 100])
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
title = r"NHC-averaged $[v]$"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_background_analysis_observations_1980_2024_NHC_reconstructed_original_space.pdf", dpi=300)

plt.figure(figsize=fig_size_3)
sub_plot = plt.subplot()
_min = min(np.nanmin(meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged), np.nanmin(meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged), np.nanmin(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged))
_max = max(np.nanmax(meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged), np.nanmax(meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged), np.nanmax(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged))
print(_min, _max)
#plt.plot(meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged, grid_levels, color='C9', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='ERA5 bg.')
#for y, x1, x2 in intervals_ERA5_fg:
#    plt.hlines(y, x1, x2, color='k', linestyle='-', linewidth=1., alpha=0.95, clip_on=False, zorder=11)
#    plt.hlines(y, x1, x2, color='C9', linestyle='-', linewidth=0.5, alpha=0.95, clip_on=False, zorder=11)
plt.errorbar(meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged, grid_levels, xerr=meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_std, fmt='o', color='C9', linestyle='-', linewidth=2, markersize=6, elinewidth=1, capsize=4, capthick=1.5, alpha=0.95, ecolor='C9', barsabove=True, clip_on=False, zorder=10, label='ERA5 bg.')
#plt.plot(meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged, grid_levels, color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='ERA5 an.')
#for y, x1, x2 in intervals_ERA5:
#    plt.hlines(y, x1, x2, color='k', linestyle='-', linewidth=1., alpha=0.95, clip_on=False, zorder=11)
#    plt.hlines(y, x1, x2, color='C0', linestyle='-', linewidth=0.5, alpha=0.95, clip_on=False, zorder=11)
plt.errorbar(meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged, grid_levels, xerr=meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_std, fmt='o', color='C0', linestyle='-', linewidth=2, markersize=6, elinewidth=1, capsize=4, capthick=1.5, alpha=0.95, ecolor='C0', barsabove=True, clip_on=False, zorder=10, label='ERA5 an.')
#plt.plot(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged, grid_levels, color='C1', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='obs.')
#for y, x1, x2 in intervals_radiosondes:
#    plt.hlines(y, x1, x2, color='k', linestyle='-', linewidth=1., alpha=0.95, clip_on=False, zorder=11)
#    plt.hlines(y, x1, x2, color='C1', linestyle='-', linewidth=0.5, alpha=0.95, clip_on=False, zorder=11)
plt.errorbar(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged, grid_levels, xerr=meridional_wind_radiosondes_1980_2024_reconstructed_NHC_std, fmt='o', color='C1', linestyle='-', linewidth=2, markersize=6, elinewidth=1, capsize=4, capthick=1.5, alpha=0.95, ecolor='C1', barsabove=True, clip_on=False, zorder=10, label='obs.')
sub_plot.axvline(c='k', zorder=-1)
sub_plot.legend(loc="best", framealpha=0.95)
axis_x = "Meridional wind [m/s]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
#sub_plot.set_xlim(round(_min-0.7, 0), round(_max+0.7, 0))
sub_plot.set_xlim(-1.4, 0.8)
sub_plot.set_ylim(1000, 50)
#sub_plot.set_yscale('log')
#sub_plot.set_ylim([_min, _max])
#sub_plot.set_xticks(np.linspace(round(_min-0.7, 0), round(_max+0.7, 0), int(round(_max+0.7, 0)-round(_min-0.7, 0))+1))
#sub_plot.set_xticks(np.linspace(round(_min-0.7, 0), round(_max+0.7, 0), int(5.*(round(_max+0.7, 0)-round(_min-0.7, 0)))+1), minor=True)
sub_plot.set_xticks(np.linspace(-1.2, 0.8, 6))
sub_plot.set_xticks(np.linspace(-1.4, 0.8, 23), minor=True)
#sub_plot.set_xticks(np.linspace(_min, _max, 11))
#sub_plot.set_xticks(np.linspace(_min, _max, 21), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
#sub_plot.set_yticks(np.linspace(_min, _max, 11))
#sub_plot.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
#sub_plot.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
#sub_plot.set_yticklabels([1000, ' ', ' ', 700, ' ', ' ', 400, ' ', ' ', 100])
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
#plt.plot(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged-meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged, grid_levels, color='C9', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='bg. dep.')
#plt.errorbar(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged-meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged, grid_levels, xerr=meridional_wind_radiosondes_1980_2024_reconstructed_NHC_std+meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_std, fmt='none', elinewidth=1.5, capsize=4, capthick=1.5, alpha=0.8, ecolor='C9', clip_on=False, zorder=10)
#plt.plot(meridional_wind_ERA5_fgdep_1980_2024_reconstructed_NHC_mean, grid_levels, color='C9', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='bg. dep.')
#for y, x1, x2 in intervals_ERA5_fgdep:
#    plt.hlines(y, x1, x2, color='k', linestyle='-', linewidth=1., alpha=0.95, clip_on=False, zorder=11)
#    plt.hlines(y, x1, x2, color='C9', linestyle='-', linewidth=0.5, alpha=0.95, clip_on=False, zorder=11)
plt.errorbar(meridional_wind_ERA5_fgdep_1980_2024_reconstructed_NHC_mean, grid_levels, xerr=meridional_wind_ERA5_fgdep_1980_2024_reconstructed_NHC_std, fmt='o', color='C9', linestyle='-', linewidth=2, markersize=6, elinewidth=1, capsize=4, capthick=1.5, alpha=0.95, ecolor='C9', barsabove=True, clip_on=False, zorder=10, label='bg. dep.')
#plt.plot(meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged-meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged, grid_levels, color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='an. inc.')
#plt.errorbar(meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged-meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged, grid_levels, xerr=meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_std+meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_std, fmt='none', elinewidth=1.5, capsize=4, capthick=1.5, alpha=0.8, ecolor='C0', clip_on=False, zorder=10)
#plt.plot(meridional_wind_ERA5_ai_1980_2024_reconstructed_NHC_mean, grid_levels, color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='an. inc.')
#for y, x1, x2 in intervals_ERA5_ai:
#    plt.hlines(y, x1, x2, color='k', linestyle='-', linewidth=1., alpha=0.95, clip_on=False, zorder=11)
#    plt.hlines(y, x1, x2, color='C0', linestyle='-', linewidth=0.5, alpha=0.95, clip_on=False, zorder=11)
plt.errorbar(meridional_wind_ERA5_ai_1980_2024_reconstructed_NHC_mean, grid_levels, xerr=meridional_wind_ERA5_ai_1980_2024_reconstructed_NHC_std, fmt='o', color='C0', linestyle='-', linewidth=2, markersize=6, elinewidth=1, capsize=4, capthick=1.5, alpha=0.95, ecolor='C0', barsabove=True, clip_on=False, zorder=10, label='an. inc.')
#plt.plot(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged, grid_levels, color='C1', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='observations')
sub_plot.axvline(c='k', zorder=-1)
sub_plot.legend(loc="best", framealpha=0.95).set_zorder(100)
axis_x = "Meridional wind [m/s]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
#sub_plot.set_xlim(round(_min-0.7, 0), round(_max+0.7, 0))
#sub_plot.set_xlim(-0.16, 0.16)
sub_plot.set_xlim(-0.12, 0.24)
sub_plot.set_ylim(1000, 50)
#sub_plot.set_yscale('log')
#sub_plot.set_ylim([_min, _max])
#sub_plot.set_xticks(np.linspace(round(_min-0.7, 0), round(_max+0.7, 0), int(round(_max+0.7, 0)-round(_min-0.7, 0))+1))
#sub_plot.set_xticks(np.linspace(round(_min-0.7, 0), round(_max+0.7, 0), int(5.*(round(_max+0.7, 0)-round(_min-0.7, 0)))+1), minor=True)
#sub_plot.set_xticks(np.linspace(-0.1, 0.1, 3))
sub_plot.set_xticks(np.linspace(-0.1, 0.2, 4))
#sub_plot.set_xticks(np.linspace(-0.16, 0.16, 17), minor=True)
sub_plot.set_xticks(np.linspace(-0.12, 0.24, 19), minor=True)
#sub_plot.set_xticks(np.linspace(_min, _max, 11))
#sub_plot.set_xticks(np.linspace(_min, _max, 21), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
#sub_plot.set_yticks(np.linspace(_min, _max, 11))
#sub_plot.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
#sub_plot.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
#sub_plot.set_yticklabels([1000, ' ', ' ', 700, ' ', ' ', 400, ' ', ' ', 100])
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
#plt.plot(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged-meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged, grid_levels, color='C9', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='bg. dep.')
#plt.errorbar(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged-meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged, grid_levels, xerr=meridional_wind_radiosondes_1980_2024_reconstructed_NHC_std+meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_std, fmt='none', elinewidth=1.5, capsize=4, capthick=1.5, alpha=0.8, ecolor='C9', clip_on=False, zorder=10)
#plt.plot(meridional_wind_ERA5_fgdep_1980_2024_reconstructed_NHC_mean, grid_levels, color='C9', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='bg. dep.')
#for y, x1, x2 in intervals_ERA5_fgdep:
#    plt.hlines(y, x1, x2, color='k', linestyle='-', linewidth=1., alpha=0.95, clip_on=False, zorder=11)
#    plt.hlines(y, x1, x2, color='C9', linestyle='-', linewidth=0.5, alpha=0.95, clip_on=False, zorder=11)
plt.errorbar(meridional_wind_ERA5_fgdep_1980_2024_reconstructed_NHC_mean, grid_levels, xerr=meridional_wind_ERA5_fgdep_1980_2024_reconstructed_NHC_std, fmt='o', color='C9', linestyle='-', linewidth=2, markersize=6, elinewidth=1, capsize=4, capthick=1.5, alpha=0.95, ecolor='C9', barsabove=True, clip_on=False, zorder=10, label='bg. dep.')
#plt.plot(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged-meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged, grid_levels, color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='an. dep.')
#plt.errorbar(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged-meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged, grid_levels, xerr=meridional_wind_radiosondes_1980_2024_reconstructed_NHC_std+meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_std, fmt='none', elinewidth=1.5, capsize=4, capthick=1.5, alpha=0.8, ecolor='C0', clip_on=False, zorder=10)
#plt.plot(meridional_wind_ERA5_andep_1980_2024_reconstructed_NHC_mean, grid_levels, color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='an. dep.')
#for y, x1, x2 in intervals_ERA5_andep:
#    plt.hlines(y, x1, x2, color='k', linestyle='-', linewidth=1., alpha=0.95, clip_on=False, zorder=11)
#    plt.hlines(y, x1, x2, color='C0', linestyle='-', linewidth=0.5, alpha=0.95, clip_on=False, zorder=11)
plt.errorbar(meridional_wind_ERA5_andep_1980_2024_reconstructed_NHC_mean, grid_levels, xerr=meridional_wind_ERA5_andep_1980_2024_reconstructed_NHC_std, fmt='o', color='C0', linestyle='-', linewidth=2, markersize=6, elinewidth=1, capsize=4, capthick=1.5, alpha=0.95, ecolor='C0', barsabove=True, clip_on=False, zorder=10, label='an. dep.')
#plt.plot(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged, grid_levels, color='C1', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='observations')
sub_plot.axvline(c='k', zorder=-1)
sub_plot.legend(loc="best", framealpha=0.95).set_zorder(100)
axis_x = "Meridional wind [m/s]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
#sub_plot.set_xlim(round(_min-0.7, 0), round(_max+0.7, 0))
#sub_plot.set_xlim(-0.16, 0.16)
sub_plot.set_xlim(-0.12, 0.24)
sub_plot.set_ylim(1000, 50)
#sub_plot.set_yscale('log')
#sub_plot.set_ylim([_min, _max])
#sub_plot.set_xticks(np.linspace(round(_min-0.7, 0), round(_max+0.7, 0), int(round(_max+0.7, 0)-round(_min-0.7, 0))+1))
#sub_plot.set_xticks(np.linspace(round(_min-0.7, 0), round(_max+0.7, 0), int(5.*(round(_max+0.7, 0)-round(_min-0.7, 0)))+1), minor=True)
#sub_plot.set_xticks(np.linspace(-0.1, 0.1, 3))
sub_plot.set_xticks(np.linspace(-0.1, 0.2, 4))
#sub_plot.set_xticks(np.linspace(-0.16, 0.16, 17), minor=True)
sub_plot.set_xticks(np.linspace(-0.12, 0.24, 19), minor=True)
#sub_plot.set_xticks(np.linspace(_min, _max, 11))
#sub_plot.set_xticks(np.linspace(_min, _max, 21), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
#sub_plot.set_yticks(np.linspace(_min, _max, 11))
#sub_plot.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
#sub_plot.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
#sub_plot.set_yticklabels([1000, ' ', ' ', 700, ' ', ' ', 400, ' ', ' ', 100])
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
#plt.plot(meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged, grid_levels, color='C6', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='MERRA-2')
#for y, x1, x2 in intervals_MERRA2:
#    plt.hlines(y, x1, x2, color='k', linestyle='-', linewidth=1., alpha=0.95, clip_on=False, zorder=11)
#    plt.hlines(y, x1, x2, color='w', linestyle='-', linewidth=0.5, alpha=1., clip_on=False, zorder=11)
#    plt.hlines(y, x1, x2, color='C6', linestyle=':', linewidth=0.5, alpha=0.95, clip_on=False, zorder=11)
plt.plot(meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged, grid_levels, color='C6', linestyle=':', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='MERRA-2')
#plt.fill_betweenx(grid_levels, meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged-meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_std, meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged+meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_std, facecolor='C6', linestyle='-', linewidth=2, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.075)
#plt.fill_betweenx(grid_levels, meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged-meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_std, meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged+meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_std, facecolor='none', edgecolor='C6', linestyle=':', linewidth=0.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.8)
#plt.errorbar(meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged, grid_levels, xerr=meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_std, fmt='none', elinewidth=1.5, capsize=4, capthick=1.5, alpha=0.8, ecolor='C6', clip_on=False, zorder=10)
#plt.plot(meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged, grid_levels, color='C5', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='JRA-55')
#for y, x1, x2 in intervals_JRA55:
#    plt.hlines(y, x1, x2, color='k', linestyle='-', linewidth=1., alpha=0.95, clip_on=False, zorder=11)
#    plt.hlines(y, x1, x2, color='w', linestyle='-', linewidth=0.5, alpha=1., clip_on=False, zorder=11)
#    plt.hlines(y, x1, x2, color='C5', linestyle='--', linewidth=0.5, alpha=0.95, clip_on=False, zorder=11)
plt.plot(meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged, grid_levels, color='C5', linestyle='--', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label=r'$^*$JRA-55')
#plt.fill_betweenx(grid_levels, meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged-meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_std, meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged+meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_std, facecolor='C5', linestyle='-', linewidth=2, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.1)
#plt.fill_betweenx(grid_levels, meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged-meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_std, meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged+meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_std, facecolor='none', edgecolor='C5', linestyle='--', linewidth=0.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.8)
#plt.errorbar(meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged, grid_levels, xerr=meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_std, fmt='none', elinewidth=1.5, capsize=4, capthick=1.5, alpha=0.8, ecolor='C5', clip_on=False, zorder=10)
#plt.plot(meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged, grid_levels, color='C3', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='JRA-3Q')
#for y, x1, x2 in intervals_JRA3Q:
#    plt.hlines(y, x1, x2, color='k', linestyle='-', linewidth=1., alpha=0.95, clip_on=False, zorder=11)
#    plt.hlines(y, x1, x2, color='w', linestyle='-', linewidth=0.5, alpha=1., clip_on=False, zorder=11)
#    plt.hlines(y, x1, x2, color='C3', linestyle='--', linewidth=0.5, alpha=0.95, clip_on=False, zorder=11)
plt.plot(meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged, grid_levels, color='C3', linestyle='--', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='JRA-3Q')
#plt.fill_betweenx(grid_levels, meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged-meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_std, meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged+meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_std, facecolor='C3', linestyle='-', linewidth=2, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.125)
#plt.fill_betweenx(grid_levels, meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged-meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_std, meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged+meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_std, facecolor='none', edgecolor='C3', linestyle='--', linewidth=0.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.8)
#plt.errorbar(meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged, grid_levels, xerr=meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_std, fmt='none', elinewidth=1.5, capsize=4, capthick=1.5, alpha=0.8, ecolor='C3', clip_on=False, zorder=10)
#plt.plot(meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged, grid_levels, color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='ERA5')
#for y, x1, x2 in intervals_ERA5:
#    plt.hlines(y, x1, x2, color='k', linestyle='-', linewidth=1., alpha=0.95, clip_on=False, zorder=11)
#    plt.hlines(y, x1, x2, color='w', linestyle='-', linewidth=0.5, alpha=1., clip_on=False, zorder=11)
#    plt.hlines(y, x1, x2, color='C0', linestyle='-', linewidth=0.5, alpha=0.95, clip_on=False, zorder=11)
plt.plot(meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged, grid_levels, color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='ERA5')
#plt.fill_betweenx(grid_levels, meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged-meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_std, meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged+meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_std, facecolor='C0', linestyle='-', linewidth=2, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.15)
#plt.fill_betweenx(grid_levels, meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged-meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_std, meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged+meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_std, facecolor='none', edgecolor='C0', linestyle='-', linewidth=0.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.8)
#plt.errorbar(meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged, grid_levels, xerr=meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_std, fmt='none', elinewidth=1.5, capsize=4, capthick=1.5, alpha=0.8, ecolor='C0', clip_on=False, zorder=10)
#plt.plot(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged, grid_levels, color='C1', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='obs.')
#for y, x1, x2 in intervals_radiosondes:
#    plt.hlines(y, x1, x2, color='k', linestyle='-', linewidth=1., alpha=0.95, clip_on=False, zorder=11)
#    plt.hlines(y, x1, x2, color='w', linestyle='-', linewidth=0.5, alpha=1., clip_on=False, zorder=11)
#    plt.hlines(y, x1, x2, color='C1', linestyle='-', linewidth=0.5, alpha=0.95, clip_on=False, zorder=11)
plt.plot(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged, grid_levels, color='C1', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='obs.')
#plt.fill_betweenx(grid_levels, meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged-meridional_wind_radiosondes_1980_2024_reconstructed_NHC_std, meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged+meridional_wind_radiosondes_1980_2024_reconstructed_NHC_std, facecolor='C1', linestyle='-', linewidth=2, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.175)
#plt.fill_betweenx(grid_levels, meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged-meridional_wind_radiosondes_1980_2024_reconstructed_NHC_std, meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged+meridional_wind_radiosondes_1980_2024_reconstructed_NHC_std, facecolor='none', edgecolor='C1', linestyle='-', linewidth=0.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.8)
#plt.errorbar(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged, grid_levels, xerr=meridional_wind_radiosondes_1980_2024_reconstructed_NHC_std, fmt='none', elinewidth=1.5, capsize=4, capthick=1.5, alpha=0.8, ecolor='C1', clip_on=False, zorder=10)
sub_plot.axvline(c='k', zorder=-1)
sub_plot.legend(loc="best", framealpha=0.95)
axis_x = "Meridional wind [m/s]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
#sub_plot.set_xlim(round(_min-0.7, 0), round(_max+0.7, 0))
sub_plot.set_xlim(-1.4, 0.8)
sub_plot.set_ylim(1000, 50)
#sub_plot.set_yscale('log')
#sub_plot.set_ylim([_min, _max])
#sub_plot.set_xticks(np.linspace(round(_min-0.7, 0), round(_max+0.7, 0), int(round(_max+0.7, 0)-round(_min-0.7, 0))+1))
#sub_plot.set_xticks(np.linspace(round(_min-0.7, 0), round(_max+0.7, 0), int(5.*(round(_max+0.7, 0)-round(_min-0.7, 0)))+1), minor=True)
sub_plot.set_xticks(np.linspace(-1.2, 0.8, 6))
sub_plot.set_xticks(np.linspace(-1.4, 0.8, 23), minor=True)
#sub_plot.set_xticks(np.linspace(_min, _max, 11))
#sub_plot.set_xticks(np.linspace(_min, _max, 21), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
#sub_plot.set_yticks(np.linspace(_min, _max, 11))
#sub_plot.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
#sub_plot.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
#sub_plot.set_yticklabels([1000, ' ', ' ', 700, ' ', ' ', 400, ' ', ' ', 100])
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
title = r"$[v]$ for 1980-2024"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_background_analysis_observations_1980_2024_NHC_reconstructed.pdf", dpi=300)
#title = u"Meridional wind from background, analysis and observations, 1980-2024, NHC"
#sub_plot.set_title(title, y=1.02)
#plt.savefig(directory_name+"/meridional_wind_background_analysis_observations_1980_2024_NHC_reconstructed.pdf", dpi=300)

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = min(np.nanmin(meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged), np.nanmin(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged), np.nanmin(meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged), np.nanmin(meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged), np.nanmax(meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged))
_max = max(np.nanmax(meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged), np.nanmax(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged), np.nanmax(meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged), np.nanmax(meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged), np.nanmax(meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged))
print(_min, _max)
plt.plot(meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged, grid_levels, color='C2', linestyle=':', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label=r'$^*$$^*$NOAA')
plt.plot(meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged, grid_levels, color='C6', linestyle=':', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='MERRA-2')
plt.plot(meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged, grid_levels, color='C5', linestyle='--', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label=r'$^*$JRA-55')
plt.plot(meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged, grid_levels, color='C3', linestyle='--', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='JRA-3Q')
plt.plot(meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged, grid_levels, color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='ERA5')
plt.plot(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged, grid_levels, color='C1', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='obs.')
sub_plot.axvline(c='k', zorder=-1)
sub_plot.legend(loc="best", framealpha=0.95)
axis_x = "Meridional wind [m/s]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
#sub_plot.set_xlim(round(_min-0.7, 0), round(_max+0.7, 0))
sub_plot.set_xlim(-1.4, 0.8)
sub_plot.set_ylim(1000, 50)
#sub_plot.set_yscale('log')
#sub_plot.set_ylim([_min, _max])
#sub_plot.set_xticks(np.linspace(round(_min-0.7, 0), round(_max+0.7, 0), int(round(_max+0.7, 0)-round(_min-0.7, 0))+1))
#sub_plot.set_xticks(np.linspace(round(_min-0.7, 0), round(_max+0.7, 0), int(5.*(round(_max+0.7, 0)-round(_min-0.7, 0)))+1), minor=True)
sub_plot.set_xticks(np.linspace(-1.2, 0.8, 6))
sub_plot.set_xticks(np.linspace(-1.4, 0.8, 23), minor=True)
#sub_plot.set_xticks(np.linspace(_min, _max, 11))
#sub_plot.set_xticks(np.linspace(_min, _max, 21), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
#sub_plot.set_yticks(np.linspace(_min, _max, 11))
#sub_plot.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
#sub_plot.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
#sub_plot.set_yticklabels([1000, ' ', ' ', 700, ' ', ' ', 400, ' ', ' ', 100])
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
title = r"$[v]$ for 1980$-$2024"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_background_analysis_observations_1980_2024_NHC_reconstructed_mod.pdf", dpi=300)
#title = u"Meridional wind from background, analysis and observations, 1980-2024, NHC"
#sub_plot.set_title(title, y=1.02)
#plt.savefig(directory_name+"/meridional_wind_background_analysis_observations_1980_2024_NHC_reconstructed_mod.pdf", dpi=300)

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = min(np.nanmin(meridional_wind_NHC_an_ERA5_reconstructed_difference), np.nanmin(meridional_wind_NHC_an_JRA3Q_reconstructed_difference), np.nanmin(meridional_wind_NHC_an_JRA55_reconstructed_difference), np.nanmin(meridional_wind_NHC_an_MERRA2_reconstructed_difference), np.nanmin(meridional_wind_NHC_an_NOAA_reconstructed_difference))
_max = max(np.nanmax(meridional_wind_NHC_an_ERA5_reconstructed_difference), np.nanmax(meridional_wind_NHC_an_JRA3Q_reconstructed_difference), np.nanmax(meridional_wind_NHC_an_JRA55_reconstructed_difference), np.nanmax(meridional_wind_NHC_an_MERRA2_reconstructed_difference), np.nanmax(meridional_wind_NHC_an_NOAA_reconstructed_difference))
print(_min, _max)
plt.errorbar(meridional_wind_NHC_an_NOAA_reconstructed_difference, grid_levels, xerr=mer_wind_NHC_an_NOAA_reconstructed_difference_test, fmt='o', color='C2', linestyle=':', linewidth=2, markersize=6, elinewidth=1, capsize=4, capthick=1.5, alpha=0.95, ecolor='C2', barsabove=True, clip_on=False, zorder=10, label=r'$^*$$^*$NOAA')
plt.errorbar(meridional_wind_NHC_an_MERRA2_reconstructed_difference, grid_levels, xerr=mer_wind_NHC_an_MERRA2_reconstructed_difference_test, fmt='o', color='C6', linestyle=':', linewidth=2, markersize=6, elinewidth=1, capsize=4, capthick=1.5, alpha=0.95, ecolor='C6', barsabove=True, clip_on=False, zorder=10, label='MERRA-2')
plt.errorbar(meridional_wind_NHC_an_JRA55_reconstructed_difference, grid_levels, xerr=mer_wind_NHC_an_JRA55_reconstructed_difference_test, fmt='o', color='C5', linestyle='--', linewidth=2, markersize=6, elinewidth=1, capsize=4, capthick=1.5, alpha=0.95, ecolor='C5', barsabove=True, clip_on=False, zorder=10, label=r'$^*$JRA-55')
plt.errorbar(meridional_wind_NHC_an_JRA3Q_reconstructed_difference, grid_levels, xerr=mer_wind_NHC_an_JRA3Q_reconstructed_difference_test, fmt='o', color='C3', linestyle='--', linewidth=2, markersize=6, elinewidth=1, capsize=4, capthick=1.5, alpha=0.95, ecolor='C3', barsabove=True, clip_on=False, zorder=10, label='JRA-3Q')
plt.errorbar(meridional_wind_NHC_an_ERA5_reconstructed_difference, grid_levels, xerr=mer_wind_NHC_an_ERA5_reconstructed_difference_test, fmt='o', color='C0', linestyle='-', linewidth=2, markersize=6, elinewidth=1, capsize=4, capthick=1.5, alpha=0.95, ecolor='C0', barsabove=True, clip_on=False, zorder=10, label='ERA5')
#plt.errorbar(meridional_wind_NHC_radiosondes_reconstructed_difference, grid_levels, xerr=mer_wind_NHC_radiosondes_reconstructed_difference_test, fmt='o', color='C1', linestyle=':', linewidth=2, markersize=6, elinewidth=1, capsize=4, capthick=1.5, alpha=0.95, ecolor='C1', barsabove=True, clip_on=False, zorder=10, label='obs.')
sub_plot.axvline(c='k', zorder=-1)
sub_plot.legend(bbox_to_anchor=(0.65, 0.5), loc="center left", framealpha=0.95).set_zorder(100)
#sub_plot.legend(loc="best", framealpha=0.95).set_zorder(100)
axis_x = "Meridional wind [m/s]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
#sub_plot.set_xlim(round(_min-0.7, 0), round(_max+0.7, 0))
sub_plot.set_xlim(-0.225, 0.225)
sub_plot.set_ylim(1000, 50)
#sub_plot.set_yscale('log')
#sub_plot.set_ylim([_min, _max])
#sub_plot.set_xticks(np.linspace(round(_min-0.7, 0), round(_max+0.7, 0), int(round(_max+0.7, 0)-round(_min-0.7, 0))+1))
#sub_plot.set_xticks(np.linspace(round(_min-0.7, 0), round(_max+0.7, 0), int(5.*(round(_max+0.7, 0)-round(_min-0.7, 0)))+1), minor=True)
sub_plot.set_xticks(np.linspace(-0.2, 0.2, 5))
sub_plot.set_xticks(np.linspace(-0.2, 0.2, 9), minor=True)
#sub_plot.set_xticks(np.linspace(_min, _max, 11))
#sub_plot.set_xticks(np.linspace(_min, _max, 21), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
#sub_plot.set_yticks(np.linspace(_min, _max, 11))
#sub_plot.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
#sub_plot.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
#sub_plot.set_yticklabels([1000, ' ', ' ', 700, ' ', ' ', 400, ' ', ' ', 100])
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
title = r"$\Delta[v]_{abs}$ for 1980$-$2024"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_background_analysis_observations_1980_2024_NHC_reconstructed_difference_ttest_"+reanalysis_mapping+".pdf", dpi=300)
#title = u"Meridional wind from background, analysis and observations, 1980-2024, NHC"
#sub_plot.set_title(title, y=1.02)
#plt.savefig(directory_name+"/meridional_wind_background_analysis_observations_1980_2024_NHC_reconstructed_difference_ttest_"+reanalysis_mapping+".pdf", dpi=300)

plt.figure(figsize=fig_size_3)
sub_plot = plt.subplot()
_min = min(np.nanmin(meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged), np.nanmin(meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged))
_max = max(np.nanmax(meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged), np.nanmax(meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged))
print(_min, _max)
#plt.plot(meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged, grid_levels, color='C2', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='NOAA')
#for y, x1, x2 in intervals_NOAA:
#    plt.hlines(y, x1, x2, color='k', linestyle='-', linewidth=1., alpha=0.95, clip_on=False, zorder=11)
#    plt.hlines(y, x1, x2, color='w', linestyle='-', linewidth=0.5, alpha=1., clip_on=False, zorder=11)
#    plt.hlines(y, x1, x2, color='C2', linestyle=':', linewidth=0.5, alpha=0.95, clip_on=False, zorder=11)
plt.plot(meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged, grid_levels, color='C2', linestyle=':', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='NOAA')
#plt.fill_betweenx(grid_levels, meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged-meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_std, meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged+meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_std, facecolor='C2', linestyle='-', linewidth=2, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.05)
#plt.fill_betweenx(grid_levels, meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged-meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_std, meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged+meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_std, facecolor='none', edgecolor='C2', linestyle=':', linewidth=0.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.8)
#plt.errorbar(meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged, grid_levels, xerr=meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_std, fmt='none', elinewidth=1.5, capsize=4, capthick=1.5, alpha=0.8, ecolor='C2', clip_on=False, zorder=10)
#plt.plot(meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged, grid_levels, color='C1', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='obs.')
#for y, x1, x2 in intervals_radiosondes_2015:
#    plt.hlines(y, x1, x2, color='k', linestyle='-', linewidth=1., alpha=0.95, clip_on=False, zorder=11)
#    plt.hlines(y, x1, x2, color='w', linestyle='-', linewidth=0.5, alpha=1., clip_on=False, zorder=11)
#    plt.hlines(y, x1, x2, color='C1', linestyle='-', linewidth=0.5, alpha=0.95, clip_on=False, zorder=11)
plt.plot(meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged, grid_levels, color='C1', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='obs.')
#plt.fill_betweenx(grid_levels, meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged-meridional_wind_radiosondes_1980_2015_reconstructed_NHC_std, meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged+meridional_wind_radiosondes_1980_2015_reconstructed_NHC_std, facecolor='C1', linestyle='-', linewidth=2, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.175)
#plt.fill_betweenx(grid_levels, meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged-meridional_wind_radiosondes_1980_2015_reconstructed_NHC_std, meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged+meridional_wind_radiosondes_1980_2015_reconstructed_NHC_std, facecolor='none', edgecolor='C1', linestyle='-', linewidth=0.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.8)
#plt.errorbar(meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged, grid_levels, xerr=meridional_wind_radiosondes_1980_2015_reconstructed_NHC_std, fmt='none', elinewidth=1.5, capsize=4, capthick=1.5, alpha=0.8, ecolor='C1', clip_on=False, zorder=10)
sub_plot.axvline(c='k', zorder=-1)
sub_plot.legend(loc="best", framealpha=0.95)
axis_x = "Meridional wind [m/s]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
#sub_plot.set_xlim(round(_min-0.7, 0), round(_max+0.7, 0))
sub_plot.set_xlim(-1.4, 0.8)
sub_plot.set_ylim(1000, 50)
#sub_plot.set_yscale('log')
#sub_plot.set_ylim([_min, _max])
#sub_plot.set_xticks(np.linspace(round(_min-0.7, 0), round(_max+0.7, 0), int(round(_max+0.7, 0)-round(_min-0.7, 0))+1))
#sub_plot.set_xticks(np.linspace(round(_min-0.7, 0), round(_max+0.7, 0), int(5.*(round(_max+0.7, 0)-round(_min-0.7, 0)))+1), minor=True)
sub_plot.set_xticks(np.linspace(-1.2, 0.8, 6))
sub_plot.set_xticks(np.linspace(-1.4, 0.8, 23), minor=True)
#sub_plot.set_xticks(np.linspace(_min, _max, 11))
#sub_plot.set_xticks(np.linspace(_min, _max, 21), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
#sub_plot.set_yticks(np.linspace(_min, _max, 11))
#sub_plot.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
#sub_plot.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
#sub_plot.set_yticklabels([1000, ' ', ' ', 700, ' ', ' ', 400, ' ', ' ', 100])
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
title = r"$[v]$ for 1980-2015"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_analysis_observations_1980_2015_NHC_reconstructed.pdf", dpi=300)
#title = u"Meridional wind from analysis and observations, 1980-2015, NHC"
#sub_plot.set_title(title, y=1.02)
#plt.savefig(directory_name+"/meridional_wind_analysis_observations_1980_2015_NHC_reconstructed.pdf", dpi=300)

plt.figure(figsize=fig_size_4)
sub_plot = plt.subplot()
_min = min(np.nanmin(meridional_wind_ERA5_an_1980_2024_original_NHC_averaged), np.nanmin(meridional_wind_ERA5_an_1980_2024_NHC_zonally_averaged), np.nanmin(meridional_wind_ERA5_an_1980_2024_NHC_zonally_binning_averaged), np.nanmin(meridional_wind_ERA5_an_1980_2024_NHC_Voronoi_averaged), np.nanmin(meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged))
_max = max(np.nanmax(meridional_wind_ERA5_an_1980_2024_original_NHC_averaged), np.nanmax(meridional_wind_ERA5_an_1980_2024_NHC_zonally_averaged), np.nanmax(meridional_wind_ERA5_an_1980_2024_NHC_zonally_binning_averaged), np.nanmax(meridional_wind_ERA5_an_1980_2024_NHC_Voronoi_averaged), np.nanmax(meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged))
print(_min, _max)
#plt.plot(meridional_wind_ERA5_an_1980_2024_original_NHC_averaged, grid_levels, color='C3', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='ERA5 original')
plt.errorbar(meridional_wind_ERA5_an_1980_2024_original_NHC_averaged, grid_levels, xerr=None, fmt='o', color='C3', linestyle='-', linewidth=2, markersize=6, alpha=0.95, barsabove=True, clip_on=False, zorder=10, label='ERA5 original')
#plt.plot(meridional_wind_ERA5_an_1980_2024_NHC_zonally_averaged, grid_levels, color='C0', linestyle='--', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='ERA5 observational space')
plt.errorbar(meridional_wind_ERA5_an_1980_2024_NHC_zonally_averaged, grid_levels, xerr=None, fmt='o', color='C0', linestyle='--', linewidth=2, markersize=6, alpha=0.95, barsabove=True, clip_on=False, zorder=10, label='ERA5 obs. equivalent\n- naive avg.')
#plt.plot(meridional_wind_ERA5_an_1980_2024_NHC_zonally_binning_averaged, grid_levels, color='C0', linestyle=':', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label=u'ERA5 observational space\n- binning')
plt.errorbar(meridional_wind_ERA5_an_1980_2024_NHC_zonally_binning_averaged, grid_levels, xerr=None, fmt='o', color='C0', linestyle=':', linewidth=2, markersize=6, alpha=0.95, barsabove=True, clip_on=False, zorder=10, label=u'ERA5 obs. equivalent\n- binned avg.')
#plt.plot(meridional_wind_ERA5_an_1980_2024_NHC_Voronoi_averaged, grid_levels, color='C0', linestyle='-.', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label=u'ERA5 observational space\n- Voronoi')
plt.errorbar(meridional_wind_ERA5_an_1980_2024_NHC_Voronoi_averaged, grid_levels, xerr=None, fmt='o', color='C0', linestyle='-.', linewidth=2, markersize=6, alpha=0.95, barsabove=True, clip_on=False, zorder=10, label=u'Nearest-neighbour int.\nfrom ERA5 obs. equivalent')
#plt.plot(meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged, grid_levels, color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label=u'MAE reconstruction\nfrom ERA5')
#for y, x1, x2 in intervals_ERA5:
#    plt.hlines(y, x1, x2, color='k', linestyle='-', linewidth=1., alpha=0.95, clip_on=False, zorder=11)
#    plt.hlines(y, x1, x2, color='C0', linestyle='-', linewidth=0.5, alpha=0.95, clip_on=False, zorder=11)
plt.errorbar(meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged, grid_levels, xerr=meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_std, fmt='o', color='C0', linestyle='-', linewidth=2, markersize=6, elinewidth=1, capsize=4, capthick=1.5, alpha=0.95, ecolor='C0', barsabove=True, clip_on=False, zorder=10, label=u'MAE reconstruction\nfrom ERA5 obs. equivalent')
#plt.errorbar(meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged, grid_levels, xerr=meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_std, fmt='none', elinewidth=1.5, capsize=4, capthick=1.5, alpha=0.7, ecolor='C0', clip_on=False, zorder=10)
sub_plot.axhline(c='k')
sub_plot.axvline(c='k')
sub_plot.legend(loc="best", framealpha=0.95)
axis_x = u"Meridional wind [m/s]"
axis_y = u"Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
#sub_plot.set_xlim(round(_min-0.7, 0), round(_max+0.7, 0))
sub_plot.set_xlim(-1.6, 1.6)
sub_plot.set_ylim(1000, 50)
#sub_plot.set_yscale('log')
#sub_plot.set_ylim([_min, _max])
#sub_plot.set_xticks(np.linspace(round(_min-0.7, 0), round(_max+0.7, 0), int(round(_max+0.7, 0)-round(_min-0.7, 0))+1))
#sub_plot.set_xticks(np.linspace(round(_min-0.7, 0), round(_max+0.7, 0), int(5.*(round(_max+0.7, 0)-round(_min-0.7, 0)))+1), minor=True)
sub_plot.set_xticks(np.linspace(-1.6, 1.6, 9))
sub_plot.set_xticks(np.linspace(-1.6, 1.6, 17), minor=True)
#sub_plot.set_xticks(np.linspace(_min, _max, 11))
#sub_plot.set_xticks(np.linspace(_min, _max, 21), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
#sub_plot.set_yticks(np.linspace(_min, _max, 11))
#sub_plot.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
#sub_plot.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
#sub_plot.set_yticklabels([1000, ' ', ' ', 700, ' ', ' ', 400, ' ', ' ', 100])
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_background_analysis_observations_1980_2024_NHC_Voronoi_original_space_mod2.pdf", dpi=300)
title = u"Meridional wind from background, analysis and observations, 1980-2024, NHC"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
#plt.savefig(directory_name+"/meridional_wind_background_analysis_observations_1980_2024_NHC_Voronoi_original_space_mod2.pdf", dpi=300)

meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend = np.zeros((2, len(grid_levels)), dtype=np.float32)
meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend = np.zeros((2, len(grid_levels)), dtype=np.float32)
meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged_trend = np.zeros((2, len(grid_levels)), dtype=np.float32)
meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged_trend = np.zeros((2, len(grid_levels)), dtype=np.float32)
meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged_trend = np.zeros((2, len(grid_levels)), dtype=np.float32)
meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged_trend = np.zeros((2, len(grid_levels)), dtype=np.float32)
meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend = np.zeros((2, len(grid_levels)), dtype=np.float32)
meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged_trend = np.zeros((2, len(grid_levels)), dtype=np.float32)

years = [1980+i for i in range(45)]
years_mod = np.array(years)
years_mod2 = years_mod[:-1]
years_mod3 = years_mod[:36]

for k in range(len(grid_levels)):
    forecasts = np.array(np.nanmean(meridional_wind_ERA5_fg_1980_2024_reconstructed[:, k, NHC_mask], axis=1))
    finiteYmask = np.isfinite(forecasts)
    slope, intercept, r_value, p_value, standard_error = stats.linregress(years_mod[finiteYmask], forecasts[finiteYmask])
    meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend[0, k] = slope
    meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend[1, k] = standard_error
    analyses = np.array(np.nanmean(meridional_wind_ERA5_an_1980_2024_reconstructed[:, k, NHC_mask], axis=1))
    finiteYmask = np.isfinite(analyses)
    slope, intercept, r_value, p_value, standard_error = stats.linregress(years_mod[finiteYmask], analyses[finiteYmask])
    meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend[0, k] = slope
    meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend[1, k] = standard_error
    observations = np.array(np.nanmean(meridional_wind_radiosondes_1980_2024_reconstructed[:, k, NHC_mask], axis=1))
    finiteYmask = np.isfinite(observations)
    slope, intercept, r_value, p_value, standard_error = stats.linregress(years_mod[finiteYmask], observations[finiteYmask])
    meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend[0, k] = slope
    meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend[1, k] = standard_error

    analyses = np.array(np.nanmean(meridional_wind_JRA3Q_an_1980_2024_reconstructed[:, k, NHC_mask], axis=1))
    finiteYmask = np.isfinite(analyses)
    slope, intercept, r_value, p_value, standard_error = stats.linregress(years_mod[finiteYmask], analyses[finiteYmask])
    meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged_trend[0, k] = slope
    meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged_trend[1, k] = standard_error

    analyses = np.array(np.nanmean(meridional_wind_JRA55_an_1980_2023_reconstructed[:, k, NHC_mask], axis=1))
    finiteYmask = np.isfinite(analyses)
    slope, intercept, r_value, p_value, standard_error = stats.linregress(years_mod2[finiteYmask], analyses[finiteYmask])
    meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged_trend[0, k] = slope
    meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged_trend[1, k] = standard_error

    analyses = np.array(np.nanmean(meridional_wind_MERRA2_an_1980_2024_reconstructed[:, k, NHC_mask], axis=1))
    finiteYmask = np.isfinite(analyses)
    slope, intercept, r_value, p_value, standard_error = stats.linregress(years_mod[finiteYmask], analyses[finiteYmask])
    meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged_trend[0, k] = slope
    meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged_trend[1, k] = standard_error
    
    analyses = np.array(np.nanmean(meridional_wind_NOAA_an_1980_2015_reconstructed[:, k, NHC_mask], axis=1))
    finiteYmask = np.isfinite(analyses)
    slope, intercept, r_value, p_value, standard_error = stats.linregress(years_mod3[finiteYmask], analyses[finiteYmask])
    meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged_trend[0, k] = slope
    meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged_trend[1, k] = standard_error
    observations = np.array(np.nanmean(meridional_wind_radiosondes_1980_2024_reconstructed[:36, k, NHC_mask], axis=1))
    finiteYmask = np.isfinite(observations)
    slope, intercept, r_value, p_value, standard_error = stats.linregress(years_mod3[finiteYmask], observations[finiteYmask])
    meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged_trend[0, k] = slope
    meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged_trend[1, k] = standard_error

meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend = (10**3)*meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend
meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend = (10**3)*meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend
meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged_trend = (10**3)*meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged_trend
meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged_trend = (10**3)*meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged_trend
meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged_trend = (10**3)*meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged_trend
meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged_trend = (10**3)*meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged_trend
meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend = (10**3)*meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend
meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged_trend = (10**3)*meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged_trend

grid_levels_modified = np.concatenate((grid_levels[:1], grid_levels[2:]))

meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend_mod = np.concatenate((meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend[:, :1], meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend[:, 2:]), axis=1)
meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend_mod = np.concatenate((meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend[:, :1], meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend[:, 2:]), axis=1)
meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged_trend_mod = np.concatenate((meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged_trend[:, :1], meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged_trend[:, 2:]), axis=1)
meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged_trend_mod = np.concatenate((meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged_trend[:, :1], meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged_trend[:, 2:]), axis=1)
meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged_trend_mod = np.concatenate((meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged_trend[:, :1], meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged_trend[:, 2:]), axis=1)
meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged_trend_mod = np.concatenate((meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged_trend[:, :1], meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged_trend[:, 2:]), axis=1)
meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod = np.concatenate((meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend[:, :1], meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend[:, 2:]), axis=1)
meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged_trend_mod = np.concatenate((meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged_trend[:, :1], meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged_trend[:, 2:]), axis=1)

#grid_levels_modified = grid_levels

#meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend_mod = meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend
#meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend_mod = meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend
#meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged_trend_mod = meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged_trend
#meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged_trend_mod = meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged_trend
#meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged_trend_mod = meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged_trend
#meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged_trend_mod = meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged_trend
#meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod = meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend
#meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged_trend_mod = meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged_trend

if extended_statistics == True:
    ERA5_an_mer_wind_trend = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(grid_levels_modified)), dtype=np.float32)
    ERA5_fg_mer_wind_trend = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(grid_levels_modified)), dtype=np.float32)
    JRA3Q_an_mer_wind_trend = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(grid_levels_modified)), dtype=np.float32)
    JRA55_an_mer_wind_trend = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(grid_levels_modified)), dtype=np.float32)
    MERRA2_an_mer_wind_trend = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(grid_levels_modified)), dtype=np.float32)
    NOAA_an_mer_wind_trend = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(grid_levels_modified)), dtype=np.float32)
    radiosondes_mer_wind_trend = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(grid_levels_modified)), dtype=np.float32)
    radiosondes_2015_mer_wind_trend = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(grid_levels_modified)), dtype=np.float32)

    ERA5_an_mer_wind_trend_error = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(grid_levels_modified)), dtype=np.float32)
    ERA5_fg_mer_wind_trend_error = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(grid_levels_modified)), dtype=np.float32)
    JRA3Q_an_mer_wind_trend_error = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(grid_levels_modified)), dtype=np.float32)
    JRA55_an_mer_wind_trend_error = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(grid_levels_modified)), dtype=np.float32)
    MERRA2_an_mer_wind_trend_error = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(grid_levels_modified)), dtype=np.float32)
    NOAA_an_mer_wind_trend_error = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(grid_levels_modified)), dtype=np.float32)
    radiosondes_mer_wind_trend_error = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(grid_levels_modified)), dtype=np.float32)
    radiosondes_2015_mer_wind_trend_error = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(grid_levels_modified)), dtype=np.float32)
else:
    ERA5_an_mer_wind_trend = np.zeros((len(good_reconstructions), len(grid_levels_modified)), dtype=np.float32)
    ERA5_fg_mer_wind_trend = np.zeros((len(good_reconstructions), len(grid_levels_modified)), dtype=np.float32)
    JRA3Q_an_mer_wind_trend = np.zeros((len(good_reconstructions), len(grid_levels_modified)), dtype=np.float32)
    JRA55_an_mer_wind_trend = np.zeros((len(good_reconstructions), len(grid_levels_modified)), dtype=np.float32)
    MERRA2_an_mer_wind_trend = np.zeros((len(good_reconstructions), len(grid_levels_modified)), dtype=np.float32)
    NOAA_an_mer_wind_trend = np.zeros((len(good_reconstructions), len(grid_levels_modified)), dtype=np.float32)
    radiosondes_mer_wind_trend = np.zeros((len(good_reconstructions), len(grid_levels_modified)), dtype=np.float32)
    radiosondes_2015_mer_wind_trend = np.zeros((len(good_reconstructions), len(grid_levels_modified)), dtype=np.float32)

    ERA5_an_mer_wind_trend_error = np.zeros((len(good_reconstructions), len(grid_levels_modified)), dtype=np.float32)
    ERA5_fg_mer_wind_trend_error = np.zeros((len(good_reconstructions), len(grid_levels_modified)), dtype=np.float32)
    JRA3Q_an_mer_wind_trend_error = np.zeros((len(good_reconstructions), len(grid_levels_modified)), dtype=np.float32)
    JRA55_an_mer_wind_trend_error = np.zeros((len(good_reconstructions), len(grid_levels_modified)), dtype=np.float32)
    MERRA2_an_mer_wind_trend_error = np.zeros((len(good_reconstructions), len(grid_levels_modified)), dtype=np.float32)
    NOAA_an_mer_wind_trend_error = np.zeros((len(good_reconstructions), len(grid_levels_modified)), dtype=np.float32)
    radiosondes_mer_wind_trend_error = np.zeros((len(good_reconstructions), len(grid_levels_modified)), dtype=np.float32)
    radiosondes_2015_mer_wind_trend_error = np.zeros((len(good_reconstructions), len(grid_levels_modified)), dtype=np.float32)

for rec in range(len(good_reconstructions)):
    print(good_reconstructions[rec])
    mer_wind_ERA5_an_trend = np.load(source_versions+good_reconstructions[rec]+"/meridional_wind_ERA5_analysis_trend_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+good_reconstructions[rec]+".npy")
    mer_wind_ERA5_fg_trend = np.load(source_versions+good_reconstructions[rec]+"/meridional_wind_ERA5_background_trend_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+good_reconstructions[rec]+".npy")
    mer_wind_JRA3Q_an_trend = np.load(source_versions+good_reconstructions[rec]+"/meridional_wind_JRA3Q_analysis_trend_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+good_reconstructions[rec]+".npy")
    mer_wind_JRA55_an_trend = np.load(source_versions+good_reconstructions[rec]+"/meridional_wind_JRA55_analysis_trend_1980_2023_NHC_reconstructed_"+reanalysis_mapping+"_v"+good_reconstructions[rec]+".npy")
    mer_wind_MERRA2_an_trend = np.load(source_versions+good_reconstructions[rec]+"/meridional_wind_MERRA2_analysis_trend_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+good_reconstructions[rec]+".npy")
    mer_wind_NOAA_an_trend = np.load(source_versions+good_reconstructions[rec]+"/meridional_wind_NOAA_20CRv3_analysis_trend_1980_2015_NHC_reconstructed_"+reanalysis_mapping+"_v"+good_reconstructions[rec]+".npy")
    mer_wind_radiosondes_trend = np.load(source_versions+good_reconstructions[rec]+"/meridional_wind_radiosondes_trend_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+good_reconstructions[rec]+".npy")
    mer_wind_radiosondes_2015_trend = np.load(source_versions+good_reconstructions[rec]+"/meridional_wind_radiosondes_trend_1980_2015_NHC_reconstructed_"+reanalysis_mapping+"_v"+good_reconstructions[rec]+".npy")

    ERA5_an_mer_wind_trend[rec, :] = mer_wind_ERA5_an_trend[0]
    ERA5_fg_mer_wind_trend[rec, :] = mer_wind_ERA5_fg_trend[0]
    JRA3Q_an_mer_wind_trend[rec, :] = mer_wind_JRA3Q_an_trend[0]
    JRA55_an_mer_wind_trend[rec, :] = mer_wind_JRA55_an_trend[0]
    MERRA2_an_mer_wind_trend[rec, :] = mer_wind_MERRA2_an_trend[0]
    NOAA_an_mer_wind_trend[rec, :] = mer_wind_NOAA_an_trend[0]
    radiosondes_mer_wind_trend[rec, :] = mer_wind_radiosondes_trend[0]
    radiosondes_2015_mer_wind_trend[rec, :] = mer_wind_radiosondes_2015_trend[0]

    ERA5_an_mer_wind_trend_error[rec, :] = mer_wind_ERA5_an_trend[1]
    ERA5_fg_mer_wind_trend_error[rec, :] = mer_wind_ERA5_fg_trend[1]
    JRA3Q_an_mer_wind_trend_error[rec, :] = mer_wind_JRA3Q_an_trend[1]
    JRA55_an_mer_wind_trend_error[rec, :] = mer_wind_JRA55_an_trend[1]
    MERRA2_an_mer_wind_trend_error[rec, :] = mer_wind_MERRA2_an_trend[1]
    NOAA_an_mer_wind_trend_error[rec, :] = mer_wind_NOAA_an_trend[1]
    radiosondes_mer_wind_trend_error[rec, :] = mer_wind_radiosondes_trend[1]
    radiosondes_2015_mer_wind_trend_error[rec, :] = mer_wind_radiosondes_2015_trend[1]

if extended_statistics == True:
    for rec in range(len(solid_reconstructions)):
        print(solid_reconstructions[rec])
        mer_wind_ERA5_an_trend = np.load(source_versions+solid_reconstructions[rec]+"/meridional_wind_ERA5_analysis_trend_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+solid_reconstructions[rec]+".npy")
        mer_wind_ERA5_fg_trend = np.load(source_versions+solid_reconstructions[rec]+"/meridional_wind_ERA5_background_trend_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+solid_reconstructions[rec]+".npy")
        mer_wind_JRA3Q_an_trend = np.load(source_versions+solid_reconstructions[rec]+"/meridional_wind_JRA3Q_analysis_trend_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+solid_reconstructions[rec]+".npy")
        mer_wind_JRA55_an_trend = np.load(source_versions+solid_reconstructions[rec]+"/meridional_wind_JRA55_analysis_trend_1980_2023_NHC_reconstructed_"+reanalysis_mapping+"_v"+solid_reconstructions[rec]+".npy")
        mer_wind_MERRA2_an_trend = np.load(source_versions+solid_reconstructions[rec]+"/meridional_wind_MERRA2_analysis_trend_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+solid_reconstructions[rec]+".npy")
        mer_wind_NOAA_an_trend = np.load(source_versions+solid_reconstructions[rec]+"/meridional_wind_NOAA_20CRv3_analysis_trend_1980_2015_NHC_reconstructed_"+reanalysis_mapping+"_v"+solid_reconstructions[rec]+".npy")
        mer_wind_radiosondes_trend = np.load(source_versions+solid_reconstructions[rec]+"/meridional_wind_radiosondes_trend_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+solid_reconstructions[rec]+".npy")
        mer_wind_radiosondes_2015_trend = np.load(source_versions+solid_reconstructions[rec]+"/meridional_wind_radiosondes_trend_1980_2015_NHC_reconstructed_"+reanalysis_mapping+"_v"+solid_reconstructions[rec]+".npy")

        ERA5_an_mer_wind_trend[len(good_reconstructions)+rec, :] = mer_wind_ERA5_an_trend[0]
        ERA5_fg_mer_wind_trend[len(good_reconstructions)+rec, :] = mer_wind_ERA5_fg_trend[0]
        JRA3Q_an_mer_wind_trend[len(good_reconstructions)+rec, :] = mer_wind_JRA3Q_an_trend[0]
        JRA55_an_mer_wind_trend[len(good_reconstructions)+rec, :] = mer_wind_JRA55_an_trend[0]
        MERRA2_an_mer_wind_trend[len(good_reconstructions)+rec, :] = mer_wind_MERRA2_an_trend[0]
        NOAA_an_mer_wind_trend[len(good_reconstructions)+rec, :] = mer_wind_NOAA_an_trend[0]
        radiosondes_mer_wind_trend[len(good_reconstructions)+rec, :] = mer_wind_radiosondes_trend[0]
        radiosondes_2015_mer_wind_trend[len(good_reconstructions)+rec, :] = mer_wind_radiosondes_2015_trend[0]

        ERA5_an_mer_wind_trend_error[len(good_reconstructions)+rec, :] = mer_wind_ERA5_an_trend[1]
        ERA5_fg_mer_wind_trend_error[len(good_reconstructions)+rec, :] = mer_wind_ERA5_fg_trend[1]
        JRA3Q_an_mer_wind_trend_error[len(good_reconstructions)+rec, :] = mer_wind_JRA3Q_an_trend[1]
        JRA55_an_mer_wind_trend_error[len(good_reconstructions)+rec, :] = mer_wind_JRA55_an_trend[1]
        MERRA2_an_mer_wind_trend_error[len(good_reconstructions)+rec, :] = mer_wind_MERRA2_an_trend[1]
        NOAA_an_mer_wind_trend_error[len(good_reconstructions)+rec, :] = mer_wind_NOAA_an_trend[1]
        radiosondes_mer_wind_trend_error[len(good_reconstructions)+rec, :] = mer_wind_radiosondes_trend[1]
        radiosondes_2015_mer_wind_trend_error[len(good_reconstructions)+rec, :] = mer_wind_radiosondes_2015_trend[1]

meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend_mod = np.zeros((2, len(grid_levels_modified)), dtype=np.float32)
meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend_mod = np.zeros((2, len(grid_levels_modified)), dtype=np.float32)
meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged_trend_mod = np.zeros((2, len(grid_levels_modified)), dtype=np.float32)
meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged_trend_mod = np.zeros((2, len(grid_levels_modified)), dtype=np.float32)
meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged_trend_mod = np.zeros((2, len(grid_levels_modified)), dtype=np.float32)
meridional_wind_NOAA_an_1980_2024_reconstructed_NHC_averaged_trend_mod = np.zeros((2, len(grid_levels_modified)), dtype=np.float32)
meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod = np.zeros((2, len(grid_levels_modified)), dtype=np.float32)
meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged_trend_mod = np.zeros((2, len(grid_levels_modified)), dtype=np.float32)

for k in range(len(grid_levels_modified)):
    # Inverse-variance weights
    ERA5_an_weights = 1 / ERA5_an_mer_wind_trend_error[:, k]**2
    ERA5_fg_weights = 1 / ERA5_fg_mer_wind_trend_error[:, k]**2
    JRA3Q_an_weights = 1 / JRA3Q_an_mer_wind_trend_error[:, k]**2
    JRA55_an_weights = 1 / JRA55_an_mer_wind_trend_error[:, k]**2
    MERRA2_an_weights = 1 / MERRA2_an_mer_wind_trend_error[:, k]**2
    NOAA_an_weights = 1 / NOAA_an_mer_wind_trend_error[:, k]**2
    radiosondes_weights = 1 / radiosondes_mer_wind_trend_error[:, k]**2
    radiosondes_2015_weights = 1 / radiosondes_2015_mer_wind_trend_error[:, k]**2

    # Combined trend estimate
    ERA5_an_combined_trend = np.sum(ERA5_an_weights * ERA5_an_mer_wind_trend[:, k]) / np.sum(ERA5_an_weights)
    ERA5_fg_combined_trend = np.sum(ERA5_fg_weights * ERA5_fg_mer_wind_trend[:, k]) / np.sum(ERA5_fg_weights)
    JRA3Q_an_combined_trend = np.sum(JRA3Q_an_weights * JRA3Q_an_mer_wind_trend[:, k]) / np.sum(JRA3Q_an_weights)
    JRA55_an_combined_trend = np.sum(JRA55_an_weights * JRA55_an_mer_wind_trend[:, k]) / np.sum(JRA55_an_weights)
    MERRA2_an_combined_trend = np.sum(MERRA2_an_weights * MERRA2_an_mer_wind_trend[:, k]) / np.sum(MERRA2_an_weights)
    NOAA_an_combined_trend = np.sum(NOAA_an_weights * NOAA_an_mer_wind_trend[:, k]) / np.sum(NOAA_an_weights)
    radiosondes_combined_trend = np.sum(radiosondes_weights * radiosondes_mer_wind_trend[:, k]) / np.sum(radiosondes_weights)
    radiosondes_2015_combined_trend = np.sum(radiosondes_2015_weights * radiosondes_2015_mer_wind_trend[:, k]) / np.sum(radiosondes_2015_weights)

    # Standard error of the combined trend
    ERA5_an_combined_se = np.sqrt(1 / np.sum(ERA5_an_weights))
    ERA5_fg_combined_se = np.sqrt(1 / np.sum(ERA5_fg_weights))
    JRA3Q_an_combined_se = np.sqrt(1 / np.sum(JRA3Q_an_weights))
    JRA55_an_combined_se = np.sqrt(1 / np.sum(JRA55_an_weights))
    MERRA2_an_combined_se = np.sqrt(1 / np.sum(MERRA2_an_weights))
    NOAA_an_combined_se = np.sqrt(1 / np.sum(NOAA_an_weights))
    radiosondes_combined_se = np.sqrt(1 / np.sum(radiosondes_weights))
    radiosondes_2015_combined_se = np.sqrt(1 / np.sum(radiosondes_2015_weights))

    meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0, k] = ERA5_an_combined_trend
    meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend_mod[0, k] = ERA5_fg_combined_trend
    meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0, k] = JRA3Q_an_combined_trend
    meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged_trend_mod[0, k] = JRA55_an_combined_trend
    meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0, k] = MERRA2_an_combined_trend
    meridional_wind_NOAA_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0, k] = NOAA_an_combined_trend
    meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod[0, k] = radiosondes_combined_trend
    meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged_trend_mod[0, k] = radiosondes_2015_combined_trend
    
    if extended_statistics == True:
        t_value = stats.t.ppf(0.975, (len(good_reconstructions)+len(solid_reconstructions) - 2))
    else:
        t_value = stats.t.ppf(0.975, (len(good_reconstructions) - 2))
    print("t-value for 95% confidence interval of reconstructed NHC meridional wind trend: ", t_value)

    meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend_mod[1, k] = t_value*ERA5_an_combined_se
    meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend_mod[1, k] = t_value*ERA5_fg_combined_se
    meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged_trend_mod[1, k] = t_value*JRA3Q_an_combined_se
    meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged_trend_mod[1, k] = t_value*JRA55_an_combined_se
    meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged_trend_mod[1, k] = t_value*MERRA2_an_combined_se
    meridional_wind_NOAA_an_1980_2024_reconstructed_NHC_averaged_trend_mod[1, k] = t_value*NOAA_an_combined_se
    meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod[1, k] = t_value*radiosondes_combined_se
    meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged_trend_mod[1, k] = t_value*radiosondes_2015_combined_se

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = min(np.nanmin(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod[1]), np.nanmin(meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend_mod[1]), np.nanmin(meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged_trend_mod[1]), np.nanmin(meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged_trend_mod[1]), np.nanmin(meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged_trend_mod[1]))
_max = max(np.nanmax(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod[1]), np.nanmax(meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend_mod[1]), np.nanmax(meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged_trend_mod[1]), np.nanmax(meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged_trend_mod[1]), np.nanmax(meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged_trend_mod[1]))
print(_min, _max)
plt.plot(meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0], grid_levels_modified, color='C6', linestyle=':', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=20, label='MERRA-2')
plt.fill_betweenx(grid_levels_modified, meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged_trend_mod[1], meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged_trend_mod[1], facecolor='C6', linestyle='-', linewidth=2, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.075)
plt.fill_betweenx(grid_levels_modified, meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged_trend_mod[1], meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_MERRA2_an_1980_2024_reconstructed_NHC_averaged_trend_mod[1], facecolor='none', edgecolor='C6', linestyle=':', linewidth=0.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.8)
plt.plot(meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged_trend_mod[0], grid_levels_modified, color='C5', linestyle='--', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=20, label=r'$^*$JRA-55')
plt.fill_betweenx(grid_levels_modified, meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged_trend_mod[1], meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged_trend_mod[1], facecolor='C5', linestyle='-', linewidth=2, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.1)
plt.fill_betweenx(grid_levels_modified, meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged_trend_mod[1], meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_JRA55_an_1980_2023_reconstructed_NHC_averaged_trend_mod[1], facecolor='none', edgecolor='C5', linestyle='--', linewidth=0.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.8)
plt.plot(meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0], grid_levels_modified, color='C3', linestyle='--', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=20, label='JRA-3Q')
plt.fill_betweenx(grid_levels_modified, meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged_trend_mod[1], meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged_trend_mod[1], facecolor='C3', linestyle='-', linewidth=2, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.125)
plt.fill_betweenx(grid_levels_modified, meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged_trend_mod[1], meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_JRA3Q_an_1980_2024_reconstructed_NHC_averaged_trend_mod[1], facecolor='none', edgecolor='C3', linestyle='--', linewidth=0.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.8)
plt.plot(meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0], grid_levels_modified, color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=20, label='ERA5')
plt.plot(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod[0], grid_levels_modified, color='C1', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=20, label='obs.')
plt.fill_betweenx(grid_levels_modified, meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend_mod[1], meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend_mod[1], facecolor='C0', linestyle='-', linewidth=2, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.15)
plt.fill_betweenx(grid_levels_modified, meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend_mod[1], meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend_mod[1], facecolor='none', edgecolor='C0', linestyle='-', linewidth=0.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.8)
plt.fill_betweenx(grid_levels_modified, meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod[1], meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod[1], facecolor='C1', linestyle='-', linewidth=2, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.175)
plt.fill_betweenx(grid_levels_modified, meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod[1], meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod[1], facecolor='none', edgecolor='C1', linestyle='-', linewidth=0.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.8)
sub_plot.axhline(c='k')
sub_plot.axvline(c='k')
sub_plot.legend(loc="upper left", framealpha=0.95).set_zorder(100)
axis_x = u"Meridional wind trend [10$^{-3}$ m/s/year]"
axis_y = u"Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
#sub_plot.set_xlim(round((_min-3.)/5., 0)*5., round((_max+3.)/5., 0)*5.)
sub_plot.set_xlim(-8., 4.)
sub_plot.set_ylim(1000, 50)
#sub_plot.set_yscale('log')
#sub_plot.set_ylim([_min, _max])
#sub_plot.set_xticks(np.linspace(round((_min-3.)/5., 0)*5., round((_max+3.)/5., 0)*5., int(((round((_max+3.)/5., 0)*5.)-(round((_min-3.)/5., 0)*5.))/5.)+1))
#sub_plot.set_xticks(np.linspace(round((_min-3.)/5., 0)*5., round((_max+3.)/5., 0)*5., int(5.*(((round((_max+3.)/5., 0)*5.)-(round((_min-3.)/5., 0)*5.))/5.))+1), minor=True)
sub_plot.set_xticks(np.linspace(-8., 4., 7))
sub_plot.set_xticks(np.linspace(-8., 4., 13), minor=True)
#sub_plot.set_xticks(np.linspace(_min, _max, 11))
#sub_plot.set_xticks(np.linspace(_min, _max, 21), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
#sub_plot.set_yticks(np.linspace(_min, _max, 11))
#sub_plot.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
#sub_plot.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
#sub_plot.set_yticklabels([1000, ' ', ' ', 700, ' ', ' ', 400, ' ', ' ', 100])
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_background_analysis_observations_trend_1980_2024_NHC_reconstructed_mod.pdf", dpi=300)
title = u"Meridional wind trend from background, analysis and observations, 1980-2024, NHC"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
#plt.savefig(directory_name+"/meridional_wind_background_analysis_observations_trend_1980_2024_NHC_reconstructed_mod.pdf", dpi=300)

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = min(np.nanmin(meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged_trend_mod[1]), np.nanmin(meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged_trend_mod[1]))
_max = max(np.nanmax(meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged_trend_mod[1]), np.nanmax(meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged_trend_mod[1]))
print(_min, _max)
plt.plot(meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged_trend_mod[0], grid_levels_modified, color='C2', linestyle=':', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=20, label='NOAA')
plt.plot(meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged_trend_mod[0], grid_levels_modified, color='C1', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=20, label='obs.')
plt.fill_betweenx(grid_levels_modified, meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged_trend_mod[1], meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged_trend_mod[1], facecolor='C2', linestyle='-', linewidth=2, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.05)
plt.fill_betweenx(grid_levels_modified, meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged_trend_mod[1], meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_NOAA_an_1980_2015_reconstructed_NHC_averaged_trend_mod[1], facecolor='none', edgecolor='C2', linestyle=':', linewidth=0.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.8)
plt.fill_betweenx(grid_levels_modified, meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged_trend_mod[1], meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged_trend_mod[1], facecolor='C1', linestyle='-', linewidth=2, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.175)
plt.fill_betweenx(grid_levels_modified, meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged_trend_mod[1], meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_radiosondes_1980_2015_reconstructed_NHC_averaged_trend_mod[1], facecolor='none', edgecolor='C1', linestyle='-', linewidth=0.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.8)
sub_plot.axhline(c='k')
sub_plot.axvline(c='k')
sub_plot.legend(loc="best", framealpha=0.95).set_zorder(100)
axis_x = u"Meridional wind trend [10$^{-3}$ m/s/year]"
axis_y = u"Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
#sub_plot.set_xlim(round((_min-3.)/5., 0)*5., round((_max+3.)/5., 0)*5.)
sub_plot.set_xlim(-8., 4.)
sub_plot.set_ylim(1000, 50)
#sub_plot.set_yscale('log')
#sub_plot.set_ylim([_min, _max])
#sub_plot.set_xticks(np.linspace(round((_min-3.)/5., 0)*5., round((_max+3.)/5., 0)*5., int(((round((_max+3.)/5., 0)*5.)-(round((_min-3.)/5., 0)*5.))/5.)+1))
#sub_plot.set_xticks(np.linspace(round((_min-3.)/5., 0)*5., round((_max+3.)/5., 0)*5., int(5.*(((round((_max+3.)/5., 0)*5.)-(round((_min-3.)/5., 0)*5.))/5.))+1), minor=True)
sub_plot.set_xticks(np.linspace(-8., 4., 7))
sub_plot.set_xticks(np.linspace(-8., 4., 13), minor=True)
#sub_plot.set_xticks(np.linspace(_min, _max, 11))
#sub_plot.set_xticks(np.linspace(_min, _max, 21), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
#sub_plot.set_yticks(np.linspace(_min, _max, 11))
#sub_plot.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
#sub_plot.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
#sub_plot.set_yticklabels([1000, ' ', ' ', 700, ' ', ' ', 400, ' ', ' ', 100])
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_analysis_observations_trend_1980_2015_NHC_reconstructed_mod.pdf", dpi=300)
title = u"Meridional wind from analysis and observations, 1980-2015, NHC"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
#plt.savefig(directory_name+"/meridional_wind_analysis_observations_trend_1980_2015_NHC_reconstructed_mod.pdf", dpi=300)

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = min(np.nanmin(meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend_mod[1]), np.nanmin(meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend_mod[1]), np.nanmin(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod[1]))
_max = max(np.nanmax(meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend_mod[1]), np.nanmax(meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend_mod[1]), np.nanmax(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod[1]))
print(_min, _max)
plt.plot(meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend_mod[0], grid_levels_modified, color='C9', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=20, label='ERA5 bg.')
plt.plot(meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0], grid_levels_modified, color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=20, label='ERA5 an.')
plt.plot(meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod[0], grid_levels_modified, color='C1', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=20, label='obs.')
plt.fill_betweenx(grid_levels_modified, meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend_mod[1], meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend_mod[1], facecolor='C9', linestyle='-', linewidth=2, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.15)
plt.fill_betweenx(grid_levels_modified, meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend_mod[1], meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_averaged_trend_mod[1], facecolor='none', edgecolor='C9', linestyle='-', linewidth=0.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.8)
plt.fill_betweenx(grid_levels_modified, meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend_mod[1], meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend_mod[1], facecolor='C0', linestyle='-', linewidth=2, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.15)
plt.fill_betweenx(grid_levels_modified, meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend_mod[1], meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_averaged_trend_mod[1], facecolor='none', edgecolor='C0', linestyle='-', linewidth=0.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.8)
plt.fill_betweenx(grid_levels_modified, meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod[1], meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod[1], facecolor='C1', linestyle='-', linewidth=2, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.175)
plt.fill_betweenx(grid_levels_modified, meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod[0]-meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod[1], meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod[0]+meridional_wind_radiosondes_1980_2024_reconstructed_NHC_averaged_trend_mod[1], facecolor='none', edgecolor='C1', linestyle='-', linewidth=0.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.8)
sub_plot.axhline(c='k')
sub_plot.axvline(c='k')
sub_plot.legend(loc="best", framealpha=0.95).set_zorder(100)
axis_x = u"Meridional wind trend [10$^{-3}$ m/s/year]"
axis_y = u"Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
#sub_plot.set_xlim(round((_min-3.)/5., 0)*5., round((_max+3.)/5., 0)*5.)
sub_plot.set_xlim(-8., 4.)
sub_plot.set_ylim(1000, 50)
#sub_plot.set_yscale('log')
#sub_plot.set_ylim([_min, _max])
#sub_plot.set_xticks(np.linspace(round((_min-3.)/5., 0)*5., round((_max+3.)/5., 0)*5., int(((round((_max+3.)/5., 0)*5.)-(round((_min-3.)/5., 0)*5.))/5.)+1))
#sub_plot.set_xticks(np.linspace(round((_min-3.)/5., 0)*5., round((_max+3.)/5., 0)*5., int(5.*(((round((_max+3.)/5., 0)*5.)-(round((_min-3.)/5., 0)*5.))/5.))+1), minor=True)
sub_plot.set_xticks(np.linspace(-8., 4., 7))
sub_plot.set_xticks(np.linspace(-8., 4., 13), minor=True)
#sub_plot.set_xticks(np.linspace(_min, _max, 11))
#sub_plot.set_xticks(np.linspace(_min, _max, 21), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
#sub_plot.set_yticks(np.linspace(_min, _max, 11))
#sub_plot.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
#sub_plot.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
#sub_plot.set_yticklabels([1000, ' ', ' ', 700, ' ', ' ', 400, ' ', ' ', 100])
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.tight_layout()
plt.savefig(directory_name+"/meridional_wind_ERA5_background_analysis_observations_trend_1980_2024_NHC_reconstructed_mod.pdf", dpi=300)
title = u"Meridional wind trend from background, analysis and observations, ERA5, 1980-2024, NHC"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
#plt.savefig(directory_name+"/meridional_wind_ERA5_background_analysis_observations_trend_1980_2024_NHC_reconstructed_mod.pdf", dpi=300)

meridional_wind_ERA5_ai_1980_2024_original_NHC_mod = np.nanmean(meridional_wind_ERA5_ai_1980_2024_original[:, ::-1, NHC_mask], axis=2)
meridional_wind_ERA5_fg_1980_2024_original_NHC_mod = np.nanmean(meridional_wind_ERA5_fg_1980_2024_original[:, ::-1, NHC_mask], axis=2)
meridional_wind_ERA5_an_1980_2024_original_NHC_mod = np.nanmean(meridional_wind_ERA5_an_1980_2024_original[:, ::-1, NHC_mask], axis=2)
meridional_wind_JRA3Q_an_1980_2024_original_NHC_mod = np.nanmean(meridional_wind_JRA3Q_an_1980_2024_original[:, ::-1, NHC_mask], axis=2)
meridional_wind_JRA55_an_1980_2023_original_NHC_mod = np.nanmean(meridional_wind_JRA55_an_1980_2023_original[:, ::-1, NHC_mask], axis=2)
meridional_wind_MERRA2_an_1980_2024_original_NHC_mod = np.nanmean(meridional_wind_MERRA2_an_1980_2024_original[:, ::-1, NHC_mask], axis=2)
meridional_wind_NOAA_an_1980_2015_original_NHC_mod = np.nanmean(meridional_wind_NOAA_an_1980_2015_original[:, ::-1, NHC_mask], axis=2)

meridional_wind_ERA5_ai_1980_2024_original_mod = np.zeros((len(years), len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
meridional_wind_ERA5_an_1980_2024_original_mod = np.zeros((len(years), len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
meridional_wind_JRA3Q_an_1980_2024_original_mod = np.zeros((len(years), len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
meridional_wind_JRA55_an_1980_2023_original_mod = np.zeros((len(years)-1, len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
meridional_wind_MERRA2_an_1980_2024_original_mod = np.zeros((len(years), len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
meridional_wind_NOAA_an_1980_2015_original_mod = np.zeros((len(years)-9, len(grid_levels_mod), len(unique_lats)), dtype=np.float32)

for lat_index, lat in enumerate(unique_lats):
    lat_mask_2d = (grid_lats == lat)
    if np.sum(lat_mask_2d) == 0:
        continue
    meridional_wind_ERA5_ai_1980_2024_original_mod[:, :, lat_index] = np.nanmean(meridional_wind_ERA5_ai_1980_2024_original[:, ::-1, lat_mask_2d], axis=2)
    meridional_wind_ERA5_an_1980_2024_original_mod[:, :, lat_index] = np.nanmean(meridional_wind_ERA5_an_1980_2024_original[:, ::-1, lat_mask_2d], axis=2)
    meridional_wind_JRA3Q_an_1980_2024_original_mod[:, :, lat_index] = np.nanmean(meridional_wind_JRA3Q_an_1980_2024_original[:, ::-1, lat_mask_2d], axis=2)
    meridional_wind_JRA55_an_1980_2023_original_mod[:, :, lat_index] = np.nanmean(meridional_wind_JRA55_an_1980_2023_original[:, ::-1, lat_mask_2d], axis=2)
    meridional_wind_MERRA2_an_1980_2024_original_mod[:, :, lat_index] = np.nanmean(meridional_wind_MERRA2_an_1980_2024_original[:, ::-1, lat_mask_2d], axis=2)
    meridional_wind_NOAA_an_1980_2015_original_mod[:, :, lat_index] = np.nanmean(meridional_wind_NOAA_an_1980_2015_original[:, ::-1, lat_mask_2d], axis=2)

meridional_wind_ERA5_an_1980_2024_reconstructed_NHC_mod = np.nanmean(meridional_wind_ERA5_an_1980_2024_reconstructed[:, ::-1, NHC_mask], axis=2)
meridional_wind_ERA5_fg_1980_2024_reconstructed_NHC_mod = np.nanmean(meridional_wind_ERA5_fg_1980_2024_reconstructed[:, ::-1, NHC_mask], axis=2)
#meridional_wind_ERA5_fgdep_1980_2024_reconstructed_NHC_mod = np.nanmean(meridional_wind_ERA5_fgdep_1980_2024_reconstructed[:, ::-1, NHC_mask], axis=2)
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
psi_an_ERA5_original = np.zeros((len(years), len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
psi_an_JRA3Q_original = np.zeros((len(years), len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
psi_an_JRA55_original = np.zeros((len(years)-1, len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
psi_an_MERRA2_original = np.zeros((len(years), len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
psi_an_NOAA_original = np.zeros((len(years)-9, len(grid_levels_mod), len(unique_lats)), dtype=np.float32)

integral_ai_ERA5_original = np.zeros((len(years), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
streamfunction_ai_ERA5_original = np.zeros((len(years), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
integral_an_ERA5_original = np.zeros((len(years), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
streamfunction_an_ERA5_original = np.zeros((len(years), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)

#pressure_levels_ERA5 = np.load("pressure_levels_ERA5.npy")
#pressure_levels_ERA5_mod = pressure_levels_ERA5[::-1]
#print(pressure_levels_ERA5_mod)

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
_min = min(min(psi_an_ERA5_original_average), min(psi_NHC_an_ERA5_original_average), min(psi_an_JRA3Q_original_average), min(psi_NHC_an_JRA3Q_original_average), min(psi_an_JRA55_original_average), min(psi_NHC_an_JRA55_original_average), min(psi_an_MERRA2_original_average), min(psi_NHC_an_MERRA2_original_average), min(psi_an_NOAA_original_average), min(psi_NHC_an_NOAA_original_average))
_max = max(max(psi_an_ERA5_original_average), max(psi_NHC_an_ERA5_original_average), max(psi_an_JRA3Q_original_average), max(psi_NHC_an_JRA3Q_original_average), max(psi_an_JRA55_original_average), max(psi_NHC_an_JRA55_original_average), max(psi_an_MERRA2_original_average), max(psi_NHC_an_MERRA2_original_average), max(psi_an_NOAA_original_average), max(psi_NHC_an_NOAA_original_average))
print(_min, _max)
plt.plot(years[:-9], (psi_an_NOAA_original_average-np.mean(psi_an_NOAA_original_average))/np.std(psi_an_NOAA_original_average), color='C2', linestyle='-', linewidth=4, marker='o', markersize=10, alpha=0.4, clip_on=False, zorder=10, label='NOAA original (exact)')
plt.plot(years[:-9], (psi_NHC_an_NOAA_original_average-np.mean(psi_NHC_an_NOAA_original_average))/np.std(psi_NHC_an_NOAA_original_average), color='C2', linestyle=':', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='NOAA original (approx.)')
plt.plot(years, (psi_an_MERRA2_original_average-np.mean(psi_an_MERRA2_original_average))/np.std(psi_an_MERRA2_original_average), color='C6', linestyle='-', linewidth=4, marker='o', markersize=10, alpha=0.4, clip_on=False, zorder=10, label='MERRA-2 original (exact)')
plt.plot(years, (psi_NHC_an_MERRA2_original_average-np.mean(psi_NHC_an_MERRA2_original_average))/np.std(psi_NHC_an_MERRA2_original_average), color='C6', linestyle=':', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='MERRA-2 original (approx.)')
plt.plot(years[:-1], (psi_an_JRA55_original_average-np.mean(psi_an_JRA55_original_average))/np.std(psi_an_JRA55_original_average), color='C5', linestyle='-', linewidth=4, marker='o', markersize=10, alpha=0.4, clip_on=False, zorder=10, label='JRA-55 original (exact)')
plt.plot(years[:-1], (psi_NHC_an_JRA55_original_average-np.mean(psi_NHC_an_JRA55_original_average))/np.std(psi_NHC_an_JRA55_original_average), color='C5', linestyle='--', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='JRA-55 original (approx.)')
plt.plot(years, (psi_an_JRA3Q_original_average-np.mean(psi_an_JRA3Q_original_average))/np.std(psi_an_JRA3Q_original_average), color='C3', linestyle='-', linewidth=4, marker='o', markersize=10, alpha=0.4, clip_on=False, zorder=10, label='JRA-3Q original (exact)')
plt.plot(years, (psi_NHC_an_JRA3Q_original_average-np.mean(psi_NHC_an_JRA3Q_original_average))/np.std(psi_NHC_an_JRA3Q_original_average), color='C3', linestyle='--', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='JRA-3Q original (approx.)')
plt.plot(years, (psi_an_ERA5_original_average-np.mean(psi_an_ERA5_original_average))/np.std(psi_an_ERA5_original_average), color='C0', linestyle='-', linewidth=4, marker='o', markersize=10, alpha=0.4, clip_on=False, zorder=10, label='ERA5 original (exact)')
plt.plot(years, (psi_NHC_an_ERA5_original_average-np.mean(psi_NHC_an_ERA5_original_average))/np.std(psi_NHC_an_ERA5_original_average), color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='ERA5 original (approx.)')
sub_plot.axhline(c="k", zorder=-1)
sub_plot.axvline(c="k", zorder=-1)
sub_plot.legend(ncol=3, loc="best", fontsize=11).set_zorder(100)
axis_x = "Year"
axis_y = r"Stand. time series of $\overline{\tilde\psi}$"
#axis_y = r"$\frac{\overline{\tilde\psi}(t) - \overline{\tilde\psi}_{1980-2024}}{\sigma_{\overline{\tilde\psi}(t)}}$"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim([1979, 2025])
sub_plot.set_xticks(np.linspace(1980, 2020, 9))
sub_plot.set_xticks(np.linspace(1980, 2024, 45), minor=True)
sub_plot.set_ylim(-3., 3.)
#sub_plot.set_ylim(_min, _max)
sub_plot.set_yticks(np.linspace(-3., 3., 7))
#sub_plot.set_yticks(np.linspace(_min, _max, 11))
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_analysis_time_series_1980_2024_NHC_original_space_relative_modified_mod.pdf", dpi=300)
title = r"$\frac{\overline{\tilde\psi}(t) - \overline{\tilde\psi}_{1980-2024}}{\sigma_{\overline{\tilde\psi}(t)}}$ from reanalyses, 1980-2024, NHC, original"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_analysis_time_series_1980_2024_NHC_original_space_relative_modified.pdf", dpi=300)

plt.figure(figsize=fig_size_4)
sub_plot = plt.subplot()
_min = min(min(psi_an_ERA5_original_average), min(psi_NHC_an_ERA5_original_average), min(psi_an_JRA3Q_original_average), min(psi_NHC_an_JRA3Q_original_average), min(psi_an_JRA55_original_average), min(psi_NHC_an_JRA55_original_average), min(psi_an_MERRA2_original_average), min(psi_NHC_an_MERRA2_original_average), min(psi_an_NOAA_original_average), min(psi_NHC_an_NOAA_original_average))
_max = max(max(psi_an_ERA5_original_average), max(psi_NHC_an_ERA5_original_average), max(psi_an_JRA3Q_original_average), max(psi_NHC_an_JRA3Q_original_average), max(psi_an_JRA55_original_average), max(psi_NHC_an_JRA55_original_average), max(psi_an_MERRA2_original_average), max(psi_NHC_an_MERRA2_original_average), max(psi_an_NOAA_original_average), max(psi_NHC_an_NOAA_original_average))
print(_min, _max)
plt.plot(years[:-9], psi_an_NOAA_original_average, color='C2', linestyle='-', linewidth=4, marker='o', markersize=10, alpha=0.4, clip_on=False, zorder=10, label='NOAA original (exact)')
plt.plot(years[:-9], psi_NHC_an_NOAA_original_average, color='C2', linestyle=':', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='NOAA original (approx.)')
plt.plot(years, psi_an_MERRA2_original_average, color='C6', linestyle='-', linewidth=4, marker='o', markersize=10, alpha=0.4, clip_on=False, zorder=10, label='MERRA-2 original (exact)')
plt.plot(years, psi_NHC_an_MERRA2_original_average, color='C6', linestyle=':', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='MERRA-2 original (approx.)')
plt.plot(years[:-1], psi_an_JRA55_original_average, color='C5', linestyle='-', linewidth=4, marker='o', markersize=10, alpha=0.4, clip_on=False, zorder=10, label='JRA-55 original (exact)')
plt.plot(years[:-1], psi_NHC_an_JRA55_original_average, color='C5', linestyle='--', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='JRA-55 original (approx.)')
plt.plot(years, psi_an_JRA3Q_original_average, color='C3', linestyle='-', linewidth=4, marker='o', markersize=10, alpha=0.4, clip_on=False, zorder=10, label='JRA-3Q original (exact)')
plt.plot(years, psi_NHC_an_JRA3Q_original_average, color='C3', linestyle='--', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='JRA-3Q original (approx.)')
plt.plot(years, psi_an_ERA5_original_average, color='C0', linestyle='-', linewidth=4, marker='o', markersize=10, alpha=0.4, clip_on=False, zorder=10, label='ERA5 original (exact)')
plt.plot(years, psi_NHC_an_ERA5_original_average, color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='ERA5 original (approx.)')
sub_plot.axhline(c="k", zorder=-1)
sub_plot.axvline(c="k", zorder=-1)
sub_plot.legend(ncol=3, loc="best", fontsize=11).set_zorder(100)
axis_x = "Year"
axis_y = r"Time series of $\overline{\tilde\psi}$ [10$^{11}$ kg/s]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim([1979, 2025])
sub_plot.set_xticks(np.linspace(1980, 2020, 9))
sub_plot.set_xticks(np.linspace(1980, 2024, 45), minor=True)
sub_plot.set_ylim(0.2, 0.55)
#sub_plot.set_ylim(_min, _max)
sub_plot.set_yticks(np.linspace(0.2, 0.5, 4))
sub_plot.set_yticks(np.linspace(0.2, 0.55, 8), minor=True)
#sub_plot.set_yticks(np.linspace(_min, _max, 11))
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
#title = "Time series of NHC stream function, original"
#sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_analysis_time_series_1980_2024_NHC_comparison_original_space_modified_mod.pdf", dpi=300)
title = r"$\overline{\tilde\psi}$(t), 1980-2024, NHC"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_analysis_time_series_1980_2024_NHC_comparison_original_space_modified.pdf", dpi=300)

plt.figure(figsize=fig_size_4)
sub_plot = plt.subplot()
_min = min(min(psi_NHC_an_ERA5_original_average), min(psi_NHC_an_JRA3Q_original_average), min(psi_NHC_an_JRA55_original_average), min(psi_NHC_an_MERRA2_original_average), min(psi_NHC_an_NOAA_original_average))
_max = max(max(psi_NHC_an_ERA5_original_average), max(psi_NHC_an_JRA3Q_original_average), max(psi_NHC_an_JRA55_original_average), max(psi_NHC_an_MERRA2_original_average), max(psi_NHC_an_NOAA_original_average))
print(_min, _max)
plt.plot(years[:-9], (psi_NHC_an_NOAA_original_average-np.mean(psi_NHC_an_NOAA_original_average))/np.std(psi_NHC_an_NOAA_original_average), color='C2', linestyle=':', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='NOAA')
plt.plot(years, (psi_NHC_an_MERRA2_original_average-np.mean(psi_NHC_an_MERRA2_original_average))/np.std(psi_NHC_an_MERRA2_original_average), color='C6', linestyle=':', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='MERRA-2')
plt.plot(years[:-1], (psi_NHC_an_JRA55_original_average-np.mean(psi_NHC_an_JRA55_original_average))/np.std(psi_NHC_an_JRA55_original_average), color='C5', linestyle='--', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='JRA-55')
plt.plot(years, (psi_NHC_an_JRA3Q_original_average-np.mean(psi_NHC_an_JRA3Q_original_average))/np.std(psi_NHC_an_JRA3Q_original_average), color='C3', linestyle='--', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='JRA-3Q')
plt.plot(years, (psi_NHC_an_ERA5_original_average-np.mean(psi_NHC_an_ERA5_original_average))/np.std(psi_NHC_an_ERA5_original_average), color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='ERA5')
sub_plot.axhline(c="k", zorder=-1)
sub_plot.axvline(c="k", zorder=-1)
sub_plot.legend(ncol=3, loc="best", framealpha=0.95).set_zorder(100)
axis_x = "Year"
axis_y = r"Stand. time series of $\overline{\tilde\psi}$"
#axis_y = r"$\frac{\overline{\tilde\psi}(t) - \overline{\tilde\psi}_{1980-2024}}{\sigma_{\overline{\tilde\psi}(t)}}$"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim([1979, 2025])
sub_plot.set_xticks(np.linspace(1980, 2020, 9))
sub_plot.set_xticks(np.linspace(1980, 2024, 45), minor=True)
sub_plot.set_ylim(-3., 4.)
#sub_plot.set_ylim(_min, _max)
sub_plot.set_yticks(np.linspace(-3., 4., 8))
sub_plot.set_yticks(np.linspace(-3., 4., 15), minor=True)
#sub_plot.set_yticks(np.linspace(_min, _max, 11))
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_ERA5_analysis_observations_time_series_1980_2024_NHC_original_space_relative_modified_mod.pdf", dpi=300)
title = r"$\frac{\overline{\tilde\psi}(t) - \overline{\tilde\psi}_{1980-2024}}{\sigma_{\overline{\tilde\psi}(t)}}$ from reanalyses, 1980-2024, NHC, original"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_ERA5_analysis_observations_time_series_1980_2024_NHC_original_space_relative_modified.pdf", dpi=300)

plt.figure(figsize=fig_size_4)
sub_plot = plt.subplot()
_min = min(min(psi_NHC_an_ERA5_original_average), min(psi_NHC_fg_ERA5_original_average), min(psi_NHC_an_JRA3Q_original_average), min(psi_NHC_an_JRA55_original_average), min(psi_NHC_an_MERRA2_original_average), min(psi_NHC_an_NOAA_original_average))
_max = max(max(psi_NHC_an_ERA5_original_average), max(psi_NHC_fg_ERA5_original_average), max(psi_NHC_an_JRA3Q_original_average), max(psi_NHC_an_JRA55_original_average), max(psi_NHC_an_MERRA2_original_average), max(psi_NHC_an_NOAA_original_average))
print("(min, max) for averaged psi_NHC original: ", _min, _max)
#plt.plot(years[:-9], psi_NHC_an_NOAA_original_average, color='C2', linestyle=':', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='NOAA')
#plt.plot(years, psi_NHC_an_MERRA2_original_average, color='C6', linestyle=':', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='MERRA-2')
#plt.plot(years[:-1], psi_NHC_an_JRA55_original_average, color='C5', linestyle='--', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='JRA-55')
#plt.plot(years, psi_NHC_an_JRA3Q_original_average, color='C3', linestyle='--', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='JRA-3Q')
plt.plot(years, psi_NHC_fg_ERA5_original_average, color='C9', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='ERA5 bg.')
plt.plot(years, psi_NHC_an_ERA5_original_average, color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='ERA5 an.')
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
#sub_plot.set_ylim(_min, _max)
sub_plot.set_yticks(np.linspace(0.1, 0.7, 4))
sub_plot.set_yticks(np.linspace(0.1, 0.7, 7), minor=True)
#sub_plot.set_yticks(np.linspace(_min, _max, 11))
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
title = "Time series of NHC stream function, original"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_ERA5_analysis_background_time_series_1980_2024_NHC_original_space_mod.pdf", dpi=300)
title = r"$\overline{\tilde\psi}$(t), 1980-2024, NHC, original"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_ERA5_analysis_background_time_series_1980_2024_NHC_original_space.pdf", dpi=300)

psi_NHC_ai_ERA5_reconstructed_average = 10**(-11)*constant*psi_NHC_ai_ERA5_reconstructed_average
psi_NHC_fg_ERA5_reconstructed_average = 10**(-11)*constant*psi_NHC_fg_ERA5_reconstructed_average
psi_NHC_an_ERA5_reconstructed_average = 10**(-11)*constant*psi_NHC_an_ERA5_reconstructed_average
psi_NHC_an_JRA3Q_reconstructed_average = 10**(-11)*constant*psi_NHC_an_JRA3Q_reconstructed_average
psi_NHC_an_JRA55_reconstructed_average = 10**(-11)*constant*psi_NHC_an_JRA55_reconstructed_average
psi_NHC_an_MERRA2_reconstructed_average = 10**(-11)*constant*psi_NHC_an_MERRA2_reconstructed_average
psi_NHC_an_NOAA_reconstructed_average = 10**(-11)*constant*psi_NHC_an_NOAA_reconstructed_average
psi_NHC_radiosondes_2015_reconstructed_average = 10**(-11)*constant*psi_NHC_radiosondes_2015_reconstructed_average
psi_NHC_radiosondes_reconstructed_average = 10**(-11)*constant*psi_NHC_radiosondes_reconstructed_average

plt.figure(figsize=fig_size_4)
sub_plot = plt.subplot()
_min = min(min(psi_NHC_an_ERA5_reconstructed_average), min(psi_NHC_radiosondes_reconstructed_average), min(psi_NHC_an_JRA55_reconstructed_average), min(psi_NHC_an_MERRA2_reconstructed_average), min(psi_NHC_an_NOAA_reconstructed_average))
_max = max(max(psi_NHC_an_ERA5_reconstructed_average), max(psi_NHC_radiosondes_reconstructed_average), max(psi_NHC_an_JRA55_reconstructed_average), max(psi_NHC_an_MERRA2_reconstructed_average), max(psi_NHC_an_NOAA_reconstructed_average))
print(_min, _max)
plt.plot(years[:-9], (psi_NHC_an_NOAA_reconstructed_average-np.mean(psi_NHC_an_NOAA_reconstructed_average))/np.std(psi_NHC_an_NOAA_reconstructed_average), color='C2', linestyle=':', linewidth=2, marker='o', markersize=6, label='NOAA')
#plt.plot(years[:-9], (psi_NHC_radiosondes_2015_reconstructed_average-np.mean(psi_NHC_radiosondes_2015_reconstructed_average))/np.std(psi_NHC_radiosondes_2015_reconstructed_average), color='C7', linestyle='-', linewidth=2, marker='o', markersize=6, label='NOAA obs')
plt.plot(years, (psi_NHC_an_MERRA2_reconstructed_average-np.mean(psi_NHC_an_MERRA2_reconstructed_average))/np.std(psi_NHC_an_MERRA2_reconstructed_average), color='C6', linestyle=':', linewidth=2, marker='o', markersize=6, label='MERRA-2')
plt.plot(years[:-1], (psi_NHC_an_JRA55_reconstructed_average-np.mean(psi_NHC_an_JRA55_reconstructed_average))/np.std(psi_NHC_an_JRA55_reconstructed_average), color='C5', linestyle='--', linewidth=2, marker='o', markersize=6, label='JRA-55')
plt.plot(years, (psi_NHC_an_JRA3Q_reconstructed_average-np.mean(psi_NHC_an_JRA3Q_reconstructed_average))/np.std(psi_NHC_an_JRA3Q_reconstructed_average), color='C3', linestyle='--', linewidth=2, marker='o', markersize=6, label='JRA-3Q')
plt.plot(years, (psi_NHC_an_ERA5_reconstructed_average-np.mean(psi_NHC_an_ERA5_reconstructed_average))/np.std(psi_NHC_an_ERA5_reconstructed_average), color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, label='ERA5')
plt.plot(years, (psi_NHC_radiosondes_reconstructed_average-np.mean(psi_NHC_radiosondes_reconstructed_average))/np.std(psi_NHC_radiosondes_reconstructed_average), color='C1', linestyle='-', linewidth=2, marker='o', markersize=6, label='obs.')
sub_plot.axhline(c="k", zorder=-1)
sub_plot.axvline(c="k", zorder=-1)
sub_plot.legend(ncol=3, loc="best", framealpha=0.95)
axis_x = "Year"
axis_y = r"Stand. time series of $\overline{\tilde\psi}$"
#axis_y = r"$\left(\overline{\tilde\psi}(t) - \overline{\tilde\psi}_{1980-2024}\right)/\left(\sigma_{\overline{\tilde\psi}(t)}\right)$"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim([1979, 2025])
sub_plot.set_xticks(np.linspace(1980, 2020, 9))
sub_plot.set_xticks(np.linspace(1980, 2024, 45), minor=True)
sub_plot.set_ylim(-3., 4.)
#sub_plot.set_ylim(_min, _max)
sub_plot.set_yticks(np.linspace(-3., 4., 8))
sub_plot.set_yticks(np.linspace(-3., 4., 15), minor=True)
#sub_plot.set_yticks(np.linspace(_min, _max, 11))
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_analysis_observations_time_series_1980_2024_NHC_reconstructed_relative_modified_mod.pdf", dpi=300)
title = r"$\frac{\overline{\tilde\psi}(t) - \overline{\tilde\psi}_{1980-2024}}{\sigma_{\overline{\tilde\psi}(t)}}$ from analyses and observations, 1980-2024, NHC"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_analysis_observations_time_series_1980_2024_NHC_reconstructed_relative_modified.pdf", dpi=300)

plt.figure(figsize=fig_size_4)
sub_plot = plt.subplot()
_min = min(min(psi_NHC_an_ERA5_reconstructed_average), min(psi_NHC_radiosondes_reconstructed_average), min(psi_NHC_an_JRA55_reconstructed_average), min(psi_NHC_an_MERRA2_reconstructed_average), min(psi_NHC_an_NOAA_reconstructed_average))
_max = max(max(psi_NHC_an_ERA5_reconstructed_average), max(psi_NHC_radiosondes_reconstructed_average), max(psi_NHC_an_JRA55_reconstructed_average), max(psi_NHC_an_MERRA2_reconstructed_average), max(psi_NHC_an_NOAA_reconstructed_average))
print(_min, _max)
plt.plot(years[:-9], (psi_NHC_radiosondes_reconstructed_average[:-9]-psi_NHC_an_NOAA_reconstructed_average), color='C2', linestyle=':', linewidth=2, marker='o', markersize=6, label='NOAA')
#plt.plot(years[:-9], (psi_NHC_radiosondes_reconstructed_average[:-9]-psi_NHC_radiosondes_2015_reconstructed_average), color='C7', linestyle='-', linewidth=2, marker='o', markersize=6, label='NOAA obs')
plt.plot(years, (psi_NHC_radiosondes_reconstructed_average-psi_NHC_an_MERRA2_reconstructed_average), color='C6', linestyle=':', linewidth=2, marker='o', markersize=6, label='MERRA-2')
plt.plot(years[:-1], (psi_NHC_radiosondes_reconstructed_average[:-1]-psi_NHC_an_JRA55_reconstructed_average), color='C5', linestyle='--', linewidth=2, marker='o', markersize=6, label='JRA-55')
plt.plot(years, (psi_NHC_radiosondes_reconstructed_average-psi_NHC_an_JRA3Q_reconstructed_average), color='C3', linestyle='--', linewidth=2, marker='o', markersize=6, label='JRA-3Q')
#plt.plot(years, (psi_NHC_radiosondes_reconstructed_average-psi_NHC_fg_ERA5_reconstructed_average), color='C9', linestyle='-', linewidth=2, marker='o', markersize=6, label='ERA5 bg.')
plt.plot(years, (psi_NHC_radiosondes_reconstructed_average-psi_NHC_an_ERA5_reconstructed_average), color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, label='ERA5')
#plt.plot(years, (psi_NHC_radiosondes_reconstructed_average-psi_NHC_radiosondes_reconstructed_average), color='C1', linestyle='-', linewidth=2, marker='o', markersize=6, label='obs.')
sub_plot.axhline(c="k", zorder=-1)
sub_plot.axvline(c="k", zorder=-1)
sub_plot.legend(ncol=3, loc="best", framealpha=0.95)
axis_x = "Year"
axis_y = r"Time series of ($\overline{\tilde\psi}_{obs.}$ - $\overline{\tilde\psi}_{an.}$) [10$^{11}$ kg/s]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim([1979, 2025])
sub_plot.set_xticks(np.linspace(1980, 2020, 9))
sub_plot.set_xticks(np.linspace(1980, 2024, 45), minor=True)
sub_plot.set_ylim(-0.15, 0.25)
#sub_plot.set_ylim(_min, _max)
sub_plot.set_yticks(np.linspace(-0.1, 0.2, 4))
sub_plot.set_yticks(np.linspace(-0.15, 0.25, 9), minor=True)
#sub_plot.set_yticks(np.linspace(_min, _max, 11))
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
title = "Time series of NHC stream function differences"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_analysis_observations_time_series_1980_2024_NHC_reconstructed_difference_modified_mod.pdf", dpi=300)
title = r"$\overline{\tilde\psi}_{obs.}$(t) - $\overline{\tilde\psi}_{an.}$(t), 1980-2024, NHC"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_analysis_observations_time_series_1980_2024_NHC_reconstructed_difference_modified.pdf", dpi=300)

plt.figure(figsize=fig_size_4)
sub_plot = plt.subplot()
_min = min(min(psi_NHC_an_ERA5_reconstructed_average), min(psi_NHC_radiosondes_reconstructed_average), min(psi_NHC_an_JRA55_reconstructed_average), min(psi_NHC_an_MERRA2_reconstructed_average), min(psi_NHC_an_NOAA_reconstructed_average))
_max = max(max(psi_NHC_an_ERA5_reconstructed_average), max(psi_NHC_radiosondes_reconstructed_average), max(psi_NHC_an_JRA55_reconstructed_average), max(psi_NHC_an_MERRA2_reconstructed_average), max(psi_NHC_an_NOAA_reconstructed_average))
print(_min, _max)
plt.plot(years[:-9], (psi_NHC_an_NOAA_reconstructed_average-psi_NHC_radiosondes_reconstructed_average[:-9]), color='C2', linestyle=':', linewidth=2, marker='o', markersize=6, label='NOAA')
#plt.plot(years[:-9], (psi_NHC_radiosondes_2015_reconstructed_average-psi_NHC_radiosondes_reconstructed_average[:-9]), color='C7', linestyle='-', linewidth=2, marker='o', markersize=6, label='NOAA obs')
plt.plot(years, (psi_NHC_an_MERRA2_reconstructed_average-psi_NHC_radiosondes_reconstructed_average), color='C6', linestyle=':', linewidth=2, marker='o', markersize=6, label='MERRA-2')
plt.plot(years[:-1], (psi_NHC_an_JRA55_reconstructed_average-psi_NHC_radiosondes_reconstructed_average[:-1]), color='C5', linestyle='--', linewidth=2, marker='o', markersize=6, label='JRA-55')
plt.plot(years, (psi_NHC_an_JRA3Q_reconstructed_average-psi_NHC_radiosondes_reconstructed_average), color='C3', linestyle='--', linewidth=2, marker='o', markersize=6, label='JRA-3Q')
plt.plot(years, (psi_NHC_fg_ERA5_reconstructed_average-psi_NHC_radiosondes_reconstructed_average), color='C9', linestyle='-', linewidth=2, marker='o', markersize=6, label='ERA5 bg.')
plt.plot(years, (psi_NHC_an_ERA5_reconstructed_average-psi_NHC_radiosondes_reconstructed_average), color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, label='ERA5 an.')
#plt.plot(years, (psi_NHC_radiosondes_reconstructed_average-psi_NHC_radiosondes_reconstructed_average), color='C1', linestyle='-', linewidth=2, marker='o', markersize=6, label='obs.')
sub_plot.axhline(c="k", zorder=-1)
sub_plot.axvline(c="k", zorder=-1)
sub_plot.legend(ncol=3, loc="best", framealpha=0.95)
axis_x = "Year"
axis_y = r"Time series of ($\overline{\tilde\psi}$ - $\overline{\tilde\psi}_{obs.}$) [10$^{11}$ kg/s]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim([1979, 2025])
sub_plot.set_xticks(np.linspace(1980, 2020, 9))
sub_plot.set_xticks(np.linspace(1980, 2024, 45), minor=True)
sub_plot.set_ylim(-0.25, 0.2)
#sub_plot.set_ylim(_min, _max)
sub_plot.set_yticks(np.linspace(-0.2, 0.2, 5))
sub_plot.set_yticks(np.linspace(-0.25, 0.2, 10), minor=True)
#sub_plot.set_yticks(np.linspace(_min, _max, 11))
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
title = "Time series of NHC stream function differences"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_analysis_background_observations_time_series_1980_2024_NHC_reconstructed_difference_modified_mod.pdf", dpi=300)
title = r"$\overline{\tilde\psi}$(t) - $\overline{\tilde\psi}_{obs.}$(t), 1980-2024, NHC"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_analysis_background_observations_time_series_1980_2024_NHC_reconstructed_difference_modified.pdf", dpi=300)

plt.figure(figsize=fig_size_4)
sub_plot = plt.subplot()
_min = min(min(psi_NHC_radiosondes_reconstructed_average), min(psi_NHC_an_ERA5_reconstructed_average), min(psi_NHC_an_JRA3Q_reconstructed_average), min(psi_NHC_an_JRA55_reconstructed_average), min(psi_NHC_an_MERRA2_reconstructed_average), min(psi_NHC_an_NOAA_reconstructed_average))
_max = max(max(psi_NHC_radiosondes_reconstructed_average), max(psi_NHC_an_ERA5_reconstructed_average), max(psi_NHC_an_JRA3Q_reconstructed_average), max(psi_NHC_an_JRA55_reconstructed_average), max(psi_NHC_an_MERRA2_reconstructed_average), max(psi_NHC_an_NOAA_reconstructed_average))
print("(min, max) for averaged psi_NHC: ", _min, _max)
plt.plot(years[:-9], psi_NHC_an_NOAA_reconstructed_average, color='C2', linestyle=':', linewidth=2, marker='o', markersize=6, label='NOAA')
#plt.plot(years[:-9], psi_NHC_radiosondes_2015_reconstructed_average, color='C7', linestyle='-', linewidth=2, marker='o', markersize=6, label='NOAA obs')
plt.plot(years, psi_NHC_an_MERRA2_reconstructed_average, color='C6', linestyle=':', linewidth=2, marker='o', markersize=6, label='MERRA-2')
plt.plot(years[:-1], psi_NHC_an_JRA55_reconstructed_average, color='C5', linestyle='--', linewidth=2, marker='o', markersize=6, label='JRA-55')
plt.plot(years, psi_NHC_an_JRA3Q_reconstructed_average, color='C3', linestyle='--', linewidth=2, marker='o', markersize=6, label='JRA-3Q')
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
#sub_plot.set_ylim(_min, _max)
sub_plot.set_yticks(np.linspace(0.1, 0.7, 4))
sub_plot.set_yticks(np.linspace(0.1, 0.7, 7), minor=True)
#sub_plot.set_yticks(np.linspace(_min, _max, 11))
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
#title = "Time series of NHC stream function"
#sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_analysis_observations_time_series_1980_2024_NHC_reconstructed_modified_mod.pdf", dpi=300)
title = r"$\overline{\tilde\psi}$(t), 1980-2024, NHC"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_analysis_observations_time_series_1980_2024_NHC_reconstructed_modified.pdf", dpi=300)

plt.figure(figsize=fig_size_4)
sub_plot = plt.subplot()
_min = min(min(psi_NHC_an_ERA5_original_average), min(psi_NHC_an_JRA3Q_original_average), min(psi_NHC_an_JRA55_original_average), min(psi_NHC_an_MERRA2_original_average), min(psi_NHC_an_NOAA_original_average))
_max = max(max(psi_NHC_an_ERA5_original_average), max(psi_NHC_an_JRA3Q_original_average), max(psi_NHC_an_JRA55_original_average), max(psi_NHC_an_MERRA2_original_average), max(psi_NHC_an_NOAA_original_average))
plt.plot(years[:-9], psi_NHC_an_NOAA_original_average, color='C2', linestyle=':', linewidth=2, marker='o', markersize=6, label='NOAA original')
plt.plot(years, psi_NHC_an_MERRA2_original_average, color='C6', linestyle=':', linewidth=2, marker='o', markersize=6, label='MERRA-2 original')
plt.plot(years[:-1], psi_NHC_an_JRA55_original_average, color='C5', linestyle='--', linewidth=2, marker='o', markersize=6, label='JRA-55 original')
plt.plot(years, psi_NHC_an_JRA3Q_original_average, color='C3', linestyle='--', linewidth=2, marker='o', markersize=6, label='JRA-3Q original')
plt.plot(years, psi_NHC_an_ERA5_original_average, color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, label='ERA5 original')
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
#sub_plot.set_ylim(_min, _max)
sub_plot.set_yticks(np.linspace(0.2, 0.5, 4))
sub_plot.set_yticks(np.linspace(0.2, 0.55, 8), minor=True)
#sub_plot.set_yticks(np.linspace(_min, _max, 11))
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
#title = "Time series of NHC stream function, original"
#sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_analysis_time_series_1980_2024_NHC_original_space_modified_mod.pdf", dpi=300)
title = r"$\overline{\tilde\psi}$(t), 1980-2024, NHC"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_analysis_time_series_1980_2024_NHC_original_space_modified.pdf", dpi=300)

plt.figure(figsize=(2, 3))
axis_x = r"$\overline{\tilde\psi}$ [10$^{11}$ kg/s]"
label_size = matplotlib.rcParams['axes.labelsize'] # Could be a number or string like 'medium'
plt.title(axis_x, fontsize=label_size)
plt.axis('off')
plt.savefig(directory_name+"/xlabel.pdf", dpi=300)

psi_NHC_fg_ERA5_original = 10**(-11)*constant*psi_NHC_fg_ERA5_original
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
plt.plot(np.mean(psi_NHC_an_NOAA_original[:, :], axis=0), grid_levels_mod, color='C2', linestyle=':', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label=r'$^*$$^*$NOAA')
plt.plot(np.mean(psi_NHC_an_MERRA2_original[:, :], axis=0), grid_levels_mod, color='C6', linestyle=':', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='MERRA-2')
plt.plot(np.mean(psi_NHC_an_JRA55_original[:, :], axis=0), grid_levels_mod, color='C5', linestyle='--', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label=r'$^*$JRA-55')
plt.plot(np.mean(psi_NHC_an_JRA3Q_original[:, :], axis=0), grid_levels_mod, color='C3', linestyle='--', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='JRA-3Q')
plt.plot(np.mean(psi_NHC_an_ERA5_original[:, :], axis=0), grid_levels_mod, color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='ERA5')
sub_plot.axvline(c='k', zorder=-1)
sub_plot.legend(loc="best", framealpha=0.95)
axis_x = "Meridional wind [m/s]"
#axis_x = r"$\overline{\tilde\psi}$ [10$^{11}$ kg/s]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
#sub_plot.set_xlim(round(_min-0.07, 1), round(_max+0.07, 1))
sub_plot.set_xlim(-0.2, 0.6)
sub_plot.set_ylim(1000, 50)
#sub_plot.set_yscale('log')
#sub_plot.set_ylim([_min, _max])
#sub_plot.set_xticks(np.linspace(round(_min-0.07, 1), round(_max+0.07, 1), int(10.*(round(_max+0.07, 1)-round(_min-0.07, 1)))+1))
#sub_plot.set_xticks(np.linspace(round(_min-0.07, 1), round(_max+0.07, 1), int(50.*(round(_max+0.07, 1)-round(_min-0.07, 1)))+1), minor=True)
sub_plot.set_xticks(np.linspace(-0.2, 0.6, 5))
sub_plot.set_xticks(np.linspace(-0.2, 0.6, 9), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
#sub_plot.set_yticks(np.linspace(_min, _max, 11))
#sub_plot.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
#sub_plot.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
#sub_plot.set_yticklabels([1000, ' ', ' ', 700, ' ', ' ', 400, ' ', ' ', 100])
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

plt.figure(figsize=fig_size_3)
sub_plot = plt.subplot()
_min = np.nanmin(psi_NHC_an_ERA5_original)
_max = np.nanmax(psi_NHC_an_ERA5_original)
print(_min, _max)
plt.plot(np.mean(psi_NHC_fg_ERA5_original[:, :], axis=0), grid_levels_mod, color='C9', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='ERA5 bg.')
plt.plot(np.mean(psi_NHC_an_ERA5_original[:, :], axis=0), grid_levels_mod, color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='ERA5 an.')
sub_plot.axvline(c='k', zorder=-1)
sub_plot.legend(loc="best", framealpha=0.95)
axis_x = "Meridional wind [m/s]"
#axis_x = r"$\overline{\tilde\psi}$ [10$^{11}$ kg/s]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
#sub_plot.set_xlim(round(_min-0.07, 1), round(_max+0.07, 1))
sub_plot.set_xlim(-0.2, 0.6)
sub_plot.set_ylim(1000, 50)
#sub_plot.set_yscale('log')
#sub_plot.set_ylim([_min, _max])
#sub_plot.set_xticks(np.linspace(round(_min-0.07, 1), round(_max+0.07, 1), int(10.*(round(_max+0.07, 1)-round(_min-0.07, 1)))+1))
#sub_plot.set_xticks(np.linspace(round(_min-0.07, 1), round(_max+0.07, 1), int(50.*(round(_max+0.07, 1)-round(_min-0.07, 1)))+1), minor=True)
sub_plot.set_xticks(np.linspace(-0.2, 0.6, 5))
sub_plot.set_xticks(np.linspace(-0.2, 0.6, 9), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
#sub_plot.set_yticks(np.linspace(_min, _max, 11))
#sub_plot.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
#sub_plot.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
#sub_plot.set_yticklabels([1000, ' ', ' ', 700, ' ', ' ', 400, ' ', ' ', 100])
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.xaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
title = "NHC, ERA5 original"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_ERA5_analysis_1980_2024_NHC_original_space_modified_mod.pdf", dpi=300)
title = r"$\overline{\tilde\psi}$(p) from ERA5, 1980-2024, NHC, original"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_ERA5_analysis_1980_2024_NHC_original_space_modified.pdf", dpi=300)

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
plt.plot(np.mean(psi_NHC_an_NOAA_Voronoi[:, :], axis=0), grid_levels_mod, color='C2', linestyle=':', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label=r'$^*$$^*$NOAA')
plt.plot(np.mean(psi_NHC_an_MERRA2_Voronoi[:, :], axis=0), grid_levels_mod, color='C6', linestyle=':', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='MERRA-2')
plt.plot(np.mean(psi_NHC_an_JRA55_Voronoi[:, :], axis=0), grid_levels_mod, color='C5', linestyle='--', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label=r'$^*$JRA-55')
plt.plot(np.mean(psi_NHC_an_JRA3Q_Voronoi[:, :], axis=0), grid_levels_mod, color='C3', linestyle='--', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='JRA-3Q')
plt.plot(np.mean(psi_NHC_an_ERA5_Voronoi[:, :], axis=0), grid_levels_mod, color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='ERA5')
plt.plot(np.mean(psi_NHC_radiosondes_Voronoi[:, :], axis=0), grid_levels_mod, color='C1', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='obs.')
sub_plot.axvline(c='k', zorder=-1)
sub_plot.legend(loc="best", framealpha=0.95)
axis_x = "Meridional wind [m/s]"
#axis_x = r"$\overline{\tilde\psi}$ [10$^{11}$ kg/s]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
#sub_plot.set_xlim(round(_min-0.07, 1), round(_max+0.07, 1))
sub_plot.set_xlim(-0.2, 1.)
sub_plot.set_ylim(1000, 50)
#sub_plot.set_yscale('log')
#sub_plot.set_ylim([_min, _max])
#sub_plot.set_xticks(np.linspace(round(_min-0.07, 1), round(_max+0.07, 1), int(10.*(round(_max+0.07, 1)-round(_min-0.07, 1)))+1))
#sub_plot.set_xticks(np.linspace(round(_min-0.07, 1), round(_max+0.07, 1), int(50.*(round(_max+0.07, 1)-round(_min-0.07, 1)))+1), minor=True)
sub_plot.set_xticks(np.linspace(-0.2, 1., 7))
sub_plot.set_xticks(np.linspace(-0.2, 1., 13), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
#sub_plot.set_yticks(np.linspace(_min, _max, 11))
#sub_plot.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
#sub_plot.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
#sub_plot.set_yticklabels([1000, ' ', ' ', 700, ' ', ' ', 400, ' ', ' ', 100])
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.xaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
title = "NHC, nearest-neighbour"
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

if extended_statistics == True:
    ERA5_an_psi_NHC = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(grid_levels_mod)), dtype=np.float32)
    ERA5_fg_psi_NHC = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(grid_levels_mod)), dtype=np.float32)
    JRA3Q_an_psi_NHC = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(grid_levels_mod)), dtype=np.float32)
    JRA55_an_psi_NHC = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(grid_levels_mod)), dtype=np.float32)
    MERRA2_an_psi_NHC = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(grid_levels_mod)), dtype=np.float32)
    NOAA_an_psi_NHC = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(grid_levels_mod)), dtype=np.float32)
    radiosondes_psi_NHC = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(grid_levels_mod)), dtype=np.float32)
    radiosondes_2015_psi_NHC = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(grid_levels_mod)), dtype=np.float32)

    ERA5_an_psi_NHC_years = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(years), len(grid_levels_mod)), dtype=np.float32)
    ERA5_fg_psi_NHC_years = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(years), len(grid_levels_mod)), dtype=np.float32)
    JRA3Q_an_psi_NHC_years = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(years), len(grid_levels_mod)), dtype=np.float32)
    JRA55_an_psi_NHC_years = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(years)-1, len(grid_levels_mod)), dtype=np.float32)
    MERRA2_an_psi_NHC_years = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(years), len(grid_levels_mod)), dtype=np.float32)
    NOAA_an_psi_NHC_years = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(years)-9, len(grid_levels_mod)), dtype=np.float32)
    radiosondes_psi_NHC_years = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(years), len(grid_levels_mod)), dtype=np.float32)
    radiosondes_2015_psi_NHC_years = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(years)-9, len(grid_levels_mod)), dtype=np.float32)
else:
    ERA5_an_psi_NHC = np.zeros((len(good_reconstructions), len(grid_levels_mod)), dtype=np.float32)
    ERA5_fg_psi_NHC = np.zeros((len(good_reconstructions), len(grid_levels_mod)), dtype=np.float32)
    JRA3Q_an_psi_NHC = np.zeros((len(good_reconstructions), len(grid_levels_mod)), dtype=np.float32)
    JRA55_an_psi_NHC = np.zeros((len(good_reconstructions), len(grid_levels_mod)), dtype=np.float32)
    MERRA2_an_psi_NHC = np.zeros((len(good_reconstructions), len(grid_levels_mod)), dtype=np.float32)
    NOAA_an_psi_NHC = np.zeros((len(good_reconstructions), len(grid_levels_mod)), dtype=np.float32)
    radiosondes_psi_NHC = np.zeros((len(good_reconstructions), len(grid_levels_mod)), dtype=np.float32)
    radiosondes_2015_psi_NHC = np.zeros((len(good_reconstructions), len(grid_levels_mod)), dtype=np.float32)

    ERA5_an_psi_NHC_years = np.zeros((len(good_reconstructions), len(years), len(grid_levels_mod)), dtype=np.float32)
    ERA5_fg_psi_NHC_years = np.zeros((len(good_reconstructions), len(years), len(grid_levels_mod)), dtype=np.float32)
    JRA3Q_an_psi_NHC_years = np.zeros((len(good_reconstructions), len(years), len(grid_levels_mod)), dtype=np.float32)
    JRA55_an_psi_NHC_years = np.zeros((len(good_reconstructions), len(years)-1, len(grid_levels_mod)), dtype=np.float32)
    MERRA2_an_psi_NHC_years = np.zeros((len(good_reconstructions), len(years), len(grid_levels_mod)), dtype=np.float32)
    NOAA_an_psi_NHC_years = np.zeros((len(good_reconstructions), len(years)-9, len(grid_levels_mod)), dtype=np.float32)
    radiosondes_psi_NHC_years = np.zeros((len(good_reconstructions), len(years), len(grid_levels_mod)), dtype=np.float32)
    radiosondes_2015_psi_NHC_years = np.zeros((len(good_reconstructions), len(years)-9, len(grid_levels_mod)), dtype=np.float32)

for rec in range(len(good_reconstructions)):
    print(good_reconstructions[rec])
    psi_NHC_ERA5_an = np.load(source_versions+good_reconstructions[rec]+"/streamfunction_ERA5_analysis_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+good_reconstructions[rec]+".npy")
    psi_NHC_ERA5_fg = np.load(source_versions+good_reconstructions[rec]+"/streamfunction_ERA5_background_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+good_reconstructions[rec]+".npy")
    psi_NHC_JRA3Q_an = np.load(source_versions+good_reconstructions[rec]+"/streamfunction_JRA3Q_analysis_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+good_reconstructions[rec]+".npy")
    psi_NHC_JRA55_an = np.load(source_versions+good_reconstructions[rec]+"/streamfunction_JRA55_analysis_1980_2023_NHC_reconstructed_"+reanalysis_mapping+"_v"+good_reconstructions[rec]+".npy")
    psi_NHC_MERRA2_an = np.load(source_versions+good_reconstructions[rec]+"/streamfunction_MERRA2_analysis_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+good_reconstructions[rec]+".npy")
    psi_NHC_NOAA_an = np.load(source_versions+good_reconstructions[rec]+"/streamfunction_NOAA_20CRv3_analysis_1980_2015_NHC_reconstructed_"+reanalysis_mapping+"_v"+good_reconstructions[rec]+".npy")
    psi_NHC_radiosondes = np.load(source_versions+good_reconstructions[rec]+"/streamfunction_radiosondes_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+good_reconstructions[rec]+".npy")

    ERA5_an_psi_NHC[rec, :] = np.mean(psi_NHC_ERA5_an[:, :], axis=0)
    ERA5_fg_psi_NHC[rec, :] = np.mean(psi_NHC_ERA5_fg[:, :], axis=0)
    JRA3Q_an_psi_NHC[rec, :] = np.mean(psi_NHC_JRA3Q_an[:, :], axis=0)
    JRA55_an_psi_NHC[rec, :] = np.mean(psi_NHC_JRA55_an[:, :], axis=0)
    MERRA2_an_psi_NHC[rec, :] = np.mean(psi_NHC_MERRA2_an[:, :], axis=0)
    NOAA_an_psi_NHC[rec, :] = np.mean(psi_NHC_NOAA_an[:, :], axis=0)
    radiosondes_psi_NHC[rec, :] = np.mean(psi_NHC_radiosondes[:, :], axis=0)
    radiosondes_2015_psi_NHC[rec, :] = np.mean(psi_NHC_radiosondes[:-9, :], axis=0)

    ERA5_an_psi_NHC_years[rec, :, :] = psi_NHC_ERA5_an[:, :]
    ERA5_fg_psi_NHC_years[rec, :, :] = psi_NHC_ERA5_fg[:, :]
    JRA3Q_an_psi_NHC_years[rec, :, :] = psi_NHC_JRA3Q_an[:, :]
    JRA55_an_psi_NHC_years[rec, :, :] = psi_NHC_JRA55_an[:, :]
    MERRA2_an_psi_NHC_years[rec, :, :] = psi_NHC_MERRA2_an[:, :]
    NOAA_an_psi_NHC_years[rec, :, :] = psi_NHC_NOAA_an[:, :]
    radiosondes_psi_NHC_years[rec, :, :] = psi_NHC_radiosondes[:, :]
    radiosondes_2015_psi_NHC_years[rec, :, :] = psi_NHC_radiosondes[:-9, :]

if extended_statistics == True:
    for rec in range(len(solid_reconstructions)):
        print(solid_reconstructions[rec])
        psi_NHC_ERA5_an = np.load(source_versions+solid_reconstructions[rec]+"/streamfunction_ERA5_analysis_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+solid_reconstructions[rec]+".npy")
        psi_NHC_ERA5_fg = np.load(source_versions+solid_reconstructions[rec]+"/streamfunction_ERA5_background_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+solid_reconstructions[rec]+".npy")
        psi_NHC_JRA3Q_an = np.load(source_versions+solid_reconstructions[rec]+"/streamfunction_JRA3Q_analysis_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+solid_reconstructions[rec]+".npy")
        psi_NHC_JRA55_an = np.load(source_versions+solid_reconstructions[rec]+"/streamfunction_JRA55_analysis_1980_2023_NHC_reconstructed_"+reanalysis_mapping+"_v"+solid_reconstructions[rec]+".npy")
        psi_NHC_MERRA2_an = np.load(source_versions+solid_reconstructions[rec]+"/streamfunction_MERRA2_analysis_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+solid_reconstructions[rec]+".npy")
        psi_NHC_NOAA_an = np.load(source_versions+solid_reconstructions[rec]+"/streamfunction_NOAA_20CRv3_analysis_1980_2015_NHC_reconstructed_"+reanalysis_mapping+"_v"+solid_reconstructions[rec]+".npy")
        psi_NHC_radiosondes = np.load(source_versions+solid_reconstructions[rec]+"/streamfunction_radiosondes_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+solid_reconstructions[rec]+".npy")

        ERA5_an_psi_NHC[len(good_reconstructions)+rec, :] = np.mean(psi_NHC_ERA5_an[:, :], axis=0)
        ERA5_fg_psi_NHC[len(good_reconstructions)+rec, :] = np.mean(psi_NHC_ERA5_fg[:, :], axis=0)
        JRA3Q_an_psi_NHC[len(good_reconstructions)+rec, :] = np.mean(psi_NHC_JRA3Q_an[:, :], axis=0)
        JRA55_an_psi_NHC[len(good_reconstructions)+rec, :] = np.mean(psi_NHC_JRA55_an[:, :], axis=0)
        MERRA2_an_psi_NHC[len(good_reconstructions)+rec, :] = np.mean(psi_NHC_MERRA2_an[:, :], axis=0)
        NOAA_an_psi_NHC[len(good_reconstructions)+rec, :] = np.mean(psi_NHC_NOAA_an[:, :], axis=0)
        radiosondes_psi_NHC[len(good_reconstructions)+rec, :] = np.mean(psi_NHC_radiosondes[:, :], axis=0)
        radiosondes_2015_psi_NHC[len(good_reconstructions)+rec, :] = np.mean(psi_NHC_radiosondes[:-9, :], axis=0)

        ERA5_an_psi_NHC_years[len(good_reconstructions)+rec, :, :] = psi_NHC_ERA5_an[:, :]
        ERA5_fg_psi_NHC_years[len(good_reconstructions)+rec, :, :] = psi_NHC_ERA5_fg[:, :]
        JRA3Q_an_psi_NHC_years[len(good_reconstructions)+rec, :, :] = psi_NHC_JRA3Q_an[:, :]
        JRA55_an_psi_NHC_years[len(good_reconstructions)+rec, :, :] = psi_NHC_JRA55_an[:, :]
        MERRA2_an_psi_NHC_years[len(good_reconstructions)+rec, :, :] = psi_NHC_MERRA2_an[:, :]
        NOAA_an_psi_NHC_years[len(good_reconstructions)+rec, :, :] = psi_NHC_NOAA_an[:, :]
        radiosondes_psi_NHC_years[len(good_reconstructions)+rec, :, :] = psi_NHC_radiosondes[:, :]
        radiosondes_2015_psi_NHC_years[len(good_reconstructions)+rec, :, :] = psi_NHC_radiosondes[:-9, :]

psi_NHC_fg_ERA5_reconstructed = np.mean(ERA5_fg_psi_NHC[:, :], axis=0)
psi_NHC_an_ERA5_reconstructed = np.mean(ERA5_an_psi_NHC[:, :], axis=0)
psi_NHC_an_JRA3Q_reconstructed = np.mean(JRA3Q_an_psi_NHC[:, :], axis=0)
psi_NHC_an_JRA55_reconstructed = np.mean(JRA55_an_psi_NHC[:, :], axis=0)
psi_NHC_an_MERRA2_reconstructed = np.mean(MERRA2_an_psi_NHC[:, :], axis=0)
psi_NHC_an_NOAA_reconstructed = np.mean(NOAA_an_psi_NHC[:, :], axis=0)
psi_NHC_radiosondes_reconstructed = np.mean(radiosondes_psi_NHC[:, :], axis=0)
psi_NHC_radiosondes_2015_reconstructed = np.mean(radiosondes_2015_psi_NHC[:, :], axis=0)

psi_NHC_fg_ERA5_reconstructed_std = np.std(ERA5_fg_psi_NHC[:, :], axis=0)
psi_NHC_an_ERA5_reconstructed_std = np.std(ERA5_an_psi_NHC[:, :], axis=0)
psi_NHC_an_JRA3Q_reconstructed_std = np.std(JRA3Q_an_psi_NHC[:, :], axis=0)
psi_NHC_an_JRA55_reconstructed_std = np.std(JRA55_an_psi_NHC[:, :], axis=0)
psi_NHC_an_MERRA2_reconstructed_std = np.std(MERRA2_an_psi_NHC[:, :], axis=0)
psi_NHC_an_NOAA_reconstructed_std = np.std(NOAA_an_psi_NHC[:, :], axis=0)
psi_NHC_radiosondes_reconstructed_std = np.std(radiosondes_psi_NHC[:, :], axis=0)
psi_NHC_radiosondes_2015_reconstructed_std = np.std(radiosondes_2015_psi_NHC[:, :], axis=0)

psi_NHC_fg_ERA5_reconstructed_difference = np.zeros(len(grid_levels_mod), dtype=np.float32)
psi_NHC_an_ERA5_reconstructed_difference = np.zeros(len(grid_levels_mod), dtype=np.float32)
psi_NHC_an_JRA3Q_reconstructed_difference = np.zeros(len(grid_levels_mod), dtype=np.float32)
psi_NHC_an_JRA55_reconstructed_difference = np.zeros(len(grid_levels_mod), dtype=np.float32)
psi_NHC_an_MERRA2_reconstructed_difference = np.zeros(len(grid_levels_mod), dtype=np.float32)
psi_NHC_an_NOAA_reconstructed_difference = np.zeros(len(grid_levels_mod), dtype=np.float32)

psi_NHC_fg_ERA5_recon_test = np.zeros(len(grid_levels_mod), dtype=np.float32)
psi_NHC_an_ERA5_recon_test = np.zeros(len(grid_levels_mod), dtype=np.float32)
psi_NHC_an_JRA3Q_recon_test = np.zeros(len(grid_levels_mod), dtype=np.float32)
psi_NHC_an_JRA55_recon_test = np.zeros(len(grid_levels_mod), dtype=np.float32)
psi_NHC_an_MERRA2_recon_test = np.zeros(len(grid_levels_mod), dtype=np.float32)
psi_NHC_an_NOAA_recon_test = np.zeros(len(grid_levels_mod), dtype=np.float32)

print("Calculating significance of NHC stream function differences...")

for k in range(len(grid_levels_mod)):
    print(grid_levels_mod[k])
    # 1. Calculate ensemble means across the member axis
    mean_ERA5_an_psi_NHC = np.mean(ERA5_an_psi_NHC_years[:, :, k], axis=0)
    mean_ERA5_fg_psi_NHC = np.mean(ERA5_fg_psi_NHC_years[:, :, k], axis=0)
    mean_JRA3Q_an_psi_NHC = np.mean(JRA3Q_an_psi_NHC_years[:, :, k], axis=0)
    mean_JRA55_an_psi_NHC = np.mean(JRA55_an_psi_NHC_years[:, :, k], axis=0)
    mean_MERRA2_an_psi_NHC = np.mean(MERRA2_an_psi_NHC_years[:, :, k], axis=0)
    mean_NOAA_an_psi_NHC = np.mean(NOAA_an_psi_NHC_years[:, :, k], axis=0)
    mean_radiosondes_psi_NHC = np.mean(radiosondes_psi_NHC_years[:, :, k], axis=0)
    mean_radiosondes_2015_psi_NHC = np.mean(radiosondes_psi_NHC_years[:, :-9, k], axis=0)

    print(mean_ERA5_an_psi_NHC.shape, mean_JRA55_an_psi_NHC.shape, mean_NOAA_an_psi_NHC.shape, mean_radiosondes_psi_NHC.shape, mean_radiosondes_2015_psi_NHC.shape)

    psi_NHC_fg_ERA5_recon_diff_yearly = mean_ERA5_fg_psi_NHC-mean_radiosondes_psi_NHC
    psi_NHC_an_ERA5_recon_diff_yearly = mean_ERA5_an_psi_NHC-mean_radiosondes_psi_NHC
    psi_NHC_an_JRA3Q_recon_diff_yearly = mean_JRA3Q_an_psi_NHC-mean_radiosondes_psi_NHC
    psi_NHC_an_JRA55_recon_diff_yearly = mean_JRA55_an_psi_NHC-mean_radiosondes_psi_NHC[:-1]
    psi_NHC_an_MERRA2_recon_diff_yearly = mean_MERRA2_an_psi_NHC-mean_radiosondes_psi_NHC
    psi_NHC_an_NOAA_recon_diff_yearly = mean_NOAA_an_psi_NHC-mean_radiosondes_psi_NHC[:-9]

    print("ERA5 analysis: (time series of differences) "+str(psi_NHC_an_ERA5_recon_diff_yearly))
    print("ERA5 background: (time series of differences) "+str(psi_NHC_fg_ERA5_recon_diff_yearly))
    print("JRA-3Q analysis: (time series of differences) "+str(psi_NHC_an_JRA3Q_recon_diff_yearly))
    print("JRA-55 analysis: (time series of differences) "+str(psi_NHC_an_JRA55_recon_diff_yearly))
    print("MERRA-2 analysis: (time series of differences) "+str(psi_NHC_an_MERRA2_recon_diff_yearly))
    print("NOAA 20CRv3 analysis: (time series of differences) "+str(psi_NHC_an_NOAA_recon_diff_yearly))

    plt.figure(figsize=fig_size_4)
    sub_plot = plt.subplot()
    _min = min(min(psi_NHC_an_ERA5_recon_diff_yearly), min(psi_NHC_fg_ERA5_recon_diff_yearly), min(psi_NHC_an_JRA3Q_recon_diff_yearly), min(psi_NHC_an_JRA55_recon_diff_yearly), min(psi_NHC_an_MERRA2_recon_diff_yearly), min(psi_NHC_an_NOAA_recon_diff_yearly))
    _max = max(max(psi_NHC_an_ERA5_recon_diff_yearly), max(psi_NHC_fg_ERA5_recon_diff_yearly), max(psi_NHC_an_JRA3Q_recon_diff_yearly), max(psi_NHC_an_JRA55_recon_diff_yearly), max(psi_NHC_an_MERRA2_recon_diff_yearly), max(psi_NHC_an_NOAA_recon_diff_yearly))
    print(_min, _max)
    plt.plot(years[:-9], psi_NHC_an_NOAA_recon_diff_yearly, color='C2', linestyle=':', linewidth=2, marker='o', markersize=6, label='NOAA')
    plt.plot(years, psi_NHC_an_MERRA2_recon_diff_yearly, color='C6', linestyle=':', linewidth=2, marker='o', markersize=6, label='MERRA-2')
    plt.plot(years[:-1], psi_NHC_an_JRA55_recon_diff_yearly, color='C5', linestyle='--', linewidth=2, marker='o', markersize=6, label='JRA-55')
    plt.plot(years, psi_NHC_an_JRA3Q_recon_diff_yearly, color='C3', linestyle='--', linewidth=2, marker='o', markersize=6, label='JRA-3Q')
    plt.plot(years, psi_NHC_fg_ERA5_recon_diff_yearly, color='C9', linestyle='-', linewidth=2, marker='o', markersize=6, label='ERA5 bg.')
    plt.plot(years, psi_NHC_an_ERA5_recon_diff_yearly, color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, label='ERA5 an.')
    #plt.plot(years, psi_NHC_radiosondes_recon_diff_yearly, color='C1', linestyle='-', linewidth=2, marker='o', markersize=6, label='obs.')
    sub_plot.axhline(c="k", zorder=-1)
    sub_plot.axvline(c="k", zorder=-1)
    sub_plot.legend(ncol=3, loc="best", framealpha=0.95)
    axis_x = "Year"
    axis_y = r"Time series of ($\tilde\psi$ - $\tilde\psi_{obs.}$) [10$^{11}$ kg/s]"
    sub_plot.set_xlabel(axis_x)
    sub_plot.set_ylabel(axis_y)
    sub_plot.set_xlim([1979, 2025])
    sub_plot.set_xticks(np.linspace(1980, 2020, 9))
    sub_plot.set_xticks(np.linspace(1980, 2024, 45), minor=True)
    sub_plot.set_ylim(-0.35, 0.25)
    #sub_plot.set_ylim(_min, _max)
    sub_plot.set_yticks(np.linspace(-0.3, 0.2, 6))
    sub_plot.set_yticks(np.linspace(-0.35, 0.25, 13), minor=True)
    #sub_plot.set_yticks(np.linspace(_min, _max, 11))
    sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    title = "Time series of NHC stream function differences, "+str(int(grid_levels_mod[k]))+" hPa"
    sub_plot.set_title(title, y=1.02)
    plt.tight_layout()
    plt.savefig(directory_name+"/streamfunction_analysis_observations_time_series_1980_2024_NHC_reconstructed_difference_"+str(int(grid_levels_mod[k]))+"hPa_mod.pdf", dpi=300)
    title = r"$\tilde\psi$(t) - $\tilde\psi_{obs.}$(t), 1980-2024, NHC"
    sub_plot.set_title(title, y=1.02)
    plt.tight_layout()
    plt.savefig(directory_name+"/streamfunction_analysis_observations_time_series_1980_2024_NHC_reconstructed_difference_"+str(int(grid_levels_mod[k]))+"hPa.pdf", dpi=300)

    plt.figure(figsize=fig_size_4)
    sub_plot = plt.subplot()
    _min = min(min(mean_radiosondes_psi_NHC), min(mean_ERA5_an_psi_NHC), min(mean_ERA5_fg_psi_NHC), min(mean_JRA3Q_an_psi_NHC), min(mean_JRA55_an_psi_NHC), min(mean_MERRA2_an_psi_NHC), min(mean_NOAA_an_psi_NHC))
    _max = max(max(mean_radiosondes_psi_NHC), max(mean_ERA5_an_psi_NHC), max(mean_ERA5_fg_psi_NHC), max(mean_JRA3Q_an_psi_NHC), max(mean_JRA55_an_psi_NHC), max(mean_MERRA2_an_psi_NHC), max(mean_NOAA_an_psi_NHC))
    print("(min, max) for mean psi_NHC at different levels: ", _min, _max)
    plt.plot(years[:-9], mean_NOAA_an_psi_NHC, color='C2', linestyle=':', linewidth=2, marker='o', markersize=6, label='NOAA')
    plt.plot(years, mean_MERRA2_an_psi_NHC, color='C6', linestyle=':', linewidth=2, marker='o', markersize=6, label='MERRA-2')
    plt.plot(years[:-1], mean_JRA55_an_psi_NHC, color='C5', linestyle='--', linewidth=2, marker='o', markersize=6, label='JRA-55')
    plt.plot(years, mean_JRA3Q_an_psi_NHC, color='C3', linestyle='--', linewidth=2, marker='o', markersize=6, label='JRA-3Q')
    plt.plot(years, mean_ERA5_fg_psi_NHC, color='C9', linestyle='-', linewidth=2, marker='o', markersize=6, label='ERA5 bg.')
    plt.plot(years, mean_ERA5_an_psi_NHC, color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, label='ERA5 an.')
    plt.plot(years, mean_radiosondes_psi_NHC, color='C1', linestyle='-', linewidth=2, marker='o', markersize=6, label='obs.')
    sub_plot.axhline(c="k", zorder=-1)
    sub_plot.axvline(c="k", zorder=-1)
    sub_plot.legend(ncol=3, loc="best", framealpha=0.95)
    axis_x = "Year"
    axis_y = r"Time series of $\tilde\psi$ [10$^{11}$ kg/s]"
    sub_plot.set_xlabel(axis_x)
    sub_plot.set_ylabel(axis_y)
    sub_plot.set_xlim([1979, 2025])
    sub_plot.set_xticks(np.linspace(1980, 2020, 9))
    sub_plot.set_xticks(np.linspace(1980, 2024, 45), minor=True)
    sub_plot.set_ylim(-0.4, 1.)
    #sub_plot.set_ylim(_min, _max)
    sub_plot.set_yticks(np.linspace(-0.4, 0.8, 4))
    sub_plot.set_yticks(np.linspace(-0.4, 1., 15), minor=True)
    #sub_plot.set_yticks(np.linspace(_min, _max, 11))
    sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    title = "Time series of NHC stream function, "+str(int(grid_levels_mod[k]))+" hPa"
    sub_plot.set_title(title, y=1.02)
    plt.tight_layout()
    plt.savefig(directory_name+"/streamfunction_analysis_observations_time_series_1980_2024_NHC_reconstructed_"+str(int(grid_levels_mod[k]))+"hPa_mod.pdf", dpi=300)
    title = r"$\tilde\psi$(t), 1980-2024, NHC"
    sub_plot.set_title(title, y=1.02)
    plt.tight_layout()
    plt.savefig(directory_name+"/streamfunction_analysis_observations_time_series_1980_2024_NHC_reconstructed_"+str(int(grid_levels_mod[k]))+"hPa.pdf", dpi=300)

    plt.figure(figsize=fig_size_4)
    sub_plot = plt.subplot()
    _min = min(min(psi_NHC_an_ERA5_original[:, k]), min(psi_NHC_fg_ERA5_original[:, k]))
    _max = max(max(psi_NHC_an_ERA5_original[:, k]), max(psi_NHC_fg_ERA5_original[:, k]))
    print(_min, _max)
    plt.plot(years, psi_NHC_fg_ERA5_original[:, k], color='C9', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='ERA5 bg.')
    plt.plot(years, psi_NHC_an_ERA5_original[:, k], color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='ERA5 an.')
    sub_plot.axhline(c="k", zorder=-1)
    sub_plot.axvline(c="k", zorder=-1)
    sub_plot.legend(ncol=3, loc="best", framealpha=0.95).set_zorder(100)
    axis_x = "Year"
    axis_y = r"Time series of $\tilde\psi$ [10$^{11}$ kg/s]"
    sub_plot.set_xlabel(axis_x)
    sub_plot.set_ylabel(axis_y)
    sub_plot.set_xlim([1979, 2025])
    sub_plot.set_xticks(np.linspace(1980, 2020, 9))
    sub_plot.set_xticks(np.linspace(1980, 2024, 45), minor=True)
    sub_plot.set_ylim(-0.4, 1.)
    #sub_plot.set_ylim(_min, _max)
    sub_plot.set_yticks(np.linspace(-0.4, 0.8, 4))
    sub_plot.set_yticks(np.linspace(-0.4, 1., 15), minor=True)
    #sub_plot.set_yticks(np.linspace(_min, _max, 11))
    sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    title = "Time series of NHC stream function, "+str(int(grid_levels_mod[k]))+" hPa, original"
    sub_plot.set_title(title, y=1.02)
    plt.tight_layout()
    plt.savefig(directory_name+"/streamfunction_ERA5_analysis_background_time_series_1980_2024_NHC_original_space_"+str(int(grid_levels_mod[k]))+"hPa_mod.pdf", dpi=300)
    title = r"$\tilde\psi$(t), 1980-2024, NHC"
    sub_plot.set_title(title, y=1.02)
    plt.tight_layout()
    plt.savefig(directory_name+"/streamfunction_ERA5_analysis_background_time_series_1980_2024_NHC_original_space_"+str(int(grid_levels_mod[k]))+"hPa.pdf", dpi=300)

    # 2. Run the paired t-test
    t_stat_ERA5_an, p_val_ERA5_an = stats.ttest_rel(mean_ERA5_an_psi_NHC, mean_radiosondes_psi_NHC)
    t_stat_ERA5_fg, p_val_ERA5_fg = stats.ttest_rel(mean_ERA5_fg_psi_NHC, mean_radiosondes_psi_NHC)
    t_stat_JRA3Q_an, p_val_JRA3Q_an = stats.ttest_rel(mean_JRA3Q_an_psi_NHC, mean_radiosondes_psi_NHC)
    t_stat_JRA55_an, p_val_JRA55_an = stats.ttest_rel(mean_JRA55_an_psi_NHC, mean_radiosondes_psi_NHC[:-1])
    t_stat_MERRA2_an, p_val_MERRA2_an = stats.ttest_rel(mean_MERRA2_an_psi_NHC, mean_radiosondes_psi_NHC)
    t_stat_NOAA_an, p_val_NOAA_an = stats.ttest_rel(mean_NOAA_an_psi_NHC, mean_radiosondes_psi_NHC[:-9])

    lag1_ERA5_an = np.corrcoef((mean_ERA5_an_psi_NHC-mean_radiosondes_psi_NHC)[:-1], (mean_ERA5_an_psi_NHC-mean_radiosondes_psi_NHC)[1:])[0, 1]
    lag1_ERA5_fg = np.corrcoef((mean_ERA5_fg_psi_NHC-mean_radiosondes_psi_NHC)[:-1], (mean_ERA5_fg_psi_NHC-mean_radiosondes_psi_NHC)[1:])[0, 1]
    lag1_JRA3Q_an = np.corrcoef((mean_JRA3Q_an_psi_NHC-mean_radiosondes_psi_NHC)[:-1], (mean_JRA3Q_an_psi_NHC-mean_radiosondes_psi_NHC)[1:])[0, 1]
    lag1_JRA55_an = np.corrcoef((mean_JRA55_an_psi_NHC-mean_radiosondes_psi_NHC[:-1])[:-1], (mean_JRA55_an_psi_NHC-mean_radiosondes_psi_NHC[:-1])[1:])[0, 1]
    lag1_MERRA2_an = np.corrcoef((mean_MERRA2_an_psi_NHC-mean_radiosondes_psi_NHC)[:-1], (mean_MERRA2_an_psi_NHC-mean_radiosondes_psi_NHC)[1:])[0, 1]
    lag1_NOAA_an = np.corrcoef((mean_NOAA_an_psi_NHC-mean_radiosondes_psi_NHC[:-9])[:-1], (mean_NOAA_an_psi_NHC-mean_radiosondes_psi_NHC[:-9])[1:])[0, 1]

    n_eff_ERA5_an = len(years) * (1 - lag1_ERA5_an) / (1 + lag1_ERA5_an)
    n_eff_ERA5_fg = len(years) * (1 - lag1_ERA5_fg) / (1 + lag1_ERA5_fg)
    n_eff_JRA3Q_an = len(years) * (1 - lag1_JRA3Q_an) / (1 + lag1_JRA3Q_an)
    n_eff_JRA55_an = (len(years)-1) * (1 - lag1_JRA55_an) / (1 + lag1_JRA55_an)
    n_eff_MERRA2_an = len(years) * (1 - lag1_MERRA2_an) / (1 + lag1_MERRA2_an)
    n_eff_NOAA_an = (len(years)-9) * (1 - lag1_NOAA_an) / (1 + lag1_NOAA_an)

    print("ERA5 analysis: (T-statistic) "+str(t_stat_ERA5_an)+", (P-value) "+str(p_val_ERA5_an)+", (Lag1 autocorrelation) "+str(lag1_ERA5_an)+", (Effective sample size) "+str(n_eff_ERA5_an))
    print("ERA5 background: (T-statistic) "+str(t_stat_ERA5_fg)+", (P-value) "+str(p_val_ERA5_fg)+", (Lag1 autocorrelation) "+str(lag1_ERA5_fg)+", (Effective sample size) "+str(n_eff_ERA5_fg))
    print("JRA-3Q analysis: (T-statistic) "+str(t_stat_JRA3Q_an)+", (P-value) "+str(p_val_JRA3Q_an)+", (Lag1 autocorrelation) "+str(lag1_JRA3Q_an)+", (Effective sample size) "+str(n_eff_JRA3Q_an))
    print("JRA-55 analysis: (T-statistic) "+str(t_stat_JRA55_an)+", (P-value) "+str(p_val_JRA55_an)+", (Lag1 autocorrelation) "+str(lag1_JRA55_an)+", (Effective sample size) "+str(n_eff_JRA55_an))
    print("MERRA-2 analysis: (T-statistic) "+str(t_stat_MERRA2_an)+", (P-value) "+str(p_val_MERRA2_an)+", (Lag1 autocorrelation) "+str(lag1_MERRA2_an)+", (Effective sample size) "+str(n_eff_MERRA2_an))
    print("NOAA 20CRv3 analysis: (T-statistic) "+str(t_stat_NOAA_an)+", (P-value) "+str(p_val_NOAA_an)+", (Lag1 autocorrelation) "+str(lag1_NOAA_an)+", (Effective sample size) "+str(n_eff_NOAA_an))

    psi_NHC_fg_ERA5_recon_diff = np.mean(mean_ERA5_fg_psi_NHC-mean_radiosondes_psi_NHC)
    psi_NHC_an_ERA5_recon_diff = np.mean(mean_ERA5_an_psi_NHC-mean_radiosondes_psi_NHC)
    psi_NHC_an_JRA3Q_recon_diff = np.mean(mean_JRA3Q_an_psi_NHC-mean_radiosondes_psi_NHC)
    psi_NHC_an_JRA55_recon_diff = np.mean(mean_JRA55_an_psi_NHC-mean_radiosondes_psi_NHC[:-1])
    psi_NHC_an_MERRA2_recon_diff = np.mean(mean_MERRA2_an_psi_NHC-mean_radiosondes_psi_NHC)
    psi_NHC_an_NOAA_recon_diff = np.mean(mean_NOAA_an_psi_NHC-mean_radiosondes_psi_NHC[:-9])

    psi_NHC_fg_ERA5_reconstructed_difference[k] = psi_NHC_fg_ERA5_recon_diff
    psi_NHC_an_ERA5_reconstructed_difference[k] = psi_NHC_an_ERA5_recon_diff
    psi_NHC_an_JRA3Q_reconstructed_difference[k] = psi_NHC_an_JRA3Q_recon_diff
    psi_NHC_an_JRA55_reconstructed_difference[k] = psi_NHC_an_JRA55_recon_diff
    psi_NHC_an_MERRA2_reconstructed_difference[k] = psi_NHC_an_MERRA2_recon_diff
    psi_NHC_an_NOAA_reconstructed_difference[k] = psi_NHC_an_NOAA_recon_diff

    psi_NHC_fg_ERA5_recon_se_diff = np.std(mean_ERA5_fg_psi_NHC-mean_radiosondes_psi_NHC, ddof=1) / np.sqrt(len(years))
    psi_NHC_an_ERA5_recon_se_diff = np.std(mean_ERA5_an_psi_NHC-mean_radiosondes_psi_NHC, ddof=1) / np.sqrt(len(years))
    psi_NHC_an_JRA3Q_recon_se_diff = np.std(mean_JRA3Q_an_psi_NHC-mean_radiosondes_psi_NHC, ddof=1) / np.sqrt(len(years))
    psi_NHC_an_JRA55_recon_se_diff = np.std(mean_JRA55_an_psi_NHC-mean_radiosondes_psi_NHC[:-1], ddof=1) / np.sqrt(len(years)-1)
    psi_NHC_an_MERRA2_recon_se_diff = np.std(mean_MERRA2_an_psi_NHC-mean_radiosondes_psi_NHC, ddof=1) / np.sqrt(len(years))
    psi_NHC_an_NOAA_recon_se_diff = np.std(mean_NOAA_an_psi_NHC-mean_radiosondes_psi_NHC[:-9], ddof=1) / np.sqrt(len(years)-9)

    t_value_ERA5_fg = stats.t.ppf(0.975, (len(years) - 1))
    t_value_ERA5_an = stats.t.ppf(0.975, (len(years) - 1))
    t_value_JRA3Q_an = stats.t.ppf(0.975, (len(years) - 1))
    t_value_JRA55_an = stats.t.ppf(0.975, (len(years)-1 - 1))
    t_value_MERRA2_an = stats.t.ppf(0.975, (len(years) - 1))
    t_value_NOAA_an = stats.t.ppf(0.975, (len(years)-9 - 1))

    psi_NHC_fg_ERA5_recon_test[k] = t_value_ERA5_fg*psi_NHC_fg_ERA5_recon_se_diff
    psi_NHC_an_ERA5_recon_test[k] = t_value_ERA5_an*psi_NHC_an_ERA5_recon_se_diff
    psi_NHC_an_JRA3Q_recon_test[k] = t_value_JRA3Q_an*psi_NHC_an_JRA3Q_recon_se_diff
    psi_NHC_an_JRA55_recon_test[k] = t_value_JRA55_an*psi_NHC_an_JRA55_recon_se_diff
    psi_NHC_an_MERRA2_recon_test[k] = t_value_MERRA2_an*psi_NHC_an_MERRA2_recon_se_diff
    psi_NHC_an_NOAA_recon_test[k] = t_value_NOAA_an*psi_NHC_an_NOAA_recon_se_diff

    print(psi_NHC_an_ERA5_reconstructed_difference[k], t_value_ERA5_an, psi_NHC_an_ERA5_recon_se_diff, psi_NHC_an_ERA5_recon_test[k])

    psi_NHC_fg_ERA5_recon_se_diff_eff = np.std(mean_ERA5_fg_psi_NHC-mean_radiosondes_psi_NHC, ddof=1) / np.sqrt(n_eff_ERA5_fg)
    psi_NHC_an_ERA5_recon_se_diff_eff = np.std(mean_ERA5_an_psi_NHC-mean_radiosondes_psi_NHC, ddof=1) / np.sqrt(n_eff_ERA5_an)
    psi_NHC_an_JRA3Q_recon_se_diff_eff = np.std(mean_JRA3Q_an_psi_NHC-mean_radiosondes_psi_NHC, ddof=1) / np.sqrt(n_eff_JRA3Q_an)
    psi_NHC_an_JRA55_recon_se_diff_eff = np.std(mean_JRA55_an_psi_NHC-mean_radiosondes_psi_NHC[:-1], ddof=1) / np.sqrt(n_eff_JRA55_an)
    psi_NHC_an_MERRA2_recon_se_diff_eff = np.std(mean_MERRA2_an_psi_NHC-mean_radiosondes_psi_NHC, ddof=1) / np.sqrt(n_eff_MERRA2_an)
    psi_NHC_an_NOAA_recon_se_diff_eff = np.std(mean_NOAA_an_psi_NHC-mean_radiosondes_psi_NHC[:-9], ddof=1) / np.sqrt(n_eff_NOAA_an)

    t_value_ERA5_fg_eff = stats.t.ppf(0.975, (n_eff_ERA5_fg - 1))
    t_value_ERA5_an_eff = stats.t.ppf(0.975, (n_eff_ERA5_an - 1))
    t_value_JRA3Q_an_eff = stats.t.ppf(0.975, (n_eff_JRA3Q_an - 1))
    t_value_JRA55_an_eff = stats.t.ppf(0.975, (n_eff_JRA55_an - 1))
    t_value_MERRA2_an_eff = stats.t.ppf(0.975, (n_eff_MERRA2_an - 1))
    t_value_NOAA_an_eff = stats.t.ppf(0.975, (n_eff_NOAA_an - 1))

    print("ERA5 analysis: (mean) "+str(psi_NHC_an_ERA5_reconstructed_difference[k])+", (error) "+str(psi_NHC_an_ERA5_recon_test[k])+", (error mod) "+str(t_value_ERA5_an_eff*psi_NHC_an_ERA5_recon_se_diff_eff))
    print("ERA5 background: (mean) "+str(psi_NHC_fg_ERA5_reconstructed_difference[k])+", (error) "+str(psi_NHC_fg_ERA5_recon_test[k])+", (error mod) "+str(t_value_ERA5_fg_eff*psi_NHC_fg_ERA5_recon_se_diff_eff))
    print("JRA-3Q analysis: (mean) "+str(psi_NHC_an_JRA3Q_reconstructed_difference[k])+", (error) "+str(psi_NHC_an_JRA3Q_recon_test[k])+", (error mod) "+str(t_value_JRA3Q_an_eff*psi_NHC_an_JRA3Q_recon_se_diff_eff))
    print("JRA-55 analysis: (mean) "+str(psi_NHC_an_JRA55_reconstructed_difference[k])+", (error) "+str(psi_NHC_an_JRA55_recon_test[k])+", (error mod) "+str(t_value_JRA55_an_eff*psi_NHC_an_JRA55_recon_se_diff_eff))
    print("MERRA-2 analysis: (mean) "+str(psi_NHC_an_MERRA2_reconstructed_difference[k])+", (error) "+str(psi_NHC_an_MERRA2_recon_test[k])+", (error mod) "+str(t_value_MERRA2_an_eff*psi_NHC_an_MERRA2_recon_se_diff_eff))
    print("NOAA 20CRv3 analysis: (mean) "+str(psi_NHC_an_NOAA_reconstructed_difference[k])+", (error) "+str(psi_NHC_an_NOAA_recon_test[k])+", (error mod) "+str(t_value_NOAA_an_eff*psi_NHC_an_NOAA_recon_se_diff_eff))

psi_NHC_fg_ERA5_reconstructed_difference_test = [psi_NHC_fg_ERA5_reconstructed_difference - (psi_NHC_fg_ERA5_reconstructed_difference - psi_NHC_fg_ERA5_recon_test), (psi_NHC_fg_ERA5_reconstructed_difference + psi_NHC_fg_ERA5_recon_test) - psi_NHC_fg_ERA5_reconstructed_difference]
psi_NHC_an_ERA5_reconstructed_difference_test = [psi_NHC_an_ERA5_reconstructed_difference - (psi_NHC_an_ERA5_reconstructed_difference - psi_NHC_an_ERA5_recon_test), (psi_NHC_an_ERA5_reconstructed_difference + psi_NHC_an_ERA5_recon_test) - psi_NHC_an_ERA5_reconstructed_difference]
psi_NHC_an_JRA3Q_reconstructed_difference_test = [psi_NHC_an_JRA3Q_reconstructed_difference - (psi_NHC_an_JRA3Q_reconstructed_difference - psi_NHC_an_JRA3Q_recon_test), (psi_NHC_an_JRA3Q_reconstructed_difference + psi_NHC_an_JRA3Q_recon_test) - psi_NHC_an_JRA3Q_reconstructed_difference]
psi_NHC_an_JRA55_reconstructed_difference_test = [psi_NHC_an_JRA55_reconstructed_difference - (psi_NHC_an_JRA55_reconstructed_difference - psi_NHC_an_JRA55_recon_test), (psi_NHC_an_JRA55_reconstructed_difference + psi_NHC_an_JRA55_recon_test) - psi_NHC_an_JRA55_reconstructed_difference]
psi_NHC_an_MERRA2_reconstructed_difference_test = [psi_NHC_an_MERRA2_reconstructed_difference - (psi_NHC_an_MERRA2_reconstructed_difference - psi_NHC_an_MERRA2_recon_test), (psi_NHC_an_MERRA2_reconstructed_difference + psi_NHC_an_MERRA2_recon_test) - psi_NHC_an_MERRA2_reconstructed_difference]
psi_NHC_an_NOAA_reconstructed_difference_test = [psi_NHC_an_NOAA_reconstructed_difference - (psi_NHC_an_NOAA_reconstructed_difference - psi_NHC_an_NOAA_recon_test), (psi_NHC_an_NOAA_reconstructed_difference + psi_NHC_an_NOAA_recon_test) - psi_NHC_an_NOAA_reconstructed_difference]
    
bin_edges_psi = [-0.2+0.01*k for k in range(91)]

counts_ERA5_an_psi, bins_ERA5_an_psi = np.histogram(ERA5_an_psi_NHC[:, :].flatten(), bins=bin_edges_psi, range=[-0.2, 0.7], density=False)
counts_JRA3Q_an_psi, bins_JRA3Q_an_psi = np.histogram(JRA3Q_an_psi_NHC[:, :].flatten(), bins=bin_edges_psi, range=[-0.2, 0.7], density=False)
counts_JRA55_an_psi, bins_JRA55_an_psi = np.histogram(JRA55_an_psi_NHC[:, :].flatten(), bins=bin_edges_psi, range=[-0.2, 0.7], density=False)
counts_MERRA2_an_psi, bins_MERRA2_an_psi = np.histogram(MERRA2_an_psi_NHC[:, :].flatten(), bins=bin_edges_psi, range=[-0.2, 0.7], density=False)
counts_NOAA_an_psi, bins_NOAA_an_psi = np.histogram(NOAA_an_psi_NHC[:, :].flatten(), bins=bin_edges_psi, range=[-0.2, 0.7], density=False)
counts_radiosondes_psi, bins_radiosondes_psi = np.histogram(radiosondes_psi_NHC[:, :].flatten(), bins=bin_edges_psi, range=[-0.2, 0.7], density=False)
print(counts_ERA5_an_psi.sum(), np.sum(counts_ERA5_an_psi*np.diff(bins_ERA5_an_psi)), len(grid_levels_mod)*len(ERA5_an_psi_NHC))
print(counts_JRA3Q_an_psi.sum(), np.sum(counts_JRA3Q_an_psi*np.diff(bins_JRA3Q_an_psi)), len(grid_levels_mod)*len(JRA3Q_an_psi_NHC))
print(counts_JRA55_an_psi.sum(), np.sum(counts_JRA55_an_psi*np.diff(bins_JRA55_an_psi)), len(grid_levels_mod)*len(JRA55_an_psi_NHC))
print(counts_MERRA2_an_psi.sum(), np.sum(counts_MERRA2_an_psi*np.diff(bins_MERRA2_an_psi)), len(grid_levels_mod)*len(MERRA2_an_psi_NHC))
print(counts_NOAA_an_psi.sum(), np.sum(counts_NOAA_an_psi*np.diff(bins_NOAA_an_psi)), len(grid_levels_mod)*len(NOAA_an_psi_NHC))
print(counts_radiosondes_psi.sum(), np.sum(counts_radiosondes_psi*np.diff(bins_radiosondes_psi)), len(grid_levels_mod)*len(radiosondes_psi_NHC))

bin_labels_psi = [str(int(bin_edges_psi[i])) for i in range(len(bin_edges_psi))]
bin_values_psi = [k for k in range(len(bin_edges_psi[:-1]))]
print(bin_values_psi)

tick_labels_psi = [str(round(-0.2+0.2*n, 1)) for n in range(5)]

plt.figure(figsize=fig_size_4)
sub_plot = plt.subplot()
plt.bar(bin_values_psi, counts_ERA5_an_psi, width=1., align='edge', color='C0', linewidth=1., edgecolor='C0', alpha=0.8, label='ERA5')
sub_plot.axhline(c='k')
#sub_plot.axvline(c='k')
sub_plot.legend(loc="best")
axis_x = u"Stream function"
axis_y = u"Number of values"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim([0., 90.])
sub_plot.set_ylim([0., 100.])
sub_plot.set_xticks(np.linspace(0., 80., 5))
sub_plot.set_xticks(np.linspace(0., 90., 10), minor=True)
sub_plot.set_xticklabels(tick_labels_psi)
sub_plot.set_yticks(np.linspace(0., 100., 6))
sub_plot.set_yticks(np.linspace(0., 100., 11), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle='--', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle='--', linewidth=0.5)
sub_plot.yaxis.grid(which='minor', color='grey', linestyle='--', linewidth=0.2)
#sub_plot.set_title(title, y=1.02)
plt.savefig(directory_name+"/streamfunction_analysis_observations_1980_2024_NHC_reconstructed_distribution_statistics_ERA5.pdf", dpi=300)

plt.figure(figsize=fig_size_4)
sub_plot = plt.subplot()
plt.bar(bin_values_psi, counts_JRA3Q_an_psi, width=1., align='edge', color='C3', linewidth=1., edgecolor='C3', alpha=0.8, label='JRA-3Q')
sub_plot.axhline(c='k')
#sub_plot.axvline(c='k')
sub_plot.legend(loc="best")
axis_x = u"Stream function"
axis_y = u"Number of values"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim([0., 90.])
sub_plot.set_ylim([0., 100.])
sub_plot.set_xticks(np.linspace(0., 80., 5))
sub_plot.set_xticks(np.linspace(0., 90., 10), minor=True)
sub_plot.set_xticklabels(tick_labels_psi)
sub_plot.set_yticks(np.linspace(0., 100., 6))
sub_plot.set_yticks(np.linspace(0., 100., 11), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle='--', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle='--', linewidth=0.5)
sub_plot.yaxis.grid(which='minor', color='grey', linestyle='--', linewidth=0.2)
#sub_plot.set_title(title, y=1.02)
plt.savefig(directory_name+"/streamfunction_analysis_observations_1980_2024_NHC_reconstructed_distribution_statistics_JRA3Q.pdf", dpi=300)

plt.figure(figsize=fig_size_4)
sub_plot = plt.subplot()
plt.bar(bin_values_psi, counts_JRA55_an_psi, width=1., align='edge', color='C5', linewidth=1., edgecolor='C5', alpha=0.8, label='JRA-55')
sub_plot.axhline(c='k')
#sub_plot.axvline(c='k')
sub_plot.legend(loc="best")
axis_x = u"Stream function"
axis_y = u"Number of values"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim([0., 90.])
sub_plot.set_ylim([0., 100.])
sub_plot.set_xticks(np.linspace(0., 80., 5))
sub_plot.set_xticks(np.linspace(0., 90., 10), minor=True)
sub_plot.set_xticklabels(tick_labels_psi)
sub_plot.set_yticks(np.linspace(0., 100., 6))
sub_plot.set_yticks(np.linspace(0., 100., 11), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle='--', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle='--', linewidth=0.5)
sub_plot.yaxis.grid(which='minor', color='grey', linestyle='--', linewidth=0.2)
#sub_plot.set_title(title, y=1.02)
plt.savefig(directory_name+"/streamfunction_analysis_observations_1980_2023_NHC_reconstructed_distribution_statistics_JRA55.pdf", dpi=300)

plt.figure(figsize=fig_size_4)
sub_plot = plt.subplot()
plt.bar(bin_values_psi, counts_MERRA2_an_psi, width=1., align='edge', color='C6', linewidth=1., edgecolor='C6', alpha=0.8, label='MERRA-2')
sub_plot.axhline(c='k')
#sub_plot.axvline(c='k')
sub_plot.legend(loc="best")
axis_x = u"Stream function"
axis_y = u"Number of values"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim([0., 90.])
sub_plot.set_ylim([0., 100.])
sub_plot.set_xticks(np.linspace(0., 80., 5))
sub_plot.set_xticks(np.linspace(0., 90., 10), minor=True)
sub_plot.set_xticklabels(tick_labels_psi)
sub_plot.set_yticks(np.linspace(0., 100., 6))
sub_plot.set_yticks(np.linspace(0., 100., 11), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle='--', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle='--', linewidth=0.5)
sub_plot.yaxis.grid(which='minor', color='grey', linestyle='--', linewidth=0.2)
#sub_plot.set_title(title, y=1.02)
plt.savefig(directory_name+"/streamfunction_analysis_observations_1980_2024_NHC_reconstructed_distribution_statistics_MERRA2.pdf", dpi=300)

plt.figure(figsize=fig_size_4)
sub_plot = plt.subplot()
plt.bar(bin_values_psi, counts_NOAA_an_psi, width=1., align='edge', color='C2', linewidth=1., edgecolor='C2', alpha=0.8, label='NOAA')
sub_plot.axhline(c='k')
#sub_plot.axvline(c='k')
sub_plot.legend(loc="best")
axis_x = u"Stream function"
axis_y = u"Number of values"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim([0., 90.])
sub_plot.set_ylim([0., 100.])
sub_plot.set_xticks(np.linspace(0., 80., 5))
sub_plot.set_xticks(np.linspace(0., 90., 10), minor=True)
sub_plot.set_xticklabels(tick_labels_psi)
sub_plot.set_yticks(np.linspace(0., 100., 6))
sub_plot.set_yticks(np.linspace(0., 100., 11), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle='--', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle='--', linewidth=0.5)
sub_plot.yaxis.grid(which='minor', color='grey', linestyle='--', linewidth=0.2)
#sub_plot.set_title(title, y=1.02)
plt.savefig(directory_name+"/streamfunction_analysis_observations_1980_2015_NHC_reconstructed_distribution_statistics_NOAA.pdf", dpi=300)

plt.figure(figsize=fig_size_4)
sub_plot = plt.subplot()
plt.bar(bin_values_psi, counts_radiosondes_psi, width=1., align='edge', color='C1', linewidth=1., edgecolor='C1', alpha=0.8, label='obs.')
sub_plot.axhline(c='k')
#sub_plot.axvline(c='k')
sub_plot.legend(loc="best")
axis_x = u"Stream function"
axis_y = u"Number of values"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim([0., 90.])
sub_plot.set_ylim([0., 100.])
sub_plot.set_xticks(np.linspace(0., 80., 5))
sub_plot.set_xticks(np.linspace(0., 90., 10), minor=True)
sub_plot.set_xticklabels(tick_labels_psi)
sub_plot.set_yticks(np.linspace(0., 100., 6))
sub_plot.set_yticks(np.linspace(0., 100., 11), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle='--', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle='--', linewidth=0.5)
sub_plot.yaxis.grid(which='minor', color='grey', linestyle='--', linewidth=0.2)
#sub_plot.set_title(title, y=1.02)
plt.savefig(directory_name+"/streamfunction_analysis_observations_1980_2024_NHC_reconstructed_distribution_statistics_radiosondes.pdf", dpi=300)

psi_NHC_fg_ERA5_reconstructed_perc10 = np.percentile(ERA5_fg_psi_NHC[:, :], 10, axis=0)
psi_NHC_an_ERA5_reconstructed_perc10 = np.percentile(ERA5_an_psi_NHC[:, :], 10, axis=0)
psi_NHC_an_JRA3Q_reconstructed_perc10 = np.percentile(JRA3Q_an_psi_NHC[:, :], 10, axis=0)
psi_NHC_an_JRA55_reconstructed_perc10 = np.percentile(JRA55_an_psi_NHC[:, :], 10, axis=0)
psi_NHC_an_MERRA2_reconstructed_perc10 = np.percentile(MERRA2_an_psi_NHC[:, :], 10, axis=0)
psi_NHC_an_NOAA_reconstructed_perc10 = np.percentile(NOAA_an_psi_NHC[:, :], 10, axis=0)
psi_NHC_radiosondes_reconstructed_perc10 = np.percentile(radiosondes_psi_NHC[:, :], 10, axis=0)

psi_NHC_fg_ERA5_reconstructed_perc90 = np.percentile(ERA5_fg_psi_NHC[:, :], 90, axis=0)
psi_NHC_an_ERA5_reconstructed_perc90 = np.percentile(ERA5_an_psi_NHC[:, :], 90, axis=0)
psi_NHC_an_JRA3Q_reconstructed_perc90 = np.percentile(JRA3Q_an_psi_NHC[:, :], 90, axis=0)
psi_NHC_an_JRA55_reconstructed_perc90 = np.percentile(JRA55_an_psi_NHC[:, :], 90, axis=0)
psi_NHC_an_MERRA2_reconstructed_perc90 = np.percentile(MERRA2_an_psi_NHC[:, :], 90, axis=0)
psi_NHC_an_NOAA_reconstructed_perc90 = np.percentile(NOAA_an_psi_NHC[:, :], 90, axis=0)
psi_NHC_radiosondes_reconstructed_perc90 = np.percentile(radiosondes_psi_NHC[:, :], 90, axis=0)

psi_NHC_fg_ERA5_reconstructed_perc = [[psi_NHC_fg_ERA5_reconstructed - psi_NHC_fg_ERA5_reconstructed_perc10], [psi_NHC_fg_ERA5_reconstructed_perc90 - psi_NHC_fg_ERA5_reconstructed]]
psi_NHC_an_ERA5_reconstructed_perc = [[psi_NHC_an_ERA5_reconstructed - psi_NHC_an_ERA5_reconstructed_perc10], [psi_NHC_an_ERA5_reconstructed_perc90 - psi_NHC_an_ERA5_reconstructed]]
psi_NHC_an_JRA3Q_reconstructed_perc = [[psi_NHC_an_JRA3Q_reconstructed - psi_NHC_an_JRA3Q_reconstructed_perc10], [psi_NHC_an_JRA3Q_reconstructed_perc90 - psi_NHC_an_JRA3Q_reconstructed]]
psi_NHC_an_JRA55_reconstructed_perc = [[psi_NHC_an_JRA55_reconstructed - psi_NHC_an_JRA55_reconstructed_perc10], [psi_NHC_an_JRA55_reconstructed_perc90 - psi_NHC_an_JRA55_reconstructed]]
psi_NHC_an_MERRA2_reconstructed_perc = [[psi_NHC_an_MERRA2_reconstructed - psi_NHC_an_MERRA2_reconstructed_perc10], [psi_NHC_an_MERRA2_reconstructed_perc90 - psi_NHC_an_MERRA2_reconstructed]]
psi_NHC_an_NOAA_reconstructed_perc = [[psi_NHC_an_NOAA_reconstructed - psi_NHC_an_NOAA_reconstructed_perc10], [psi_NHC_an_NOAA_reconstructed_perc90 - psi_NHC_an_NOAA_reconstructed]]
psi_NHC_radiosondes_reconstructed_perc = [[psi_NHC_radiosondes_reconstructed - psi_NHC_radiosondes_reconstructed_perc10], [psi_NHC_radiosondes_reconstructed_perc90 - psi_NHC_radiosondes_reconstructed]]

psi_NHC_fg_ERA5_reconstructed_diff = np.mean(ERA5_fg_psi_NHC[:, :]-radiosondes_psi_NHC[:, :], axis=0)
psi_NHC_an_ERA5_reconstructed_diff = np.mean(ERA5_an_psi_NHC[:, :]-radiosondes_psi_NHC[:, :], axis=0)
psi_NHC_an_JRA3Q_reconstructed_diff = np.mean(JRA3Q_an_psi_NHC[:, :]-radiosondes_psi_NHC[:, :], axis=0)
psi_NHC_an_JRA55_reconstructed_diff = np.mean(JRA55_an_psi_NHC[:, :]-radiosondes_psi_NHC[:, :], axis=0)
psi_NHC_an_MERRA2_reconstructed_diff = np.mean(MERRA2_an_psi_NHC[:, :]-radiosondes_psi_NHC[:, :], axis=0)
psi_NHC_an_NOAA_reconstructed_diff = np.mean(NOAA_an_psi_NHC[:, :]-radiosondes_psi_NHC[:, :], axis=0)

psi_NHC_fg_ERA5_reconstructed_diff_std = np.std(ERA5_fg_psi_NHC[:, :]-radiosondes_psi_NHC[:, :], axis=0)
psi_NHC_an_ERA5_reconstructed_diff_std = np.std(ERA5_an_psi_NHC[:, :]-radiosondes_psi_NHC[:, :], axis=0)
psi_NHC_an_JRA3Q_reconstructed_diff_std = np.std(JRA3Q_an_psi_NHC[:, :]-radiosondes_psi_NHC[:, :], axis=0)
psi_NHC_an_JRA55_reconstructed_diff_std = np.std(JRA55_an_psi_NHC[:, :]-radiosondes_psi_NHC[:, :], axis=0)
psi_NHC_an_MERRA2_reconstructed_diff_std = np.std(MERRA2_an_psi_NHC[:, :]-radiosondes_psi_NHC[:, :], axis=0)
psi_NHC_an_NOAA_reconstructed_diff_std = np.std(NOAA_an_psi_NHC[:, :]-radiosondes_psi_NHC[:, :], axis=0)

bin_edges_psi = [-0.25+0.01*k for k in range(46)]

counts_ERA5_an_psi, bins_ERA5_an_psi = np.histogram((ERA5_an_psi_NHC[:, :]-radiosondes_psi_NHC[:, :]).flatten(), bins=bin_edges_psi, range=[-0.25, 0.2], density=False)
counts_JRA3Q_an_psi, bins_JRA3Q_an_psi = np.histogram((JRA3Q_an_psi_NHC[:, :]-radiosondes_psi_NHC[:, :]).flatten(), bins=bin_edges_psi, range=[-0.25, 0.2], density=False)
counts_JRA55_an_psi, bins_JRA55_an_psi = np.histogram((JRA55_an_psi_NHC[:, :]-radiosondes_psi_NHC[:, :]).flatten(), bins=bin_edges_psi, range=[-0.25, 0.2], density=False)
counts_MERRA2_an_psi, bins_MERRA2_an_psi = np.histogram((MERRA2_an_psi_NHC[:, :]-radiosondes_psi_NHC[:, :]).flatten(), bins=bin_edges_psi, range=[-0.25, 0.2], density=False)
counts_NOAA_an_psi, bins_NOAA_an_psi = np.histogram((NOAA_an_psi_NHC[:, :]-radiosondes_psi_NHC[:, :]).flatten(), bins=bin_edges_psi, range=[-0.25, 0.2], density=False)
print(counts_ERA5_an_psi.sum(), np.sum(counts_ERA5_an_psi*np.diff(bins_ERA5_an_psi)), len(grid_levels_mod)*len(ERA5_an_psi_NHC))
print(counts_JRA3Q_an_psi.sum(), np.sum(counts_JRA3Q_an_psi*np.diff(bins_JRA3Q_an_psi)), len(grid_levels_mod)*len(JRA3Q_an_psi_NHC))
print(counts_JRA55_an_psi.sum(), np.sum(counts_JRA55_an_psi*np.diff(bins_JRA55_an_psi)), len(grid_levels_mod)*len(JRA55_an_psi_NHC))
print(counts_MERRA2_an_psi.sum(), np.sum(counts_MERRA2_an_psi*np.diff(bins_MERRA2_an_psi)), len(grid_levels_mod)*len(MERRA2_an_psi_NHC))
print(counts_NOAA_an_psi.sum(), np.sum(counts_NOAA_an_psi*np.diff(bins_NOAA_an_psi)), len(grid_levels_mod)*len(NOAA_an_psi_NHC))

bin_labels_psi = [str(int(bin_edges_psi[i])) for i in range(len(bin_edges_psi))]
bin_values_psi = [k for k in range(len(bin_edges_psi[:-1]))]
print(bin_values_psi)

tick_labels_psi = [str(round(-0.2+0.1*n, 1)) for n in range(5)]

plt.figure(figsize=fig_size_4)
sub_plot = plt.subplot()
plt.bar(bin_values_psi, counts_ERA5_an_psi, width=1., align='edge', color='C0', linewidth=1., edgecolor='C0', alpha=0.8, label='ERA5')
sub_plot.axhline(c='k')
#sub_plot.axvline(c='k')
sub_plot.legend(loc="best")
axis_x = u"Stream function difference"
axis_y = u"Number of values"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim([0., 45.])
sub_plot.set_ylim([0., 150.])
sub_plot.set_xticks(np.linspace(5., 45., 5))
sub_plot.set_xticks(np.linspace(0., 45., 46), minor=True)
sub_plot.set_xticklabels(tick_labels_psi)
sub_plot.set_yticks(np.linspace(0., 150., 6))
sub_plot.set_yticks(np.linspace(0., 150., 16), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle='--', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle='--', linewidth=0.5)
sub_plot.yaxis.grid(which='minor', color='grey', linestyle='--', linewidth=0.2)
#sub_plot.set_title(title, y=1.02)
plt.savefig(directory_name+"/streamfunction_analysis_observations_1980_2024_NHC_reconstructed_difference_distribution_statistics_ERA5.pdf", dpi=300)

plt.figure(figsize=fig_size_4)
sub_plot = plt.subplot()
plt.bar(bin_values_psi, counts_JRA3Q_an_psi, width=1., align='edge', color='C3', linewidth=1., edgecolor='C3', alpha=0.8, label='JRA-3Q')
sub_plot.axhline(c='k')
#sub_plot.axvline(c='k')
sub_plot.legend(loc="best")
axis_x = u"Stream function difference"
axis_y = u"Number of values"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim([0., 45.])
sub_plot.set_ylim([0., 150.])
sub_plot.set_xticks(np.linspace(5., 45., 5))
sub_plot.set_xticks(np.linspace(0., 45., 46), minor=True)
sub_plot.set_xticklabels(tick_labels_psi)
sub_plot.set_yticks(np.linspace(0., 150., 6))
sub_plot.set_yticks(np.linspace(0., 150., 16), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle='--', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle='--', linewidth=0.5)
sub_plot.yaxis.grid(which='minor', color='grey', linestyle='--', linewidth=0.2)
#sub_plot.set_title(title, y=1.02)
plt.savefig(directory_name+"/streamfunction_analysis_observations_1980_2024_NHC_reconstructed_difference_distribution_statistics_JRA3Q.pdf", dpi=300)

plt.figure(figsize=fig_size_4)
sub_plot = plt.subplot()
plt.bar(bin_values_psi, counts_JRA55_an_psi, width=1., align='edge', color='C5', linewidth=1., edgecolor='C5', alpha=0.8, label='JRA-55')
sub_plot.axhline(c='k')
#sub_plot.axvline(c='k')
sub_plot.legend(loc="best")
axis_x = u"Stream function difference"
axis_y = u"Number of values"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim([0., 45.])
sub_plot.set_ylim([0., 150.])
sub_plot.set_xticks(np.linspace(5., 45., 5))
sub_plot.set_xticks(np.linspace(0., 45., 46), minor=True)
sub_plot.set_xticklabels(tick_labels_psi)
sub_plot.set_yticks(np.linspace(0., 150., 6))
sub_plot.set_yticks(np.linspace(0., 150., 16), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle='--', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle='--', linewidth=0.5)
sub_plot.yaxis.grid(which='minor', color='grey', linestyle='--', linewidth=0.2)
#sub_plot.set_title(title, y=1.02)
plt.savefig(directory_name+"/streamfunction_analysis_observations_1980_2023_NHC_reconstructed_difference_distribution_statistics_JRA55.pdf", dpi=300)

plt.figure(figsize=fig_size_4)
sub_plot = plt.subplot()
plt.bar(bin_values_psi, counts_MERRA2_an_psi, width=1., align='edge', color='C6', linewidth=1., edgecolor='C6', alpha=0.8, label='MERRA-2')
sub_plot.axhline(c='k')
#sub_plot.axvline(c='k')
sub_plot.legend(loc="best")
axis_x = u"Stream function difference"
axis_y = u"Number of values"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim([0., 45.])
sub_plot.set_ylim([0., 150.])
sub_plot.set_xticks(np.linspace(5., 45., 5))
sub_plot.set_xticks(np.linspace(0., 45., 46), minor=True)
sub_plot.set_xticklabels(tick_labels_psi)
sub_plot.set_yticks(np.linspace(0., 150., 6))
sub_plot.set_yticks(np.linspace(0., 150., 16), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle='--', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle='--', linewidth=0.5)
sub_plot.yaxis.grid(which='minor', color='grey', linestyle='--', linewidth=0.2)
#sub_plot.set_title(title, y=1.02)
plt.savefig(directory_name+"/streamfunction_analysis_observations_1980_2024_NHC_reconstructed_difference_distribution_statistics_MERRA2.pdf", dpi=300)

plt.figure(figsize=fig_size_4)
sub_plot = plt.subplot()
plt.bar(bin_values_psi, counts_NOAA_an_psi, width=1., align='edge', color='C2', linewidth=1., edgecolor='C2', alpha=0.8, label='NOAA')
sub_plot.axhline(c='k')
#sub_plot.axvline(c='k')
sub_plot.legend(loc="best")
axis_x = u"Stream function difference"
axis_y = u"Number of values"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim([0., 45.])
sub_plot.set_ylim([0., 150.])
sub_plot.set_xticks(np.linspace(5., 45., 5))
sub_plot.set_xticks(np.linspace(0., 45., 46), minor=True)
sub_plot.set_xticklabels(tick_labels_psi)
sub_plot.set_yticks(np.linspace(0., 150., 6))
sub_plot.set_yticks(np.linspace(0., 150., 16), minor=True)
sub_plot.xaxis.grid(which='major', color='grey', linestyle='--', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle='--', linewidth=0.5)
sub_plot.yaxis.grid(which='minor', color='grey', linestyle='--', linewidth=0.2)
#sub_plot.set_title(title, y=1.02)
plt.savefig(directory_name+"/streamfunction_analysis_observations_1980_2015_NHC_reconstructed_difference_distribution_statistics_NOAA.pdf", dpi=300)

psi_NHC_fg_ERA5_reconstructed_diff_perc10 = np.percentile(ERA5_fg_psi_NHC[:, :]-radiosondes_psi_NHC[:, :], 10, axis=0)
psi_NHC_an_ERA5_reconstructed_diff_perc10 = np.percentile(ERA5_an_psi_NHC[:, :]-radiosondes_psi_NHC[:, :], 10, axis=0)
psi_NHC_an_JRA3Q_reconstructed_diff_perc10 = np.percentile(JRA3Q_an_psi_NHC[:, :]-radiosondes_psi_NHC[:, :], 10, axis=0)
psi_NHC_an_JRA55_reconstructed_diff_perc10 = np.percentile(JRA55_an_psi_NHC[:, :]-radiosondes_psi_NHC[:, :], 10, axis=0)
psi_NHC_an_MERRA2_reconstructed_diff_perc10 = np.percentile(MERRA2_an_psi_NHC[:, :]-radiosondes_psi_NHC[:, :], 10, axis=0)
psi_NHC_an_NOAA_reconstructed_diff_perc10 = np.percentile(NOAA_an_psi_NHC[:, :]-radiosondes_psi_NHC[:, :], 10, axis=0)

psi_NHC_fg_ERA5_reconstructed_diff_perc90 = np.percentile(ERA5_fg_psi_NHC[:, :]-radiosondes_psi_NHC[:, :], 90, axis=0)
psi_NHC_an_ERA5_reconstructed_diff_perc90 = np.percentile(ERA5_an_psi_NHC[:, :]-radiosondes_psi_NHC[:, :], 90, axis=0)
psi_NHC_an_JRA3Q_reconstructed_diff_perc90 = np.percentile(JRA3Q_an_psi_NHC[:, :]-radiosondes_psi_NHC[:, :], 90, axis=0)
psi_NHC_an_JRA55_reconstructed_diff_perc90 = np.percentile(JRA55_an_psi_NHC[:, :]-radiosondes_psi_NHC[:, :], 90, axis=0)
psi_NHC_an_MERRA2_reconstructed_diff_perc90 = np.percentile(MERRA2_an_psi_NHC[:, :]-radiosondes_psi_NHC[:, :], 90, axis=0)
psi_NHC_an_NOAA_reconstructed_diff_perc90 = np.percentile(NOAA_an_psi_NHC[:, :]-radiosondes_psi_NHC[:, :], 90, axis=0)

psi_NHC_fg_ERA5_reconstructed_diff_perc = [psi_NHC_fg_ERA5_reconstructed_diff - psi_NHC_fg_ERA5_reconstructed_diff_perc10, psi_NHC_fg_ERA5_reconstructed_diff_perc90 - psi_NHC_fg_ERA5_reconstructed_diff]
psi_NHC_an_ERA5_reconstructed_diff_perc = [psi_NHC_an_ERA5_reconstructed_diff - psi_NHC_an_ERA5_reconstructed_diff_perc10, psi_NHC_an_ERA5_reconstructed_diff_perc90 - psi_NHC_an_ERA5_reconstructed_diff]
psi_NHC_an_JRA3Q_reconstructed_diff_perc = [psi_NHC_an_JRA3Q_reconstructed_diff - psi_NHC_an_JRA3Q_reconstructed_diff_perc10, psi_NHC_an_JRA3Q_reconstructed_diff_perc90 - psi_NHC_an_JRA3Q_reconstructed_diff]
psi_NHC_an_JRA55_reconstructed_diff_perc = [psi_NHC_an_JRA55_reconstructed_diff - psi_NHC_an_JRA55_reconstructed_diff_perc10, psi_NHC_an_JRA55_reconstructed_diff_perc90 - psi_NHC_an_JRA55_reconstructed_diff]
psi_NHC_an_MERRA2_reconstructed_diff_perc = [psi_NHC_an_MERRA2_reconstructed_diff - psi_NHC_an_MERRA2_reconstructed_diff_perc10, psi_NHC_an_MERRA2_reconstructed_diff_perc90 - psi_NHC_an_MERRA2_reconstructed_diff]
psi_NHC_an_NOAA_reconstructed_diff_perc = [psi_NHC_an_NOAA_reconstructed_diff - psi_NHC_an_NOAA_reconstructed_diff_perc10, psi_NHC_an_NOAA_reconstructed_diff_perc90 - psi_NHC_an_NOAA_reconstructed_diff]

grid_levels_NOAA = np.array([grid_levels_mod[k]+12.5 if grid_levels_mod[k] > 100. else grid_levels_mod[k]+7.5 for k in range(len(grid_levels_mod))])
grid_levels_MERRA2 = np.array([grid_levels_mod[k]+7.5 if grid_levels_mod[k] > 100. else grid_levels_mod[k]+4.5 for k in range(len(grid_levels_mod))])
grid_levels_JRA55 = np.array([grid_levels_mod[k]-12.5 if grid_levels_mod[k] > 100. else grid_levels_mod[k]-7.5 for k in range(len(grid_levels_mod))])
grid_levels_JRA3Q = np.array([grid_levels_mod[k]-7.5 if grid_levels_mod[k] > 100. else grid_levels_mod[k]-4.5 for k in range(len(grid_levels_mod))])
grid_levels_ERA5 = np.array([grid_levels_mod[k]-2.5 if grid_levels_mod[k] > 100. else grid_levels_mod[k]-1.5 for k in range(len(grid_levels_mod))])
grid_levels_radiosondes = np.array([grid_levels_mod[k]+2.5 if grid_levels_mod[k] > 100. else grid_levels_mod[k]+1.5 for k in range(len(grid_levels_mod))])
grid_levels_ERA5_fg = np.array([grid_levels_mod[k]-7.5 if grid_levels_mod[k] > 100. else grid_levels_mod[k]-4.5 for k in range(len(grid_levels_mod))])

psi_NHC_NOAA_min = np.array([psi_NHC_an_NOAA_reconstructed[k]-psi_NHC_an_NOAA_reconstructed_std[k] for k in range(len(grid_levels_mod))])
psi_NHC_MERRA2_min = np.array([psi_NHC_an_MERRA2_reconstructed[k]-psi_NHC_an_MERRA2_reconstructed_std[k] for k in range(len(grid_levels_mod))])
psi_NHC_JRA55_min = np.array([psi_NHC_an_JRA55_reconstructed[k]-psi_NHC_an_JRA55_reconstructed_std[k] for k in range(len(grid_levels_mod))])
psi_NHC_JRA3Q_min = np.array([psi_NHC_an_JRA3Q_reconstructed[k]-psi_NHC_an_JRA3Q_reconstructed_std[k] for k in range(len(grid_levels_mod))])
psi_NHC_ERA5_min = np.array([psi_NHC_an_ERA5_reconstructed[k]-psi_NHC_an_ERA5_reconstructed_std[k] for k in range(len(grid_levels_mod))])
psi_NHC_radiosondes_min = np.array([psi_NHC_radiosondes_reconstructed[k]-psi_NHC_radiosondes_reconstructed_std[k] for k in range(len(grid_levels_mod))])
psi_NHC_ERA5_fg_min = np.array([psi_NHC_fg_ERA5_reconstructed[k]-psi_NHC_fg_ERA5_reconstructed_std[k] for k in range(len(grid_levels_mod))])

psi_NHC_NOAA_max = np.array([psi_NHC_an_NOAA_reconstructed[k]+psi_NHC_an_NOAA_reconstructed_std[k] for k in range(len(grid_levels_mod))])
psi_NHC_MERRA2_max = np.array([psi_NHC_an_MERRA2_reconstructed[k]+psi_NHC_an_MERRA2_reconstructed_std[k] for k in range(len(grid_levels_mod))])
psi_NHC_JRA55_max = np.array([psi_NHC_an_JRA55_reconstructed[k]+psi_NHC_an_JRA55_reconstructed_std[k] for k in range(len(grid_levels_mod))])
psi_NHC_JRA3Q_max = np.array([psi_NHC_an_JRA3Q_reconstructed[k]+psi_NHC_an_JRA3Q_reconstructed_std[k] for k in range(len(grid_levels_mod))])
psi_NHC_ERA5_max = np.array([psi_NHC_an_ERA5_reconstructed[k]+psi_NHC_an_ERA5_reconstructed_std[k] for k in range(len(grid_levels_mod))])
psi_NHC_radiosondes_max = np.array([psi_NHC_radiosondes_reconstructed[k]+psi_NHC_radiosondes_reconstructed_std[k] for k in range(len(grid_levels_mod))])
psi_NHC_ERA5_fg_max = np.array([psi_NHC_fg_ERA5_reconstructed[k]+psi_NHC_fg_ERA5_reconstructed_std[k] for k in range(len(grid_levels_mod))])

intervals_NOAA = list(zip(grid_levels_NOAA, psi_NHC_NOAA_min, psi_NHC_NOAA_max))
intervals_MERRA2 = list(zip(grid_levels_MERRA2, psi_NHC_MERRA2_min, psi_NHC_MERRA2_max))
intervals_JRA55 = list(zip(grid_levels_JRA55, psi_NHC_JRA55_min, psi_NHC_JRA55_max))
intervals_JRA3Q = list(zip(grid_levels_JRA3Q, psi_NHC_JRA3Q_min, psi_NHC_JRA3Q_max))
intervals_ERA5 = list(zip(grid_levels_ERA5, psi_NHC_ERA5_min, psi_NHC_ERA5_max))
intervals_radiosondes = list(zip(grid_levels_radiosondes, psi_NHC_radiosondes_min, psi_NHC_radiosondes_max))
intervals_ERA5_fg = list(zip(grid_levels_ERA5_fg, psi_NHC_ERA5_fg_min, psi_NHC_ERA5_fg_max))

plt.figure(figsize=fig_size_3)
sub_plot = plt.subplot()
_min = np.nanmin(psi_NHC_radiosondes_reconstructed)
_max = np.nanmax(psi_NHC_radiosondes_reconstructed)
print(_min, _max)
plt.plot(psi_NHC_an_NOAA_reconstructed, grid_levels_mod, color='C2', linestyle=':', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label=r'$^*$$^*$NOAA')
#plt.fill_betweenx(grid_levels_mod, psi_NHC_an_NOAA_reconstructed-psi_NHC_an_NOAA_reconstructed_std, psi_NHC_an_NOAA_reconstructed+psi_NHC_an_NOAA_reconstructed_std, facecolor='C2', linestyle='-', linewidth=2, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.05)
#plt.fill_betweenx(grid_levels_mod, psi_NHC_an_NOAA_reconstructed-psi_NHC_an_NOAA_reconstructed_std, psi_NHC_an_NOAA_reconstructed+psi_NHC_an_NOAA_reconstructed_std, facecolor='none', edgecolor='C2', linestyle=':', linewidth=0.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.8)
#for y, x1, x2 in intervals_NOAA:
#    plt.hlines(y, x1, x2, color='k', linestyle='-', linewidth=1., alpha=0.95, clip_on=False, zorder=11)
#    plt.hlines(y, x1, x2, color='w', linestyle='-', linewidth=0.5, alpha=1., clip_on=False, zorder=11)
#    plt.hlines(y, x1, x2, color='C2', linestyle=':', linewidth=0.5, alpha=0.95, clip_on=False, zorder=11)
#plt.errorbar(psi_NHC_an_NOAA_reconstructed, grid_levels_mod, xerr=psi_NHC_an_NOAA_reconstructed_std, fmt='o', color='C2', linestyle='-', linewidth=2, markersize=6, elinewidth=1.6, capsize=11.5, capthick=1.6, alpha=0.8, ecolor='C2', clip_on=False, zorder=10, label='NOAA')
plt.plot(psi_NHC_an_MERRA2_reconstructed, grid_levels_mod, color='C6', linestyle=':', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='MERRA-2')
#plt.fill_betweenx(grid_levels_mod, psi_NHC_an_MERRA2_reconstructed-psi_NHC_an_MERRA2_reconstructed_std, psi_NHC_an_MERRA2_reconstructed+psi_NHC_an_MERRA2_reconstructed_std, facecolor='C6', linestyle='-', linewidth=2, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.075)
#plt.fill_betweenx(grid_levels_mod, psi_NHC_an_MERRA2_reconstructed-psi_NHC_an_MERRA2_reconstructed_std, psi_NHC_an_MERRA2_reconstructed+psi_NHC_an_MERRA2_reconstructed_std, facecolor='none', edgecolor='C6', linestyle=':', linewidth=0.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.8)
#for y, x1, x2 in intervals_MERRA2:
#    plt.hlines(y, x1, x2, color='k', linestyle='-', linewidth=1., alpha=0.95, clip_on=False, zorder=11)
#    plt.hlines(y, x1, x2, color='w', linestyle='-', linewidth=0.5, alpha=1., clip_on=False, zorder=11)
#    plt.hlines(y, x1, x2, color='C6', linestyle=':', linewidth=0.5, alpha=0.95, clip_on=False, zorder=11)
#plt.errorbar(psi_NHC_an_MERRA2_reconstructed, grid_levels_mod, xerr=psi_NHC_an_MERRA2_reconstructed_std, fmt='o', color='C6', linestyle='-', linewidth=2, markersize=6, elinewidth=1.45, capsize=10, capthick=1.45, alpha=0.8, ecolor='C6', clip_on=False, zorder=10, label='MERRA-2')
plt.plot(psi_NHC_an_JRA55_reconstructed, grid_levels_mod, color='C5', linestyle='--', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label=r'$^*$JRA-55')
#plt.fill_betweenx(grid_levels_mod, psi_NHC_an_JRA55_reconstructed-psi_NHC_an_JRA55_reconstructed_std, psi_NHC_an_JRA55_reconstructed+psi_NHC_an_JRA55_reconstructed_std, facecolor='C5', linestyle='-', linewidth=2, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.1)
#plt.fill_betweenx(grid_levels_mod, psi_NHC_an_JRA55_reconstructed-psi_NHC_an_JRA55_reconstructed_std, psi_NHC_an_JRA55_reconstructed+psi_NHC_an_JRA55_reconstructed_std, facecolor='none', edgecolor='C5', linestyle='--', linewidth=0.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.8)
#for y, x1, x2 in intervals_JRA55:
#    plt.hlines(y, x1, x2, color='k', linestyle='-', linewidth=1., alpha=0.95, clip_on=False, zorder=11)
#    plt.hlines(y, x1, x2, color='w', linestyle='-', linewidth=0.5, alpha=1., clip_on=False, zorder=11)
#    plt.hlines(y, x1, x2, color='C5', linestyle='--', linewidth=0.5, alpha=0.95, clip_on=False, zorder=11)
#plt.errorbar(psi_NHC_an_JRA55_reconstructed, grid_levels_mod, xerr=psi_NHC_an_JRA55_reconstructed_std, fmt='o', color='C5', linestyle='-', linewidth=2, markersize=6, elinewidth=1.3, capsize=8.5, capthick=1.3, alpha=0.8, ecolor='C5', clip_on=False, zorder=10, label='JRA-55')
plt.plot(psi_NHC_an_JRA3Q_reconstructed, grid_levels_mod, color='C3', linestyle='--', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='JRA-3Q')
#plt.fill_betweenx(grid_levels_mod, psi_NHC_an_JRA3Q_reconstructed-psi_NHC_an_JRA3Q_reconstructed_std, psi_NHC_an_JRA3Q_reconstructed+psi_NHC_an_JRA3Q_reconstructed_std, facecolor='C3', linestyle='-', linewidth=2, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.125)
#plt.fill_betweenx(grid_levels_mod, psi_NHC_an_JRA3Q_reconstructed-psi_NHC_an_JRA3Q_reconstructed_std, psi_NHC_an_JRA3Q_reconstructed+psi_NHC_an_JRA3Q_reconstructed_std, facecolor='none', edgecolor='C3', linestyle='--', linewidth=0.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.8)
#for y, x1, x2 in intervals_JRA3Q:
#    plt.hlines(y, x1, x2, color='k', linestyle='-', linewidth=1., alpha=0.95, clip_on=False, zorder=11)
#    plt.hlines(y, x1, x2, color='w', linestyle='-', linewidth=0.5, alpha=1., clip_on=False, zorder=11)
#    plt.hlines(y, x1, x2, color='C3', linestyle='--', linewidth=0.5, alpha=0.95, clip_on=False, zorder=11)
#plt.errorbar(psi_NHC_an_JRA3Q_reconstructed, grid_levels_mod, xerr=psi_NHC_an_JRA3Q_reconstructed_std, fmt='o', color='C3', linestyle='-', linewidth=2, markersize=6, elinewidth=1.15, capsize=7, capthick=1.15, alpha=0.8, ecolor='C3', clip_on=False, zorder=10, label='JRA-3Q')
plt.plot(psi_NHC_an_ERA5_reconstructed, grid_levels_mod, color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='ERA5')
#plt.fill_betweenx(grid_levels_mod, psi_NHC_an_ERA5_reconstructed-psi_NHC_an_ERA5_reconstructed_std, psi_NHC_an_ERA5_reconstructed+psi_NHC_an_ERA5_reconstructed_std, facecolor='C0', linestyle='-', linewidth=2, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.15)
#plt.fill_betweenx(grid_levels_mod, psi_NHC_an_ERA5_reconstructed-psi_NHC_an_ERA5_reconstructed_std, psi_NHC_an_ERA5_reconstructed+psi_NHC_an_ERA5_reconstructed_std, facecolor='none', edgecolor='C0', linestyle='-', linewidth=0.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.8)
#for y, x1, x2 in intervals_ERA5:
#    plt.hlines(y, x1, x2, color='k', linestyle='-', linewidth=1., alpha=0.95, clip_on=False, zorder=11)
#    plt.hlines(y, x1, x2, color='w', linestyle='-', linewidth=0.5, alpha=1., clip_on=False, zorder=11)
#    plt.hlines(y, x1, x2, color='C0', linestyle='-', linewidth=0.5, alpha=0.95, clip_on=False, zorder=11)
#plt.errorbar(psi_NHC_an_ERA5_reconstructed, grid_levels_mod, xerr=psi_NHC_an_ERA5_reconstructed_std, fmt='o', color='C0', linestyle='-', linewidth=2, markersize=6, elinewidth=1., capsize=5.5, capthick=1., alpha=0.8, ecolor='C0', clip_on=False, zorder=10, label='ERA5')
plt.plot(psi_NHC_radiosondes_reconstructed, grid_levels_mod, color='C1', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='obs.')
#plt.fill_betweenx(grid_levels_mod, psi_NHC_radiosondes_reconstructed-psi_NHC_radiosondes_reconstructed_std, psi_NHC_radiosondes_reconstructed+psi_NHC_radiosondes_reconstructed_std, facecolor='C1', linestyle='-', linewidth=2, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.175)
#plt.fill_betweenx(grid_levels_mod, psi_NHC_radiosondes_reconstructed-psi_NHC_radiosondes_reconstructed_std, psi_NHC_radiosondes_reconstructed+psi_NHC_radiosondes_reconstructed_std, facecolor='none', edgecolor='C1', linestyle='-', linewidth=0.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.8)
#for y, x1, x2 in intervals_radiosondes:
#    plt.hlines(y, x1, x2, color='k', linestyle='-', linewidth=1., alpha=0.95, clip_on=False, zorder=11)
#    plt.hlines(y, x1, x2, color='w', linestyle='-', linewidth=0.5, alpha=1., clip_on=False, zorder=11)
#    plt.hlines(y, x1, x2, color='C1', linestyle='-', linewidth=0.5, alpha=0.95, clip_on=False, zorder=11)
#plt.errorbar(psi_NHC_radiosondes_reconstructed, grid_levels_mod, xerr=psi_NHC_radiosondes_reconstructed_std, fmt='o', color='C1', linestyle='-', linewidth=2, markersize=6, elinewidth=0.85, capsize=4, capthick=0.85, alpha=0.8, ecolor='C1', clip_on=False, zorder=10, label='obs.')
sub_plot.axvline(c='k', zorder=-1)
sub_plot.legend(loc="best", framealpha=0.95)
axis_x = "Meridional wind [m/s]"
#axis_x = r"$\overline{\tilde\psi}$ [10$^{11}$ kg/s]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
#sub_plot.set_xlim(round(_min-0.07, 1), round(_max+0.07, 1))
sub_plot.set_xlim(-0.2, 0.6)
sub_plot.set_ylim(1000, 50)
#sub_plot.set_yscale('log')
#sub_plot.set_ylim([_min, _max])
#sub_plot.set_xticks(np.linspace(round(_min-0.07, 1), round(_max+0.07, 1), int(10.*(round(_max+0.07, 1)-round(_min-0.07, 1)))+1))
#sub_plot.set_xticks(np.linspace(round(_min-0.07, 1), round(_max+0.07, 1), int(50.*(round(_max+0.07, 1)-round(_min-0.07, 1)))+1), minor=True)
sub_plot.set_xticks(np.linspace(-0.2, 0.6, 5))
sub_plot.set_xticks(np.linspace(-0.2, 0.6, 9), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
#sub_plot.set_yticks(np.linspace(_min, _max, 11))
#sub_plot.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
#sub_plot.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
#sub_plot.set_yticklabels([1000, ' ', ' ', 700, ' ', ' ', 400, ' ', ' ', 100])
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.xaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
if reanalysis_mapping == "ERA5":
    title = "Trained on ERA5"
elif reanalysis_mapping == "JRA3Q":
    title = "Trained on JRA-3Q"
elif reanalysis_mapping == "JRA55":
    title = "Trained on JRA-55"
elif reanalysis_mapping == "MERRA2":
    title = "Trained on MERRA-2"
#title = "NHC stream function"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_analysis_observations_1980_2024_NHC_reconstructed_modified_"+reanalysis_mapping+"_mod.pdf", dpi=300)
title = r"$\overline{\tilde\psi}$(p) from analyses and radiosonde observations, 1980-2024, NHC"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_analysis_observations_1980_2024_NHC_reconstructed_modified_"+reanalysis_mapping+".pdf", dpi=300)

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = np.nanmin(psi_NHC_radiosondes_reconstructed)
_max = np.nanmax(psi_NHC_radiosondes_reconstructed)
print(_min, _max)
plt.plot(psi_NHC_an_NOAA_reconstructed, grid_levels_mod, color='C2', linestyle=':', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label=r'$^*$$^*$NOAA')
plt.plot(psi_NHC_an_MERRA2_reconstructed, grid_levels_mod, color='C6', linestyle=':', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='MERRA-2')
plt.plot(psi_NHC_an_JRA55_reconstructed, grid_levels_mod, color='C5', linestyle='--', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label=r'$^*$JRA-55')
plt.plot(psi_NHC_an_JRA3Q_reconstructed, grid_levels_mod, color='C3', linestyle='--', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='JRA-3Q')
plt.plot(psi_NHC_an_ERA5_reconstructed, grid_levels_mod, color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='ERA5')
plt.plot(psi_NHC_radiosondes_reconstructed, grid_levels_mod, color='C1', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='obs.')
sub_plot.axvline(c='k', zorder=-1)
sub_plot.legend(loc="best", framealpha=0.95)
axis_x = "Meridional wind [m/s]"
#axis_x = r"$\overline{\tilde\psi}$ [10$^{11}$ kg/s]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
#sub_plot.set_xlim(round(_min-0.07, 1), round(_max+0.07, 1))
sub_plot.set_xlim(-0.2, 0.6)
sub_plot.set_ylim(1000, 50)
#sub_plot.set_yscale('log')
#sub_plot.set_ylim([_min, _max])
#sub_plot.set_xticks(np.linspace(round(_min-0.07, 1), round(_max+0.07, 1), int(10.*(round(_max+0.07, 1)-round(_min-0.07, 1)))+1))
#sub_plot.set_xticks(np.linspace(round(_min-0.07, 1), round(_max+0.07, 1), int(50.*(round(_max+0.07, 1)-round(_min-0.07, 1)))+1), minor=True)
sub_plot.set_xticks(np.linspace(-0.2, 0.6, 5))
sub_plot.set_xticks(np.linspace(-0.2, 0.6, 9), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
#sub_plot.set_yticks(np.linspace(_min, _max, 11))
#sub_plot.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
#sub_plot.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
#sub_plot.set_yticklabels([1000, ' ', ' ', 700, ' ', ' ', 400, ' ', ' ', 100])
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.xaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
if reanalysis_mapping == "ERA5":
    title = "Trained on ERA5"
elif reanalysis_mapping == "JRA3Q":
    title = "Trained on JRA-3Q"
elif reanalysis_mapping == "JRA55":
    title = "Trained on JRA-55"
elif reanalysis_mapping == "MERRA2":
    title = "Trained on MERRA-2"
#title = "NHC stream function"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_analysis_observations_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_mod.pdf", dpi=300)
title = r"$\overline{\tilde\psi}$(p) from analyses and radiosonde observations, 1980-2024, NHC"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_analysis_observations_1980_2024_NHC_reconstructed_"+reanalysis_mapping+".pdf", dpi=300)

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = np.nanmin(psi_NHC_radiosondes_reconstructed)
_max = np.nanmax(psi_NHC_radiosondes_reconstructed)
print(_min, _max)
plt.errorbar(psi_NHC_an_NOAA_reconstructed_difference, grid_levels_mod, xerr=psi_NHC_an_NOAA_reconstructed_difference_test, fmt='o', color='C2', linestyle=':', linewidth=2, markersize=6, elinewidth=1, capsize=4, capthick=1.5, alpha=0.95, ecolor='C2', barsabove=True, clip_on=False, zorder=10, label=r'$^*$$^*$NOAA')
plt.errorbar(psi_NHC_an_MERRA2_reconstructed_difference, grid_levels_mod, xerr=psi_NHC_an_MERRA2_reconstructed_difference_test, fmt='o', color='C6', linestyle=':', linewidth=2, markersize=6, elinewidth=1, capsize=4, capthick=1.5, alpha=0.95, ecolor='C6', barsabove=True, clip_on=False, zorder=10, label='MERRA-2')
plt.errorbar(psi_NHC_an_JRA55_reconstructed_difference, grid_levels_mod, xerr=psi_NHC_an_JRA55_reconstructed_difference_test, fmt='o', color='C5', linestyle='--', linewidth=2, markersize=6, elinewidth=1, capsize=4, capthick=1.5, alpha=0.95, ecolor='C5', barsabove=True, clip_on=False, zorder=10, label=r'$^*$JRA-55')
plt.errorbar(psi_NHC_an_JRA3Q_reconstructed_difference, grid_levels_mod, xerr=psi_NHC_an_JRA3Q_reconstructed_difference_test, fmt='o', color='C3', linestyle='--', linewidth=2, markersize=6, elinewidth=1, capsize=4, capthick=1.5, alpha=0.95, ecolor='C3', barsabove=True, clip_on=False, zorder=10, label='JRA-3Q')
plt.errorbar(psi_NHC_an_ERA5_reconstructed_difference, grid_levels_mod, xerr=psi_NHC_an_ERA5_reconstructed_difference_test, fmt='o', color='C0', linestyle='-', linewidth=2, markersize=6, elinewidth=1, capsize=4, capthick=1.5, alpha=0.95, ecolor='C0', barsabove=True, clip_on=False, zorder=10, label='ERA5')
#plt.errorbar(psi_NHC_radiosondes_reconstructed_difference, grid_levels_mod, xerr=psi_NHC_radiosondes_reconstructed_difference_test, fmt='o', color='C1', linestyle='-', linewidth=2, markersize=6, elinewidth=1, capsize=4, capthick=1.5, alpha=0.95, ecolor='C1', barsabove=True, clip_on=False, zorder=10, label='obs.')
sub_plot.axvline(c='k', zorder=-1)
sub_plot.legend(bbox_to_anchor=(0.65, 0.5), loc="center left", framealpha=0.95).set_zorder(100)
#sub_plot.legend(loc="best", framealpha=0.95).set_zorder(100)
axis_x = "Meridional wind [m/s]"
#axis_x = r"$\overline{\tilde\psi}$ [10$^{11}$ kg/s]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
#sub_plot.set_xlim(round(_min-0.07, 1), round(_max+0.07, 1))
sub_plot.set_xlim(-0.15, 0.15)
sub_plot.set_ylim(1000, 50)
#sub_plot.set_yscale('log')
#sub_plot.set_ylim([_min, _max])
#sub_plot.set_xticks(np.linspace(round(_min-0.07, 1), round(_max+0.07, 1), int(10.*(round(_max+0.07, 1)-round(_min-0.07, 1)))+1))
#sub_plot.set_xticks(np.linspace(round(_min-0.07, 1), round(_max+0.07, 1), int(50.*(round(_max+0.07, 1)-round(_min-0.07, 1)))+1), minor=True)
sub_plot.set_xticks(np.linspace(-0.1, 0.1, 3))
sub_plot.set_xticks(np.linspace(-0.15, 0.15, 7), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
#sub_plot.set_yticks(np.linspace(_min, _max, 11))
#sub_plot.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
#sub_plot.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
#sub_plot.set_yticklabels([1000, ' ', ' ', 700, ' ', ' ', 400, ' ', ' ', 100])
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
if reanalysis_mapping == "ERA5":
    title = "Trained on ERA5"
elif reanalysis_mapping == "JRA3Q":
    title = "Trained on JRA-3Q"
elif reanalysis_mapping == "JRA55":
    title = "Trained on JRA-55"
elif reanalysis_mapping == "MERRA2":
    title = "Trained on MERRA-2"
#title = "NHC stream function difference"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_analysis_observations_1980_2024_NHC_reconstructed_difference_ttest_"+reanalysis_mapping+"_mod.pdf", dpi=300)
title = r"$\Delta\overline{\tilde\psi}$(p) from analyses and radiosonde observations, 1980-2024, NHC"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_analysis_observations_1980_2024_NHC_reconstructed_difference_ttest_"+reanalysis_mapping+".pdf", dpi=300)

plt.figure(figsize=fig_size_3)
sub_plot = plt.subplot()
_min = np.nanmin(psi_NHC_radiosondes_reconstructed)
_max = np.nanmax(psi_NHC_radiosondes_reconstructed)
print(_min, _max)
plt.plot(psi_NHC_an_NOAA_reconstructed, grid_levels_mod, color='C2', linestyle=':', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='NOAA')
plt.fill_betweenx(grid_levels_mod, psi_NHC_an_NOAA_reconstructed_perc10, psi_NHC_an_NOAA_reconstructed_perc90, facecolor='C2', linestyle='-', linewidth=2, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.05)
plt.fill_betweenx(grid_levels_mod, psi_NHC_an_NOAA_reconstructed_perc10, psi_NHC_an_NOAA_reconstructed_perc90, facecolor='none', edgecolor='C2', linestyle=':', linewidth=0.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.8)
#for y, x1, x2 in intervals_NOAA:
#    plt.hlines(y, x1, x2, color='k', linestyle='-', linewidth=1., alpha=0.95, clip_on=False, zorder=11)
#    plt.hlines(y, x1, x2, color='w', linestyle='-', linewidth=0.5, alpha=1., clip_on=False, zorder=11)
#    plt.hlines(y, x1, x2, color='C2', linestyle=':', linewidth=0.5, alpha=0.95, clip_on=False, zorder=11)
#plt.errorbar(psi_NHC_an_NOAA_reconstructed, grid_levels_mod, xerr=psi_NHC_an_NOAA_reconstructed_std, fmt='o', color='C2', linestyle='-', linewidth=2, markersize=6, elinewidth=1.6, capsize=11.5, capthick=1.6, alpha=0.8, ecolor='C2', clip_on=False, zorder=10, label='NOAA')
plt.plot(psi_NHC_an_MERRA2_reconstructed, grid_levels_mod, color='C6', linestyle=':', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='MERRA-2')
plt.fill_betweenx(grid_levels_mod, psi_NHC_an_MERRA2_reconstructed_perc10, psi_NHC_an_MERRA2_reconstructed_perc90, facecolor='C6', linestyle='-', linewidth=2, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.075)
plt.fill_betweenx(grid_levels_mod, psi_NHC_an_MERRA2_reconstructed_perc10, psi_NHC_an_MERRA2_reconstructed_perc90, facecolor='none', edgecolor='C6', linestyle=':', linewidth=0.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.8)
#for y, x1, x2 in intervals_MERRA2:
#    plt.hlines(y, x1, x2, color='k', linestyle='-', linewidth=1., alpha=0.95, clip_on=False, zorder=11)
#    plt.hlines(y, x1, x2, color='w', linestyle='-', linewidth=0.5, alpha=1., clip_on=False, zorder=11)
#    plt.hlines(y, x1, x2, color='C6', linestyle=':', linewidth=0.5, alpha=0.95, clip_on=False, zorder=11)
#plt.errorbar(psi_NHC_an_MERRA2_reconstructed, grid_levels_mod, xerr=psi_NHC_an_MERRA2_reconstructed_std, fmt='o', color='C6', linestyle='-', linewidth=2, markersize=6, elinewidth=1.45, capsize=10, capthick=1.45, alpha=0.8, ecolor='C6', clip_on=False, zorder=10, label='MERRA-2')
plt.plot(psi_NHC_an_JRA55_reconstructed, grid_levels_mod, color='C5', linestyle='--', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='JRA-55')
plt.fill_betweenx(grid_levels_mod, psi_NHC_an_JRA55_reconstructed_perc10, psi_NHC_an_JRA55_reconstructed_perc90, facecolor='C5', linestyle='-', linewidth=2, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.1)
plt.fill_betweenx(grid_levels_mod, psi_NHC_an_JRA55_reconstructed_perc10, psi_NHC_an_JRA55_reconstructed_perc90, facecolor='none', edgecolor='C5', linestyle='--', linewidth=0.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.8)
#for y, x1, x2 in intervals_JRA55:
#    plt.hlines(y, x1, x2, color='k', linestyle='-', linewidth=1., alpha=0.95, clip_on=False, zorder=11)
#    plt.hlines(y, x1, x2, color='w', linestyle='-', linewidth=0.5, alpha=1., clip_on=False, zorder=11)
#    plt.hlines(y, x1, x2, color='C5', linestyle='--', linewidth=0.5, alpha=0.95, clip_on=False, zorder=11)
#plt.errorbar(psi_NHC_an_JRA55_reconstructed, grid_levels_mod, xerr=psi_NHC_an_JRA55_reconstructed_std, fmt='o', color='C5', linestyle='-', linewidth=2, markersize=6, elinewidth=1.3, capsize=8.5, capthick=1.3, alpha=0.8, ecolor='C5', clip_on=False, zorder=10, label='JRA-55')
plt.plot(psi_NHC_an_JRA3Q_reconstructed, grid_levels_mod, color='C3', linestyle='--', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='JRA-3Q')
plt.fill_betweenx(grid_levels_mod, psi_NHC_an_JRA3Q_reconstructed_perc10, psi_NHC_an_JRA3Q_reconstructed_perc90, facecolor='C3', linestyle='-', linewidth=2, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.125)
plt.fill_betweenx(grid_levels_mod, psi_NHC_an_JRA3Q_reconstructed_perc10, psi_NHC_an_JRA3Q_reconstructed_perc90, facecolor='none', edgecolor='C3', linestyle='--', linewidth=0.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.8)
#for y, x1, x2 in intervals_JRA3Q:
#    plt.hlines(y, x1, x2, color='k', linestyle='-', linewidth=1., alpha=0.95, clip_on=False, zorder=11)
#    plt.hlines(y, x1, x2, color='w', linestyle='-', linewidth=0.5, alpha=1., clip_on=False, zorder=11)
#    plt.hlines(y, x1, x2, color='C3', linestyle='--', linewidth=0.5, alpha=0.95, clip_on=False, zorder=11)
#plt.errorbar(psi_NHC_an_JRA3Q_reconstructed, grid_levels_mod, xerr=psi_NHC_an_JRA3Q_reconstructed_std, fmt='o', color='C3', linestyle='-', linewidth=2, markersize=6, elinewidth=1.15, capsize=7, capthick=1.15, alpha=0.8, ecolor='C3', clip_on=False, zorder=10, label='JRA-3Q')
plt.plot(psi_NHC_an_ERA5_reconstructed, grid_levels_mod, color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='ERA5')
plt.fill_betweenx(grid_levels_mod, psi_NHC_an_ERA5_reconstructed_perc10, psi_NHC_an_ERA5_reconstructed_perc90, facecolor='C0', linestyle='-', linewidth=2, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.15)
plt.fill_betweenx(grid_levels_mod, psi_NHC_an_ERA5_reconstructed_perc10, psi_NHC_an_ERA5_reconstructed_perc90, facecolor='none', edgecolor='C0', linestyle='-', linewidth=0.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.8)
#for y, x1, x2 in intervals_ERA5:
#    plt.hlines(y, x1, x2, color='k', linestyle='-', linewidth=1., alpha=0.95, clip_on=False, zorder=11)
#    plt.hlines(y, x1, x2, color='w', linestyle='-', linewidth=0.5, alpha=1., clip_on=False, zorder=11)
#    plt.hlines(y, x1, x2, color='C0', linestyle='-', linewidth=0.5, alpha=0.95, clip_on=False, zorder=11)
#plt.errorbar(psi_NHC_an_ERA5_reconstructed, grid_levels_mod, xerr=psi_NHC_an_ERA5_reconstructed_std, fmt='o', color='C0', linestyle='-', linewidth=2, markersize=6, elinewidth=1., capsize=5.5, capthick=1., alpha=0.8, ecolor='C0', clip_on=False, zorder=10, label='ERA5')
plt.plot(psi_NHC_radiosondes_reconstructed, grid_levels_mod, color='C1', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='obs.')
plt.fill_betweenx(grid_levels_mod, psi_NHC_radiosondes_reconstructed_perc10, psi_NHC_radiosondes_reconstructed_perc90, facecolor='C1', linestyle='-', linewidth=2, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.175)
plt.fill_betweenx(grid_levels_mod, psi_NHC_radiosondes_reconstructed_perc10, psi_NHC_radiosondes_reconstructed_perc90, facecolor='none', edgecolor='C1', linestyle='-', linewidth=0.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.8)
#for y, x1, x2 in intervals_radiosondes:
#    plt.hlines(y, x1, x2, color='k', linestyle='-', linewidth=1., alpha=0.95, clip_on=False, zorder=11)
#    plt.hlines(y, x1, x2, color='w', linestyle='-', linewidth=0.5, alpha=1., clip_on=False, zorder=11)
#    plt.hlines(y, x1, x2, color='C1', linestyle='-', linewidth=0.5, alpha=0.95, clip_on=False, zorder=11)
#plt.errorbar(psi_NHC_radiosondes_reconstructed, grid_levels_mod, xerr=psi_NHC_radiosondes_reconstructed_std, fmt='o', color='C1', linestyle='-', linewidth=2, markersize=6, elinewidth=0.85, capsize=4, capthick=0.85, alpha=0.8, ecolor='C1', clip_on=False, zorder=10, label='obs.')
sub_plot.axvline(c='k', zorder=-1)
sub_plot.legend(loc="best", framealpha=0.95)
axis_x = "Meridional wind [m/s]"
#axis_x = r"$\overline{\tilde\psi}$ [10$^{11}$ kg/s]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
#sub_plot.set_xlim(round(_min-0.07, 1), round(_max+0.07, 1))
sub_plot.set_xlim(-0.2, 0.6)
sub_plot.set_ylim(1000, 50)
#sub_plot.set_yscale('log')
#sub_plot.set_ylim([_min, _max])
#sub_plot.set_xticks(np.linspace(round(_min-0.07, 1), round(_max+0.07, 1), int(10.*(round(_max+0.07, 1)-round(_min-0.07, 1)))+1))
#sub_plot.set_xticks(np.linspace(round(_min-0.07, 1), round(_max+0.07, 1), int(50.*(round(_max+0.07, 1)-round(_min-0.07, 1)))+1), minor=True)
sub_plot.set_xticks(np.linspace(-0.2, 0.6, 5))
sub_plot.set_xticks(np.linspace(-0.2, 0.6, 9), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
#sub_plot.set_yticks(np.linspace(_min, _max, 11))
#sub_plot.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
#sub_plot.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
#sub_plot.set_yticklabels([1000, ' ', ' ', 700, ' ', ' ', 400, ' ', ' ', 100])
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.xaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
title = "NHC stream function"
#title = "MAE reconstruction"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_analysis_observations_1980_2024_NHC_reconstructed_modified_percentiles_"+reanalysis_mapping+"_mod.pdf", dpi=300)
title = r"$\overline{\tilde\psi}$(p) from analyses and radiosonde observations, 1980-2024, NHC"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_analysis_observations_1980_2024_NHC_reconstructed_modified_percentiles_"+reanalysis_mapping+".pdf", dpi=300)

plt.figure(figsize=fig_size_3)
sub_plot = plt.subplot()
_min = np.nanmin(psi_NHC_radiosondes_reconstructed)
_max = np.nanmax(psi_NHC_radiosondes_reconstructed)
print(_min, _max)
plt.errorbar(psi_NHC_an_NOAA_reconstructed_diff, grid_levels_mod, xerr=psi_NHC_an_NOAA_reconstructed_diff_std, fmt='o', color='C2', linestyle=':', linewidth=2, markersize=6, elinewidth=1, capsize=4, capthick=1.5, alpha=0.95, ecolor='C2', barsabove=True, clip_on=False, zorder=10, label='NOAA')
plt.errorbar(psi_NHC_an_MERRA2_reconstructed_diff, grid_levels_mod, xerr=psi_NHC_an_MERRA2_reconstructed_diff_std, fmt='o', color='C6', linestyle=':', linewidth=2, markersize=6, elinewidth=1, capsize=4, capthick=1.5, alpha=0.95, ecolor='C6', barsabove=True, clip_on=False, zorder=10, label='MERRA-2')
plt.errorbar(psi_NHC_an_JRA55_reconstructed_diff, grid_levels_mod, xerr=psi_NHC_an_JRA55_reconstructed_diff_std, fmt='o', color='C5', linestyle='--', linewidth=2, markersize=6, elinewidth=1, capsize=4, capthick=1.5, alpha=0.95, ecolor='C5', barsabove=True, clip_on=False, zorder=10, label='JRA-55')
plt.errorbar(psi_NHC_an_JRA3Q_reconstructed_diff, grid_levels_mod, xerr=psi_NHC_an_JRA3Q_reconstructed_diff_std, fmt='o', color='C3', linestyle='--', linewidth=2, markersize=6, elinewidth=1, capsize=4, capthick=1.5, alpha=0.95, ecolor='C3', barsabove=True, clip_on=False, zorder=10, label='JRA-3Q')
plt.errorbar(psi_NHC_an_ERA5_reconstructed_diff, grid_levels_mod, xerr=psi_NHC_an_ERA5_reconstructed_diff_std, fmt='o', color='C0', linestyle='-', linewidth=2, markersize=6, elinewidth=1, capsize=4, capthick=1.5, alpha=0.95, ecolor='C0', barsabove=True, clip_on=False, zorder=10, label='ERA5')
#plt.errorbar(psi_NHC_radiosondes_reconstructed_diff, grid_levels_mod, xerr=psi_NHC_radiosondes_reconstructed_diff_std, fmt='o', color='C1', linestyle='-', linewidth=2, markersize=6, elinewidth=1, capsize=4, capthick=1.5, alpha=0.95, ecolor='C1', barsabove=True, clip_on=False, zorder=10, label='obs.')
sub_plot.axvline(c='k', zorder=-1)
sub_plot.legend(loc="best", framealpha=0.95).set_zorder(100)
axis_x = "Meridional wind [m/s]"
#axis_x = r"$\overline{\tilde\psi}$ [10$^{11}$ kg/s]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
#sub_plot.set_xlim(round(_min-0.07, 1), round(_max+0.07, 1))
sub_plot.set_xlim(-0.2, 0.1)
sub_plot.set_ylim(1000, 50)
#sub_plot.set_yscale('log')
#sub_plot.set_ylim([_min, _max])
#sub_plot.set_xticks(np.linspace(round(_min-0.07, 1), round(_max+0.07, 1), int(10.*(round(_max+0.07, 1)-round(_min-0.07, 1)))+1))
#sub_plot.set_xticks(np.linspace(round(_min-0.07, 1), round(_max+0.07, 1), int(50.*(round(_max+0.07, 1)-round(_min-0.07, 1)))+1), minor=True)
sub_plot.set_xticks(np.linspace(-0.2, 0.1, 4))
sub_plot.set_xticks(np.linspace(-0.2, 0.1, 7), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
#sub_plot.set_yticks(np.linspace(_min, _max, 11))
#sub_plot.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
#sub_plot.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
#sub_plot.set_yticklabels([1000, ' ', ' ', 700, ' ', ' ', 400, ' ', ' ', 100])
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
title = "NHC stream function difference"
#title = "MAE reconstruction"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_analysis_observations_1980_2024_NHC_reconstructed_difference_"+reanalysis_mapping+"_mod.pdf", dpi=300)
title = r"$\Delta\overline{\tilde\psi}$(p) from analyses and radiosonde observations, 1980-2024, NHC"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_analysis_observations_1980_2024_NHC_reconstructed_difference_"+reanalysis_mapping+".pdf", dpi=300)

plt.figure(figsize=fig_size_3)
sub_plot = plt.subplot()
_min = np.nanmin(psi_NHC_radiosondes_reconstructed)
_max = np.nanmax(psi_NHC_radiosondes_reconstructed)
print(_min, _max)
plt.errorbar(psi_NHC_an_NOAA_reconstructed_diff, grid_levels_mod, xerr=psi_NHC_an_NOAA_reconstructed_diff_perc, fmt='o', color='C2', linestyle=':', linewidth=2, markersize=6, elinewidth=1, capsize=4, capthick=1.5, alpha=0.95, ecolor='C2', barsabove=True, clip_on=False, zorder=10, label='NOAA')
plt.errorbar(psi_NHC_an_MERRA2_reconstructed_diff, grid_levels_mod, xerr=psi_NHC_an_MERRA2_reconstructed_diff_perc, fmt='o', color='C6', linestyle=':', linewidth=2, markersize=6, elinewidth=1, capsize=4, capthick=1.5, alpha=0.95, ecolor='C6', barsabove=True, clip_on=False, zorder=10, label='MERRA-2')
plt.errorbar(psi_NHC_an_JRA55_reconstructed_diff, grid_levels_mod, xerr=psi_NHC_an_JRA55_reconstructed_diff_perc, fmt='o', color='C5', linestyle='--', linewidth=2, markersize=6, elinewidth=1, capsize=4, capthick=1.5, alpha=0.95, ecolor='C5', barsabove=True, clip_on=False, zorder=10, label='JRA-55')
plt.errorbar(psi_NHC_an_JRA3Q_reconstructed_diff, grid_levels_mod, xerr=psi_NHC_an_JRA3Q_reconstructed_diff_perc, fmt='o', color='C3', linestyle='--', linewidth=2, markersize=6, elinewidth=1, capsize=4, capthick=1.5, alpha=0.95, ecolor='C3', barsabove=True, clip_on=False, zorder=10, label='JRA-3Q')
plt.errorbar(psi_NHC_an_ERA5_reconstructed_diff, grid_levels_mod, xerr=psi_NHC_an_ERA5_reconstructed_diff_perc, fmt='o', color='C0', linestyle='-', linewidth=2, markersize=6, elinewidth=1, capsize=4, capthick=1.5, alpha=0.95, ecolor='C0', barsabove=True, clip_on=False, zorder=10, label='ERA5')
#plt.errorbar(psi_NHC_radiosondes_reconstructed_diff, grid_levels_mod, xerr=psi_NHC_radiosondes_reconstructed_diff_perc, fmt='o', color='C1', linestyle='-', linewidth=2, markersize=6, elinewidth=1, capsize=4, capthick=1.5, alpha=0.95, ecolor='C1', barsabove=True, clip_on=False, zorder=10, label='obs.')
sub_plot.axvline(c='k', zorder=-1)
sub_plot.legend(loc="best", framealpha=0.95).set_zorder(100)
axis_x = "Meridional wind [m/s]"
#axis_x = r"$\overline{\tilde\psi}$ [10$^{11}$ kg/s]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
#sub_plot.set_xlim(round(_min-0.07, 1), round(_max+0.07, 1))
sub_plot.set_xlim(-0.2, 0.1)
sub_plot.set_ylim(1000, 50)
#sub_plot.set_yscale('log')
#sub_plot.set_ylim([_min, _max])
#sub_plot.set_xticks(np.linspace(round(_min-0.07, 1), round(_max+0.07, 1), int(10.*(round(_max+0.07, 1)-round(_min-0.07, 1)))+1))
#sub_plot.set_xticks(np.linspace(round(_min-0.07, 1), round(_max+0.07, 1), int(50.*(round(_max+0.07, 1)-round(_min-0.07, 1)))+1), minor=True)
sub_plot.set_xticks(np.linspace(-0.2, 0.1, 4))
sub_plot.set_xticks(np.linspace(-0.2, 0.1, 7), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
#sub_plot.set_yticks(np.linspace(_min, _max, 11))
#sub_plot.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
#sub_plot.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
#sub_plot.set_yticklabels([1000, ' ', ' ', 700, ' ', ' ', 400, ' ', ' ', 100])
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
title = "NHC stream function difference"
#title = "MAE reconstruction"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_analysis_observations_1980_2024_NHC_reconstructed_difference_percentiles_"+reanalysis_mapping+"_mod.pdf", dpi=300)
title = r"$\Delta\overline{\tilde\psi}$(p) from analyses and radiosonde observations, 1980-2024, NHC"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_analysis_observations_1980_2024_NHC_reconstructed_difference_percentiles_"+reanalysis_mapping+".pdf", dpi=300)

plt.figure(figsize=fig_size_3)
sub_plot = plt.subplot()
_min = np.nanmin(psi_NHC_radiosondes_reconstructed)
_max = np.nanmax(psi_NHC_radiosondes_reconstructed)
print(_min, _max)
#plt.plot(psi_NHC_fg_ERA5_reconstructed, grid_levels_mod, color='C9', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='ERA5 bg.')
#for y, x1, x2 in intervals_ERA5_fg:
#    plt.hlines(y, x1, x2, color='k', linestyle='-', linewidth=1., alpha=0.95, clip_on=False, zorder=11)
#    plt.hlines(y, x1, x2, color='C9', linestyle='-', linewidth=0.5, alpha=0.95, clip_on=False, zorder=11)
plt.errorbar(psi_NHC_fg_ERA5_reconstructed, grid_levels_mod, xerr=psi_NHC_fg_ERA5_reconstructed_std, fmt='o', color='C9', linestyle='-', linewidth=2, markersize=6, elinewidth=1, capsize=4, capthick=1.5, alpha=0.95, ecolor='C9', barsabove=True, clip_on=False, zorder=10, label='ERA5 bg.')
#plt.plot(psi_NHC_an_ERA5_reconstructed, grid_levels_mod, color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='ERA5 an.')
#for y, x1, x2 in intervals_ERA5:
#    plt.hlines(y, x1, x2, color='k', linestyle='-', linewidth=1., alpha=0.95, clip_on=False, zorder=11)
#    plt.hlines(y, x1, x2, color='C0', linestyle='-', linewidth=0.5, alpha=0.95, clip_on=False, zorder=11)
plt.errorbar(psi_NHC_an_ERA5_reconstructed, grid_levels_mod, xerr=psi_NHC_an_ERA5_reconstructed_std, fmt='o', color='C0', linestyle='-', linewidth=2, markersize=6, elinewidth=1, capsize=4, capthick=1.5, alpha=0.95, ecolor='C0', barsabove=True, clip_on=False, zorder=10, label='ERA5 an.')
#plt.plot(psi_NHC_radiosondes_reconstructed, grid_levels_mod, color='C1', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='obs.')
#for y, x1, x2 in intervals_radiosondes:
#    plt.hlines(y, x1, x2, color='k', linestyle='-', linewidth=1., alpha=0.95, clip_on=False, zorder=11)
#    plt.hlines(y, x1, x2, color='C1', linestyle='-', linewidth=0.5, alpha=0.95, clip_on=False, zorder=11)
plt.errorbar(psi_NHC_radiosondes_reconstructed, grid_levels_mod, xerr=psi_NHC_radiosondes_reconstructed_std, fmt='o', color='C1', linestyle='-', linewidth=2, markersize=6, elinewidth=1, capsize=4, capthick=1.5, alpha=0.95, ecolor='C1', barsabove=True, clip_on=False, zorder=10, label='obs.')
sub_plot.axvline(c='k', zorder=-1)
sub_plot.legend(loc="best", framealpha=0.95)
axis_x = "Meridional wind [m/s]"
#axis_x = r"$\overline{\tilde\psi}$ [10$^{11}$ kg/s]"
axis_y = "Pressure [hPa]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
#sub_plot.set_xlim(round(_min-0.07, 1), round(_max+0.07, 1))
sub_plot.set_xlim(-0.2, 0.6)
sub_plot.set_ylim(1000, 50)
#sub_plot.set_yscale('log')
#sub_plot.set_ylim([_min, _max])
#sub_plot.set_xticks(np.linspace(round(_min-0.07, 1), round(_max+0.07, 1), int(10.*(round(_max+0.07, 1)-round(_min-0.07, 1)))+1))
#sub_plot.set_xticks(np.linspace(round(_min-0.07, 1), round(_max+0.07, 1), int(50.*(round(_max+0.07, 1)-round(_min-0.07, 1)))+1), minor=True)
sub_plot.set_xticks(np.linspace(-0.2, 0.6, 5))
sub_plot.set_xticks(np.linspace(-0.2, 0.6, 9), minor=True)
sub_plot.set_yticks(np.linspace(1000, 100, 10))
sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
#sub_plot.set_yticks(np.linspace(_min, _max, 11))
#sub_plot.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
#sub_plot.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
#sub_plot.set_yticklabels([1000, ' ', ' ', 700, ' ', ' ', 400, ' ', ' ', 100])
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.xaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
title = "NHC stream function"
#title = "MAE reconstruction"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_ERA5_analysis_observations_1980_2024_NHC_reconstructed_modified_"+reanalysis_mapping+"_mod.pdf", dpi=300)
title = r"$\overline{\tilde\psi}$(p) from ERA5 and radiosonde observations, 1980-2024, NHC"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_ERA5_analysis_observations_1980_2024_NHC_reconstructed_modified_"+reanalysis_mapping+".pdf", dpi=300)

# plt.figure(figsize=fig_size_3)
# sub_plot = plt.subplot()
# _min = np.nanmin(psi_NHC_radiosondes_reconstructed)
# _max = np.nanmax(psi_NHC_radiosondes_reconstructed)
# print(_min, _max)
# plt.plot(np.mean(psi_NHC_an_NOAA_reconstructed[:, :], axis=0), grid_levels_mod, color='C2', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='NOAA')
# plt.plot(np.mean(psi_NHC_an_MERRA2_reconstructed[:, :], axis=0), grid_levels_mod, color='C6', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='MERRA-2')
# plt.plot(np.mean(psi_NHC_an_JRA55_reconstructed[:, :], axis=0), grid_levels_mod, color='C5', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='JRA-55')
# plt.plot(np.mean(psi_NHC_an_JRA3Q_reconstructed[:, :], axis=0), grid_levels_mod, color='C3', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='JRA-3Q')
# plt.plot(np.mean(psi_NHC_an_ERA5_reconstructed[:, :], axis=0), grid_levels_mod, color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='ERA5')
# plt.plot(np.mean(psi_NHC_radiosondes_reconstructed[:, :], axis=0), grid_levels_mod, color='C1', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='obs.')
# sub_plot.axvline(c='k', zorder=-1)
# sub_plot.legend(loc="best", framealpha=0.95)
# axis_x = "Meridional wind [m/s]"
# #axis_x = r"$\overline{\tilde\psi}$ [10$^{11}$ kg/s]"
# axis_y = "Pressure [hPa]"
# sub_plot.set_xlabel(axis_x)
# sub_plot.set_ylabel(axis_y)
# #sub_plot.set_xlim(round(_min-0.07, 1), round(_max+0.07, 1))
# sub_plot.set_xlim(-0.1, 0.5)
# sub_plot.set_ylim(1000, 50)
# #sub_plot.set_yscale('log')
# #sub_plot.set_ylim([_min, _max])
# #sub_plot.set_xticks(np.linspace(round(_min-0.07, 1), round(_max+0.07, 1), int(10.*(round(_max+0.07, 1)-round(_min-0.07, 1)))+1))
# #sub_plot.set_xticks(np.linspace(round(_min-0.07, 1), round(_max+0.07, 1), int(50.*(round(_max+0.07, 1)-round(_min-0.07, 1)))+1), minor=True)
# sub_plot.set_xticks(np.linspace(-0.1, 0.5, 7))
# sub_plot.set_xticks(np.linspace(-0.1, 0.5, 13), minor=True)
# sub_plot.set_yticks(np.linspace(1000, 100, 10))
# sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
# #sub_plot.set_yticks(np.linspace(_min, _max, 11))
# #sub_plot.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
# #sub_plot.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
# #sub_plot.set_yticklabels([1000, ' ', ' ', 700, ' ', ' ', 400, ' ', ' ', 100])
# sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
# sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
# title = "NHC stream function"
# #title = "MAE reconstruction"
# sub_plot.set_title(title, y=1.02)
# plt.tight_layout()
# plt.savefig(directory_name+"/streamfunction_analysis_observations_1980_2024_NHC_reconstructed_modified_mod.pdf", dpi=300)
# title = r"$\overline{\tilde\psi}$(p) from analyses and radiosonde observations, 1980-2024, NHC"
# sub_plot.set_title(title, y=1.02)
# plt.tight_layout()
# plt.savefig(directory_name+"/streamfunction_analysis_observations_1980_2024_NHC_reconstructed_modified.pdf", dpi=300)

# plt.figure(figsize=fig_size_3)
# sub_plot = plt.subplot()
# _min = np.nanmin(psi_NHC_radiosondes_reconstructed)
# _max = np.nanmax(psi_NHC_radiosondes_reconstructed)
# print(_min, _max)
# plt.plot(np.mean(psi_NHC_fg_ERA5_reconstructed[:, :], axis=0), grid_levels_mod, color='C9', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='ERA5 bg.')
# plt.plot(np.mean(psi_NHC_an_ERA5_reconstructed[:, :], axis=0), grid_levels_mod, color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='ERA5 an.')
# plt.plot(np.mean(psi_NHC_radiosondes_reconstructed[:, :], axis=0), grid_levels_mod, color='C1', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='obs.')
# sub_plot.axvline(c='k', zorder=-1)
# sub_plot.legend(loc="best", framealpha=0.95)
# axis_x = "Meridional wind [m/s]"
# #axis_x = r"$\overline{\tilde\psi}$ [10$^{11}$ kg/s]"
# axis_y = "Pressure [hPa]"
# sub_plot.set_xlabel(axis_x)
# sub_plot.set_ylabel(axis_y)
# #sub_plot.set_xlim(round(_min-0.07, 1), round(_max+0.07, 1))
# sub_plot.set_xlim(-0.1, 0.5)
# sub_plot.set_ylim(1000, 50)
# #sub_plot.set_yscale('log')
# #sub_plot.set_ylim([_min, _max])
# #sub_plot.set_xticks(np.linspace(round(_min-0.07, 1), round(_max+0.07, 1), int(10.*(round(_max+0.07, 1)-round(_min-0.07, 1)))+1))
# #sub_plot.set_xticks(np.linspace(round(_min-0.07, 1), round(_max+0.07, 1), int(50.*(round(_max+0.07, 1)-round(_min-0.07, 1)))+1), minor=True)
# sub_plot.set_xticks(np.linspace(-0.1, 0.5, 7))
# sub_plot.set_xticks(np.linspace(-0.1, 0.5, 13), minor=True)
# sub_plot.set_yticks(np.linspace(1000, 100, 10))
# sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
# #sub_plot.set_yticks(np.linspace(_min, _max, 11))
# #sub_plot.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
# #sub_plot.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
# #sub_plot.set_yticklabels([1000, ' ', ' ', 700, ' ', ' ', 400, ' ', ' ', 100])
# sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
# sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
# title = "NHC stream function"
# #title = "MAE reconstruction"
# sub_plot.set_title(title, y=1.02)
# plt.tight_layout()
# plt.savefig(directory_name+"/streamfunction_ERA5_analysis_observations_1980_2024_NHC_reconstructed_modified_mod.pdf", dpi=300)
# title = r"$\overline{\tilde\psi}$(p) from ERA5 and radiosonde observations, 1980-2024, NHC"
# sub_plot.set_title(title, y=1.02)
# plt.tight_layout()
# plt.savefig(directory_name+"/streamfunction_ERA5_analysis_observations_1980_2024_NHC_reconstructed_modified.pdf", dpi=300)

psi_NHC_trends_reconstructed = np.zeros((10, 2), dtype=np.float32)
psi_NHC_trends_original = np.zeros((10, 2), dtype=np.float32)
psi_NHC_trends = np.zeros((11, len(years)-1, 2), dtype=np.float32)

slope_ai_MAE, intercept, r_value, p_value, standard_error_ai_MAE = stats.linregress(years, psi_NHC_ai_ERA5_reconstructed_average)
print("ERA5 analysis increments masked AE: ", slope_ai_MAE, standard_error_ai_MAE, p_value)
slope_bg_MAE, intercept, r_value, p_value, standard_error_bg_MAE = stats.linregress(years, psi_NHC_fg_ERA5_reconstructed_average)
print("ERA5 background masked AE: ", slope_bg_MAE, standard_error_bg_MAE, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, psi_NHC_an_ERA5_reconstructed_average)
psi_NHC_trends_reconstructed[0, 0] = (10**3)*slope
psi_NHC_trends_reconstructed[0, 1] = (10**3)*standard_error
print("ERA5 analysis masked AE: ", slope, standard_error, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, psi_NHC_radiosondes_reconstructed_average)
psi_NHC_trends_reconstructed[1, 0] = (10**3)*slope
psi_NHC_trends_reconstructed[1, 1] = (10**3)*standard_error
print("ERA5 observations masked AE: ", slope, standard_error, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, psi_NHC_an_JRA3Q_reconstructed_average)
psi_NHC_trends_reconstructed[2, 0] = (10**3)*slope
psi_NHC_trends_reconstructed[2, 1] = (10**3)*standard_error
print("JRA-3Q analysis masked AE: ", slope, standard_error, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, psi_NHC_radiosondes_reconstructed_average)
psi_NHC_trends_reconstructed[3, 0] = (10**3)*slope
psi_NHC_trends_reconstructed[3, 1] = (10**3)*standard_error
print("JRA-3Q observations masked AE: ", slope, standard_error, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years[:-1], psi_NHC_an_JRA55_reconstructed_average)
psi_NHC_trends_reconstructed[4, 0] = (10**3)*slope
psi_NHC_trends_reconstructed[4, 1] = (10**3)*standard_error
print("JRA-55 analysis masked AE: ", slope, standard_error, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years[:-1], psi_NHC_radiosondes_reconstructed_average[:-1])
psi_NHC_trends_reconstructed[5, 0] = (10**3)*slope
psi_NHC_trends_reconstructed[5, 1] = (10**3)*standard_error
print("JRA-55 observations masked AE: ", slope, standard_error, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, psi_NHC_an_MERRA2_reconstructed_average)
psi_NHC_trends_reconstructed[6, 0] = (10**3)*slope
psi_NHC_trends_reconstructed[6, 1] = (10**3)*standard_error
print("MERRA-2 analysis masked AE: ", slope, standard_error, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, psi_NHC_radiosondes_reconstructed_average)
psi_NHC_trends_reconstructed[7, 0] = (10**3)*slope
psi_NHC_trends_reconstructed[7, 1] = (10**3)*standard_error
print("MERRA-2 observations masked AE: ", slope, standard_error, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years[:-9], psi_NHC_an_NOAA_reconstructed_average)
psi_NHC_trends_reconstructed[8, 0] = (10**3)*slope
psi_NHC_trends_reconstructed[8, 1] = (10**3)*standard_error
print("NOAA analysis masked AE: ", slope, standard_error, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years[:-9], psi_NHC_radiosondes_2015_reconstructed_average)
psi_NHC_trends_reconstructed[9, 0] = (10**3)*slope
psi_NHC_trends_reconstructed[9, 1] = (10**3)*standard_error
print("NOAA observations masked AE: ", slope, standard_error, p_value)

t_value = stats.t.ppf(0.975, (len(years) - 2))
t_value_2023 = stats.t.ppf(0.975, (len(years[:-1]) - 2))
t_value_2015 = stats.t.ppf(0.975, (len(years[:-9]) - 2))
print("t-values for 95% confidence interval: ", t_value, t_value_2023, t_value_2015)

slope_ai, intercept, r_value, p_value, standard_error_ai = stats.linregress(years, psi_NHC_ai_ERA5_original_average)
print("ERA5 analysis increments: ", slope_ai, standard_error_ai, p_value)
slope_bg, intercept, r_value, p_value, standard_error_bg = stats.linregress(years, psi_NHC_fg_ERA5_original_average)
print("ERA5 background: ", slope_bg, standard_error_bg, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, psi_NHC_an_ERA5_original_average)
psi_NHC_trends_original[1, 0] = (10**3)*slope
psi_NHC_trends_original[1, 1] = (10**3)*t_value*standard_error
print("ERA5 analysis: ", slope, standard_error, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, psi_NHC_an_JRA3Q_original_average)
psi_NHC_trends_original[3, 0] = (10**3)*slope
psi_NHC_trends_original[3, 1] = (10**3)*t_value*standard_error
print("JRA-3Q analysis: ", slope, standard_error, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years[:-1], psi_NHC_an_JRA55_original_average)
psi_NHC_trends_original[5, 0] = (10**3)*slope
psi_NHC_trends_original[5, 1] = (10**3)*t_value_2023*standard_error
print("JRA-55 analysis: ", slope, standard_error, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, psi_NHC_an_MERRA2_original_average)
psi_NHC_trends_original[7, 0] = (10**3)*slope
psi_NHC_trends_original[7, 1] = (10**3)*t_value*standard_error
print("MERRA-2 analysis: ", slope, standard_error, p_value)
slope, intercept, r_value, p_value, standard_error = stats.linregress(years[:-9], psi_NHC_an_NOAA_original_average)
psi_NHC_trends_original[9, 0] = (10**3)*slope
psi_NHC_trends_original[9, 1] = (10**3)*t_value_2015*standard_error
print("NOAA analysis: ", slope, standard_error, p_value)

for n in range(int(len(years)-1)):
    slope, intercept, r_value, p_value, standard_error = stats.linregress(years[:(n+1)], psi_NHC_radiosondes_reconstructed_average[:(n+1)])
    psi_NHC_trends[0, n, 0] = (10**3)*slope
    psi_NHC_trends[0, n, 1] = (10**3)*standard_error
    slope, intercept, r_value, p_value, standard_error = stats.linregress(years[:(n+1)], psi_NHC_an_ERA5_reconstructed_average[:(n+1)])
    psi_NHC_trends[1, n, 0] = (10**3)*slope
    psi_NHC_trends[1, n, 1] = (10**3)*standard_error
    slope, intercept, r_value, p_value, standard_error = stats.linregress(years[:(n+1)], psi_NHC_an_JRA3Q_reconstructed_average[:(n+1)])
    psi_NHC_trends[2, n, 0] = (10**3)*slope
    psi_NHC_trends[2, n, 1] = (10**3)*standard_error
    if n < (int(len(years)-1)-1):
        slope, intercept, r_value, p_value, standard_error = stats.linregress(years[:(n+1)], psi_NHC_an_JRA55_reconstructed_average[:(n+1)])
        psi_NHC_trends[3, n, 0] = (10**3)*slope
        psi_NHC_trends[3, n, 1] = (10**3)*standard_error
    slope, intercept, r_value, p_value, standard_error = stats.linregress(years[:(n+1)], psi_NHC_an_MERRA2_reconstructed_average[:(n+1)])
    psi_NHC_trends[4, n, 0] = (10**3)*slope
    psi_NHC_trends[4, n, 1] = (10**3)*standard_error
    if n < (int(len(years)-1)-9):
        slope, intercept, r_value, p_value, standard_error = stats.linregress(years[:(n+1)], psi_NHC_an_NOAA_reconstructed_average[:(n+1)])
        psi_NHC_trends[5, n, 0] = (10**3)*slope
        psi_NHC_trends[5, n, 1] = (10**3)*standard_error
    slope, intercept, r_value, p_value, standard_error = stats.linregress(years[:(n+1)], psi_NHC_an_ERA5_original_average[:(n+1)])
    psi_NHC_trends[6, n, 0] = (10**3)*slope
    psi_NHC_trends[6, n, 1] = (10**3)*standard_error
    slope, intercept, r_value, p_value, standard_error = stats.linregress(years[:(n+1)], psi_NHC_an_JRA3Q_original_average[:(n+1)])
    psi_NHC_trends[7, n, 0] = (10**3)*slope
    psi_NHC_trends[7, n, 1] = (10**3)*standard_error
    if n < (int(len(years)-1)-1):
        slope, intercept, r_value, p_value, standard_error = stats.linregress(years[:(n+1)], psi_NHC_an_JRA55_original_average[:(n+1)])
        psi_NHC_trends[8, n, 0] = (10**3)*slope
        psi_NHC_trends[8, n, 1] = (10**3)*standard_error
    slope, intercept, r_value, p_value, standard_error = stats.linregress(years[:(n+1)], psi_NHC_an_MERRA2_original_average[:(n+1)])
    psi_NHC_trends[9, n, 0] = (10**3)*slope
    psi_NHC_trends[9, n, 1] = (10**3)*standard_error
    if n < (int(len(years)-1)-9):
        slope, intercept, r_value, p_value, standard_error = stats.linregress(years[:(n+1)], psi_NHC_an_NOAA_original_average[:(n+1)])
        psi_NHC_trends[10, n, 0] = (10**3)*slope
        psi_NHC_trends[10, n, 1] = (10**3)*standard_error
print("trendi ERA5 ...")
print(psi_NHC_trends[6, :, 0])
print(psi_NHC_trends[6, :, 1])

if extended_statistics == True:
    trends_psi_NHC_recon = np.zeros((len(good_reconstructions)+len(solid_reconstructions), 10), dtype=np.float32)
    trends_error_psi_NHC_recon = np.zeros((len(good_reconstructions)+len(solid_reconstructions), 10), dtype=np.float32)
    trends_psi_NHC = np.zeros((len(good_reconstructions)+len(solid_reconstructions), 11, len(years)-1), dtype=np.float32)
    trends_error_psi_NHC = np.zeros((len(good_reconstructions)+len(solid_reconstructions), 11, len(years)-1), dtype=np.float32)
    MAE_bg_slope = np.zeros(len(good_reconstructions)+len(solid_reconstructions), dtype=np.float32)
    MAE_bg_std = np.zeros(len(good_reconstructions)+len(solid_reconstructions), dtype=np.float32)
    MAE_ai_slope = np.zeros(len(good_reconstructions)+len(solid_reconstructions), dtype=np.float32)
    MAE_ai_std = np.zeros(len(good_reconstructions)+len(solid_reconstructions), dtype=np.float32)
else:
    trends_psi_NHC_recon = np.zeros((len(good_reconstructions), 10), dtype=np.float32)
    trends_error_psi_NHC_recon = np.zeros((len(good_reconstructions), 10), dtype=np.float32)
    trends_psi_NHC = np.zeros((len(good_reconstructions), 11, len(years)-1), dtype=np.float32)
    trends_error_psi_NHC = np.zeros((len(good_reconstructions), 11, len(years)-1), dtype=np.float32)
    MAE_bg_slope = np.zeros(len(good_reconstructions), dtype=np.float32)
    MAE_bg_std = np.zeros(len(good_reconstructions), dtype=np.float32)
    MAE_ai_slope = np.zeros(len(good_reconstructions), dtype=np.float32)
    MAE_ai_std = np.zeros(len(good_reconstructions), dtype=np.float32)

for rec in range(len(good_reconstructions)):
    print(good_reconstructions[rec])
    psi_NHC_trends_recon = np.load(source_versions+good_reconstructions[rec]+"/streamfunction_trends_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+good_reconstructions[rec]+".npy")
    psi_NHC_trends_all = np.load(source_versions+good_reconstructions[rec]+"/streamfunction_trends_1980_2024_NHC_reconstructed_original_space_"+reanalysis_mapping+"_v"+good_reconstructions[rec]+".npy")
    bg_slope_MAE = np.load(source_versions+good_reconstructions[rec]+"/streamfunction_ERA5_background_trend_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+good_reconstructions[rec]+".npy")
    bg_std_MAE = np.load(source_versions+good_reconstructions[rec]+"/streamfunction_ERA5_background_trend_error_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+good_reconstructions[rec]+".npy")
    ai_slope_MAE = np.load(source_versions+good_reconstructions[rec]+"/streamfunction_ERA5_analysis_increments_trend_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+good_reconstructions[rec]+".npy")
    ai_std_MAE = np.load(source_versions+good_reconstructions[rec]+"/streamfunction_ERA5_analysis_increments_trend_error_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+good_reconstructions[rec]+".npy")
    
    trends_psi_NHC_recon[rec, :] = psi_NHC_trends_recon[:, 0]
    trends_error_psi_NHC_recon[rec, :] = psi_NHC_trends_recon[:, 1]
    trends_psi_NHC[rec, :, :] = psi_NHC_trends_all[:, :, 0]
    trends_error_psi_NHC[rec, :, :] = psi_NHC_trends_all[:, :, 1]
    MAE_bg_slope[rec] = bg_slope_MAE
    MAE_bg_std[rec] = bg_std_MAE
    MAE_ai_slope[rec] = ai_slope_MAE
    MAE_ai_std[rec] = ai_std_MAE

if extended_statistics == True:
    for rec in range(len(solid_reconstructions)):
        print(solid_reconstructions[rec])
        psi_NHC_trends_recon = np.load(source_versions+solid_reconstructions[rec]+"/streamfunction_trends_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+solid_reconstructions[rec]+".npy")
        psi_NHC_trends_all = np.load(source_versions+solid_reconstructions[rec]+"/streamfunction_trends_1980_2024_NHC_reconstructed_original_space_"+reanalysis_mapping+"_v"+solid_reconstructions[rec]+".npy")
        bg_slope_MAE = np.load(source_versions+solid_reconstructions[rec]+"/streamfunction_ERA5_background_trend_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+solid_reconstructions[rec]+".npy")
        bg_std_MAE = np.load(source_versions+solid_reconstructions[rec]+"/streamfunction_ERA5_background_trend_error_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+solid_reconstructions[rec]+".npy")
        ai_slope_MAE = np.load(source_versions+solid_reconstructions[rec]+"/streamfunction_ERA5_analysis_increments_trend_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+solid_reconstructions[rec]+".npy")
        ai_std_MAE = np.load(source_versions+solid_reconstructions[rec]+"/streamfunction_ERA5_analysis_increments_trend_error_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+solid_reconstructions[rec]+".npy")
        
        trends_psi_NHC_recon[len(good_reconstructions)+rec, :] = psi_NHC_trends_recon[:, 0]
        trends_error_psi_NHC_recon[len(good_reconstructions)+rec, :] = psi_NHC_trends_recon[:, 1]
        trends_psi_NHC[len(good_reconstructions)+rec, :, :] = psi_NHC_trends_all[:, :, 0]
        trends_error_psi_NHC[len(good_reconstructions)+rec, :, :] = psi_NHC_trends_all[:, :, 1]
        MAE_bg_slope[len(good_reconstructions)+rec] = bg_slope_MAE
        MAE_bg_std[len(good_reconstructions)+rec] = bg_std_MAE
        MAE_ai_slope[len(good_reconstructions)+rec] = ai_slope_MAE
        MAE_ai_std[len(good_reconstructions)+rec] = ai_std_MAE

psi_NHC_trends_reconstructed = np.zeros((10, 2), dtype=np.float32)
psi_NHC_trends = np.zeros((11, len(years)-1, 2), dtype=np.float32)
slope_bg_MAE = np.zeros(1, dtype=np.float32)
standard_error_bg_MAE = np.zeros(1, dtype=np.float32)
slope_ai_MAE = np.zeros(1, dtype=np.float32)
standard_error_bg_MAE = np.zeros(1, dtype=np.float32)

for n in range(10):
    # Inverse-variance weights
    psi_NHC_weights = 1 / trends_error_psi_NHC_recon[:, n]**2

    # Combined trend estimate
    psi_NHC_combined_trend = np.sum(psi_NHC_weights * trends_psi_NHC_recon[:, n]) / np.sum(psi_NHC_weights)

    # Standard error of the combined trend
    psi_NHC_combined_se = np.sqrt(1 / np.sum(psi_NHC_weights))
    
    if extended_statistics == True:
        t_value = stats.t.ppf(0.975, (len(good_reconstructions)+len(solid_reconstructions) - 2))
    else:
        t_value = stats.t.ppf(0.975, (len(good_reconstructions) - 2))
    print("t-value for 95% confidence interval of reconstructed NHC streamfunction trend: ", t_value)

    psi_NHC_trends_reconstructed[n, 0] = psi_NHC_combined_trend
    psi_NHC_trends_reconstructed[n, 1] = t_value*psi_NHC_combined_se

for n in range(11):
    if n < 6:
        for m in range(len(years)-1):
            # Inverse-variance weights
            psi_NHC_weights = 1 / trends_error_psi_NHC[:, n, m]**2
    
            # Combined trend estimate
            psi_NHC_combined_trend = np.sum(psi_NHC_weights * trends_psi_NHC[:, n, m]) / np.sum(psi_NHC_weights)
    
            # Standard error of the combined trend
            psi_NHC_combined_se = np.sqrt(1 / np.sum(psi_NHC_weights))
            
            if extended_statistics == True:
                t_value = stats.t.ppf(0.975, (len(good_reconstructions)+len(solid_reconstructions) - 2))
            else:
                t_value = stats.t.ppf(0.975, (len(good_reconstructions) - 2))
            print("t-value for 95% confidence interval of reconstructed NHC streamfunction trend: ", t_value)
    
            psi_NHC_trends[n, m, 0] = psi_NHC_combined_trend
            psi_NHC_trends[n, m, 1] = t_value*psi_NHC_combined_se
    else:
        if n == 8:
            for m in range(1, int(len(years)-1)-1):
                t_value_mod = stats.t.ppf(0.975, (len(years[:(m+1)]) - 2))
                psi_NHC_trends_all[n, m, 1] = t_value_mod*psi_NHC_trends_all[n, m, 1]
        elif n == 10:
            for m in range(1, int(len(years)-1)-9):
                t_value_mod = stats.t.ppf(0.975, (len(years[:(m+1)]) - 2))
                psi_NHC_trends_all[n, m, 1] = t_value_mod*psi_NHC_trends_all[n, m, 1]
        else:
            for m in range(1, int(len(years)-1)):
                t_value_mod = stats.t.ppf(0.975, (len(years[:(m+1)]) - 2))
                psi_NHC_trends_all[n, m, 1] = t_value_mod*psi_NHC_trends_all[n, m, 1]
        psi_NHC_trends[n, :, :] = psi_NHC_trends_all[n, :, :]

# Inverse-variance weights
slope_bg_weights = 1 / MAE_bg_std[:]**2
slope_ai_weights = 1 / MAE_ai_std[:]**2

# Combined trend estimate
slope_bg_combined_trend = np.sum(slope_bg_weights * MAE_bg_slope[:]) / np.sum(slope_bg_weights)
slope_ai_combined_trend = np.sum(slope_ai_weights * MAE_ai_slope[:]) / np.sum(slope_ai_weights)

# Standard error of the combined trend
slope_bg_combined_se = np.sqrt(1 / np.sum(slope_bg_weights))
slope_ai_combined_se = np.sqrt(1 / np.sum(slope_ai_weights))

if extended_statistics == True:
    t_value = stats.t.ppf(0.975, (len(good_reconstructions)+len(solid_reconstructions) - 2))
else:
    t_value = stats.t.ppf(0.975, (len(good_reconstructions) - 2))
print("t-value for 95% confidence interval of reconstructed background and increments NHC streamfunction trend: ", t_value)

slope_bg_MAE = slope_bg_combined_trend
standard_error_bg_MAE = t_value*slope_bg_combined_se
slope_ai_MAE = slope_ai_combined_trend
standard_error_ai_MAE = t_value*slope_ai_combined_se

trends_psi_NHC_ERA5 = trends_psi_NHC_recon[:, 0]
trends_psi_NHC_JRA3Q = trends_psi_NHC_recon[:, 2]
trends_psi_NHC_JRA55 = trends_psi_NHC_recon[:, 4]
trends_psi_NHC_MERRA2 = trends_psi_NHC_recon[:, 6]
trends_psi_NHC_NOAA = trends_psi_NHC_recon[:, 8]
trends_psi_NHC_radiosondes = trends_psi_NHC_recon[:, 1]
trends_psi_NHC_radiosondes_2015 = trends_psi_NHC_recon[:, 9]

# Quartiles
Q1_ERA5 = np.percentile(trends_psi_NHC_ERA5, 25)
median_ERA5 = np.percentile(trends_psi_NHC_ERA5, 50)
Q3_ERA5 = np.percentile(trends_psi_NHC_ERA5, 75)

Q1_radiosondes = np.percentile(trends_psi_NHC_radiosondes, 25)
median_radiosondes = np.percentile(trends_psi_NHC_radiosondes, 50)
Q3_radiosondes = np.percentile(trends_psi_NHC_radiosondes, 75)

# Interquartile range
IQR_ERA5 = Q3_ERA5 - Q1_ERA5
IQR_radiosondes = Q3_radiosondes - Q1_radiosondes

# Whisker limits
lower_limit_ERA5 = Q1_ERA5 - 1.5 * IQR_ERA5
upper_limit_ERA5 = Q3_ERA5 + 1.5 * IQR_ERA5
lower_limit_radiosondes = Q1_radiosondes - 1.5 * IQR_radiosondes
upper_limit_radiosondes = Q3_radiosondes + 1.5 * IQR_radiosondes

# Whiskers
lower_whisker_ERA5 = trends_psi_NHC_ERA5[trends_psi_NHC_ERA5 >= lower_limit_ERA5].min()
upper_whisker_ERA5 = trends_psi_NHC_ERA5[trends_psi_NHC_ERA5 <= upper_limit_ERA5].max()
lower_whisker_radiosondes = trends_psi_NHC_radiosondes[trends_psi_NHC_radiosondes >= lower_limit_radiosondes].min()
upper_whisker_radiosondes = trends_psi_NHC_radiosondes[trends_psi_NHC_radiosondes <= upper_limit_radiosondes].max()

whis5_ERA5 = np.percentile(trends_psi_NHC_ERA5, 5)
whis95_ERA5 = np.percentile(trends_psi_NHC_ERA5, 95)
whis5_JRA3Q = np.percentile(trends_psi_NHC_JRA3Q, 5)
whis95_JRA3Q = np.percentile(trends_psi_NHC_JRA3Q, 95)
whis5_JRA55 = np.percentile(trends_psi_NHC_JRA55, 5)
whis95_JRA55 = np.percentile(trends_psi_NHC_JRA55, 95)
whis5_MERRA2 = np.percentile(trends_psi_NHC_MERRA2, 5)
whis95_MERRA2 = np.percentile(trends_psi_NHC_MERRA2, 95)
whis5_NOAA = np.percentile(trends_psi_NHC_NOAA, 5)
whis95_NOAA = np.percentile(trends_psi_NHC_NOAA, 95)
whis5_radiosondes = np.percentile(trends_psi_NHC_radiosondes, 5)
whis95_radiosondes = np.percentile(trends_psi_NHC_radiosondes, 95)
whis5_radiosondes_2015 = np.percentile(trends_psi_NHC_radiosondes_2015, 5)
whis95_radiosondes_2015 = np.percentile(trends_psi_NHC_radiosondes_2015, 95)

# Outliers
outliers_ERA5 = trends_psi_NHC_ERA5[(trends_psi_NHC_ERA5 < lower_limit_ERA5) | (trends_psi_NHC_ERA5 > upper_limit_ERA5)]
outliers_radiosondes = trends_psi_NHC_radiosondes[(trends_psi_NHC_radiosondes < lower_limit_radiosondes) | (trends_psi_NHC_radiosondes > upper_limit_radiosondes)]
outliers_ERA5_mod = trends_psi_NHC_ERA5[(trends_psi_NHC_ERA5 < whis5_ERA5) | (trends_psi_NHC_ERA5 > whis95_ERA5)]
outliers_JRA3Q_mod = trends_psi_NHC_JRA3Q[(trends_psi_NHC_JRA3Q < whis5_JRA3Q) | (trends_psi_NHC_JRA3Q > whis95_JRA3Q)]
outliers_JRA55_mod = trends_psi_NHC_JRA55[(trends_psi_NHC_JRA55 < whis5_JRA55) | (trends_psi_NHC_JRA55 > whis95_JRA55)]
outliers_MERRA2_mod = trends_psi_NHC_MERRA2[(trends_psi_NHC_MERRA2 < whis5_MERRA2) | (trends_psi_NHC_MERRA2 > whis95_MERRA2)]
outliers_NOAA_mod = trends_psi_NHC_NOAA[(trends_psi_NHC_NOAA < whis5_NOAA) | (trends_psi_NHC_NOAA > whis95_NOAA)]
outliers_radiosondes_mod = trends_psi_NHC_radiosondes[(trends_psi_NHC_radiosondes < whis5_radiosondes) | (trends_psi_NHC_radiosondes > whis95_radiosondes)]
outliers_radiosondes_2015_mod = trends_psi_NHC_radiosondes_2015[(trends_psi_NHC_radiosondes_2015 < whis5_radiosondes_2015) | (trends_psi_NHC_radiosondes_2015 > whis95_radiosondes_2015)]

print("Trends ERA5:", trends_psi_NHC_ERA5)
print("Trends JRA-3Q:", trends_psi_NHC_JRA3Q)
print("Trends JRA-55:", trends_psi_NHC_JRA55)
print("Trends MERRA-2:", trends_psi_NHC_MERRA2)
print("Trends NOAA:", trends_psi_NHC_NOAA)
print("Trends radiosondes:", trends_psi_NHC_radiosondes)
print("Trends radiosondes 2015:", trends_psi_NHC_radiosondes_2015)

print("Mean:", np.mean(trends_psi_NHC_ERA5), np.mean(trends_psi_NHC_radiosondes))
print("Median:", np.median(trends_psi_NHC_ERA5), np.median(trends_psi_NHC_radiosondes))
print("Q1:", Q1_ERA5, Q1_radiosondes)
print("Median:", median_ERA5, median_radiosondes)
print("Q3:", Q3_ERA5, Q3_radiosondes)

print("Lower whisker:", lower_whisker_ERA5, lower_whisker_radiosondes)
print("Upper whisker:", upper_whisker_ERA5, upper_whisker_radiosondes)
print("Whisker 5-th percentile:", whis5_ERA5, whis5_radiosondes)
print("Whisker 95-th percentile:", whis95_ERA5, whis95_radiosondes)

print("Outliers (lower, upper):", outliers_ERA5, outliers_radiosondes)
print("Outliers (5perc, 95perc):", outliers_ERA5_mod, outliers_JRA3Q_mod, outliers_JRA55_mod, outliers_MERRA2_mod, outliers_NOAA_mod, outliers_radiosondes_mod, outliers_radiosondes_2015_mod)

data_type = ["obs.", "ERA5", "JRA-3Q", r"$^*$JRA-55", "MERRA-2", "obs.", "NOAA"]# 20CRv3"]

positions = np.arange(1, len(data_type) + 1)
print(positions)

fig = plt.figure(figsize=fig_size_3)
ax = fig.add_subplot(1,1,1)
box_plot = ax.boxplot([trends_psi_NHC_radiosondes, trends_psi_NHC_ERA5, trends_psi_NHC_JRA3Q, trends_psi_NHC_JRA55, trends_psi_NHC_MERRA2, trends_psi_NHC_radiosondes_2015, trends_psi_NHC_NOAA], positions=positions, whis=(5, 95), showmeans=True, patch_artist=True, widths=0.5)
ax.axhline(c="k")
ax.axvline(x=0.5*(positions[4]+positions[5]), c="k", lw=2, ls='--')
#ax.legend(loc="best", fontsize=10)
axis_x = "Year"
axis_y = r"Trend of $\overline{\tilde\psi}$ [10$^8$ kg/s/year]"
#title = r"\frac{d$\overline{\tilde\psi}$}{dt}"
if reanalysis_mapping == "ERA5":
    title = "Trained on ERA5"
elif reanalysis_mapping == "JRA3Q":
    title = "Trained on JRA-3Q"
elif reanalysis_mapping == "JRA55":
    title = "Trained on JRA-55"
elif reanalysis_mapping == "MERRA2":
    title = "Trained on MERRA-2"
ax.set_xlabel(axis_x)
ax.set_ylabel(axis_y)

box_colors = ['C1', 'C0', 'C3', 'C5', 'C6', 'C1', 'C2']

for patch, color in zip(box_plot['boxes'], box_colors):
    patch.set_facecolor(matplotlib.colors.to_rgba(color, alpha=0.75))
    #patch.set_facecolor(color)
    #patch.set_alpha(0.5)
    patch.set_edgecolor('black')
    patch.set_linewidth(2)

# Median line
for median in box_plot['medians']:
    median.set_color('black')
    median.set_linewidth(4)

# Mean marker
for mean, color in zip(box_plot['means'], box_colors):
    mean.set_marker('o')
    mean.set_markerfacecolor(color)
    mean.set_markeredgecolor('black')
    mean.set_markeredgewidth(2)
    mean.set_markersize(12)

# Whiskers
for whisker in box_plot['whiskers']:
    whisker.set_color('black')
    whisker.set_linewidth(2)

# Caps
for cap in box_plot['caps']:
    cap.set_color('black')
    cap.set_linewidth(2)

# Outliers
for flier in box_plot['fliers']:
    flier.set_marker('o')
    #flier.set_markerfacecolor(matplotlib.colors.to_rgba('darkred', alpha=0.5))
    flier.set_markerfacecolor('white')
    flier.set_markeredgecolor('black')
    flier.set_markeredgewidth(1.5)
    flier.set_markersize(6)

ax.set_xlim(0.4, 7.6)
ax.set_ylim(-6., 3.)
#ax.set_ylim(_min, _max)
ax.set_xticks(np.linspace(1, 7, 7))
ax.set_xticklabels(data_type, ha='center')
#ax.set_xticklabels(data_type)
ax.set_yticks(np.linspace(-6., 2., 5))
ax.set_yticks(np.linspace(-6., 3., 10), minor=True)
#ax.set_yticks(np.linspace(_min, _max, 11))
ax.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5, alpha=0.8)
ax.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.2, alpha=0.8)
#ax.xaxis.set_rotation(270)
#ax.set_title(title, y=1.02)
plt.tight_layout()
fig.savefig(directory_name+"/streamfunction_analysis_observations_trend_1980_2024_NHC_reconstructed_boxplot_"+reanalysis_mapping+"_mod.pdf", dpi=300)
ax.set_title(title, y=1.02)
plt.tight_layout()
fig.savefig(directory_name+"/streamfunction_analysis_observations_trend_1980_2024_NHC_reconstructed_boxplot_"+reanalysis_mapping+".pdf", dpi=300)

data_type = ["obs.", "ERA5", "JRA-3Q", r"$^*$JRA-55", "MERRA-2", "obs.", "NOAA"]# 20CRv3"]

X = np.arange(len(data_type))
print(X)
width = 0.4

fig = plt.figure(figsize=fig_size_3)
ax = fig.add_subplot(1,1,1)
ax.bar(X[0], psi_NHC_trends_reconstructed[1, 0], width, yerr=psi_NHC_trends_reconstructed[1, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C1', edgecolor='black')
ax.bar(X[1], psi_NHC_trends_reconstructed[0, 0], width, yerr=psi_NHC_trends_reconstructed[0, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C0', edgecolor='black')
ax.bar(X[2], psi_NHC_trends_reconstructed[2, 0], width, yerr=psi_NHC_trends_reconstructed[2, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C3', edgecolor='black')
ax.bar(X[3], psi_NHC_trends_reconstructed[4, 0], width, yerr=psi_NHC_trends_reconstructed[4, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C5', edgecolor='black')
ax.bar(X[4], psi_NHC_trends_reconstructed[6, 0], width, yerr=psi_NHC_trends_reconstructed[6, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C6', edgecolor='black')
ax.bar(X[5], psi_NHC_trends_reconstructed[9, 0], width, yerr=psi_NHC_trends_reconstructed[9, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C1', edgecolor='black')
ax.bar(X[6], psi_NHC_trends_reconstructed[8, 0], width, yerr=psi_NHC_trends_reconstructed[8, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C2', edgecolor='black')
ax.axhline(c="k")
ax.axvline(x=0.5*(X[4]+X[5]), c="k", lw=2, ls='--')
#ax.legend(loc="best", fontsize=10)
axis_x = "Year"
axis_y = r"Trend of $\overline{\tilde\psi}$ [10$^8$ kg/s/year]"
title = r"\frac{d$\overline{\tilde\psi}$}{dt}"
ax.set_xlabel(axis_x)
ax.set_ylabel(axis_y)
ax.set_xlim([-0.5, 6.5])
ax.set_ylim([-4., 1.])
#ax.set_ylim(_min, _max)
ax.set_xticks(np.linspace(0, 6, 7))
ax.set_xticklabels(data_type, ha='center')
#ax.set_xticklabels(data_type)
ax.set_yticks(np.linspace(-4., 1., 6))
ax.set_yticks(np.linspace(-4., 1., 11), minor=True)
#ax.set_yticks(np.linspace(_min, _max, 11))
ax.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.2)
#ax.xaxis.set_rotation(270)
#ax.set_title(title, y=1.02)
plt.tight_layout()
fig.savefig(directory_name+"/streamfunction_analysis_observations_trend_1980_2024_NHC_reconstructed_modified_"+reanalysis_mapping+".pdf", dpi=300)

data_type = ["obs.", "ERA5 bg.", "ERA5 an.", "ERA5 an. inc."]

X = np.arange(len(data_type))
print(X)
width = 0.4

fig = plt.figure(figsize=fig_size_3)
ax = fig.add_subplot(1,1,1)
ax.bar(X[0], psi_NHC_trends_reconstructed[1, 0], width, yerr=psi_NHC_trends_reconstructed[1, 1], error_kw=dict(lw=3., capsize=8, capthick=3.), color='C1', edgecolor='black')
ax.bar(X[1], (10**3)*slope_bg_MAE, width, yerr=(10**3)*standard_error_bg_MAE, error_kw=dict(lw=3., capsize=8, capthick=3.), color='C9', edgecolor='black')
ax.bar(X[2], psi_NHC_trends_reconstructed[0, 0], width, yerr=psi_NHC_trends_reconstructed[0, 1], error_kw=dict(lw=3., capsize=8, capthick=3.), color='C0', edgecolor='black')
ax.bar(X[3], (10**3)*slope_ai_MAE, width, yerr=(10**3)*standard_error_ai_MAE, error_kw=dict(lw=3., capsize=8, capthick=3.), color='C4', edgecolor='black')
ax.axhline(c="k")
#ax.axvline(x=0.5*(X[3]+X[4]), c="k", lw=2, ls='--')
#ax.legend(loc="best", fontsize=10)
axis_x = "Year"
axis_y = r"Trend of $\overline{\tilde\psi}$ [10$^8$ kg/s/year]"
title = "ERA5"
ax.set_xlabel(axis_x)
ax.set_ylabel(axis_y)
ax.set_xlim([-0.5, 3.5])
ax.set_ylim([-4., 1.])
#ax.set_ylim(_min, _max)
ax.set_xticks(np.linspace(0, 3, 4))
ax.set_xticklabels(data_type, ha='center')
#ax.set_xticklabels(data_type)
ax.set_yticks(np.linspace(-4., 1., 6))
ax.set_yticks(np.linspace(-4., 1., 11), minor=True)
#ax.set_yticks(np.linspace(_min, _max, 11))
ax.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.2)
#ax.xaxis.set_rotation(270)
#ax.set_title(title, y=1.02)
plt.tight_layout()
fig.savefig(directory_name+"/streamfunction_ERA5_analysis_observations_trend_1980_2024_NHC_reconstructed_modified.pdf", dpi=300)

data_type = ["ERA5", "JRA-3Q", r"$^*$JRA-55", "MERRA-2", "NOAA"]# 20CRv3"]

X = np.arange(len(data_type))
print(X)
width = 0.4

fig = plt.figure(figsize=fig_size_3)
ax = fig.add_subplot(1,1,1)
ax.bar(X[0], psi_NHC_trends_original[1, 0], width, yerr=psi_NHC_trends_original[1, 1], error_kw=dict(lw=2.5, capsize=6, capthick=2.5), color='C0', edgecolor='black')
ax.bar(X[1], psi_NHC_trends_original[3, 0], width, yerr=psi_NHC_trends_original[3, 1], error_kw=dict(lw=2.5, capsize=6, capthick=2.5), color='C3', edgecolor='black')
ax.bar(X[2], psi_NHC_trends_original[5, 0], width, yerr=psi_NHC_trends_original[5, 1], error_kw=dict(lw=2.5, capsize=6, capthick=2.5), color='C5', edgecolor='black')
ax.bar(X[3], psi_NHC_trends_original[7, 0], width, yerr=psi_NHC_trends_original[7, 1], error_kw=dict(lw=2.5, capsize=6, capthick=2.5), color='C6', edgecolor='black')
ax.bar(X[4], psi_NHC_trends_original[9, 0], width, yerr=psi_NHC_trends_original[9, 1], error_kw=dict(lw=2.5, capsize=6, capthick=2.5), color='C2', edgecolor='black')
ax.axhline(c="k")
ax.axvline(x=0.5*(X[3]+X[4]), c="k", lw=2, ls='--')
#ax.legend(loc="best", fontsize=10)
axis_x = "Year"
axis_y = r"Trend of $\overline{\tilde\psi}$ [10$^8$ kg/s/year]"
title = "original"
ax.set_xlabel(axis_x)
ax.set_ylabel(axis_y)
ax.set_xlim([-0.5, 4.5])
ax.set_ylim([-2., 3.])
#ax.set_ylim(_min, _max)
ax.set_xticks(np.linspace(0, 4, 5))
ax.set_xticklabels(data_type, ha='center')
#ax.set_xticklabels(data_type)
ax.set_yticks(np.linspace(-2., 3., 6))
ax.set_yticks(np.linspace(-2., 3., 11), minor=True)
#ax.set_yticks(np.linspace(_min, _max, 11))
ax.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.2)
#ax.xaxis.set_rotation(270)
#ax.set_title(title, y=1.02)
plt.tight_layout()
fig.savefig(directory_name+"/streamfunction_analysis_trend_1980_2024_NHC_original_modified.pdf", dpi=300)

t_value = stats.t.ppf(0.975, (len(years) - 2))

data_type = ["ERA5 bg.", "ERA5 an.", "ERA5 an. inc."]

X = np.arange(len(data_type))
print(X)
width = 0.4

fig = plt.figure(figsize=fig_size_3)
ax = fig.add_subplot(1,1,1)
ax.bar(X[0], (10**3)*slope_bg, width, yerr=(10**3)*t_value*standard_error_bg, error_kw=dict(lw=4., capsize=12, capthick=4.), color='C9', edgecolor='black')
ax.bar(X[1], psi_NHC_trends_original[1, 0], width, yerr=psi_NHC_trends_original[1, 1], error_kw=dict(lw=4., capsize=12, capthick=4.), color='C0', edgecolor='black')
ax.bar(X[2], (10**3)*slope_ai, width, yerr=(10**3)*t_value*standard_error_ai, error_kw=dict(lw=4., capsize=4, capthick=4.), color='C4', edgecolor='black')
ax.axhline(c="k")
#ax.axvline(x=0.5*(X[3]+X[4]), c="k", lw=2, ls='--')
#ax.legend(loc="best", fontsize=10)
axis_x = "Year"
axis_y = r"Trend of $\overline{\tilde\psi}$ [10$^8$ kg/s/year]"
title = "original"
ax.set_xlabel(axis_x)
ax.set_ylabel(axis_y)
ax.set_xlim([-0.5, 2.5])
ax.set_ylim([-4., 1.])
#ax.set_ylim(_min, _max)
ax.set_xticks(np.linspace(0, 2, 3))
ax.set_xticklabels(data_type, ha='center')
#ax.set_xticklabels(data_type)
ax.set_yticks(np.linspace(-4., 1., 6))
ax.set_yticks(np.linspace(-4., 1., 11), minor=True)
#ax.set_yticks(np.linspace(_min, _max, 11))
ax.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.2)
#ax.xaxis.set_rotation(270)
#ax.set_title(title, y=1.02)
plt.tight_layout()
fig.savefig(directory_name+"/streamfunction_ERA5_analysis_trend_1980_2024_NHC_original_modified.pdf", dpi=300)

data_type = ["MAE recon.", "original"]

X = np.arange(len(data_type))
print(X)
width = 0.4

fig = plt.figure(figsize=fig_size_3)
ax = fig.add_subplot(1,1,1)
ax.bar(X[0], (10**3)*slope_ai_MAE, width, yerr=(10**3)*standard_error_ai_MAE, error_kw=dict(lw=4., capsize=16, capthick=4.), color='C4', edgecolor='black')
ax.bar(X[1], (10**3)*slope_ai, width, yerr=(10**3)*t_value*standard_error_ai, error_kw=dict(lw=4., capsize=16, capthick=4.), color='C4', edgecolor='black')
ax.axhline(c="k")
#ax.axvline(x=0.5*(X[3]+X[4]), c="k", lw=2, ls='--')
#ax.legend(loc="best", fontsize=10)
axis_x = "Year"
axis_y = r"Trend of $\overline{\tilde\psi}$ [10$^8$ kg/s/year]"
title = "original"
ax.set_xlabel(axis_x)
ax.set_ylabel(axis_y)
ax.set_xlim([-0.5, 1.5])
ax.set_ylim([-4., 1.])
#ax.set_ylim(_min, _max)
ax.set_xticks(np.linspace(0, 1, 2))
ax.set_xticklabels(data_type, ha='center')
#ax.set_xticklabels(data_type)
ax.set_yticks(np.linspace(-4., 1., 6))
ax.set_yticks(np.linspace(-4., 1., 11), minor=True)
#ax.set_yticks(np.linspace(_min, _max, 11))
ax.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.2)
#ax.xaxis.set_rotation(270)
#ax.set_title(title, y=1.02)
plt.tight_layout()
fig.savefig(directory_name+"/streamfunction_ERA5_analysis_increments_trend_1980_2024_NHC_reconstructed_original_modified.pdf", dpi=300)

data_type = ["obs.", "ERA5 MAE", "JRA-3Q MAE", "JRA-55 MAE", "MERRA-2 MAE", "NOAA MAE", "ERA5", "JRA-3Q", "JRA-55", "MERRA-2", "NOAA"]

year_cut = 20

#fig, ax_array = plt.subplots(9, sharex=True)#'col', gridspec_kw={'hspace': 0, 'wspace': 0})
fig = plt.figure(figsize=(6 * 2 * 0.85, 4 * 5.5 * 0.85))
fig_axes = fig.subplots(11, 1, sharex=True)
#for i in range(9):
for i, ax in enumerate(fig_axes):
    if i % 5 == 0 and i != 0:
        ax.plot(years[year_cut:-9], psi_NHC_trends[i, year_cut-1:-9, 0], color='k', linestyle='-', linewidth=1.5, marker='o', markersize=3, clip_on=False, zorder=10, label=data_type[i])
        ax.fill_between(years[year_cut:-9], psi_NHC_trends[i, year_cut-1:-9, 0]-psi_NHC_trends[i, year_cut-1:-9, 1], psi_NHC_trends[i, year_cut-1:-9, 0]+psi_NHC_trends[i, year_cut-1:-9, 1], facecolor='k', linestyle='-', linewidth=1.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.2)
        ax.fill_between(years[year_cut:-9], psi_NHC_trends[i, year_cut-1:-9, 0]-psi_NHC_trends[i, year_cut-1:-9, 1], psi_NHC_trends[i, year_cut-1:-9, 0]+psi_NHC_trends[i, year_cut-1:-9, 1], facecolor='none', edgecolor='k', linewidth=0.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.8)
        ax.axhline(c="k", zorder=-1)
        ax.axvline(c="k", zorder=-1)
        ax.legend(loc="upper right", framealpha=0.95).set_zorder(100)
        ax.set_xlim([1999, 2025])
        ax.set_ylim(-9, 9)
        ax.set_xticks(np.linspace(2000, 2020, 5))
        ax.set_xticks(np.linspace(2000, 2024, 25), minor=True)
        ax.set_yticks(np.linspace(-9, 9, 3))
        ax.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    elif i % 5 == 3 and i != 0:
        ax.plot(years[year_cut:-1], psi_NHC_trends[i, year_cut-1:-1, 0], color='k', linestyle='-', linewidth=1.5, marker='o', markersize=3, clip_on=False, zorder=10, label=data_type[i])
        ax.fill_between(years[year_cut:-1], psi_NHC_trends[i, year_cut-1:-1, 0]-psi_NHC_trends[i, year_cut-1:-1, 1], psi_NHC_trends[i, year_cut-1:-1, 0]+psi_NHC_trends[i, year_cut-1:-1, 1], facecolor='k', linestyle='-', linewidth=1.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.2)
        ax.fill_between(years[year_cut:-1], psi_NHC_trends[i, year_cut-1:-1, 0]-psi_NHC_trends[i, year_cut-1:-1, 1], psi_NHC_trends[i, year_cut-1:-1, 0]+psi_NHC_trends[i, year_cut-1:-1, 1], facecolor='none', edgecolor='k', linewidth=0.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.8)
        ax.axhline(c="k", zorder=-1)
        ax.axvline(c="k", zorder=-1)
        if i == 8:
            ax.legend(loc="lower right", framealpha=0.95).set_zorder(100)
        else:
            ax.legend(loc="upper right", framealpha=0.95).set_zorder(100)
        ax.set_xlim([1999, 2025])
        ax.set_ylim(-9, 9)
        ax.set_xticks(np.linspace(2000, 2020, 5))
        ax.set_xticks(np.linspace(2000, 2024, 25), minor=True)
        ax.set_yticks(np.linspace(-9, 9, 3))
        ax.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
    else:
        ax.plot(years[year_cut:], psi_NHC_trends[i, year_cut-1:, 0], color='k', linestyle='-', linewidth=1.5, marker='o', markersize=3, clip_on=False, zorder=10, label=data_type[i])
        ax.fill_between(years[year_cut:], psi_NHC_trends[i, year_cut-1:, 0]-psi_NHC_trends[i, year_cut-1:, 1], psi_NHC_trends[i, year_cut-1:, 0]+psi_NHC_trends[i, year_cut-1:, 1], facecolor='k', linestyle='-', linewidth=1.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.2)
        ax.fill_between(years[year_cut:], psi_NHC_trends[i, year_cut-1:, 0]-psi_NHC_trends[i, year_cut-1:, 1], psi_NHC_trends[i, year_cut-1:, 0]+psi_NHC_trends[i, year_cut-1:, 1], facecolor='none', edgecolor='k', linewidth=0.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.8)
        ax.axhline(c="k", zorder=-1)
        ax.axvline(c="k", zorder=-1)
        if i == 7 or i == 9:
            ax.legend(loc="lower right", framealpha=0.95).set_zorder(100)
        else:
            ax.legend(loc="upper right", framealpha=0.95).set_zorder(100)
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
#ax.set_xlim([1989, 2023])
#ax.set_xticks(np.linspace(1990, 2020, 7))
#ax.set_xticks(np.linspace(1980, 2024, 43), minor=True)
#ax.set_ylim(-10, 10)
#ax.set_yticks(np.linspace(-10, 10, 11))
#ax.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
fig.tight_layout()
fig.savefig(directory_name+"/streamfunction_analysis_observations_trend_1980_2024_NHC_reconstructed_original_space_modified_"+reanalysis_mapping+"_mod.pdf", dpi=300)
title = r"Trend of $\overline{\tilde\psi}$, NHC"
fig.suptitle(title, y=1.02)
fig.tight_layout()
fig.savefig(directory_name+"/streamfunction_analysis_observations_trend_1980_2024_NHC_reconstructed_original_space_modified_"+reanalysis_mapping+".pdf", dpi=300)

#fig, ax_array = plt.subplots(9, sharex=True)#'col', gridspec_kw={'hspace': 0, 'wspace': 0})
fig = plt.figure(figsize=(6 * 3 * 0.85, 4 * 5.5 * 0.85))
ax_1 = fig.add_subplot(6, 2, 1)
ax_2 = fig.add_subplot(6, 2, 3)
ax_3 = fig.add_subplot(6, 2, 5)
ax_4 = fig.add_subplot(6, 2, 7)
ax_5 = fig.add_subplot(6, 2, 9)
ax_6 = fig.add_subplot(6, 2, 11)
ax_7 = fig.add_subplot(6, 2, 2)
ax_8 = fig.add_subplot(6, 2, 4)
ax_9 = fig.add_subplot(6, 2, 6)
ax_10 = fig.add_subplot(6, 2, 8)
ax_11 = fig.add_subplot(6, 2, 10)
ax_12 = fig.add_subplot(6, 2, 12)
ax_1.plot(years[year_cut:], psi_NHC_trends[1, year_cut-1:, 0], color='k', linestyle='-', linewidth=1.5, marker='o', markersize=3, clip_on=False, zorder=10, label=data_type[1])
ax_1.fill_between(years[year_cut:], psi_NHC_trends[1, year_cut-1:, 0]-psi_NHC_trends[1, year_cut-1:, 1], psi_NHC_trends[1, year_cut-1:, 0]+psi_NHC_trends[1, year_cut-1:, 1], facecolor='k', linestyle='-', linewidth=1.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.2)
ax_1.fill_between(years[year_cut:], psi_NHC_trends[1, year_cut-1:, 0]-psi_NHC_trends[1, year_cut-1:, 1], psi_NHC_trends[1, year_cut-1:, 0]+psi_NHC_trends[1, year_cut-1:, 1], facecolor='none', edgecolor='k', linewidth=0.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.8)
ax_1.axhline(c="k", zorder=-1)
ax_1.axvline(c="k", zorder=-1)
ax_1.legend(loc="upper right", framealpha=0.95).set_zorder(100)
ax_1.set_xlim([1999, 2025])
ax_1.set_ylim(-11, 11)
ax_1.set_xticks(np.linspace(2000, 2020, 5))
ax_1.set_xticks(np.linspace(2000, 2024, 25), minor=True)
ax_1.set_yticks(np.linspace(-11, 11, 3))
ax_1.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax_1.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax_2.plot(years[year_cut:], psi_NHC_trends[2, year_cut-1:, 0], color='k', linestyle='-', linewidth=1.5, marker='o', markersize=3, clip_on=False, zorder=10, label=data_type[2])
ax_2.fill_between(years[year_cut:], psi_NHC_trends[2, year_cut-1:, 0]-psi_NHC_trends[2, year_cut-1:, 1], psi_NHC_trends[2, year_cut-1:, 0]+psi_NHC_trends[2, year_cut-1:, 1], facecolor='k', linestyle='-', linewidth=1.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.2)
ax_2.fill_between(years[year_cut:], psi_NHC_trends[2, year_cut-1:, 0]-psi_NHC_trends[2, year_cut-1:, 1], psi_NHC_trends[2, year_cut-1:, 0]+psi_NHC_trends[2, year_cut-1:, 1], facecolor='none', edgecolor='k', linewidth=0.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.8)
ax_2.axhline(c="k", zorder=-1)
ax_2.axvline(c="k", zorder=-1)
ax_2.legend(loc="upper right", framealpha=0.95).set_zorder(100)
ax_2.set_xlim([1999, 2025])
ax_2.set_ylim(-11, 11)
ax_2.set_xticks(np.linspace(2000, 2020, 5))
ax_2.set_xticks(np.linspace(2000, 2024, 25), minor=True)
ax_2.set_yticks(np.linspace(-11, 11, 3))
ax_2.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax_2.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax_3.plot(years[year_cut:-1], psi_NHC_trends[3, year_cut-1:-1, 0], color='k', linestyle='-', linewidth=1.5, marker='o', markersize=3, clip_on=False, zorder=10, label=data_type[3])
ax_3.fill_between(years[year_cut:-1], psi_NHC_trends[3, year_cut-1:-1, 0]-psi_NHC_trends[3, year_cut-1:-1, 1], psi_NHC_trends[3, year_cut-1:-1, 0]+psi_NHC_trends[3, year_cut-1:-1, 1], facecolor='k', linestyle='-', linewidth=1.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.2)
ax_3.fill_between(years[year_cut:-1], psi_NHC_trends[3, year_cut-1:-1, 0]-psi_NHC_trends[3, year_cut-1:-1, 1], psi_NHC_trends[3, year_cut-1:-1, 0]+psi_NHC_trends[3, year_cut-1:-1, 1], facecolor='none', edgecolor='k', linewidth=0.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.8)
ax_3.axhline(c="k", zorder=-1)
ax_3.axvline(c="k", zorder=-1)
ax_3.legend(loc="upper right", framealpha=0.95).set_zorder(100)
ax_3.set_xlim([1999, 2025])
ax_3.set_ylim(-11, 11)
ax_3.set_xticks(np.linspace(2000, 2020, 5))
ax_3.set_xticks(np.linspace(2000, 2024, 25), minor=True)
ax_3.set_yticks(np.linspace(-11, 11, 3))
ax_3.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax_3.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax_4.plot(years[year_cut:], psi_NHC_trends[4, year_cut-1:, 0], color='k', linestyle='-', linewidth=1.5, marker='o', markersize=3, clip_on=False, zorder=10, label=data_type[4])
ax_4.fill_between(years[year_cut:], psi_NHC_trends[4, year_cut-1:, 0]-psi_NHC_trends[4, year_cut-1:, 1], psi_NHC_trends[4, year_cut-1:, 0]+psi_NHC_trends[4, year_cut-1:, 1], facecolor='k', linestyle='-', linewidth=1.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.2)
ax_4.fill_between(years[year_cut:], psi_NHC_trends[4, year_cut-1:, 0]-psi_NHC_trends[4, year_cut-1:, 1], psi_NHC_trends[4, year_cut-1:, 0]+psi_NHC_trends[4, year_cut-1:, 1], facecolor='none', edgecolor='k', linewidth=0.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.8)
ax_4.axhline(c="k", zorder=-1)
ax_4.axvline(c="k", zorder=-1)
ax_4.legend(loc="upper right", framealpha=0.95).set_zorder(100)
ax_4.set_xlim([1999, 2025])
ax_4.set_ylim(-11, 11)
ax_4.set_xticks(np.linspace(2000, 2020, 5))
ax_4.set_xticks(np.linspace(2000, 2024, 25), minor=True)
ax_4.set_yticks(np.linspace(-11, 11, 3))
ax_4.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax_4.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax_5.plot(years[year_cut:-9], psi_NHC_trends[5, year_cut-1:-9, 0], color='k', linestyle='-', linewidth=1.5, marker='o', markersize=3, clip_on=False, zorder=10, label=data_type[5])
ax_5.fill_between(years[year_cut:-9], psi_NHC_trends[5, year_cut-1:-9, 0]-psi_NHC_trends[5, year_cut-1:-9, 1], psi_NHC_trends[5, year_cut-1:-9, 0]+psi_NHC_trends[5, year_cut-1:-9, 1], facecolor='k', linestyle='-', linewidth=1.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.2)
ax_5.fill_between(years[year_cut:-9], psi_NHC_trends[5, year_cut-1:-9, 0]-psi_NHC_trends[5, year_cut-1:-9, 1], psi_NHC_trends[5, year_cut-1:-9, 0]+psi_NHC_trends[5, year_cut-1:-9, 1], facecolor='none', edgecolor='k', linewidth=0.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.8)
ax_5.axhline(c="k", zorder=-1)
ax_5.axvline(c="k", zorder=-1)
ax_5.legend(loc="upper right", framealpha=0.95).set_zorder(100)
ax_5.set_xlim([1999, 2025])
ax_5.set_ylim(-11, 11)
ax_5.set_xticks(np.linspace(2000, 2020, 5))
ax_5.set_xticks(np.linspace(2000, 2024, 25), minor=True)
ax_5.set_yticks(np.linspace(-11, 11, 3))
ax_5.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax_5.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax_6.plot(years[year_cut:], psi_NHC_trends[0, year_cut-1:, 0], color='k', linestyle='-', linewidth=1.5, marker='o', markersize=3, clip_on=False, zorder=10, label='observations')#data_type[0])
ax_6.fill_between(years[year_cut:], psi_NHC_trends[0, year_cut-1:, 0]-psi_NHC_trends[0, year_cut-1:, 1], psi_NHC_trends[0, year_cut-1:, 0]+psi_NHC_trends[0, year_cut-1:, 1], facecolor='k', linestyle='-', linewidth=1.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.2)
ax_6.fill_between(years[year_cut:], psi_NHC_trends[0, year_cut-1:, 0]-psi_NHC_trends[0, year_cut-1:, 1], psi_NHC_trends[0, year_cut-1:, 0]+psi_NHC_trends[0, year_cut-1:, 1], facecolor='none', edgecolor='k', linewidth=0.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.8)
ax_6.axhline(c="k", zorder=-1)
ax_6.axvline(c="k", zorder=-1)
ax_6.legend(loc="upper right", framealpha=0.95).set_zorder(100)
ax_6.set_xlim([1999, 2025])
ax_6.set_ylim(-11, 11)
ax_6.set_xticks(np.linspace(2000, 2020, 5))
ax_6.set_xticks(np.linspace(2000, 2024, 25), minor=True)
ax_6.set_yticks(np.linspace(-11, 11, 3))
ax_6.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax_6.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax_7.plot(years[year_cut:], psi_NHC_trends[6, year_cut-1:, 0], color='k', linestyle='-', linewidth=1.5, marker='o', markersize=3, clip_on=False, zorder=10, label=data_type[6])
ax_7.fill_between(years[year_cut:], psi_NHC_trends[6, year_cut-1:, 0]-psi_NHC_trends[6, year_cut-1:, 1], psi_NHC_trends[6, year_cut-1:, 0]+psi_NHC_trends[6, year_cut-1:, 1], facecolor='k', linestyle='-', linewidth=1.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.2)
ax_7.fill_between(years[year_cut:], psi_NHC_trends[6, year_cut-1:, 0]-psi_NHC_trends[6, year_cut-1:, 1], psi_NHC_trends[6, year_cut-1:, 0]+psi_NHC_trends[6, year_cut-1:, 1], facecolor='none', edgecolor='k', linewidth=0.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.8)
ax_7.axhline(c="k", zorder=-1)
ax_7.axvline(c="k", zorder=-1)
ax_7.legend(loc="upper right", framealpha=0.95).set_zorder(100)
ax_7.set_xlim([1999, 2025])
ax_7.set_ylim(-11, 11)
ax_7.set_xticks(np.linspace(2000, 2020, 5))
ax_7.set_xticks(np.linspace(2000, 2024, 25), minor=True)
ax_7.set_yticks(np.linspace(-11, 11, 3))
ax_7.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax_7.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax_8.plot(years[year_cut:], psi_NHC_trends[7, year_cut-1:, 0], color='k', linestyle='-', linewidth=1.5, marker='o', markersize=3, clip_on=False, zorder=10, label=data_type[7])
ax_8.fill_between(years[year_cut:], psi_NHC_trends[7, year_cut-1:, 0]-psi_NHC_trends[7, year_cut-1:, 1], psi_NHC_trends[7, year_cut-1:, 0]+psi_NHC_trends[7, year_cut-1:, 1], facecolor='k', linestyle='-', linewidth=1.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.2)
ax_8.fill_between(years[year_cut:], psi_NHC_trends[7, year_cut-1:, 0]-psi_NHC_trends[7, year_cut-1:, 1], psi_NHC_trends[7, year_cut-1:, 0]+psi_NHC_trends[7, year_cut-1:, 1], facecolor='none', edgecolor='k', linewidth=0.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.8)
ax_8.axhline(c="k", zorder=-1)
ax_8.axvline(c="k", zorder=-1)
ax_8.legend(loc="upper right", framealpha=0.95).set_zorder(100)
ax_8.set_xlim([1999, 2025])
ax_8.set_ylim(-11, 11)
ax_8.set_xticks(np.linspace(2000, 2020, 5))
ax_8.set_xticks(np.linspace(2000, 2024, 25), minor=True)
ax_8.set_yticks(np.linspace(-11, 11, 3))
ax_8.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax_8.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax_9.plot(years[year_cut:-1], psi_NHC_trends[8, year_cut-1:-1, 0], color='k', linestyle='-', linewidth=1.5, marker='o', markersize=3, clip_on=False, zorder=10, label=data_type[8])
ax_9.fill_between(years[year_cut:-1], psi_NHC_trends[8, year_cut-1:-1, 0]-psi_NHC_trends[8, year_cut-1:-1, 1], psi_NHC_trends[8, year_cut-1:-1, 0]+psi_NHC_trends[8, year_cut-1:-1, 1], facecolor='k', linestyle='-', linewidth=1.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.2)
ax_9.fill_between(years[year_cut:-1], psi_NHC_trends[8, year_cut-1:-1, 0]-psi_NHC_trends[8, year_cut-1:-1, 1], psi_NHC_trends[8, year_cut-1:-1, 0]+psi_NHC_trends[8, year_cut-1:-1, 1], facecolor='none', edgecolor='k', linewidth=0.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.8)
ax_9.axhline(c="k", zorder=-1)
ax_9.axvline(c="k", zorder=-1)
ax_9.legend(loc="upper right", framealpha=0.95).set_zorder(100)
ax_9.set_xlim([1999, 2025])
ax_9.set_ylim(-11, 11)
ax_9.set_xticks(np.linspace(2000, 2020, 5))
ax_9.set_xticks(np.linspace(2000, 2024, 25), minor=True)
ax_9.set_yticks(np.linspace(-11, 11, 3))
ax_9.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax_9.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax_10.plot(years[year_cut:], psi_NHC_trends[9, year_cut-1:, 0], color='k', linestyle='-', linewidth=1.5, marker='o', markersize=3, clip_on=False, zorder=10, label=data_type[9])
ax_10.fill_between(years[year_cut:], psi_NHC_trends[9, year_cut-1:, 0]-psi_NHC_trends[9, year_cut-1:, 1], psi_NHC_trends[9, year_cut-1:, 0]+psi_NHC_trends[9, year_cut-1:, 1], facecolor='k', linestyle='-', linewidth=1.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.2)
ax_10.fill_between(years[year_cut:], psi_NHC_trends[9, year_cut-1:, 0]-psi_NHC_trends[9, year_cut-1:, 1], psi_NHC_trends[9, year_cut-1:, 0]+psi_NHC_trends[9, year_cut-1:, 1], facecolor='none', edgecolor='k', linewidth=0.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.8)
ax_10.axhline(c="k", zorder=-1)
ax_10.axvline(c="k", zorder=-1)
ax_10.legend(loc="upper right", framealpha=0.95).set_zorder(100)
ax_10.set_xlim([1999, 2025])
ax_10.set_ylim(-11, 11)
ax_10.set_xticks(np.linspace(2000, 2020, 5))
ax_10.set_xticks(np.linspace(2000, 2024, 25), minor=True)
ax_10.set_yticks(np.linspace(-11, 11, 3))
ax_10.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax_10.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax_11.plot(years[year_cut:-9], psi_NHC_trends[10, year_cut-1:-9, 0], color='k', linestyle='-', linewidth=1.5, marker='o', markersize=3, clip_on=False, zorder=10, label=data_type[10])
ax_11.fill_between(years[year_cut:-9], psi_NHC_trends[10, year_cut-1:-9, 0]-psi_NHC_trends[10, year_cut-1:-9, 1], psi_NHC_trends[10, year_cut-1:-9, 0]+psi_NHC_trends[10, year_cut-1:-9, 1], facecolor='k', linestyle='-', linewidth=1.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.2)
ax_11.fill_between(years[year_cut:-9], psi_NHC_trends[10, year_cut-1:-9, 0]-psi_NHC_trends[10, year_cut-1:-9, 1], psi_NHC_trends[10, year_cut-1:-9, 0]+psi_NHC_trends[10, year_cut-1:-9, 1], facecolor='none', edgecolor='k', linewidth=0.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.8)
ax_11.axhline(c="k", zorder=-1)
ax_11.axvline(c="k", zorder=-1)
ax_11.legend(loc="upper right", framealpha=0.95).set_zorder(100)
ax_11.set_xlim([1999, 2025])
ax_11.set_ylim(-11, 11)
ax_11.set_xticks(np.linspace(2000, 2020, 5))
ax_11.set_xticks(np.linspace(2000, 2024, 25), minor=True)
ax_11.set_yticks(np.linspace(-11, 11, 3))
ax_11.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax_11.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
axis_x = "Trend end year"
axis_y = r"Trend of $\overline{\tilde\psi}$ [10$^8$ kg/s/year]"
#ax_12.set_xticks([])
#ax_12.set_yticks([])
#ax_12.set_axis_off()
ax_6.set_xlabel(axis_x)
ax_12.set_xlabel(axis_x)
#fig.supxlabel(axis_x)
fig.supylabel(axis_y)
#fig.delaxes(ax_12)
#ax.set_xlim([1989, 2023])
#ax.set_xticks(np.linspace(1990, 2020, 7))
#ax.set_xticks(np.linspace(1980, 2024, 43), minor=True)
#ax.set_ylim(-10, 10)
#ax.set_yticks(np.linspace(-10, 10, 11))
#ax.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
fig.subplots_adjust(top=0.925, bottom=0.05, left=0.1, right=0.95, wspace=0.2, hspace=0.35)
#fig.tight_layout()
fig.savefig(directory_name+"/streamfunction_analysis_observations_trend_1980_2024_NHC_reconstructed_original_space_modified_extra_"+reanalysis_mapping+"_mod.pdf", dpi=300)
title = r"Trend of $\overline{\tilde\psi}$, NHC"
fig.suptitle(title, fontsize=28)
fig.subplots_adjust(top=0.925, bottom=0.05, left=0.1, right=0.95, wspace=0.2, hspace=0.35)
#fig.tight_layout()
fig.savefig(directory_name+"/streamfunction_analysis_observations_trend_1980_2024_NHC_reconstructed_original_space_modified_extra_"+reanalysis_mapping+".pdf", dpi=300)

year_cut = 10

fig = plt.figure(figsize=(6 * 3 * 0.85, 4 * 5.5 * 0.85))
ax_1 = fig.add_subplot(6, 2, 1)
ax_2 = fig.add_subplot(6, 2, 3)
ax_3 = fig.add_subplot(6, 2, 5)
ax_4 = fig.add_subplot(6, 2, 7)
ax_5 = fig.add_subplot(6, 2, 9)
ax_6 = fig.add_subplot(6, 2, 11)
ax_7 = fig.add_subplot(6, 2, 2)
ax_8 = fig.add_subplot(6, 2, 4)
ax_9 = fig.add_subplot(6, 2, 6)
ax_10 = fig.add_subplot(6, 2, 8)
ax_11 = fig.add_subplot(6, 2, 10)
ax_12 = fig.add_subplot(6, 2, 12)
ax_1.plot(years[year_cut:], psi_NHC_trends[1, year_cut-1:, 0], color='k', linestyle='-', linewidth=1.5, marker='o', markersize=3, clip_on=False, zorder=10, label=data_type[1])
ax_1.fill_between(years[year_cut:], psi_NHC_trends[1, year_cut-1:, 0]-psi_NHC_trends[1, year_cut-1:, 1], psi_NHC_trends[1, year_cut-1:, 0]+psi_NHC_trends[1, year_cut-1:, 1], facecolor='k', linestyle='-', linewidth=1.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.2)
ax_1.fill_between(years[year_cut:], psi_NHC_trends[1, year_cut-1:, 0]-psi_NHC_trends[1, year_cut-1:, 1], psi_NHC_trends[1, year_cut-1:, 0]+psi_NHC_trends[1, year_cut-1:, 1], facecolor='none', edgecolor='k', linewidth=0.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.8)
ax_1.axhline(c="k", zorder=-1)
ax_1.axvline(c="k", zorder=-1)
ax_1.legend(loc="upper right", framealpha=0.95).set_zorder(100)
ax_1.set_xlim([1989, 2025])
ax_1.set_ylim(-11, 11)
ax_1.set_xticks(np.linspace(1990, 2020, 7))
ax_1.set_xticks(np.linspace(1990, 2024, 35), minor=True)
ax_1.set_yticks(np.linspace(-11, 11, 3))
ax_1.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax_1.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax_2.plot(years[year_cut:], psi_NHC_trends[2, year_cut-1:, 0], color='k', linestyle='-', linewidth=1.5, marker='o', markersize=3, clip_on=False, zorder=10, label=data_type[2])
ax_2.fill_between(years[year_cut:], psi_NHC_trends[2, year_cut-1:, 0]-psi_NHC_trends[2, year_cut-1:, 1], psi_NHC_trends[2, year_cut-1:, 0]+psi_NHC_trends[2, year_cut-1:, 1], facecolor='k', linestyle='-', linewidth=1.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.2)
ax_2.fill_between(years[year_cut:], psi_NHC_trends[2, year_cut-1:, 0]-psi_NHC_trends[2, year_cut-1:, 1], psi_NHC_trends[2, year_cut-1:, 0]+psi_NHC_trends[2, year_cut-1:, 1], facecolor='none', edgecolor='k', linewidth=0.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.8)
ax_2.axhline(c="k", zorder=-1)
ax_2.axvline(c="k", zorder=-1)
ax_2.legend(loc="upper right", framealpha=0.95).set_zorder(100)
ax_2.set_xlim([1989, 2025])
ax_2.set_ylim(-11, 11)
ax_2.set_xticks(np.linspace(1990, 2020, 7))
ax_2.set_xticks(np.linspace(1990, 2024, 35), minor=True)
ax_2.set_yticks(np.linspace(-11, 11, 3))
ax_2.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax_2.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax_3.plot(years[year_cut:-1], psi_NHC_trends[3, year_cut-1:-1, 0], color='k', linestyle='-', linewidth=1.5, marker='o', markersize=3, clip_on=False, zorder=10, label=data_type[3])
ax_3.fill_between(years[year_cut:-1], psi_NHC_trends[3, year_cut-1:-1, 0]-psi_NHC_trends[3, year_cut-1:-1, 1], psi_NHC_trends[3, year_cut-1:-1, 0]+psi_NHC_trends[3, year_cut-1:-1, 1], facecolor='k', linestyle='-', linewidth=1.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.2)
ax_3.fill_between(years[year_cut:-1], psi_NHC_trends[3, year_cut-1:-1, 0]-psi_NHC_trends[3, year_cut-1:-1, 1], psi_NHC_trends[3, year_cut-1:-1, 0]+psi_NHC_trends[3, year_cut-1:-1, 1], facecolor='none', edgecolor='k', linewidth=0.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.8)
ax_3.axhline(c="k", zorder=-1)
ax_3.axvline(c="k", zorder=-1)
ax_3.legend(loc="upper right", framealpha=0.95).set_zorder(100)
ax_3.set_xlim([1989, 2025])
ax_3.set_ylim(-11, 11)
ax_3.set_xticks(np.linspace(1990, 2020, 7))
ax_3.set_xticks(np.linspace(1990, 2024, 35), minor=True)
ax_3.set_yticks(np.linspace(-11, 11, 3))
ax_3.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax_3.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax_4.plot(years[year_cut:], psi_NHC_trends[4, year_cut-1:, 0], color='k', linestyle='-', linewidth=1.5, marker='o', markersize=3, clip_on=False, zorder=10, label=data_type[4])
ax_4.fill_between(years[year_cut:], psi_NHC_trends[4, year_cut-1:, 0]-psi_NHC_trends[4, year_cut-1:, 1], psi_NHC_trends[4, year_cut-1:, 0]+psi_NHC_trends[4, year_cut-1:, 1], facecolor='k', linestyle='-', linewidth=1.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.2)
ax_4.fill_between(years[year_cut:], psi_NHC_trends[4, year_cut-1:, 0]-psi_NHC_trends[4, year_cut-1:, 1], psi_NHC_trends[4, year_cut-1:, 0]+psi_NHC_trends[4, year_cut-1:, 1], facecolor='none', edgecolor='k', linewidth=0.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.8)
ax_4.axhline(c="k", zorder=-1)
ax_4.axvline(c="k", zorder=-1)
ax_4.legend(loc="upper right", framealpha=0.95).set_zorder(100)
ax_4.set_xlim([1989, 2025])
ax_4.set_ylim(-11, 11)
ax_4.set_xticks(np.linspace(1990, 2020, 7))
ax_4.set_xticks(np.linspace(1990, 2024, 35), minor=True)
ax_4.set_yticks(np.linspace(-11, 11, 3))
ax_4.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax_4.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax_5.plot(years[year_cut:-9], psi_NHC_trends[5, year_cut-1:-9, 0], color='k', linestyle='-', linewidth=1.5, marker='o', markersize=3, clip_on=False, zorder=10, label=data_type[5])
ax_5.fill_between(years[year_cut:-9], psi_NHC_trends[5, year_cut-1:-9, 0]-psi_NHC_trends[5, year_cut-1:-9, 1], psi_NHC_trends[5, year_cut-1:-9, 0]+psi_NHC_trends[5, year_cut-1:-9, 1], facecolor='k', linestyle='-', linewidth=1.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.2)
ax_5.fill_between(years[year_cut:-9], psi_NHC_trends[5, year_cut-1:-9, 0]-psi_NHC_trends[5, year_cut-1:-9, 1], psi_NHC_trends[5, year_cut-1:-9, 0]+psi_NHC_trends[5, year_cut-1:-9, 1], facecolor='none', edgecolor='k', linewidth=0.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.8)
ax_5.axhline(c="k", zorder=-1)
ax_5.axvline(c="k", zorder=-1)
ax_5.legend(loc="upper right", framealpha=0.95).set_zorder(100)
ax_5.set_xlim([1989, 2025])
ax_5.set_ylim(-11, 11)
ax_5.set_xticks(np.linspace(1990, 2020, 7))
ax_5.set_xticks(np.linspace(1990, 2024, 35), minor=True)
ax_5.set_yticks(np.linspace(-11, 11, 3))
ax_5.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax_5.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax_6.plot(years[year_cut:], psi_NHC_trends[0, year_cut-1:, 0], color='k', linestyle='-', linewidth=1.5, marker='o', markersize=3, clip_on=False, zorder=10, label='observations')#data_type[0])
ax_6.fill_between(years[year_cut:], psi_NHC_trends[0, year_cut-1:, 0]-psi_NHC_trends[0, year_cut-1:, 1], psi_NHC_trends[0, year_cut-1:, 0]+psi_NHC_trends[0, year_cut-1:, 1], facecolor='k', linestyle='-', linewidth=1.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.2)
ax_6.fill_between(years[year_cut:], psi_NHC_trends[0, year_cut-1:, 0]-psi_NHC_trends[0, year_cut-1:, 1], psi_NHC_trends[0, year_cut-1:, 0]+psi_NHC_trends[0, year_cut-1:, 1], facecolor='none', edgecolor='k', linewidth=0.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.8)
ax_6.axhline(c="k", zorder=-1)
ax_6.axvline(c="k", zorder=-1)
ax_6.legend(loc="upper right", framealpha=0.95).set_zorder(100)
ax_6.set_xlim([1989, 2025])
ax_6.set_ylim(-11, 11)
ax_6.set_xticks(np.linspace(1990, 2020, 7))
ax_6.set_xticks(np.linspace(1990, 2024, 35), minor=True)
ax_6.set_yticks(np.linspace(-11, 11, 3))
ax_6.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax_6.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax_7.plot(years[year_cut:], psi_NHC_trends[6, year_cut-1:, 0], color='k', linestyle='-', linewidth=1.5, marker='o', markersize=3, clip_on=False, zorder=10, label=data_type[6])
ax_7.fill_between(years[year_cut:], psi_NHC_trends[6, year_cut-1:, 0]-psi_NHC_trends[6, year_cut-1:, 1], psi_NHC_trends[6, year_cut-1:, 0]+psi_NHC_trends[6, year_cut-1:, 1], facecolor='k', linestyle='-', linewidth=1.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.2)
ax_7.fill_between(years[year_cut:], psi_NHC_trends[6, year_cut-1:, 0]-psi_NHC_trends[6, year_cut-1:, 1], psi_NHC_trends[6, year_cut-1:, 0]+psi_NHC_trends[6, year_cut-1:, 1], facecolor='none', edgecolor='k', linewidth=0.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.8)
ax_7.axhline(c="k", zorder=-1)
ax_7.axvline(c="k", zorder=-1)
ax_7.legend(loc="upper right", framealpha=0.95).set_zorder(100)
ax_7.set_xlim([1989, 2025])
ax_7.set_ylim(-11, 11)
ax_7.set_xticks(np.linspace(1990, 2020, 7))
ax_7.set_xticks(np.linspace(1990, 2024, 35), minor=True)
ax_7.set_yticks(np.linspace(-11, 11, 3))
ax_7.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax_7.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax_8.plot(years[year_cut:], psi_NHC_trends[7, year_cut-1:, 0], color='k', linestyle='-', linewidth=1.5, marker='o', markersize=3, clip_on=False, zorder=10, label=data_type[7])
ax_8.fill_between(years[year_cut:], psi_NHC_trends[7, year_cut-1:, 0]-psi_NHC_trends[7, year_cut-1:, 1], psi_NHC_trends[7, year_cut-1:, 0]+psi_NHC_trends[7, year_cut-1:, 1], facecolor='k', linestyle='-', linewidth=1.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.2)
ax_8.fill_between(years[year_cut:], psi_NHC_trends[7, year_cut-1:, 0]-psi_NHC_trends[7, year_cut-1:, 1], psi_NHC_trends[7, year_cut-1:, 0]+psi_NHC_trends[7, year_cut-1:, 1], facecolor='none', edgecolor='k', linewidth=0.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.8)
ax_8.axhline(c="k", zorder=-1)
ax_8.axvline(c="k", zorder=-1)
ax_8.legend(loc="upper right", framealpha=0.95).set_zorder(100)
ax_8.set_xlim([1989, 2025])
ax_8.set_ylim(-11, 11)
ax_8.set_xticks(np.linspace(1990, 2020, 7))
ax_8.set_xticks(np.linspace(1990, 2024, 35), minor=True)
ax_8.set_yticks(np.linspace(-11, 11, 3))
ax_8.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax_8.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax_9.plot(years[year_cut:-1], psi_NHC_trends[8, year_cut-1:-1, 0], color='k', linestyle='-', linewidth=1.5, marker='o', markersize=3, clip_on=False, zorder=10, label=data_type[8])
ax_9.fill_between(years[year_cut:-1], psi_NHC_trends[8, year_cut-1:-1, 0]-psi_NHC_trends[8, year_cut-1:-1, 1], psi_NHC_trends[8, year_cut-1:-1, 0]+psi_NHC_trends[8, year_cut-1:-1, 1], facecolor='k', linestyle='-', linewidth=1.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.2)
ax_9.fill_between(years[year_cut:-1], psi_NHC_trends[8, year_cut-1:-1, 0]-psi_NHC_trends[8, year_cut-1:-1, 1], psi_NHC_trends[8, year_cut-1:-1, 0]+psi_NHC_trends[8, year_cut-1:-1, 1], facecolor='none', edgecolor='k', linewidth=0.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.8)
ax_9.axhline(c="k", zorder=-1)
ax_9.axvline(c="k", zorder=-1)
ax_9.legend(loc="upper right", framealpha=0.95).set_zorder(100)
ax_9.set_xlim([1989, 2025])
ax_9.set_ylim(-11, 11)
ax_9.set_xticks(np.linspace(1990, 2020, 7))
ax_9.set_xticks(np.linspace(1990, 2024, 35), minor=True)
ax_9.set_yticks(np.linspace(-11, 11, 3))
ax_9.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax_9.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax_10.plot(years[year_cut:], psi_NHC_trends[9, year_cut-1:, 0], color='k', linestyle='-', linewidth=1.5, marker='o', markersize=3, clip_on=False, zorder=10, label=data_type[9])
ax_10.fill_between(years[year_cut:], psi_NHC_trends[9, year_cut-1:, 0]-psi_NHC_trends[9, year_cut-1:, 1], psi_NHC_trends[9, year_cut-1:, 0]+psi_NHC_trends[9, year_cut-1:, 1], facecolor='k', linestyle='-', linewidth=1.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.2)
ax_10.fill_between(years[year_cut:], psi_NHC_trends[9, year_cut-1:, 0]-psi_NHC_trends[9, year_cut-1:, 1], psi_NHC_trends[9, year_cut-1:, 0]+psi_NHC_trends[9, year_cut-1:, 1], facecolor='none', edgecolor='k', linewidth=0.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.8)
ax_10.axhline(c="k", zorder=-1)
ax_10.axvline(c="k", zorder=-1)
ax_10.legend(loc="upper right", framealpha=0.95).set_zorder(100)
ax_10.set_xlim([1989, 2025])
ax_10.set_ylim(-11, 11)
ax_10.set_xticks(np.linspace(1990, 2020, 7))
ax_10.set_xticks(np.linspace(1990, 2024, 35), minor=True)
ax_10.set_yticks(np.linspace(-11, 11, 3))
ax_10.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax_10.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax_11.plot(years[year_cut:-9], psi_NHC_trends[10, year_cut-1:-9, 0], color='k', linestyle='-', linewidth=1.5, marker='o', markersize=3, clip_on=False, zorder=10, label=data_type[10])
ax_11.fill_between(years[year_cut:-9], psi_NHC_trends[10, year_cut-1:-9, 0]-psi_NHC_trends[10, year_cut-1:-9, 1], psi_NHC_trends[10, year_cut-1:-9, 0]+psi_NHC_trends[10, year_cut-1:-9, 1], facecolor='k', linestyle='-', linewidth=1.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.2)
ax_11.fill_between(years[year_cut:-9], psi_NHC_trends[10, year_cut-1:-9, 0]-psi_NHC_trends[10, year_cut-1:-9, 1], psi_NHC_trends[10, year_cut-1:-9, 0]+psi_NHC_trends[10, year_cut-1:-9, 1], facecolor='none', edgecolor='k', linewidth=0.5, antialiased=True, capstyle='round', clip_on=False, zorder=10, alpha=0.8)
ax_11.axhline(c="k", zorder=-1)
ax_11.axvline(c="k", zorder=-1)
ax_11.legend(loc="upper right", framealpha=0.95).set_zorder(100)
ax_11.set_xlim([1989, 2025])
ax_11.set_ylim(-11, 11)
ax_11.set_xticks(np.linspace(1990, 2020, 7))
ax_11.set_xticks(np.linspace(1990, 2024, 35), minor=True)
ax_11.set_yticks(np.linspace(-11, 11, 3))
ax_11.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax_11.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
axis_x = "Trend end year"
axis_y = r"Trend of $\overline{\tilde\psi}$ [10$^8$ kg/s/year]"
#ax_12.set_xticks([])
#ax_12.set_yticks([])
#ax_12.set_axis_off()
ax_6.set_xlabel(axis_x)
ax_12.set_xlabel(axis_x)
#fig.supxlabel(axis_x)
fig.supylabel(axis_y)
#fig.delaxes(ax_12)
#ax.set_xlim([1989, 2023])
#ax.set_xticks(np.linspace(1990, 2020, 7))
#ax.set_xticks(np.linspace(1980, 2024, 43), minor=True)
#ax.set_ylim(-10, 10)
#ax.set_yticks(np.linspace(-10, 10, 11))
#ax.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
fig.subplots_adjust(top=0.925, bottom=0.05, left=0.1, right=0.95, wspace=0.2, hspace=0.35)
#fig.tight_layout()
fig.savefig(directory_name+"/streamfunction_analysis_observations_trend_1980_2024_NHC_reconstructed_original_space_modified_extra_1990_"+reanalysis_mapping+"_mod.pdf", dpi=300)
title = r"Trend of $\overline{\tilde\psi}$, NHC"
fig.suptitle(title, fontsize=28)
fig.subplots_adjust(top=0.925, bottom=0.05, left=0.1, right=0.95, wspace=0.2, hspace=0.35)
#fig.tight_layout()
fig.savefig(directory_name+"/streamfunction_analysis_observations_trend_1980_2024_NHC_reconstructed_original_space_modified_extra_1990_"+reanalysis_mapping+".pdf", dpi=300)

reanalysis = "ERA5"
reanalysis_name = "ERA5"
area = "global"

streamfunction_an_ERA5_original_averaged = np.mean(streamfunction_an_ERA5_original[:, :, :], axis=0)
streamfunction_ai_ERA5_original_averaged = np.mean(streamfunction_ai_ERA5_original[:, :, :], axis=0)

streamfunction_an_ERA5_original_averaged = streamfunction_an_ERA5_original_averaged/(10**11)
streamfunction_ai_ERA5_original_averaged = streamfunction_ai_ERA5_original_averaged/(10**11)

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
#plt_range = np.linspace(_min, _max, 11)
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
    
angle_constant = np.pi/180.
cos_lat, year_num = np.meshgrid(np.cos(angle_constant*np.array(unique_lats)[:]), years)

integral_ai_original = np.zeros((len(meridional_wind_ERA5_ai_1980_2024_original_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
streamfunction_ai_original = np.zeros((len(meridional_wind_ERA5_ai_1980_2024_original_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
integral_fg_original = np.zeros((len(meridional_wind_ERA5_fg_1980_2024_original_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
streamfunction_fg_original = np.zeros((len(meridional_wind_ERA5_fg_1980_2024_original_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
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
        integral_ai_original[:, k, :] = 0.5*meridional_wind_ERA5_ai_1980_2024_original_mod[:, k, :]*100*grid_levels_mod[k]
        streamfunction_ai_original[:, k, :] = constant*cos_lat*integral_ai_original[:, k, :]
        integral_fg_original[:, k, :] = 0.5*meridional_wind_ERA5_fg_1980_2024_original_mod[:, k, :]*100*grid_levels_mod[k]
        streamfunction_fg_original[:, k, :] = constant*cos_lat*integral_fg_original[:, k, :]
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
        integral_ai_original[:, k, :] = integral_ai_original[:, k-1, :] + 0.5*np.nansum(meridional_wind_ERA5_ai_1980_2024_original_mod[:, k-1:k+1, :], axis=1)*100*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
        streamfunction_ai_original[:, k, :] = constant*cos_lat*integral_ai_original[:, k, :]
        integral_fg_original[:, k, :] = integral_fg_original[:, k-1, :] + 0.5*np.nansum(meridional_wind_ERA5_fg_1980_2024_original_mod[:, k-1:k+1, :], axis=1)*100*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
        streamfunction_fg_original[:, k, :] = constant*cos_lat*integral_fg_original[:, k, :]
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

integral_ERA5_ai_original = np.zeros((len(meridional_wind_ERA5_ai_1980_2024_original_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
streamfunction_ERA5_ai_original = np.zeros((len(meridional_wind_ERA5_ai_1980_2024_original_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
integral_ERA5_fg_original = np.zeros((len(meridional_wind_ERA5_fg_1980_2024_original_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
streamfunction_ERA5_fg_original = np.zeros((len(meridional_wind_ERA5_fg_1980_2024_original_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
integral_ERA5_an_original = np.zeros((len(meridional_wind_ERA5_an_1980_2024_original_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
streamfunction_ERA5_an_original = np.zeros((len(meridional_wind_ERA5_an_1980_2024_original_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
integral_JRA3Q_an_original = np.zeros((len(meridional_wind_JRA3Q_an_1980_2024_original_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
streamfunction_JRA3Q_an_original = np.zeros((len(meridional_wind_JRA3Q_an_1980_2024_original_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
integral_JRA55_an_original = np.zeros((len(meridional_wind_JRA55_an_1980_2023_original_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
streamfunction_JRA55_an_original = np.zeros((len(meridional_wind_JRA55_an_1980_2023_original_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
integral_MERRA2_an_original = np.zeros((len(meridional_wind_MERRA2_an_1980_2024_original_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
streamfunction_MERRA2_an_original = np.zeros((len(meridional_wind_MERRA2_an_1980_2024_original_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
integral_NOAA_an_original = np.zeros((len(meridional_wind_NOAA_an_1980_2015_original_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
streamfunction_NOAA_an_original = np.zeros((len(meridional_wind_NOAA_an_1980_2015_original_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)

# integral_ERA5_an_reconstructed = np.zeros((len(meridional_wind_ERA5_an_1980_2024_reconstructed_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
# streamfunction_ERA5_an_reconstructed = np.zeros((len(meridional_wind_ERA5_an_1980_2024_reconstructed_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
# integral_ERA5_fg_reconstructed = np.zeros((len(meridional_wind_ERA5_fg_1980_2024_reconstructed_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
# streamfunction_ERA5_fg_reconstructed = np.zeros((len(meridional_wind_ERA5_fg_1980_2024_reconstructed_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
# integral_ERA5_fgdep_reconstructed = np.zeros((len(meridional_wind_ERA5_fgdep_1980_2024_reconstructed_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
# streamfunction_ERA5_fgdep_reconstructed = np.zeros((len(meridional_wind_ERA5_fgdep_1980_2024_reconstructed_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
# integral_ERA5_ai_reconstructed = np.zeros((len(meridional_wind_ERA5_ai_1980_2024_reconstructed_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
# streamfunction_ERA5_ai_reconstructed = np.zeros((len(meridional_wind_ERA5_ai_1980_2024_reconstructed_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
# integral_JRA3Q_an_reconstructed = np.zeros((len(meridional_wind_JRA3Q_an_1980_2024_reconstructed_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
# streamfunction_JRA3Q_an_reconstructed = np.zeros((len(meridional_wind_JRA3Q_an_1980_2024_reconstructed_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
# integral_JRA55_an_reconstructed = np.zeros((len(meridional_wind_JRA55_an_1980_2023_reconstructed_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
# streamfunction_JRA55_an_reconstructed = np.zeros((len(meridional_wind_JRA55_an_1980_2023_reconstructed_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
# integral_MERRA2_an_reconstructed = np.zeros((len(meridional_wind_MERRA2_an_1980_2024_reconstructed_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
# streamfunction_MERRA2_an_reconstructed = np.zeros((len(meridional_wind_MERRA2_an_1980_2024_reconstructed_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
# integral_NOAA_an_reconstructed = np.zeros((len(meridional_wind_NOAA_an_1980_2015_reconstructed_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
# streamfunction_NOAA_an_reconstructed = np.zeros((len(meridional_wind_NOAA_an_1980_2015_reconstructed_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
# integral_radiosondes_reconstructed = np.zeros((len(meridional_wind_radiosondes_1980_2024_reconstructed_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)
# streamfunction_radiosondes_reconstructed = np.zeros((len(meridional_wind_radiosondes_1980_2024_reconstructed_mod), len(grid_levels_mod), len(unique_lats)), dtype=np.float64)

cos_lat = np.cos(angle_constant*np.array(unique_lats)[:])

for m in range(len(years)):
    for k in range(len(grid_levels_mod)):
        if k == 0:
            integral_ERA5_ai_original[m, k, :] = 0.5*meridional_wind_ERA5_ai_1980_2024_original_mod[m, k, :]*100*grid_levels_mod[k]
            streamfunction_ERA5_ai_original[m, k, :] = constant*cos_lat*integral_ERA5_ai_original[m, k, :]
            integral_ERA5_fg_original[m, k, :] = 0.5*meridional_wind_ERA5_fg_1980_2024_original_mod[m, k, :]*100*grid_levels_mod[k]
            streamfunction_ERA5_fg_original[m, k, :] = constant*cos_lat*integral_ERA5_fg_original[m, k, :]
            integral_ERA5_an_original[m, k, :] = 0.5*meridional_wind_ERA5_an_1980_2024_original_mod[m, k, :]*100*grid_levels_mod[k]
            streamfunction_ERA5_an_original[m, k, :] = constant*cos_lat*integral_ERA5_an_original[m, k, :]
            integral_JRA3Q_an_original[m, k, :] = 0.5*meridional_wind_JRA3Q_an_1980_2024_original_mod[m, k, :]*100*grid_levels_mod[k]
            streamfunction_JRA3Q_an_original[m, k, :] = constant*cos_lat*integral_JRA3Q_an_original[m, k, :]
            if years[m] <= 2023:
                integral_JRA55_an_original[m, k, :] = 0.5*meridional_wind_JRA55_an_1980_2023_original_mod[m, k, :]*100*grid_levels_mod[k]
                streamfunction_JRA55_an_original[m, k, :] = constant*cos_lat*integral_JRA55_an_original[m, k, :]
            integral_MERRA2_an_original[m, k, :] = 0.5*meridional_wind_MERRA2_an_1980_2024_original_mod[m, k, :]*100*grid_levels_mod[k]
            streamfunction_MERRA2_an_original[m, k, :] = constant*cos_lat*integral_MERRA2_an_original[m, k, :]
            if years[m] <= 2015:
                integral_NOAA_an_original[m, k, :] = 0.5*meridional_wind_NOAA_an_1980_2015_original_mod[m, k, :]*100*grid_levels_mod[k]
                streamfunction_NOAA_an_original[m, k, :] = constant*cos_lat*integral_NOAA_an_original[m, k, :]
            
#             integral_ERA5_an_reconstructed[m, k, :] = 0.5*meridional_wind_ERA5_an_1980_2024_reconstructed_mod[m, k, :]*100*grid_levels_mod[k]
#             streamfunction_ERA5_an_reconstructed[m, k, :] = constant*cos_lat*integral_ERA5_an_reconstructed[m, k, :]
#             integral_ERA5_fg_reconstructed[m, k, :] = 0.5*meridional_wind_ERA5_fg_1980_2024_reconstructed_mod[m, k, :]*100*grid_levels_mod[k]
#             streamfunction_ERA5_fg_reconstructed[m, k, :] = constant*cos_lat*integral_ERA5_fg_reconstructed[m, k, :]
#             integral_ERA5_fgdep_reconstructed[m, k, :] = 0.5*meridional_wind_ERA5_fgdep_1980_2024_reconstructed_mod[m, k, :]*100*grid_levels_mod[k]
#             streamfunction_ERA5_fgdep_reconstructed[m, k, :] = constant*cos_lat*integral_ERA5_fgdep_reconstructed[m, k, :]
#             integral_ERA5_ai_reconstructed[m, k, :] = 0.5*meridional_wind_ERA5_ai_1980_2024_reconstructed_mod[m, k, :]*100*grid_levels_mod[k]
#             streamfunction_ERA5_ai_reconstructed[m, k, :] = constant*cos_lat*integral_ERA5_ai_reconstructed[m, k, :]
#             integral_JRA3Q_an_reconstructed[m, k, :] = 0.5*meridional_wind_JRA3Q_an_1980_2024_reconstructed_mod[m, k, :]*100*grid_levels_mod[k]
#             streamfunction_JRA3Q_an_reconstructed[m, k, :] = constant*cos_lat*integral_JRA3Q_an_reconstructed[m, k, :]
#             if years[m] <= 2023:
#                 integral_JRA55_an_reconstructed[m, k, :] = 0.5*meridional_wind_JRA55_an_1980_2023_reconstructed_mod[m, k, :]*100*grid_levels_mod[k]
#                 streamfunction_JRA55_an_reconstructed[m, k, :] = constant*cos_lat*integral_JRA55_an_reconstructed[m, k, :]
#             integral_MERRA2_an_reconstructed[m, k, :] = 0.5*meridional_wind_MERRA2_an_1980_2024_reconstructed_mod[m, k, :]*100*grid_levels_mod[k]
#             streamfunction_MERRA2_an_reconstructed[m, k, :] = constant*cos_lat*integral_MERRA2_an_reconstructed[m, k, :]
#             if years[m] <= 2015:
#                 integral_NOAA_an_reconstructed[m, k, :] = 0.5*meridional_wind_NOAA_an_1980_2015_reconstructed_mod[m, k, :]*100*grid_levels_mod[k]
#                 streamfunction_NOAA_an_reconstructed[m, k, :] = constant*cos_lat*integral_NOAA_an_reconstructed[m, k, :]
#             integral_radiosondes_reconstructed[m, k, :] = 0.5*meridional_wind_radiosondes_1980_2024_reconstructed_mod[m, k, :]*100*grid_levels_mod[k]
#             streamfunction_radiosondes_reconstructed[m, k, :] = constant*cos_lat*integral_radiosondes_reconstructed[m, k, :]
        else:
            integral_ERA5_ai_original[m, k, :] = integral_ERA5_ai_original[m, k-1, :] + 0.5*np.nansum(meridional_wind_ERA5_ai_1980_2024_original_mod[m, k-1:k+1, :], axis=0)*100*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
            streamfunction_ERA5_ai_original[m, k, :] = constant*cos_lat*integral_ERA5_ai_original[m, k, :]
            integral_ERA5_fg_original[m, k, :] = integral_ERA5_fg_original[m, k-1, :] + 0.5*np.nansum(meridional_wind_ERA5_fg_1980_2024_original_mod[m, k-1:k+1, :], axis=0)*100*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
            streamfunction_ERA5_fg_original[m, k, :] = constant*cos_lat*integral_ERA5_fg_original[m, k, :]
            integral_ERA5_an_original[m, k, :] = integral_ERA5_an_original[m, k-1, :] + 0.5*np.nansum(meridional_wind_ERA5_an_1980_2024_original_mod[m, k-1:k+1, :], axis=0)*100*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
            streamfunction_ERA5_an_original[m, k, :] = constant*cos_lat*integral_ERA5_an_original[m, k, :]
            integral_JRA3Q_an_original[m, k, :] = integral_JRA3Q_an_original[m, k-1, :] + 0.5*np.nansum(meridional_wind_JRA3Q_an_1980_2024_original_mod[m, k-1:k+1, :], axis=0)*100*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
            streamfunction_JRA3Q_an_original[m, k, :] = constant*cos_lat*integral_JRA3Q_an_original[m, k, :]
            if years[m] <= 2023:
                integral_JRA55_an_original[m, k, :] = integral_JRA55_an_original[m, k-1, :] + 0.5*np.nansum(meridional_wind_JRA55_an_1980_2023_original_mod[m, k-1:k+1, :], axis=0)*100*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
                streamfunction_JRA55_an_original[m, k, :] = constant*cos_lat*integral_JRA55_an_original[m, k, :]
            integral_MERRA2_an_original[m, k, :] = integral_MERRA2_an_original[m, k-1, :] + 0.5*np.nansum(meridional_wind_MERRA2_an_1980_2024_original_mod[m, k-1:k+1, :], axis=0)*100*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
            streamfunction_MERRA2_an_original[m, k, :] = constant*cos_lat*integral_MERRA2_an_original[m, k, :]
            if years[m] <= 2015:
                integral_NOAA_an_original[m, k, :] = integral_NOAA_an_original[m, k-1, :] + 0.5*np.nansum(meridional_wind_NOAA_an_1980_2015_original_mod[m, k-1:k+1, :], axis=0)*100*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
                streamfunction_NOAA_an_original[m, k, :] = constant*cos_lat*integral_NOAA_an_original[m, k, :]
            
#             integral_ERA5_an_reconstructed[m, k, :] = integral_ERA5_an_reconstructed[m, k-1, :] + 0.5*np.nansum(meridional_wind_ERA5_an_1980_2024_reconstructed_mod[m, k-1:k+1, :], axis=0)*100*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
#             streamfunction_ERA5_an_reconstructed[m, k, :] = constant*cos_lat*integral_ERA5_an_reconstructed[m, k, :]
#             integral_ERA5_fg_reconstructed[m, k, :] = integral_ERA5_fg_reconstructed[m, k-1, :] + 0.5*np.nansum(meridional_wind_ERA5_fg_1980_2024_reconstructed_mod[m, k-1:k+1, :], axis=0)*100*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
#             streamfunction_ERA5_fg_reconstructed[m, k, :] = constant*cos_lat*integral_ERA5_fg_reconstructed[m, k, :]
#             integral_ERA5_fgdep_reconstructed[m, k, :] = integral_ERA5_fgdep_reconstructed[m, k-1, :] + 0.5*np.nansum(meridional_wind_ERA5_fgdep_1980_2024_reconstructed_mod[m, k-1:k+1, :], axis=0)*100*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
#             streamfunction_ERA5_fgdep_reconstructed[m, k, :] = constant*cos_lat*integral_ERA5_fgdep_reconstructed[m, k, :]
#             integral_ERA5_ai_reconstructed[m, k, :] = integral_ERA5_ai_reconstructed[m, k-1, :] + 0.5*np.nansum(meridional_wind_ERA5_ai_1980_2024_reconstructed_mod[m, k-1:k+1, :], axis=0)*100*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
#             streamfunction_ERA5_ai_reconstructed[m, k, :] = constant*cos_lat*integral_ERA5_ai_reconstructed[m, k, :]
#             integral_JRA3Q_an_reconstructed[m, k, :] = integral_JRA3Q_an_reconstructed[m, k-1, :] + 0.5*np.nansum(meridional_wind_JRA3Q_an_1980_2024_reconstructed_mod[m, k-1:k+1, :], axis=0)*100*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
#             streamfunction_JRA3Q_an_reconstructed[m, k, :] = constant*cos_lat*integral_JRA3Q_an_reconstructed[m, k, :]
#             if years[m] <= 2023:
#                 integral_JRA55_an_reconstructed[m, k, :] = integral_JRA55_an_reconstructed[m, k-1, :] + 0.5*np.nansum(meridional_wind_JRA55_an_1980_2023_reconstructed_mod[m, k-1:k+1, :], axis=0)*100*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
#                 streamfunction_JRA55_an_reconstructed[m, k, :] = constant*cos_lat*integral_JRA55_an_reconstructed[m, k, :]
#             integral_MERRA2_an_reconstructed[m, k, :] = integral_MERRA2_an_reconstructed[m, k-1, :] + 0.5*np.nansum(meridional_wind_MERRA2_an_1980_2024_reconstructed_mod[m, k-1:k+1, :], axis=0)*100*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
#             streamfunction_MERRA2_an_reconstructed[m, k, :] = constant*cos_lat*integral_MERRA2_an_reconstructed[m, k, :]
#             if years[m] <= 2015:
#                 integral_NOAA_an_reconstructed[m, k, :] = integral_NOAA_an_reconstructed[m, k-1, :] + 0.5*np.nansum(meridional_wind_NOAA_an_1980_2015_reconstructed_mod[m, k-1:k+1, :], axis=0)*100*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
#                 streamfunction_NOAA_an_reconstructed[m, k, :] = constant*cos_lat*integral_NOAA_an_reconstructed[m, k, :]
#             integral_radiosondes_reconstructed[m, k, :] = integral_radiosondes_reconstructed[m, k-1, :] + 0.5*np.nansum(meridional_wind_radiosondes_1980_2024_reconstructed_mod[m, k-1:k+1, :], axis=0)*100*np.subtract(grid_levels_mod[k], grid_levels_mod[k-1])
#             streamfunction_radiosondes_reconstructed[m, k, :] = constant*cos_lat*integral_radiosondes_reconstructed[m, k, :]

streamfunction_NHC_average_ERA5_ai_original = np.zeros(len(years), dtype=np.float32)
streamfunction_NHC_average_ERA5_fg_original = np.zeros(len(years), dtype=np.float32)
streamfunction_NHC_average_ERA5_an_original = np.zeros(len(years), dtype=np.float32)
streamfunction_NHC_average_JRA3Q_an_original = np.zeros(len(years), dtype=np.float32)
streamfunction_NHC_average_JRA55_an_original = np.zeros(len(years)-1, dtype=np.float32)
streamfunction_NHC_average_MERRA2_an_original = np.zeros(len(years), dtype=np.float32)
streamfunction_NHC_average_NOAA_an_original = np.zeros(len(years)-9, dtype=np.float32)

# streamfunction_NHC_average_ERA5_an_reconstructed = np.zeros(len(years), dtype=np.float32)
# streamfunction_NHC_average_ERA5_fg_reconstructed = np.zeros(len(years), dtype=np.float32)
# streamfunction_NHC_average_ERA5_fgdep_reconstructed = np.zeros(len(years), dtype=np.float32)
# streamfunction_NHC_average_ERA5_ai_reconstructed = np.zeros(len(years), dtype=np.float32)
# streamfunction_NHC_average_JRA3Q_an_reconstructed = np.zeros(len(years), dtype=np.float32)
# streamfunction_NHC_average_JRA55_an_reconstructed = np.zeros(len(years)-1, dtype=np.float32)
# streamfunction_NHC_average_MERRA2_an_reconstructed = np.zeros(len(years), dtype=np.float32)
# streamfunction_NHC_average_NOAA_an_reconstructed = np.zeros(len(years)-9, dtype=np.float32)
# streamfunction_NHC_average_radiosondes_reconstructed = np.zeros(len(years), dtype=np.float32)
# streamfunction_NHC_average_radiosondes_2015_reconstructed = np.zeros(len(years)-9, dtype=np.float32)

for m in range(len(years)):
    sum_ERA5_ai_orig = 0
    sum_ERA5_fg_orig = 0
    sum_ERA5_an_orig = 0
    sum_JRA3Q_an_orig = 0
    sum_JRA55_an_orig = 0
    sum_MERRA2_an_orig = 0
    sum_NOAA_an_orig = 0
    
#     sum_ERA5_an_recon = 0
#     sum_ERA5_fg_recon = 0
#     sum_ERA5_fgdep_recon = 0
#     sum_ERA5_ai_recon = 0
#     sum_JRA3Q_an_recon = 0
#     sum_JRA55_an_recon = 0
#     sum_MERRA2_an_recon = 0
#     sum_NOAA_an_recon = 0
#     sum_radiosondes_recon = 0
    
    index_ERA5_ai_orig = 0
    index_ERA5_fg_orig = 0
    index_ERA5_an_orig = 0
    index_JRA3Q_an_orig = 0
    index_JRA55_an_orig = 0
    index_MERRA2_an_orig = 0
    index_NOAA_an_orig = 0
    
#     index_ERA5_an_recon = 0
#     index_ERA5_fg_recon = 0
#     index_ERA5_fgdep_recon = 0
#     index_ERA5_ai_recon = 0
#     index_JRA3Q_an_recon = 0
#     index_JRA55_an_recon = 0
#     index_MERRA2_an_recon = 0
#     index_NOAA_an_recon = 0
#     index_radiosondes_recon = 0
    
    for k in range(len(grid_levels_mod)):
        if grid_levels_mod[k] >= 100. and grid_levels_mod[k] % 50 == 0:
            sum_ERA5_ai_orig = sum_ERA5_ai_orig + sum([streamfunction_ERA5_ai_original[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_ERA5_ai_original[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
            index_ERA5_ai_orig = index_ERA5_ai_orig + len([streamfunction_ERA5_ai_original[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_ERA5_ai_original[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
            sum_ERA5_fg_orig = sum_ERA5_fg_orig + sum([streamfunction_ERA5_fg_original[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_ERA5_fg_original[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
            index_ERA5_fg_orig = index_ERA5_fg_orig + len([streamfunction_ERA5_fg_original[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_ERA5_fg_original[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
            sum_ERA5_an_orig = sum_ERA5_an_orig + sum([streamfunction_ERA5_an_original[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_ERA5_an_original[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
            index_ERA5_an_orig = index_ERA5_an_orig + len([streamfunction_ERA5_an_original[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_ERA5_an_original[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
            sum_JRA3Q_an_orig = sum_JRA3Q_an_orig + sum([streamfunction_JRA3Q_an_original[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_JRA3Q_an_original[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
            index_JRA3Q_an_orig = index_JRA3Q_an_orig + len([streamfunction_JRA3Q_an_original[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_JRA3Q_an_original[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
            if years[m] <= 2023:
                sum_JRA55_an_orig = sum_JRA55_an_orig + sum([streamfunction_JRA55_an_original[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_JRA55_an_original[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
                index_JRA55_an_orig = index_JRA55_an_orig + len([streamfunction_JRA55_an_original[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_JRA55_an_original[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
            sum_MERRA2_an_orig = sum_MERRA2_an_orig + sum([streamfunction_MERRA2_an_original[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_MERRA2_an_original[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
            index_MERRA2_an_orig = index_MERRA2_an_orig + len([streamfunction_MERRA2_an_original[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_MERRA2_an_original[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
            if years[m] <= 2015:
                sum_NOAA_an_orig = sum_NOAA_an_orig + sum([streamfunction_NOAA_an_original[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_NOAA_an_original[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
                index_NOAA_an_orig = index_NOAA_an_orig + len([streamfunction_NOAA_an_original[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_NOAA_an_original[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
            
#             sum_ERA5_an_recon = sum_ERA5_an_recon + sum([streamfunction_ERA5_an_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_ERA5_an_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
#             index_ERA5_an_recon = index_ERA5_an_recon + len([streamfunction_ERA5_an_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_ERA5_an_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
#             sum_ERA5_fg_recon = sum_ERA5_fg_recon + sum([streamfunction_ERA5_fg_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_ERA5_fg_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
#             index_ERA5_fg_recon = index_ERA5_fg_recon + len([streamfunction_ERA5_fg_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_ERA5_fg_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
#             sum_ERA5_fgdep_recon = sum_ERA5_fgdep_recon + sum([streamfunction_ERA5_fgdep_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_ERA5_fgdep_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
#             index_ERA5_fgdep_recon = index_ERA5_fgdep_recon + len([streamfunction_ERA5_fgdep_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_ERA5_fgdep_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
#             sum_ERA5_ai_recon = sum_ERA5_ai_recon + sum([streamfunction_ERA5_ai_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_ERA5_ai_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
#             index_ERA5_ai_recon = index_ERA5_ai_recon + len([streamfunction_ERA5_ai_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_ERA5_ai_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
#             sum_JRA3Q_an_recon = sum_JRA3Q_an_recon + sum([streamfunction_JRA3Q_an_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_JRA3Q_an_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
#             index_JRA3Q_an_recon = index_JRA3Q_an_recon + len([streamfunction_JRA3Q_an_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_JRA3Q_an_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
#             if years[m] <= 2023:
#                 sum_JRA55_an_recon = sum_JRA55_an_recon + sum([streamfunction_JRA55_an_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_JRA55_an_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
#                 index_JRA55_an_recon = index_JRA55_an_recon + len([streamfunction_JRA55_an_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_JRA55_an_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
#             sum_MERRA2_an_recon = sum_MERRA2_an_recon + sum([streamfunction_MERRA2_an_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_MERRA2_an_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
#             index_MERRA2_an_recon = index_MERRA2_an_recon + len([streamfunction_MERRA2_an_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_MERRA2_an_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
#             if years[m] <= 2015:
#                 sum_NOAA_an_recon = sum_NOAA_an_recon + sum([streamfunction_NOAA_an_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_NOAA_an_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
#                 index_NOAA_an_recon = index_NOAA_an_recon + len([streamfunction_NOAA_an_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_NOAA_an_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
#             sum_radiosondes_recon = sum_radiosondes_recon + sum([streamfunction_radiosondes_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_radiosondes_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
#             index_radiosondes_recon = index_radiosondes_recon + len([streamfunction_radiosondes_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_radiosondes_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45.])
            
    streamfunction_NHC_average_ERA5_ai_original[m] = sum_ERA5_ai_orig/index_ERA5_ai_orig
    streamfunction_NHC_average_ERA5_fg_original[m] = sum_ERA5_fg_orig/index_ERA5_fg_orig
    streamfunction_NHC_average_ERA5_an_original[m] = sum_ERA5_an_orig/index_ERA5_an_orig
    streamfunction_NHC_average_JRA3Q_an_original[m] = sum_JRA3Q_an_orig/index_JRA3Q_an_orig
    if years[m] <= 2023:
        streamfunction_NHC_average_JRA55_an_original[m] = sum_JRA55_an_orig/index_JRA55_an_orig
    streamfunction_NHC_average_MERRA2_an_original[m] = sum_MERRA2_an_orig/index_MERRA2_an_orig
    if years[m] <= 2015:
        streamfunction_NHC_average_NOAA_an_original[m] = sum_NOAA_an_orig/index_NOAA_an_orig
    
#     streamfunction_NHC_average_ERA5_an_reconstructed[m] = sum_ERA5_an_recon/index_ERA5_an_recon
#     streamfunction_NHC_average_ERA5_fg_reconstructed[m] = sum_ERA5_fg_recon/index_ERA5_fg_recon
#     streamfunction_NHC_average_ERA5_fgdep_reconstructed[m] = sum_ERA5_fgdep_recon/index_ERA5_fgdep_recon
#     streamfunction_NHC_average_ERA5_ai_reconstructed[m] = sum_ERA5_ai_recon/index_ERA5_ai_recon
#     streamfunction_NHC_average_JRA3Q_an_reconstructed[m] = sum_JRA3Q_an_recon/index_JRA3Q_an_recon
#     if years[m] <= 2023:
#         streamfunction_NHC_average_JRA55_an_reconstructed[m] = sum_JRA55_an_recon/index_JRA55_an_recon
#     streamfunction_NHC_average_MERRA2_an_reconstructed[m] = sum_MERRA2_an_recon/index_MERRA2_an_recon
#     if years[m] <= 2015:
#         streamfunction_NHC_average_NOAA_an_reconstructed[m] = sum_NOAA_an_recon/index_NOAA_an_recon
#     streamfunction_NHC_average_radiosondes_reconstructed[m] = sum_radiosondes_recon/index_radiosondes_recon

streamfunction_NHC_average_ERA5_ai_original = streamfunction_NHC_average_ERA5_ai_original/(10**11)
streamfunction_NHC_average_ERA5_fg_original = streamfunction_NHC_average_ERA5_fg_original/(10**11)
streamfunction_NHC_average_ERA5_an_original = streamfunction_NHC_average_ERA5_an_original/(10**11)
streamfunction_NHC_average_JRA3Q_an_original = streamfunction_NHC_average_JRA3Q_an_original/(10**11)
streamfunction_NHC_average_JRA55_an_original = streamfunction_NHC_average_JRA55_an_original/(10**11)
streamfunction_NHC_average_MERRA2_an_original = streamfunction_NHC_average_MERRA2_an_original/(10**11)
streamfunction_NHC_average_NOAA_an_original = streamfunction_NHC_average_NOAA_an_original/(10**11)

# streamfunction_NHC_average_ERA5_an_reconstructed = streamfunction_NHC_average_ERA5_an_reconstructed/(10**11)
# streamfunction_NHC_average_ERA5_fg_reconstructed = streamfunction_NHC_average_ERA5_fg_reconstructed/(10**11)
# streamfunction_NHC_average_ERA5_fgdep_reconstructed = streamfunction_NHC_average_ERA5_fgdep_reconstructed/(10**11)
# streamfunction_NHC_average_ERA5_ai_reconstructed = streamfunction_NHC_average_ERA5_ai_reconstructed/(10**11)
# streamfunction_NHC_average_JRA3Q_an_reconstructed = streamfunction_NHC_average_JRA3Q_an_reconstructed/(10**11)
# streamfunction_NHC_average_JRA55_an_reconstructed = streamfunction_NHC_average_JRA55_an_reconstructed/(10**11)
# streamfunction_NHC_average_MERRA2_an_reconstructed = streamfunction_NHC_average_MERRA2_an_reconstructed/(10**11)
# streamfunction_NHC_average_NOAA_an_reconstructed = streamfunction_NHC_average_NOAA_an_reconstructed/(10**11)
# streamfunction_NHC_average_radiosondes_reconstructed = streamfunction_NHC_average_radiosondes_reconstructed/(10**11)

plt.figure(figsize=fig_size_4)
sub_plot = plt.subplot()
_min = min(min(streamfunction_NHC_average_ERA5_an_original), min(streamfunction_NHC_average_JRA3Q_an_original), min(streamfunction_NHC_average_JRA55_an_original), min(streamfunction_NHC_average_MERRA2_an_original), min(streamfunction_NHC_average_NOAA_an_original))
_max = max(max(streamfunction_NHC_average_ERA5_an_original), max(streamfunction_NHC_average_JRA3Q_an_original), max(streamfunction_NHC_average_JRA55_an_original), max(streamfunction_NHC_average_MERRA2_an_original), max(streamfunction_NHC_average_NOAA_an_original))
print(_min, _max)
plt.plot(years[:-9], (streamfunction_NHC_average_NOAA_an_original-np.mean(streamfunction_NHC_average_NOAA_an_original))/np.std(streamfunction_NHC_average_NOAA_an_original), color='C2', linestyle=':', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='NOAA')
plt.plot(years, (streamfunction_NHC_average_MERRA2_an_original-np.mean(streamfunction_NHC_average_MERRA2_an_original))/np.std(streamfunction_NHC_average_MERRA2_an_original), color='C6', linestyle=':', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='MERRA-2')
plt.plot(years[:-1], (streamfunction_NHC_average_JRA55_an_original-np.mean(streamfunction_NHC_average_JRA55_an_original))/np.std(streamfunction_NHC_average_JRA55_an_original), color='C5', linestyle='--', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='JRA-55')
plt.plot(years, (streamfunction_NHC_average_JRA3Q_an_original-np.mean(streamfunction_NHC_average_JRA3Q_an_original))/np.std(streamfunction_NHC_average_JRA3Q_an_original), color='C3', linestyle='--', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='JRA-3Q')
plt.plot(years, (streamfunction_NHC_average_ERA5_an_original-np.mean(streamfunction_NHC_average_ERA5_an_original))/np.std(streamfunction_NHC_average_ERA5_an_original), color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='ERA5')
sub_plot.axhline(c="k", zorder=-1)
sub_plot.axvline(c="k", zorder=-1)
sub_plot.legend(ncol=3, loc="best", framealpha=0.95).set_zorder(100)
axis_x = "Year"
axis_y = r"Stand. time series of $\overline{\psi}$"
#axis_y = r"$\frac{\overline{\tilde\psi}(t) - \overline{\tilde\psi}_{1980-2024}}{\sigma_{\overline{\tilde\psi}(t)}}$"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim([1979, 2025])
sub_plot.set_xticks(np.linspace(1980, 2020, 9))
sub_plot.set_xticks(np.linspace(1980, 2024, 45), minor=True)
sub_plot.set_ylim(-3., 4.)
#sub_plot.set_ylim(_min, _max)
sub_plot.set_yticks(np.linspace(-3., 4., 8))
sub_plot.set_yticks(np.linspace(-3., 4., 15), minor=True)
#sub_plot.set_yticks(np.linspace(_min, _max, 11))
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_ERA5_analysis_observations_time_series_1980_2024_NHC_original_space_relative_average_mod.pdf", dpi=300)
title = r"$\frac{\overline{\psi}(t) - \overline{\psi}_{1980-2024}}{\sigma_{\overline{\psi}(t)}}$ from reanalyses, 1980-2024, NHC, original"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_ERA5_analysis_observations_time_series_1980_2024_NHC_original_space_relative_average.pdf", dpi=300)

# psi_NHC_trends_reconstructed = np.zeros((10, 2), dtype=np.float32)
psi_NHC_trends_original = np.zeros((7, 2), dtype=np.float32)

# slope, intercept, r_value, p_value, standard_error = stats.linregress(years, streamfunction_NHC_average_ERA5_an_reconstructed)
# psi_NHC_trends_reconstructed[0, 0] = (10**3)*slope
# psi_NHC_trends_reconstructed[0, 1] = (10**3)*standard_error
# slope, intercept, r_value, p_value, standard_error = stats.linregress(years, streamfunction_NHC_average_radiosondes_reconstructed)
# psi_NHC_trends_reconstructed[1, 0] = (10**3)*slope
# psi_NHC_trends_reconstructed[1, 1] = (10**3)*standard_error
# slope, intercept, r_value, p_value, standard_error = stats.linregress(years, streamfunction_NHC_average_ERA5_fg_reconstructed)
# psi_NHC_trends_reconstructed[2, 0] = (10**3)*slope
# psi_NHC_trends_reconstructed[2, 1] = (10**3)*standard_error
# slope, intercept, r_value, p_value, standard_error = stats.linregress(years, streamfunction_NHC_average_ERA5_fgdep_reconstructed)
# psi_NHC_trends_reconstructed[3, 0] = (10**3)*slope
# psi_NHC_trends_reconstructed[3, 1] = (10**3)*standard_error
# slope, intercept, r_value, p_value, standard_error = stats.linregress(years, streamfunction_NHC_average_ERA5_ai_reconstructed)
# psi_NHC_trends_reconstructed[4, 0] = (10**3)*slope
# psi_NHC_trends_reconstructed[4, 1] = (10**3)*standard_error
# slope, intercept, r_value, p_value, standard_error = stats.linregress(years, streamfunction_NHC_average_JRA3Q_an_reconstructed)
# psi_NHC_trends_reconstructed[5, 0] = (10**3)*slope
# psi_NHC_trends_reconstructed[5, 1] = (10**3)*standard_error
# slope, intercept, r_value, p_value, standard_error = stats.linregress(years[:-1], streamfunction_NHC_average_JRA55_an_reconstructed)
# psi_NHC_trends_reconstructed[6, 0] = (10**3)*slope
# psi_NHC_trends_reconstructed[6, 1] = (10**3)*standard_error
# slope, intercept, r_value, p_value, standard_error = stats.linregress(years, streamfunction_NHC_average_MERRA2_an_reconstructed)
# psi_NHC_trends_reconstructed[7, 0] = (10**3)*slope
# psi_NHC_trends_reconstructed[7, 1] = (10**3)*standard_error
# slope, intercept, r_value, p_value, standard_error = stats.linregress(years[:-9], streamfunction_NHC_average_NOAA_an_reconstructed)
# psi_NHC_trends_reconstructed[8, 0] = (10**3)*slope
# psi_NHC_trends_reconstructed[8, 1] = (10**3)*standard_error
# slope, intercept, r_value, p_value, standard_error = stats.linregress(years[:-9], streamfunction_NHC_average_radiosondes_reconstructed[:-9])
# psi_NHC_trends_reconstructed[9, 0] = (10**3)*slope
# psi_NHC_trends_reconstructed[9, 1] = (10**3)*standard_error

slope, intercept, r_value, p_value, standard_error = stats.linregress(years, streamfunction_NHC_average_ERA5_ai_original)
psi_NHC_trends_original[0, 0] = (10**3)*slope
psi_NHC_trends_original[0, 1] = (10**3)*standard_error
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, streamfunction_NHC_average_ERA5_fg_original)
psi_NHC_trends_original[1, 0] = (10**3)*slope
psi_NHC_trends_original[1, 1] = (10**3)*standard_error
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, streamfunction_NHC_average_ERA5_an_original)
psi_NHC_trends_original[2, 0] = (10**3)*slope
psi_NHC_trends_original[2, 1] = (10**3)*standard_error
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, streamfunction_NHC_average_JRA3Q_an_original)
psi_NHC_trends_original[3, 0] = (10**3)*slope
psi_NHC_trends_original[3, 1] = (10**3)*standard_error
slope, intercept, r_value, p_value, standard_error = stats.linregress(years[:-1], streamfunction_NHC_average_JRA55_an_original)
psi_NHC_trends_original[4, 0] = (10**3)*slope
psi_NHC_trends_original[4, 1] = (10**3)*standard_error
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, streamfunction_NHC_average_MERRA2_an_original)
psi_NHC_trends_original[5, 0] = (10**3)*slope
psi_NHC_trends_original[5, 1] = (10**3)*standard_error
slope, intercept, r_value, p_value, standard_error = stats.linregress(years[:-9], streamfunction_NHC_average_NOAA_an_original)
psi_NHC_trends_original[6, 0] = (10**3)*slope
psi_NHC_trends_original[6, 1] = (10**3)*standard_error

if extended_statistics == True:
    trends_psi_NHC_recon = np.zeros((len(good_reconstructions)+len(solid_reconstructions), 10), dtype=np.float32)
    trends_error_psi_NHC_recon = np.zeros((len(good_reconstructions)+len(solid_reconstructions), 10), dtype=np.float32)
    streamfunction_NHC_average_ERA5_an_reconstructed = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(years)), dtype=np.float32)
    streamfunction_NHC_average_JRA3Q_an_reconstructed = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(years)), dtype=np.float32)
    streamfunction_NHC_average_JRA55_an_reconstructed = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(years)-1), dtype=np.float32)
    streamfunction_NHC_average_MERRA2_an_reconstructed = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(years)), dtype=np.float32)
    streamfunction_NHC_average_NOAA_an_reconstructed = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(years)-9), dtype=np.float32)
    streamfunction_NHC_average_radiosondes_reconstructed = np.zeros((len(good_reconstructions)+len(solid_reconstructions), len(years)), dtype=np.float32)
else:
    trends_psi_NHC_recon = np.zeros((len(good_reconstructions), 10), dtype=np.float32)
    trends_error_psi_NHC_recon = np.zeros((len(good_reconstructions), 10), dtype=np.float32)
    streamfunction_NHC_average_ERA5_an_reconstructed = np.zeros((len(good_reconstructions), len(years)), dtype=np.float32)
    streamfunction_NHC_average_JRA3Q_an_reconstructed = np.zeros((len(good_reconstructions), len(years)), dtype=np.float32)
    streamfunction_NHC_average_JRA55_an_reconstructed = np.zeros((len(good_reconstructions), len(years)-1), dtype=np.float32)
    streamfunction_NHC_average_MERRA2_an_reconstructed = np.zeros((len(good_reconstructions), len(years)), dtype=np.float32)
    streamfunction_NHC_average_NOAA_an_reconstructed = np.zeros((len(good_reconstructions), len(years)-9), dtype=np.float32)
    streamfunction_NHC_average_radiosondes_reconstructed = np.zeros((len(good_reconstructions), len(years)), dtype=np.float32)

for rec in range(len(good_reconstructions)):
    print(good_reconstructions[rec])
    psi_NHC_trends_recon = np.load(source_versions+good_reconstructions[rec]+"/streamfunction_average_trends_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+good_reconstructions[rec]+".npy")
    psi_NHC_average_ERA5_an_reconstructed = np.load(source_versions+good_reconstructions[rec]+"/streamfunction_average_ERA5_analysis_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+good_reconstructions[rec]+".npy")
    psi_NHC_average_JRA3Q_an_reconstructed = np.load(source_versions+good_reconstructions[rec]+"/streamfunction_average_JRA3Q_analysis_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+good_reconstructions[rec]+".npy")
    psi_NHC_average_JRA55_an_reconstructed = np.load(source_versions+good_reconstructions[rec]+"/streamfunction_average_JRA55_analysis_1980_2023_NHC_reconstructed_"+reanalysis_mapping+"_v"+good_reconstructions[rec]+".npy")
    psi_NHC_average_MERRA2_an_reconstructed = np.load(source_versions+good_reconstructions[rec]+"/streamfunction_average_MERRA2_analysis_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+good_reconstructions[rec]+".npy")
    psi_NHC_average_NOAA_an_reconstructed = np.load(source_versions+good_reconstructions[rec]+"/streamfunction_average_NOAA_20CRv3_analysis_1980_2015_NHC_reconstructed_"+reanalysis_mapping+"_v"+good_reconstructions[rec]+".npy")
    psi_NHC_average_radiosondes_reconstructed = np.load(source_versions+good_reconstructions[rec]+"/streamfunction_average_radiosondes_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+good_reconstructions[rec]+".npy")

    trends_psi_NHC_recon[rec, :] = psi_NHC_trends_recon[:, 0]
    trends_error_psi_NHC_recon[rec, :] = psi_NHC_trends_recon[:, 1]
    streamfunction_NHC_average_ERA5_an_reconstructed[rec, :] = psi_NHC_average_ERA5_an_reconstructed
    streamfunction_NHC_average_JRA3Q_an_reconstructed[rec, :] = psi_NHC_average_JRA3Q_an_reconstructed
    streamfunction_NHC_average_JRA55_an_reconstructed[rec, :] = psi_NHC_average_JRA55_an_reconstructed
    streamfunction_NHC_average_MERRA2_an_reconstructed[rec, :] = psi_NHC_average_MERRA2_an_reconstructed
    streamfunction_NHC_average_NOAA_an_reconstructed[rec, :] = psi_NHC_average_NOAA_an_reconstructed
    streamfunction_NHC_average_radiosondes_reconstructed[rec, :] = psi_NHC_average_radiosondes_reconstructed

if extended_statistics == True:
    for rec in range(len(solid_reconstructions)):
        print(solid_reconstructions[rec])
        psi_NHC_trends_recon = np.load(source_versions+solid_reconstructions[rec]+"/streamfunction_average_trends_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+solid_reconstructions[rec]+".npy")
        psi_NHC_average_ERA5_an_reconstructed = np.load(source_versions+solid_reconstructions[rec]+"/streamfunction_average_ERA5_analysis_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+solid_reconstructions[rec]+".npy")
        psi_NHC_average_JRA3Q_an_reconstructed = np.load(source_versions+solid_reconstructions[rec]+"/streamfunction_average_JRA3Q_analysis_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+solid_reconstructions[rec]+".npy")
        psi_NHC_average_JRA55_an_reconstructed = np.load(source_versions+solid_reconstructions[rec]+"/streamfunction_average_JRA55_analysis_1980_2023_NHC_reconstructed_"+reanalysis_mapping+"_v"+solid_reconstructions[rec]+".npy")
        psi_NHC_average_MERRA2_an_reconstructed = np.load(source_versions+solid_reconstructions[rec]+"/streamfunction_average_MERRA2_analysis_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+solid_reconstructions[rec]+".npy")
        psi_NHC_average_NOAA_an_reconstructed = np.load(source_versions+solid_reconstructions[rec]+"/streamfunction_average_NOAA_20CRv3_analysis_1980_2015_NHC_reconstructed_"+reanalysis_mapping+"_v"+solid_reconstructions[rec]+".npy")
        psi_NHC_average_radiosondes_reconstructed = np.load(source_versions+solid_reconstructions[rec]+"/streamfunction_average_radiosondes_1980_2024_NHC_reconstructed_"+reanalysis_mapping+"_v"+solid_reconstructions[rec]+".npy")

        trends_psi_NHC_recon[len(good_reconstructions)+rec, :] = psi_NHC_trends_recon[:, 0]
        trends_error_psi_NHC_recon[len(good_reconstructions)+rec, :] = psi_NHC_trends_recon[:, 1]
        streamfunction_NHC_average_ERA5_an_reconstructed[len(good_reconstructions)+rec, :] = psi_NHC_average_ERA5_an_reconstructed
        streamfunction_NHC_average_JRA3Q_an_reconstructed[len(good_reconstructions)+rec, :] = psi_NHC_average_JRA3Q_an_reconstructed
        streamfunction_NHC_average_JRA55_an_reconstructed[len(good_reconstructions)+rec, :] = psi_NHC_average_JRA55_an_reconstructed
        streamfunction_NHC_average_MERRA2_an_reconstructed[len(good_reconstructions)+rec, :] = psi_NHC_average_MERRA2_an_reconstructed
        streamfunction_NHC_average_NOAA_an_reconstructed[len(good_reconstructions)+rec, :] = psi_NHC_average_NOAA_an_reconstructed
        streamfunction_NHC_average_radiosondes_reconstructed[len(good_reconstructions)+rec, :] = psi_NHC_average_radiosondes_reconstructed

psi_NHC_trends_reconstructed = np.zeros((10, 2), dtype=np.float32)

for n in range(10):
    # Inverse-variance weights
    psi_NHC_weights = 1 / trends_error_psi_NHC_recon[:, n]**2

    # Combined trend estimate
    psi_NHC_combined_trend = np.sum(psi_NHC_weights * trends_psi_NHC_recon[:, n]) / np.sum(psi_NHC_weights)

    # Standard error of the combined trend
    psi_NHC_combined_se = np.sqrt(1 / np.sum(psi_NHC_weights))
    
    if extended_statistics == True:
        t_value = stats.t.ppf(0.975, (len(good_reconstructions)+len(solid_reconstructions) - 2))
    else:
        t_value = stats.t.ppf(0.975, (len(good_reconstructions) - 2))
    print("t-value for 95% confidence interval of reconstructed NHC streamfunction trend: ", t_value)

    psi_NHC_trends_reconstructed[n, 0] = psi_NHC_combined_trend
    psi_NHC_trends_reconstructed[n, 1] = t_value*psi_NHC_combined_se

data_type = ["obs.", "ERA5", "JRA-3Q", r"$^*$JRA-55", "MERRA-2", "obs.", "NOAA"]# 20CRv3"]

X = np.arange(len(data_type))
print(X)
width = 0.4

fig = plt.figure(figsize=fig_size_3)
ax = fig.add_subplot(1,1,1)
ax.bar(X[0], psi_NHC_trends_reconstructed[1, 0], width, yerr=psi_NHC_trends_reconstructed[1, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C1', edgecolor='black')
ax.bar(X[1], psi_NHC_trends_reconstructed[0, 0], width, yerr=psi_NHC_trends_reconstructed[0, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C0', edgecolor='black')
ax.bar(X[2], psi_NHC_trends_reconstructed[5, 0], width, yerr=psi_NHC_trends_reconstructed[5, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C3', edgecolor='black')
ax.bar(X[3], psi_NHC_trends_reconstructed[6, 0], width, yerr=psi_NHC_trends_reconstructed[6, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C5', edgecolor='black')
ax.bar(X[4], psi_NHC_trends_reconstructed[7, 0], width, yerr=psi_NHC_trends_reconstructed[7, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C6', edgecolor='black')
ax.bar(X[5], psi_NHC_trends_reconstructed[9, 0], width, yerr=psi_NHC_trends_reconstructed[9, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C1', edgecolor='black')
ax.bar(X[6], psi_NHC_trends_reconstructed[8, 0], width, yerr=psi_NHC_trends_reconstructed[8, 1], error_kw=dict(lw=2., capsize=4, capthick=2.), color='C2', edgecolor='black')
ax.axhline(c="k")
ax.axvline(x=0.5*(X[4]+X[5]), c="k", lw=2, ls='--')
#ax.legend(loc="best", fontsize=10)
axis_x = "Year"
axis_y = r"Trend of $\overline{\psi}$ [10$^8$ kg/s/year]"
title = r"\frac{d$\overline{\psi}$}{dt}"
ax.set_xlabel(axis_x)
ax.set_ylabel(axis_y)
ax.set_xlim([-0.5, 6.5])
ax.set_ylim([-4., 1.])
#ax.set_ylim(_min, _max)
ax.set_xticks(np.linspace(0, 6, 7))
ax.set_xticklabels(data_type, ha='center')
#ax.set_xticklabels(data_type)
ax.set_yticks(np.linspace(-4., 1., 6))
ax.set_yticks(np.linspace(-4., 1., 11), minor=True)
#ax.set_yticks(np.linspace(_min, _max, 11))
ax.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.2)
#ax.xaxis.set_rotation(270)
#ax.set_title(title, y=1.02)
plt.tight_layout()
fig.savefig(directory_name+"/streamfunction_analysis_observations_trend_1980_2024_NHC_reconstructed_average_"+reanalysis_mapping+".pdf", dpi=300)

data_type = ["obs.", "ERA5 bg.", "ERA5 an.", "ERA5 an. inc."]

X = np.arange(len(data_type))
print(X)
width = 0.4

fig = plt.figure(figsize=fig_size_3)
ax = fig.add_subplot(1,1,1)
ax.bar(X[0], psi_NHC_trends_reconstructed[1, 0], width, yerr=psi_NHC_trends_reconstructed[1, 1], error_kw=dict(lw=3., capsize=8, capthick=3.), color='C1', edgecolor='black')
ax.bar(X[1], psi_NHC_trends_reconstructed[2, 0], width, yerr=psi_NHC_trends_reconstructed[2, 1], error_kw=dict(lw=3., capsize=8, capthick=3.), color='C9', edgecolor='black')
ax.bar(X[2], psi_NHC_trends_reconstructed[0, 0], width, yerr=psi_NHC_trends_reconstructed[0, 1], error_kw=dict(lw=3., capsize=8, capthick=3.), color='C0', edgecolor='black')
ax.bar(X[3], psi_NHC_trends_reconstructed[4, 0], width, yerr=psi_NHC_trends_reconstructed[4, 1], error_kw=dict(lw=3., capsize=8, capthick=3.), color='C4', edgecolor='black')
ax.axhline(c="k")
#ax.axvline(x=0.5*(X[3]+X[4]), c="k", lw=2, ls='--')
#ax.legend(loc="best", fontsize=10)
axis_x = "Year"
axis_y = r"Trend of $\overline{\psi}$ [10$^8$ kg/s/year]"
title = "ERA5"
ax.set_xlabel(axis_x)
ax.set_ylabel(axis_y)
ax.set_xlim([-0.5, 3.5])
ax.set_ylim([-4., 1.])
#ax.set_ylim(_min, _max)
ax.set_xticks(np.linspace(0, 3, 4))
ax.set_xticklabels(data_type, ha='center')
#ax.set_xticklabels(data_type)
ax.set_yticks(np.linspace(-4., 1., 6))
ax.set_yticks(np.linspace(-4., 1., 11), minor=True)
#ax.set_yticks(np.linspace(_min, _max, 11))
ax.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.2)
#ax.xaxis.set_rotation(270)
#ax.set_title(title, y=1.02)
plt.tight_layout()
fig.savefig(directory_name+"/streamfunction_ERA5_analysis_observations_trend_1980_2024_NHC_reconstructed_average.pdf", dpi=300)

data_type = ["ERA5", "JRA-3Q", r"$^*$JRA-55", "MERRA-2", "NOAA"]# 20CRv3"]

X = np.arange(len(data_type))
print(X)
width = 0.4

fig = plt.figure(figsize=fig_size_3)
ax = fig.add_subplot(1,1,1)
ax.bar(X[0], psi_NHC_trends_original[2, 0], width, yerr=psi_NHC_trends_original[2, 1], error_kw=dict(lw=2.5, capsize=6, capthick=2.5), color='C0', edgecolor='black')
ax.bar(X[1], psi_NHC_trends_original[3, 0], width, yerr=psi_NHC_trends_original[3, 1], error_kw=dict(lw=2.5, capsize=6, capthick=2.5), color='C3', edgecolor='black')
ax.bar(X[2], psi_NHC_trends_original[4, 0], width, yerr=psi_NHC_trends_original[4, 1], error_kw=dict(lw=2.5, capsize=6, capthick=2.5), color='C5', edgecolor='black')
ax.bar(X[3], psi_NHC_trends_original[5, 0], width, yerr=psi_NHC_trends_original[5, 1], error_kw=dict(lw=2.5, capsize=6, capthick=2.5), color='C6', edgecolor='black')
ax.bar(X[4], psi_NHC_trends_original[6, 0], width, yerr=psi_NHC_trends_original[6, 1], error_kw=dict(lw=2.5, capsize=6, capthick=2.5), color='C2', edgecolor='black')
ax.axhline(c="k")
ax.axvline(x=0.5*(X[3]+X[4]), c="k", lw=2, ls='--')
#ax.legend(loc="best", fontsize=10)
axis_x = "Year"
axis_y = r"Trend of $\overline{\psi}$ [10$^8$ kg/s/year]"
title = "original"
ax.set_xlabel(axis_x)
ax.set_ylabel(axis_y)
ax.set_xlim([-0.5, 4.5])
ax.set_ylim([-2., 3.])
#ax.set_ylim(_min, _max)
ax.set_xticks(np.linspace(0, 4, 5))
ax.set_xticklabels(data_type, ha='center')
#ax.set_xticklabels(data_type)
ax.set_yticks(np.linspace(-2., 3., 6))
ax.set_yticks(np.linspace(-2., 3., 11), minor=True)
#ax.set_yticks(np.linspace(_min, _max, 11))
ax.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.2)
#ax.xaxis.set_rotation(270)
#ax.set_title(title, y=1.02)
plt.tight_layout()
fig.savefig(directory_name+"/streamfunction_analysis_trend_1980_2024_NHC_original_average.pdf", dpi=300)

streamfunction_NHC_500hPa_ERA5_ai_original = np.zeros(len(years), dtype=np.float32)
streamfunction_NHC_500hPa_ERA5_fg_original = np.zeros(len(years), dtype=np.float32)
streamfunction_NHC_500hPa_ERA5_an_original = np.zeros(len(years), dtype=np.float32)
streamfunction_NHC_500hPa_JRA3Q_an_original = np.zeros(len(years), dtype=np.float32)
streamfunction_NHC_500hPa_JRA55_an_original = np.zeros(len(years)-1, dtype=np.float32)
streamfunction_NHC_500hPa_MERRA2_an_original = np.zeros(len(years), dtype=np.float32)
streamfunction_NHC_500hPa_NOAA_an_original = np.zeros(len(years)-9, dtype=np.float32)

# streamfunction_NHC_500hPa_ERA5_an_reconstructed = np.zeros(len(years), dtype=np.float32)
# streamfunction_NHC_500hPa_ERA5_fg_reconstructed = np.zeros(len(years), dtype=np.float32)
# streamfunction_NHC_500hPa_ERA5_fgdep_reconstructed = np.zeros(len(years), dtype=np.float32)
# streamfunction_NHC_500hPa_ERA5_ai_reconstructed = np.zeros(len(years), dtype=np.float32)
# streamfunction_NHC_500hPa_JRA3Q_an_reconstructed = np.zeros(len(years), dtype=np.float32)
# streamfunction_NHC_500hPa_JRA55_an_reconstructed = np.zeros(len(years)-1, dtype=np.float32)
# streamfunction_NHC_500hPa_MERRA2_an_reconstructed = np.zeros(len(years), dtype=np.float32)
# streamfunction_NHC_500hPa_NOAA_an_reconstructed = np.zeros(len(years)-9, dtype=np.float32)
# streamfunction_NHC_500hPa_radiosondes_reconstructed = np.zeros(len(years), dtype=np.float32)

for m in range(len(years)):
    for k in range(len(grid_levels_mod)):
        if grid_levels_mod[k] == 500.:
            streamfunction_NHC_500hPa_ERA5_ai_original[m] = max([streamfunction_ERA5_ai_original[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_ERA5_ai_original[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45. and grid_levels_mod[k] == 500.])
            streamfunction_NHC_500hPa_ERA5_fg_original[m] = max([streamfunction_ERA5_fg_original[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_ERA5_fg_original[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45. and grid_levels_mod[k] == 500.])
            streamfunction_NHC_500hPa_ERA5_an_original[m] = max([streamfunction_ERA5_an_original[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_ERA5_an_original[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45. and grid_levels_mod[k] == 500.])
            streamfunction_NHC_500hPa_JRA3Q_an_original[m] = max([streamfunction_JRA3Q_an_original[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_JRA3Q_an_original[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45. and grid_levels_mod[k] == 500.])
            if years[m] <= 2023:
                streamfunction_NHC_500hPa_JRA55_an_original[m] = max([streamfunction_JRA55_an_original[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_JRA55_an_original[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45. and grid_levels_mod[k] == 500.])
            streamfunction_NHC_500hPa_MERRA2_an_original[m] = max([streamfunction_MERRA2_an_original[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_MERRA2_an_original[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45. and grid_levels_mod[k] == 500.])
            if years[m] <= 2015:
                streamfunction_NHC_500hPa_NOAA_an_original[m] = max([streamfunction_NOAA_an_original[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_NOAA_an_original[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45. and grid_levels_mod[k] == 500.])

            # streamfunction_NHC_500hPa_ERA5_an_reconstructed[m] = max([streamfunction_ERA5_an_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_ERA5_an_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45. and grid_levels_mod[k] == 500.])
            # streamfunction_NHC_500hPa_ERA5_fg_reconstructed[m] = max([streamfunction_ERA5_fg_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_ERA5_fg_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45. and grid_levels_mod[k] == 500.])
            # streamfunction_NHC_500hPa_ERA5_fgdep_reconstructed[m] = max([streamfunction_ERA5_fgdep_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_ERA5_fgdep_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45. and grid_levels_mod[k] == 500.])
            # streamfunction_NHC_500hPa_ERA5_ai_reconstructed[m] = max([streamfunction_ERA5_ai_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_ERA5_ai_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45. and grid_levels_mod[k] == 500.])
            # streamfunction_NHC_500hPa_JRA3Q_an_reconstructed[m] = max([streamfunction_JRA3Q_an_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_JRA3Q_an_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45. and grid_levels_mod[k] == 500.])
            # if years[m] <= 2023:
            #     streamfunction_NHC_500hPa_JRA55_an_reconstructed[m] = max([streamfunction_JRA55_an_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_JRA55_an_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45. and grid_levels_mod[k] == 500.])
            # streamfunction_NHC_500hPa_MERRA2_an_reconstructed[m] = max([streamfunction_MERRA2_an_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_MERRA2_an_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45. and grid_levels_mod[k] == 500.])
            # if years[m] <= 2015:
            #     streamfunction_NHC_500hPa_NOAA_an_reconstructed[m] = max([streamfunction_NOAA_an_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_NOAA_an_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45. and grid_levels_mod[k] == 500.])
            # streamfunction_NHC_500hPa_radiosondes_reconstructed[m] = max([streamfunction_radiosondes_reconstructed[m, k, lat_index] for lat_index, lat in enumerate(unique_lats) if streamfunction_radiosondes_reconstructed[m, k, lat_index] >= 0. and lat >= -15. and lat <= 45. and grid_levels_mod[k] == 500.])

streamfunction_NHC_500hPa_ERA5_ai_original = streamfunction_NHC_500hPa_ERA5_ai_original/(10**11)
streamfunction_NHC_500hPa_ERA5_fg_original = streamfunction_NHC_500hPa_ERA5_fg_original/(10**11)
streamfunction_NHC_500hPa_ERA5_an_original = streamfunction_NHC_500hPa_ERA5_an_original/(10**11)
streamfunction_NHC_500hPa_JRA3Q_an_original = streamfunction_NHC_500hPa_JRA3Q_an_original/(10**11)
streamfunction_NHC_500hPa_JRA55_an_original = streamfunction_NHC_500hPa_JRA55_an_original/(10**11)
streamfunction_NHC_500hPa_MERRA2_an_original = streamfunction_NHC_500hPa_MERRA2_an_original/(10**11)
streamfunction_NHC_500hPa_NOAA_an_original = streamfunction_NHC_500hPa_NOAA_an_original/(10**11)

# streamfunction_NHC_500hPa_ERA5_an_reconstructed = streamfunction_NHC_500hPa_ERA5_an_reconstructed/(10**11)
# streamfunction_NHC_500hPa_ERA5_fg_reconstructed = streamfunction_NHC_500hPa_ERA5_fg_reconstructed/(10**11)
# streamfunction_NHC_500hPa_ERA5_fgdep_reconstructed = streamfunction_NHC_500hPa_ERA5_fgdep_reconstructed/(10**11)
# streamfunction_NHC_500hPa_ERA5_ai_reconstructed = streamfunction_NHC_500hPa_ERA5_ai_reconstructed/(10**11)
# streamfunction_NHC_500hPa_JRA3Q_an_reconstructed = streamfunction_NHC_500hPa_JRA3Q_an_reconstructed/(10**11)
# streamfunction_NHC_500hPa_JRA55_an_reconstructed = streamfunction_NHC_500hPa_JRA55_an_reconstructed/(10**11)
# streamfunction_NHC_500hPa_MERRA2_an_reconstructed = streamfunction_NHC_500hPa_MERRA2_an_reconstructed/(10**11)
# streamfunction_NHC_500hPa_NOAA_an_reconstructed = streamfunction_NHC_500hPa_NOAA_an_reconstructed/(10**11)
# streamfunction_NHC_500hPa_radiosondes_reconstructed = streamfunction_NHC_500hPa_radiosondes_reconstructed/(10**11)

plt.figure(figsize=fig_size_4)
sub_plot = plt.subplot()
_min = min(min(streamfunction_NHC_500hPa_ERA5_an_original), min(streamfunction_NHC_500hPa_JRA3Q_an_original), min(streamfunction_NHC_500hPa_JRA55_an_original), min(streamfunction_NHC_500hPa_MERRA2_an_original), min(streamfunction_NHC_500hPa_NOAA_an_original))
_max = max(max(streamfunction_NHC_500hPa_ERA5_an_original), max(streamfunction_NHC_500hPa_JRA3Q_an_original), max(streamfunction_NHC_500hPa_JRA55_an_original), max(streamfunction_NHC_500hPa_MERRA2_an_original), max(streamfunction_NHC_500hPa_NOAA_an_original))
print(_min, _max)
plt.plot(years[:-9], (streamfunction_NHC_500hPa_NOAA_an_original-np.mean(streamfunction_NHC_500hPa_NOAA_an_original))/np.std(streamfunction_NHC_500hPa_NOAA_an_original), color='C2', linestyle=':', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='NOAA')
plt.plot(years, (streamfunction_NHC_500hPa_MERRA2_an_original-np.mean(streamfunction_NHC_500hPa_MERRA2_an_original))/np.std(streamfunction_NHC_500hPa_MERRA2_an_original), color='C6', linestyle=':', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='MERRA-2')
plt.plot(years[:-1], (streamfunction_NHC_500hPa_JRA55_an_original-np.mean(streamfunction_NHC_500hPa_JRA55_an_original))/np.std(streamfunction_NHC_500hPa_JRA55_an_original), color='C5', linestyle='--', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='JRA-55')
plt.plot(years, (streamfunction_NHC_500hPa_JRA3Q_an_original-np.mean(streamfunction_NHC_500hPa_JRA3Q_an_original))/np.std(streamfunction_NHC_500hPa_JRA3Q_an_original), color='C3', linestyle='--', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='JRA-3Q')
plt.plot(years, (streamfunction_NHC_500hPa_ERA5_an_original-np.mean(streamfunction_NHC_500hPa_ERA5_an_original))/np.std(streamfunction_NHC_500hPa_ERA5_an_original), color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, clip_on=False, zorder=10, label='ERA5')
sub_plot.axhline(c="k", zorder=-1)
sub_plot.axvline(c="k", zorder=-1)
sub_plot.legend(ncol=3, loc="best", framealpha=0.95).set_zorder(100)
axis_x = "Year"
axis_y = r"Stand. time series of $\psi^{max, 500 hPa}$"
#axis_y = r"$\frac{\overline{\tilde\psi}(t) - \overline{\tilde\psi}_{1980-2024}}{\sigma_{\overline{\tilde\psi}(t)}}$"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim([1979, 2025])
sub_plot.set_xticks(np.linspace(1980, 2020, 9))
sub_plot.set_xticks(np.linspace(1980, 2024, 45), minor=True)
sub_plot.set_ylim(-3., 4.)
#sub_plot.set_ylim(_min, _max)
sub_plot.set_yticks(np.linspace(-3., 4., 8))
sub_plot.set_yticks(np.linspace(-3., 4., 15), minor=True)
#sub_plot.set_yticks(np.linspace(_min, _max, 11))
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_ERA5_analysis_observations_time_series_1980_2024_NHC_original_space_relative_500hPa_mod.pdf", dpi=300)
title = r"$\frac{\psi^{max, 500 hPa}(t) - \psi^{max, 500 hPa}_{1980-2024}}{\sigma_{\psi^{max, 500 hPa}(t)}}$ from reanalyses, 1980-2024, NHC, original"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_ERA5_analysis_observations_time_series_1980_2024_NHC_original_space_relative_500hPa.pdf", dpi=300)

psi_500hPa_trends_original = np.zeros((7, 2), dtype=np.float32)

slope, intercept, r_value, p_value, standard_error = stats.linregress(years, streamfunction_NHC_500hPa_ERA5_ai_original)
psi_500hPa_trends_original[0, 0] = (10**3)*slope
psi_500hPa_trends_original[0, 1] = (10**3)*standard_error
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, streamfunction_NHC_500hPa_ERA5_fg_original)
psi_500hPa_trends_original[1, 0] = (10**3)*slope
psi_500hPa_trends_original[1, 1] = (10**3)*standard_error
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, streamfunction_NHC_500hPa_ERA5_an_original)
psi_500hPa_trends_original[2, 0] = (10**3)*slope
psi_500hPa_trends_original[2, 1] = (10**3)*standard_error
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, streamfunction_NHC_500hPa_JRA3Q_an_original)
psi_500hPa_trends_original[3, 0] = (10**3)*slope
psi_500hPa_trends_original[3, 1] = (10**3)*standard_error
slope, intercept, r_value, p_value, standard_error = stats.linregress(years[:-1], streamfunction_NHC_500hPa_JRA55_an_original)
psi_500hPa_trends_original[4, 0] = (10**3)*slope
psi_500hPa_trends_original[4, 1] = (10**3)*standard_error
slope, intercept, r_value, p_value, standard_error = stats.linregress(years, streamfunction_NHC_500hPa_MERRA2_an_original)
psi_500hPa_trends_original[5, 0] = (10**3)*slope
psi_500hPa_trends_original[5, 1] = (10**3)*standard_error
slope, intercept, r_value, p_value, standard_error = stats.linregress(years[:-9], streamfunction_NHC_500hPa_NOAA_an_original)
psi_500hPa_trends_original[6, 0] = (10**3)*slope
psi_500hPa_trends_original[6, 1] = (10**3)*standard_error

fig = plt.figure(figsize=fig_size_3)
ax = fig.add_subplot(1,1,1)
ax.bar(X[0], psi_500hPa_trends_original[2, 0], width, yerr=psi_500hPa_trends_original[2, 1], error_kw=dict(lw=2.5, capsize=6, capthick=2.5), color='C0', edgecolor='black')
ax.bar(X[1], psi_500hPa_trends_original[3, 0], width, yerr=psi_500hPa_trends_original[3, 1], error_kw=dict(lw=2.5, capsize=6, capthick=2.5), color='C3', edgecolor='black')
ax.bar(X[2], psi_500hPa_trends_original[4, 0], width, yerr=psi_500hPa_trends_original[4, 1], error_kw=dict(lw=2.5, capsize=6, capthick=2.5), color='C5', edgecolor='black')
ax.bar(X[3], psi_500hPa_trends_original[5, 0], width, yerr=psi_500hPa_trends_original[5, 1], error_kw=dict(lw=2.5, capsize=6, capthick=2.5), color='C6', edgecolor='black')
ax.bar(X[4], psi_500hPa_trends_original[6, 0], width, yerr=psi_500hPa_trends_original[6, 1], error_kw=dict(lw=2.5, capsize=6, capthick=2.5), color='C2', edgecolor='black')
ax.axhline(c="k")
ax.axvline(x=0.5*(X[3]+X[4]), c="k", lw=2, ls='--')
#ax.legend(loc="best", fontsize=10)
axis_x = "Year"
axis_y = r"Trend of $\psi^{max, 500 hPa}}$ [10$^8$ kg/s/year]"
title = "original"
ax.set_xlabel(axis_x)
ax.set_ylabel(axis_y)
ax.set_xlim([-0.5, 4.5])
ax.set_ylim([-2., 6.])
#ax.set_ylim(_min, _max)
ax.set_xticks(np.linspace(0, 4, 5))
ax.set_xticklabels(data_type, ha='center')
#ax.set_xticklabels(data_type)
ax.set_yticks(np.linspace(-2., 6., 5))
ax.set_yticks(np.linspace(-2., 6., 9), minor=True)
#ax.set_yticks(np.linspace(_min, _max, 11))
ax.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
ax.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.2)
#ax.xaxis.set_rotation(270)
#ax.set_title(title, y=1.02)
plt.tight_layout()
fig.savefig(directory_name+"/streamfunction_analysis_trend_1980_2024_NHC_original_500hPa.pdf", dpi=300)

plt.figure(figsize=fig_size_4)
sub_plot = plt.subplot()
_min = min(np.nanmin(10.*(streamfunction_NHC_average_radiosondes_reconstructed)), np.nanmin(10.*(streamfunction_NHC_average_ERA5_an_reconstructed)), np.nanmin(10.*(streamfunction_NHC_average_JRA3Q_an_reconstructed)), np.nanmin(10.*(streamfunction_NHC_average_JRA55_an_reconstructed)), np.nanmin(10.*(streamfunction_NHC_average_MERRA2_an_reconstructed)), np.nanmin(10.*(streamfunction_NHC_average_NOAA_an_reconstructed)))
_max = max(np.nanmax(10.*(streamfunction_NHC_average_radiosondes_reconstructed)), np.nanmax(10.*(streamfunction_NHC_average_ERA5_an_reconstructed)), np.nanmax(10.*(streamfunction_NHC_average_JRA3Q_an_reconstructed)), np.nanmax(10.*(streamfunction_NHC_average_JRA55_an_reconstructed)), np.nanmax(10.*(streamfunction_NHC_average_MERRA2_an_reconstructed)), np.nanmax(10.*(streamfunction_NHC_average_NOAA_an_reconstructed)))
print(_min, _max)
for i in range((len(good_reconstructions)+len(solid_reconstructions))):
    if i == 0:
        plt.plot(years[:-9], 10.*(streamfunction_NHC_average_NOAA_an_reconstructed[i]), color='C2', linestyle=':', linewidth=0.5, marker='o', markersize=1.5, label='NOAA')
        plt.plot(years, 10.*(streamfunction_NHC_average_MERRA2_an_reconstructed[i]), color='C6', linestyle=':', linewidth=0.5, marker='o', markersize=1.5, label='MERRA-2')
        plt.plot(years[:-1], 10.*(streamfunction_NHC_average_JRA55_an_reconstructed[i]), color='C5', linestyle='--', linewidth=0.5, marker='o', markersize=1.5, label='JRA-55')
        plt.plot(years, 10.*(streamfunction_NHC_average_JRA3Q_an_reconstructed[i]), color='C3', linestyle='--', linewidth=0.5, marker='o', markersize=1.5, label='JRA-3Q')
        plt.plot(years, 10.*(streamfunction_NHC_average_ERA5_an_reconstructed[i]), color='C0', linestyle='-', linewidth=0.5, marker='o', markersize=1.5, label='ERA5')
        plt.plot(years, 10.*(streamfunction_NHC_average_radiosondes_reconstructed[i]), color='C1', linestyle='-', linewidth=0.5, marker='o', markersize=1.5, label='obs.')
    else:
        plt.plot(years[:-9], 10.*(streamfunction_NHC_average_NOAA_an_reconstructed[i]), color='C2', linestyle=':', linewidth=0.5, marker='o', markersize=1.5)
        plt.plot(years, 10.*(streamfunction_NHC_average_MERRA2_an_reconstructed[i]), color='C6', linestyle=':', linewidth=0.5, marker='o', markersize=1.5)
        plt.plot(years[:-1], 10.*(streamfunction_NHC_average_JRA55_an_reconstructed[i]), color='C5', linestyle='--', linewidth=0.5, marker='o', markersize=1.5)
        plt.plot(years, 10.*(streamfunction_NHC_average_JRA3Q_an_reconstructed[i]), color='C3', linestyle='--', linewidth=0.5, marker='o', markersize=1.5)
        plt.plot(years, 10.*(streamfunction_NHC_average_ERA5_an_reconstructed[i]), color='C0', linestyle='-', linewidth=0.5, marker='o', markersize=1.5)
        plt.plot(years, 10.*(streamfunction_NHC_average_radiosondes_reconstructed[i]), color='C1', linestyle='-', linewidth=0.5, marker='o', markersize=1.5)
sub_plot.axhline(c="k", zorder=-1)
sub_plot.axvline(c="k", zorder=-1)
sub_plot.legend(ncol=3, loc="best", framealpha=0.95)
axis_x = "Year"
axis_y = r"$\overline{\psi}$ [10$^{10}$ kg/s]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim([1979, 2025])
sub_plot.set_xticks(np.linspace(1980, 2020, 9))
sub_plot.set_xticks(np.linspace(1980, 2024, 45), minor=True)
sub_plot.set_ylim(round(_min-0.7, 0), round(_max+0.7, 0))
#sub_plot.set_ylim(0.3, 0.6)
#sub_plot.set_ylim(_min, _max)
sub_plot.set_yticks(np.linspace(round(_min-0.7, 0), round(_max+0.7, 0), int((round(_max+0.7, 0)-round(_min-0.7, 0)))+1))
sub_plot.set_yticks(np.linspace(round(_min-0.7, 0), round(_max+0.7, 0), int(2.*(round(_max+0.7, 0)-round(_min-0.7, 0)))+1), minor=True)
#sub_plot.set_yticks(np.linspace(0.3, 0.6, 4))
#sub_plot.set_yticks(np.linspace(0.3, 0.6, 7), minor=True)
#sub_plot.set_yticks(np.linspace(_min, _max, 11))
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.5)
plt.savefig(directory_name+"/streamfunction_NHC_time_series_{0}_{1}_reconstructed_average_mod.pdf".format(int(years[0]), int(years[-1])), dpi=300)
title = r"$\overline{\psi}$(t)"+", NHC, {0}-{1}, MAE reconstruction".format(int(years[0]), int(years[-1]))
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_NHC_time_series_{0}_{1}_reconstructed_average.pdf".format(int(years[0]), int(years[-1])), dpi=300)

plt.figure(figsize=fig_size_4)
sub_plot = plt.subplot()
_min = min(np.nanmin(10.*(np.mean(streamfunction_NHC_average_radiosondes_reconstructed[:, :], axis=0))), np.nanmin(10.*(np.mean(streamfunction_NHC_average_ERA5_an_reconstructed[:, :], axis=0))), np.nanmin(10.*(np.mean(streamfunction_NHC_average_JRA3Q_an_reconstructed[:, :], axis=0))), np.nanmin(10.*(np.mean(streamfunction_NHC_average_JRA55_an_reconstructed[:, :], axis=0))), np.nanmin(10.*(np.mean(streamfunction_NHC_average_MERRA2_an_reconstructed[:, :], axis=0))), np.nanmin(10.*(np.mean(streamfunction_NHC_average_NOAA_an_reconstructed[:, :], axis=0))))
_max = max(np.nanmax(10.*(np.mean(streamfunction_NHC_average_radiosondes_reconstructed[:, :], axis=0))), np.nanmax(10.*(np.mean(streamfunction_NHC_average_ERA5_an_reconstructed[:, :], axis=0))), np.nanmax(10.*(np.mean(streamfunction_NHC_average_JRA3Q_an_reconstructed[:, :], axis=0))), np.nanmax(10.*(np.mean(streamfunction_NHC_average_JRA55_an_reconstructed[:, :], axis=0))), np.nanmax(10.*(np.mean(streamfunction_NHC_average_MERRA2_an_reconstructed[:, :], axis=0))), np.nanmax(10.*(np.mean(streamfunction_NHC_average_NOAA_an_reconstructed[:, :], axis=0))))
print(_min, _max)
plt.plot(years[:-9], 10.*(np.mean(streamfunction_NHC_average_NOAA_an_reconstructed[:, :], axis=0)), color='C2', linestyle=':', linewidth=2, marker='o', markersize=6, label='NOAA')
plt.plot(years, 10.*(np.mean(streamfunction_NHC_average_MERRA2_an_reconstructed[:, :], axis=0)), color='C6', linestyle=':', linewidth=2, marker='o', markersize=6, label='MERRA-2')
plt.plot(years[:-1], 10.*(np.mean(streamfunction_NHC_average_JRA55_an_reconstructed[:, :], axis=0)), color='C5', linestyle='--', linewidth=2, marker='o', markersize=6, label='JRA-55')
plt.plot(years, 10.*(np.mean(streamfunction_NHC_average_JRA3Q_an_reconstructed[:, :], axis=0)), color='C3', linestyle='--', linewidth=2, marker='o', markersize=6, label='JRA-3Q')
plt.plot(years, 10.*(np.mean(streamfunction_NHC_average_ERA5_an_reconstructed[:, :], axis=0)), color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, label='ERA5')
plt.plot(years, 10.*(np.mean(streamfunction_NHC_average_radiosondes_reconstructed[:, :], axis=0)), color='C1', linestyle='-', linewidth=2, marker='o', markersize=6, label='obs.')
sub_plot.axhline(c="k", zorder=-1)
sub_plot.axvline(c="k", zorder=-1)
sub_plot.legend(ncol=3, loc="best", framealpha=0.95)
axis_x = "Year"
axis_y = r"$\overline{\psi}$ [10$^{10}$ kg/s]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim([1979, 2025])
sub_plot.set_xticks(np.linspace(1980, 2020, 9))
sub_plot.set_xticks(np.linspace(1980, 2024, 45), minor=True)
sub_plot.set_ylim(round(_min-0.7, 0), round(_max+0.7, 0))
#sub_plot.set_ylim(0.3, 0.6)
#sub_plot.set_ylim(_min, _max)
sub_plot.set_yticks(np.linspace(round(_min-0.7, 0), round(_max+0.7, 0), int((round(_max+0.7, 0)-round(_min-0.7, 0)))+1))
sub_plot.set_yticks(np.linspace(round(_min-0.7, 0), round(_max+0.7, 0), int(2.*(round(_max+0.7, 0)-round(_min-0.7, 0)))+1), minor=True)
#sub_plot.set_yticks(np.linspace(0.3, 0.6, 4))
#sub_plot.set_yticks(np.linspace(0.3, 0.6, 7), minor=True)
#sub_plot.set_yticks(np.linspace(_min, _max, 11))
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.5)
plt.savefig(directory_name+"/streamfunction_NHC_time_series_{0}_{1}_reconstructed_average_averaged_mod.pdf".format(int(years[0]), int(years[-1])), dpi=300)
title = r"$\overline{\psi}$(t)"+", NHC, {0}-{1}, MAE reconstruction".format(int(years[0]), int(years[-1]))
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_NHC_time_series_{0}_{1}_reconstructed_average_averaged.pdf".format(int(years[0]), int(years[-1])), dpi=300)

plt.figure(figsize=fig_size_4)
sub_plot = plt.subplot()
_min = min(np.nanmin(10.*(streamfunction_NHC_average_ERA5_an_original)), np.nanmin(10.*(streamfunction_NHC_average_JRA3Q_an_original)), np.nanmin(10.*(streamfunction_NHC_average_JRA55_an_original)), np.nanmin(10.*(streamfunction_NHC_average_MERRA2_an_original)), np.nanmin(10.*(streamfunction_NHC_average_NOAA_an_original)))
_max = max(np.nanmax(10.*(streamfunction_NHC_average_ERA5_an_original)), np.nanmax(10.*(streamfunction_NHC_average_JRA3Q_an_original)), np.nanmax(10.*(streamfunction_NHC_average_JRA55_an_original)), np.nanmax(10.*(streamfunction_NHC_average_MERRA2_an_original)), np.nanmax(10.*(streamfunction_NHC_average_NOAA_an_original)))
print(_min, _max)
plt.plot(years[:-9], 10.*(streamfunction_NHC_average_NOAA_an_original), color='C2', linestyle=':', linewidth=2, marker='o', markersize=6, label='NOAA')
plt.plot(years, 10.*(streamfunction_NHC_average_MERRA2_an_original), color='C6', linestyle=':', linewidth=2, marker='o', markersize=6, label='MERRA-2')
plt.plot(years[:-1], 10.*(streamfunction_NHC_average_JRA55_an_original), color='C5', linestyle='--', linewidth=2, marker='o', markersize=6, label='JRA-55')
plt.plot(years, 10.*(streamfunction_NHC_average_JRA3Q_an_original), color='C3', linestyle='--', linewidth=2, marker='o', markersize=6, label='JRA-3Q')
plt.plot(years, 10.*(streamfunction_NHC_average_ERA5_an_original), color='C0', linestyle='-', linewidth=2, marker='o', markersize=6, label='ERA5')
sub_plot.axhline(c="k", zorder=-1)
sub_plot.axvline(c="k", zorder=-1)
sub_plot.legend(ncol=3, loc="best", framealpha=0.95)
axis_x = "Year"
axis_y = r"$\overline{\psi}$ [10$^{10}$ kg/s]"
sub_plot.set_xlabel(axis_x)
sub_plot.set_ylabel(axis_y)
sub_plot.set_xlim([1979, 2025])
sub_plot.set_xticks(np.linspace(1980, 2020, 9))
sub_plot.set_xticks(np.linspace(1980, 2024, 45), minor=True)
sub_plot.set_ylim(round(_min-0.7, 0), round(_max+0.7, 0))
#sub_plot.set_ylim(0.3, 0.6)
#sub_plot.set_ylim(_min, _max)
sub_plot.set_yticks(np.linspace(round(_min-0.7, 0), round(_max+0.7, 0), int((round(_max+0.7, 0)-round(_min-0.7, 0)))+1))
sub_plot.set_yticks(np.linspace(round(_min-0.7, 0), round(_max+0.7, 0), int(2.*(round(_max+0.7, 0)-round(_min-0.7, 0)))+1), minor=True)
#sub_plot.set_yticks(np.linspace(0.3, 0.6, 4))
#sub_plot.set_yticks(np.linspace(0.3, 0.6, 7), minor=True)
#sub_plot.set_yticks(np.linspace(_min, _max, 11))
sub_plot.xaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.5)
plt.savefig(directory_name+"/streamfunction_NHC_time_series_{0}_{1}_original_space_average_mod.pdf".format(int(years[0]), int(years[-1])), dpi=300)
title = r"$\overline{\psi}$(t)"+", NHC, {0}-{1}, original".format(int(years[0]), int(years[-1]))
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_NHC_time_series_{0}_{1}_original_space_average.pdf".format(int(years[0]), int(years[-1])), dpi=300)

averaged_streamfunction_ai_original = np.nanmean(streamfunction_ai_original[:, :, :], axis=0)
averaged_streamfunction_fg_original = np.nanmean(streamfunction_fg_original[:, :, :], axis=0)
averaged_streamfunction_an_original = np.nanmean(streamfunction_an_original[:, :, :], axis=0)
averaged_streamfunction_ai_reconstructed = np.nanmean(streamfunction_ai_reconstructed[:, :, :], axis=0)
averaged_streamfunction_fg_reconstructed = np.nanmean(streamfunction_fg_reconstructed[:, :, :], axis=0)
averaged_streamfunction_an_reconstructed = np.nanmean(streamfunction_an_reconstructed[:, :, :], axis=0)
averaged_streamfunction_radiosondes_reconstructed = np.nanmean(streamfunction_radiosondes_reconstructed[:, :, :], axis=0)

streamfunction_ai_original_trend = np.zeros((len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
streamfunction_fg_original_trend = np.zeros((len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
streamfunction_an_original_trend = np.zeros((len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
streamfunction_ai_reconstructed_trend = np.zeros((len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
streamfunction_fg_reconstructed_trend = np.zeros((len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
streamfunction_an_reconstructed_trend = np.zeros((len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
streamfunction_radiosondes_reconstructed_trend = np.zeros((len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
ai_original_trend = np.zeros((len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
fg_original_trend = np.zeros((len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
an_original_trend = np.zeros((len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
ai_reconstructed_trend = np.zeros((len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
fg_reconstructed_trend = np.zeros((len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
an_reconstructed_trend = np.zeros((len(grid_levels_mod), len(unique_lats)), dtype=np.float32)
radiosondes_reconstructed_trend = np.zeros((len(grid_levels_mod), len(unique_lats)), dtype=np.float32)

for k in range(len(grid_levels_mod)):
    for i in range(len(unique_lats)):
        psi_ai_year_orig = np.zeros(len(years), dtype=np.float32)
        psi_fg_year_orig = np.zeros(len(years), dtype=np.float32)
        psi_an_year_orig = np.zeros(len(years), dtype=np.float32)
        psi_ai_year = np.zeros(len(years), dtype=np.float32)
        psi_fg_year = np.zeros(len(years), dtype=np.float32)
        psi_an_year = np.zeros(len(years), dtype=np.float32)
        psi_radiosondes_year = np.zeros(len(years), dtype=np.float32)
        psi_ai_year_orig[:] = streamfunction_ai_original[:, k, i]
        psi_fg_year_orig[:] = streamfunction_fg_original[:, k, i]
        psi_an_year_orig[:] = streamfunction_an_original[:, k, i]
        psi_ai_year[:] = streamfunction_ai_reconstructed[:, k, i]
        psi_fg_year[:] = streamfunction_fg_reconstructed[:, k, i]
        psi_an_year[:] = streamfunction_an_reconstructed[:, k, i]
        psi_radiosondes_year[:] = streamfunction_radiosondes_reconstructed[:, k, i]
        
        slope_ai_year_orig, intercept_ai_year_orig, r_value_ai_year_orig, p_value_ai_year_orig, standard_error_ai_year_orig = stats.linregress(years, psi_ai_year_orig)
        slope_fg_year_orig, intercept_fg_year_orig, r_value_fg_year_orig, p_value_fg_year_orig, standard_error_fg_year_orig = stats.linregress(years, psi_fg_year_orig)
        slope_an_year_orig, intercept_an_year_orig, r_value_an_year_orig, p_value_an_year_orig, standard_error_an_year_orig = stats.linregress(years, psi_an_year_orig)
        slope_ai_year, intercept_ai_year, r_value_ai_year, p_value_ai_year, standard_error_ai_year = stats.linregress(years, psi_ai_year)
        slope_fg_year, intercept_fg_year, r_value_fg_year, p_value_fg_year, standard_error_fg_year = stats.linregress(years, psi_fg_year)
        slope_an_year, intercept_an_year, r_value_an_year, p_value_an_year, standard_error_an_year = stats.linregress(years, psi_an_year)
        slope_rad_year, intercept_rad_year, r_value_rad_year, p_value_rad_year, standard_error_rad_year = stats.linregress(years, psi_radiosondes_year)
        
        streamfunction_ai_original_trend[k, i] = slope_ai_year_orig/(10**8)
        streamfunction_fg_original_trend[k, i] = slope_fg_year_orig/(10**8)
        streamfunction_an_original_trend[k, i] = slope_an_year_orig/(10**8)
        streamfunction_ai_reconstructed_trend[k, i] = slope_ai_year/(10**8)
        streamfunction_fg_reconstructed_trend[k, i] = slope_fg_year/(10**8)
        streamfunction_an_reconstructed_trend[k, i] = slope_an_year/(10**8)
        streamfunction_radiosondes_reconstructed_trend[k, i] = slope_rad_year/(10**8)
        
        trend_ai_orig, h_ai_orig, p_ai_orig, z_ai_orig, tau_ai_orig, s_ai_orig, var_s_ai_orig, slope_ai_orig, intercept_ai_orig = mk.trend_free_pre_whitening_modification_test(psi_ai_year_orig, alpha=0.05)
        trend_fg_orig, h_fg_orig, p_fg_orig, z_fg_orig, tau_fg_orig, s_fg_orig, var_s_fg_orig, slope_fg_orig, intercept_fg_orig = mk.trend_free_pre_whitening_modification_test(psi_fg_year_orig, alpha=0.05)
        trend_an_orig, h_an_orig, p_an_orig, z_an_orig, tau_an_orig, s_an_orig, var_s_an_orig, slope_an_orig, intercept_an_orig = mk.trend_free_pre_whitening_modification_test(psi_an_year_orig, alpha=0.05)
        trend_ai, h_ai, p_ai, z_ai, tau_ai, s_ai, var_s_ai, slope_ai, intercept_ai = mk.trend_free_pre_whitening_modification_test(psi_ai_year, alpha=0.05)
        trend_fg, h_fg, p_fg, z_fg, tau_fg, s_fg, var_s_fg, slope_fg, intercept_fg = mk.trend_free_pre_whitening_modification_test(psi_fg_year, alpha=0.05)
        trend_an, h_an, p_an, z_an, tau_an, s_an, var_s_an, slope_an, intercept_an = mk.trend_free_pre_whitening_modification_test(psi_an_year, alpha=0.05)
        trend_rad, h_rad, p_rad, z_rad, tau_rad, s_rad, var_s_rad, slope_rad, intercept_rad = mk.trend_free_pre_whitening_modification_test(psi_radiosondes_year, alpha=0.05)
        
        if (averaged_streamfunction_ai_original[k, i] > 0 and trend_ai_orig == 'increasing' and h_ai_orig == True) or (averaged_streamfunction_ai_original[k, i] < 0 and trend_ai_orig == 'decreasing' and h_ai_orig == True):
            ai_original_trend[k, i] = 1
        elif (averaged_streamfunction_ai_original[k, i] > 0 and trend_ai_orig == 'decreasing' and h_ai_orig == True) or (averaged_streamfunction_ai_original[k, i] < 0 and trend_ai_orig == 'increasing' and h_ai_orig == True):
            ai_original_trend[k, i] = -1
        if (averaged_streamfunction_fg_original[k, i] > 0 and trend_fg_orig == 'increasing' and h_fg_orig == True) or (averaged_streamfunction_fg_original[k, i] < 0 and trend_fg_orig == 'decreasing' and h_fg_orig == True):
            fg_original_trend[k, i] = 1
        elif (averaged_streamfunction_fg_original[k, i] > 0 and trend_fg_orig == 'decreasing' and h_fg_orig == True) or (averaged_streamfunction_fg_original[k, i] < 0 and trend_fg_orig == 'increasing' and h_fg_orig == True):
            fg_original_trend[k, i] = -1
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

averaged_streamfunction_ai_original = averaged_streamfunction_ai_original/(10**11)
averaged_streamfunction_fg_original = averaged_streamfunction_fg_original/(10**11)
averaged_streamfunction_an_original = averaged_streamfunction_an_original/(10**11)
averaged_streamfunction_ai_reconstructed = averaged_streamfunction_ai_reconstructed/(10**11)
averaged_streamfunction_fg_reconstructed = averaged_streamfunction_fg_reconstructed/(10**11)
averaged_streamfunction_an_reconstructed = averaged_streamfunction_an_reconstructed/(10**11)
averaged_streamfunction_radiosondes_reconstructed = averaged_streamfunction_radiosondes_reconstructed/(10**11)

plt.figure(figsize=fig_size_4)
sub_plot = plt.subplot()
_min = np.nanmin(averaged_streamfunction_an_original)
_max = np.nanmax(averaged_streamfunction_an_original)
plt_range = [-1.5, -1., -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1., 1.5]
#plt_range = np.linspace(_min, _max, 11)
plt_ticks = plt_range
plot = plt.contourf(unique_lats[(np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], grid_levels_mod, averaged_streamfunction_an_original[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], plt_range, cmap=cmap_two_way, extend='both', levels=plt_range)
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
plt.savefig(directory_name+"/streamfunction_{0}_analysis_original_average_{1}_{2}_year_{3}_12hours_without_caption.pdf".format(reanalysis, int(years[0]), int(years[-1]), area), dpi=300)
title = r"$\bar\psi_{ERA5}$, original"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_{0}_analysis_original_average_{1}_{2}_year_{3}_12hours.pdf".format(reanalysis, int(years[0]), int(years[-1]), area), dpi=300)

plt.figure(figsize=fig_size_2)
sub_plot = plt.subplot()
_min = np.nanmin(averaged_streamfunction_ai_reconstructed)
_max = np.nanmax(averaged_streamfunction_ai_reconstructed)
plt_range = [-1.5, -1., -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1., 1.5]
plt_range = [0.1*plt_range[k] for k in range(len(plt_range))]
contour_range_averaged = [-2.5, -2., -1.5, -1., -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1., 1.5, 2., 2.5]
#plt_range = np.linspace(_min, _max, 11)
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
#title = u"A\n"r"$\psi^{inc}$"+", MAE reconstruction from {0}".format(reanalysis_name)
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_{0}_analysis_increments_reconstruction_average_{1}_{2}_year_{3}.pdf".format(reanalysis, int(years[0]), int(years[-1]), area), dpi=300)

X_ai_year_orig = []
Y_ai_year_orig = []
    
for k in range(len(grid_levels_mod)):
    for i in range(len(np.argwhere(ai_original_trend!=0)[:, 0])):
        if ((grid_levels_mod[k] % 25 == 0 or grid_levels_mod[k] % 50 == 1) and k == np.argwhere(ai_original_trend!=0)[i, 0] and (np.argwhere(ai_original_trend!=0)[i, 1] % 2 == 0)):
            X_ai_year_orig.append(unique_lats[np.argwhere(ai_original_trend!=0)[i, 1]])
            Y_ai_year_orig.append(grid_levels_mod[np.argwhere(ai_original_trend!=0)[i, 0]])

print(X_ai_year_orig)
print(Y_ai_year_orig)

X_fg_year_orig = []
Y_fg_year_orig = []
    
for k in range(len(grid_levels_mod)):
    for i in range(len(np.argwhere(fg_original_trend!=0)[:, 0])):
        if ((grid_levels_mod[k] % 25 == 0 or grid_levels_mod[k] % 50 == 1) and k == np.argwhere(fg_original_trend!=0)[i, 0] and (np.argwhere(fg_original_trend!=0)[i, 1] % 2 == 0)):
            X_fg_year_orig.append(unique_lats[np.argwhere(fg_original_trend!=0)[i, 1]])
            Y_fg_year_orig.append(grid_levels_mod[np.argwhere(fg_original_trend!=0)[i, 0]])

print(X_fg_year_orig)
print(Y_fg_year_orig)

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
_min = np.nanmin(streamfunction_ai_original_trend)
_max = np.nanmax(streamfunction_ai_original_trend)
plt_range = [-7.5, -5., -3., -1.5, -0.5, 0.5, 1.5, 3., 5., 7.5]
contour_range_averaged = [-2.5, -2., -1.5, -1., -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1., 1.5, 2., 2.5]
#plt_range = np.linspace(_min, _max, 11)
plt_ticks = plt_range
plot = plt.contourf(unique_lats[(np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], grid_levels_mod, streamfunction_ai_original_trend[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], plt_range, cmap=cmap_two_way, extend='both', levels=plt_range)
plt.plot(X_ai_year_orig, Y_ai_year_orig, "kx", markersize=6)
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
plt.savefig(directory_name+"/streamfunction_{0}_trend_MK_{1}_{2}_analysis_increments_year_{3}_original_mod_without_caption.pdf".format(reanalysis, int(years[0]), int(years[-1]), area), dpi=300)
title = "ERA5 original"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_{0}_trend_MK_{1}_{2}_analysis_increments_year_{3}_original_mod.pdf".format(reanalysis, int(years[0]), int(years[-1]), area), dpi=300)

plt.figure(figsize=fig_size_4)
sub_plot = plt.subplot()
_min = np.nanmin(streamfunction_ai_original_trend)
_max = np.nanmax(streamfunction_ai_original_trend)
plt_range = [-7.5, -5., -3., -1.5, -0.5, 0.5, 1.5, 3., 5., 7.5]
contour_range_averaged = [-2.5, -2., -1.5, -1., -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1., 1.5, 2., 2.5]
#plt_range = np.linspace(_min, _max, 11)
plt_ticks = plt_range
plot = plt.contourf(unique_lats[(np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], grid_levels_mod, streamfunction_ai_original_trend[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], plt_range, cmap=cmap_two_way, extend='both', levels=plt_range)
plt.plot(X_ai_year_orig, Y_ai_year_orig, "kx", markersize=6)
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
plt.savefig(directory_name+"/streamfunction_{0}_trend_MK_{1}_{2}_analysis_increments_year_{3}_original_without_caption.pdf".format(reanalysis, int(years[0]), int(years[-1]), area), dpi=300)
title = "Analysis increments, ERA5 original"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_{0}_trend_MK_{1}_{2}_analysis_increments_year_{3}_original.pdf".format(reanalysis, int(years[0]), int(years[-1]), area), dpi=300)

plt.figure(figsize=fig_size_4)
sub_plot = plt.subplot()
_min = np.nanmin(streamfunction_fg_original_trend)
_max = np.nanmax(streamfunction_fg_original_trend)
plt_range = [-7.5, -5., -3., -1.5, -0.5, 0.5, 1.5, 3., 5., 7.5]
contour_range_averaged = [-2.5, -2., -1.5, -1., -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1., 1.5, 2., 2.5]
#plt_range = np.linspace(_min, _max, 11)
plt_ticks = plt_range
plot = plt.contourf(unique_lats[(np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], grid_levels_mod, streamfunction_fg_original_trend[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], plt_range, cmap=cmap_two_way, extend='both', levels=plt_range)
plt.plot(X_fg_year_orig, Y_fg_year_orig, "kx", markersize=6)
plt.contour(unique_lats[(np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], grid_levels_mod, averaged_streamfunction_fg_original[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], contour_range_averaged, colors=colors_averaged, linewidths=2.5, linestyles='solid', extend='both')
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
plt.savefig(directory_name+"/streamfunction_{0}_trend_MK_{1}_{2}_background_year_{3}_original_without_caption.pdf".format(reanalysis, int(years[0]), int(years[-1]), area), dpi=300)
title = "Background, ERA5 original"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_{0}_trend_MK_{1}_{2}_background_year_{3}_original.pdf".format(reanalysis, int(years[0]), int(years[-1]), area), dpi=300)

plt.figure(figsize=fig_size_4)
sub_plot = plt.subplot()
_min = np.nanmin(streamfunction_an_original_trend)
_max = np.nanmax(streamfunction_an_original_trend)
plt_range = [-7.5, -5., -3., -1.5, -0.5, 0.5, 1.5, 3., 5., 7.5]
contour_range_averaged = [-2.5, -2., -1.5, -1., -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1., 1.5, 2., 2.5]
#plt_range = np.linspace(_min, _max, 11)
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
#plt_range = np.linspace(_min, _max, 11)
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
title = "MAE reconstruction"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_{0}_trend_MK_{1}_{2}_analysis_increments_year_{3}_reconstructed_mod.pdf".format(reanalysis, int(years[0]), int(years[-1]), area), dpi=300)

plt.figure(figsize=fig_size_4)
sub_plot = plt.subplot()
_min = np.nanmin(streamfunction_ai_reconstructed_trend)
_max = np.nanmax(streamfunction_ai_reconstructed_trend)
plt_range = [-7.5, -5., -3., -1.5, -0.5, 0.5, 1.5, 3., 5., 7.5]
contour_range_averaged = [-2.5, -2., -1.5, -1., -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1., 1.5, 2., 2.5]
#plt_range = np.linspace(_min, _max, 11)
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
#plt_range = np.linspace(_min, _max, 11)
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
#plt_range = np.linspace(_min, _max, 11)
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
plt.savefig(directory_name+"/streamfunction_{0}_trend_MK_{1}_{2}_analysis_year_{3}_reconstructed_mod_without_caption.pdf".format(reanalysis, int(years[0]), int(years[-1]), area), dpi=300)
title = "ERA5 analysis"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_{0}_trend_MK_{1}_{2}_analysis_year_{3}_reconstructed_mod.pdf".format(reanalysis, int(years[0]), int(years[-1]), area), dpi=300)

plt.figure(figsize=fig_size_4)
sub_plot = plt.subplot()
_min = np.nanmin(streamfunction_an_reconstructed_trend)
_max = np.nanmax(streamfunction_an_reconstructed_trend)
plt_range = [-7.5, -5., -3., -1.5, -0.5, 0.5, 1.5, 3., 5., 7.5]
contour_range_averaged = [-2.5, -2., -1.5, -1., -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1., 1.5, 2., 2.5]
#plt_range = np.linspace(_min, _max, 11)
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
#plt_range = np.linspace(_min, _max, 11)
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
plt.savefig(directory_name+"/streamfunction_observations_trend_MK_{0}_{1}_year_{2}_reconstructed_mod_without_caption.pdf".format(int(years[0]), int(years[-1]), area), dpi=300)
title = "Observations"
sub_plot.set_title(title, y=1.02)
plt.tight_layout()
plt.savefig(directory_name+"/streamfunction_observations_trend_MK_{0}_{1}_year_{2}_reconstructed_mod.pdf".format(int(years[0]), int(years[-1]), area), dpi=300)

plt.figure(figsize=fig_size_4)
sub_plot = plt.subplot()
_min = np.nanmin(streamfunction_radiosondes_reconstructed_trend)
_max = np.nanmax(streamfunction_radiosondes_reconstructed_trend)
plt_range = [-7.5, -5., -3., -1.5, -0.5, 0.5, 1.5, 3., 5., 7.5]
contour_range_averaged = [-2.5, -2., -1.5, -1., -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1., 1.5, 2., 2.5]
#plt_range = np.linspace(_min, _max, 11)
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

for m in range(8):
    streamfunction_an_ERA5_original_averaged_5year = np.mean(streamfunction_an_ERA5_original[5*m+1:5*(m+1)+1, :, :], axis=0)
    streamfunction_ai_ERA5_original_averaged_5year = np.mean(streamfunction_ai_ERA5_original[5*m+1:5*(m+1)+1, :, :], axis=0)
    streamfunction_an_ERA5_original_averaged_5year = streamfunction_an_ERA5_original_averaged_5year/(10**11)
    streamfunction_ai_ERA5_original_averaged_5year = streamfunction_ai_ERA5_original_averaged_5year/(10**11)
    if m < 4:
        streamfunction_an_ERA5_original_averaged_10year = np.mean(streamfunction_an_ERA5_original[10*m+1:10*(m+1)+1, :, :], axis=0)
        streamfunction_ai_ERA5_original_averaged_10year = np.mean(streamfunction_ai_ERA5_original[10*m+1:10*(m+1)+1, :, :], axis=0)
        streamfunction_an_ERA5_original_averaged_10year = streamfunction_an_ERA5_original_averaged_10year/(10**11)
        streamfunction_ai_ERA5_original_averaged_10year = streamfunction_ai_ERA5_original_averaged_10year/(10**11)
    
    averaged_streamfunction_ai_reconstructed_5year = np.nanmean(streamfunction_ai_reconstructed[5*m+1:5*(m+1)+1, :, :], axis=0)
    averaged_streamfunction_an_reconstructed_5year = np.nanmean(streamfunction_an_reconstructed[5*m+1:5*(m+1)+1, :, :], axis=0)
    averaged_streamfunction_ai_reconstructed_5year = averaged_streamfunction_ai_reconstructed_5year/(10**11)
    averaged_streamfunction_an_reconstructed_5year = averaged_streamfunction_an_reconstructed_5year/(10**11)
    if m < 4:
        averaged_streamfunction_ai_reconstructed_10year = np.mean(streamfunction_ai_reconstructed[10*m+1:10*(m+1)+1, :, :], axis=0)
        averaged_streamfunction_an_reconstructed_10year = np.mean(streamfunction_an_reconstructed[10*m+1:10*(m+1)+1, :, :], axis=0)
        averaged_streamfunction_ai_reconstructed_10year = averaged_streamfunction_ai_reconstructed_10year/(10**11)
        averaged_streamfunction_an_reconstructed_10year = averaged_streamfunction_an_reconstructed_10year/(10**11)

    plt.figure(figsize=fig_size_2)
    sub_plot = plt.subplot()
    _min = np.nanmin(streamfunction_ai_ERA5_original_averaged_5year[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1])
    _max = np.nanmax(streamfunction_ai_ERA5_original_averaged_5year[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1])
    plt_range = [-1.5, -1., -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1., 1.5]
    plt_range = [0.1*plt_range[k] for k in range(len(plt_range))]
    contour_range_averaged = [-2.5, -2., -1.5, -1., -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1., 1.5, 2., 2.5]
    #plt_range = np.linspace(_min, _max, 11)
    plt_ticks = plt_range
    plot = plt.contourf(unique_lats[(np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], grid_levels_mod, streamfunction_ai_ERA5_original_averaged_5year[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], plt_range, cmap=cmap_two_way, extend='both', levels=plt_range)
    plt.contour(unique_lats[(np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], grid_levels_mod, streamfunction_an_ERA5_original_averaged_5year[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], contour_range_averaged, colors=colors_averaged, linewidths=2.5, linestyles='solid', extend='both')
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
    plt.savefig(directory_name+"/streamfunction_{0}_analysis_increments_average_{1}_{2}_year_{3}_without_caption.pdf".format(reanalysis, int(years[5*m+1]), int(years[5*(m+1)]), area), dpi=300)
    title = r"$\psi_{"+str(int(years[5*m+1]))+"-"+str(int(years[5*(m+1)]))+"}^{inc}$"+", {0} original".format(reanalysis_name)
    sub_plot.set_title(title, y=1.02)
    plt.tight_layout()
    plt.savefig(directory_name+"/streamfunction_{0}_analysis_increments_average_{1}_{2}_year_{3}.pdf".format(reanalysis, int(years[5*m+1]), int(years[5*(m+1)]), area), dpi=300)

    plt.figure(figsize=fig_size_2)
    sub_plot = plt.subplot()
    _min = np.nanmin(averaged_streamfunction_ai_reconstructed_5year)
    _max = np.nanmax(averaged_streamfunction_ai_reconstructed_5year)
    plt_range = [-1.5, -1., -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1., 1.5]
    plt_range = [0.1*plt_range[k] for k in range(len(plt_range))]
    contour_range_averaged = [-2.5, -2., -1.5, -1., -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1., 1.5, 2., 2.5]
    #plt_range = np.linspace(_min, _max, 11)
    plt_ticks = plt_range
    plot = plt.contourf(unique_lats[(np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], grid_levels_mod, averaged_streamfunction_ai_reconstructed_5year[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], plt_range, cmap=cmap_two_way, extend='both', levels=plt_range)
    plt.contour(unique_lats[(np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], grid_levels_mod, averaged_streamfunction_an_reconstructed_5year[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], contour_range_averaged, colors=colors_averaged, linewidths=2.5, linestyles='solid', extend='both')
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
    plt.savefig(directory_name+"/streamfunction_{0}_analysis_increments_reconstruction_average_{1}_{2}_year_{3}_without_caption.pdf".format(reanalysis, int(years[5*m+1]), int(years[5*(m+1)]), area), dpi=300)
    title = r"$\psi_{"+str(int(years[5*m+1]))+"-"+str(int(years[5*(m+1)]))+"}^{inc}$"
    #title = u"A\n"r"$\psi^{inc}$"+", MAE reconstruction from {0}".format(reanalysis_name)
    sub_plot.set_title(title, y=1.02)
    plt.tight_layout()
    plt.savefig(directory_name+"/streamfunction_{0}_analysis_increments_reconstruction_average_{1}_{2}_year_{3}.pdf".format(reanalysis, int(years[5*m+1]), int(years[5*(m+1)]), area), dpi=300)

    if m < 4:
        plt.figure(figsize=fig_size_2)
        sub_plot = plt.subplot()
        _min = np.nanmin(streamfunction_ai_ERA5_original_averaged_10year[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1])
        _max = np.nanmax(streamfunction_ai_ERA5_original_averaged_10year[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1])
        plt_range = [-1.5, -1., -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1., 1.5]
        plt_range = [0.1*plt_range[k] for k in range(len(plt_range))]
        contour_range_averaged = [-2.5, -2., -1.5, -1., -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1., 1.5, 2., 2.5]
        #plt_range = np.linspace(_min, _max, 11)
        plt_ticks = plt_range
        plot = plt.contourf(unique_lats[(np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], grid_levels_mod, streamfunction_ai_ERA5_original_averaged_10year[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], plt_range, cmap=cmap_two_way, extend='both', levels=plt_range)
        plt.contour(unique_lats[(np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], grid_levels_mod, streamfunction_an_ERA5_original_averaged_10year[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], contour_range_averaged, colors=colors_averaged, linewidths=2.5, linestyles='solid', extend='both')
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
        plt.savefig(directory_name+"/streamfunction_{0}_analysis_increments_average_{1}_{2}_year_{3}_without_caption.pdf".format(reanalysis, int(years[10*m+1]), int(years[10*(m+1)]), area), dpi=300)
        title = r"$\psi_{"+str(int(years[10*m+1]))+"-"+str(int(years[10*(m+1)]))+"}^{inc}$"+", {0} original".format(reanalysis_name)
        sub_plot.set_title(title, y=1.02)
        plt.tight_layout()
        plt.savefig(directory_name+"/streamfunction_{0}_analysis_increments_average_{1}_{2}_year_{3}.pdf".format(reanalysis, int(years[10*m+1]), int(years[10*(m+1)]), area), dpi=300)

        plt.figure(figsize=fig_size_2)
        sub_plot = plt.subplot()
        _min = np.nanmin(averaged_streamfunction_ai_reconstructed_10year)
        _max = np.nanmax(averaged_streamfunction_ai_reconstructed_10year)
        plt_range = [-1.5, -1., -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1., 1.5]
        plt_range = [0.1*plt_range[k] for k in range(len(plt_range))]
        contour_range_averaged = [-2.5, -2., -1.5, -1., -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1., 1.5, 2., 2.5]
        #plt_range = np.linspace(_min, _max, 11)
        plt_ticks = plt_range
        plot = plt.contourf(unique_lats[(np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], grid_levels_mod, averaged_streamfunction_ai_reconstructed_10year[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], plt_range, cmap=cmap_two_way, extend='both', levels=plt_range)
        plt.contour(unique_lats[(np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], grid_levels_mod, averaged_streamfunction_an_reconstructed_10year[:, (np.argwhere(unique_lats <= 50.)[0][0]):(np.argwhere(unique_lats >= -50.)[-1][0])+1], contour_range_averaged, colors=colors_averaged, linewidths=2.5, linestyles='solid', extend='both')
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
        plt.savefig(directory_name+"/streamfunction_{0}_analysis_increments_reconstruction_average_{1}_{2}_year_{3}_without_caption.pdf".format(reanalysis, int(years[10*m+1]), int(years[10*(m+1)]), area), dpi=300)
        title = r"$\psi_{"+str(int(years[10*m+1]))+"-"+str(int(years[10*(m+1)]))+"}^{inc}$"
        #title = u"A\n"r"$\psi^{inc}$"+", MAE reconstruction from {0}".format(reanalysis_name)
        sub_plot.set_title(title, y=1.02)
        plt.tight_layout()
        plt.savefig(directory_name+"/streamfunction_{0}_analysis_increments_reconstruction_average_{1}_{2}_year_{3}.pdf".format(reanalysis, int(years[10*m+1]), int(years[10*(m+1)]), area), dpi=300)

average_NHC = np.load("ERA5_average_NHC_1980_2024_global_year_12hours.npy")
average_SHC = np.load("ERA5_average_SHC_1980_2024_global_year_12hours.npy")

average_NHC = average_NHC/(10**11)
average_SHC = average_SHC/(10**11)

plt.figure(figsize=fig_size_4)
sub_plot = plt.subplot()
_min = min(min(average_NHC), min(average_SHC))
_max = max(max(average_NHC), max(average_SHC))
print(_min, _max)
plt.plot(years, average_SHC, color='blue', linestyle='-', linewidth=2, marker='o', markersize=6, label='$\psi^{SHC}$')
plt.plot(years, average_NHC, color='red', linestyle='-', linewidth=2, marker='o', markersize=6, label='$\psi^{NHC}$')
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
#sub_plot.set_ylim(_min, _max)
sub_plot.set_yticks(np.linspace(-0.6, 0.6, 7))
sub_plot.set_yticks(np.linspace(-0.6, 0.6, 13), minor=True)
#sub_plot.set_yticks(np.linspace(_min, _max, 11))
sub_plot.yaxis.grid(which='major', color='grey', linestyle=':', linewidth=0.5)
sub_plot.yaxis.grid(which='minor', color='grey', linestyle=':', linewidth=0.5)
title = r"$\psi$(t)"+", {0}, {1}-{2}, {3}".format(reanalysis, int(years[0]), int(years[-1]), area)
sub_plot.set_title(title, y=1.01)
plt.savefig(directory_name+"/streamfunction_{0}_time_series_NHC_SHC_{1}_{2}_{3}_original_space.pdf".format(reanalysis, int(years[0]), int(years[-1]), area), dpi=300)

print("End of computation and plotting: "+ctime())

t2 = time.time()
t = t2 - t1
print("It lasted "+str(t)+" seconds or "+str(int(t/3600))+" h, "+str(int((t-3600*int(t/3600))/60))+" min and "+str(t-3600*int(t/3600)-60*int((t-3600*int(t/3600))/60))+" s.")