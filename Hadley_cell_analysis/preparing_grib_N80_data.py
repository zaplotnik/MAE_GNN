#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import gc
import time
from time import ctime
import numpy as np
import pandas as pd
from netCDF4 import Dataset as NetCDFFile
import xarray
from cfgrib import xarray_to_grib
from calendar import monthrange

print("Start of reading, computation and writing data: "+ctime())

t1 = time.time()

pressure = np.load("additional_files/grid_levels.npy")
lat = np.load("additional_files/grid_lats.npy")
lon = np.load("additional_files/grid_lons.npy")
time_steps = pd.date_range(start="1979-01-01 00:00:00", end="2024-12-01 12:00:00", freq="12H").to_numpy()

print(pressure)
print(lat)
print(lon)
print(time_steps)

mer_wind_background_ERA5 = np.zeros((12*2*46, 13, 181, 360), dtype=np.float32)
mer_wind_analysis_ERA5 = np.zeros((12*2*46, 13, 181, 360), dtype=np.float32)
mer_wind_analysis_increments_ERA5 = np.zeros((12*2*46, 13, 181, 360), dtype=np.float32)
mer_wind_analysis_JRA3Q = np.zeros((12*2*46, 13, 145, 288), dtype=np.float32)
mer_wind_analysis_JRA55 = np.zeros((12*2*46, 13, 145, 288), dtype=np.float32)
mer_wind_analysis_MERRA2 = np.zeros((12*2*46, 13, 361, 576), dtype=np.float32)
mer_wind_analysis_NOAA = np.zeros((12*2*46, 13, 181, 360), dtype=np.float32)
mer_wind_climate_model = np.zeros((12*2*46, 13, 192, 288), dtype=np.float32)

print("Computing monthly means for climate model. ", ctime())

mer_wind_data_1 = NetCDFFile("va_Amon_CESM2_historical_r1i1p1f1_gn_19790115-20141215.nc")
mer_wind_data_2 = NetCDFFile("va_Amon_CESM2_ssp245_r4i1p1f1_gn_20150115-20241215.nc")

mer_wind_1 = mer_wind_data_1.variables['va'][:,:,:,:]   # meridional wind from CESM2 in whole 3D grid
mer_wind_2 = mer_wind_data_2.variables['va'][:,:,:,:]   # meridional wind from CESM2 in whole 3D grid
time_1 = mer_wind_data_1.variables['time'][:]            # days since 1. 1. 0001

_lon_ = mer_wind_data_1.dimensions['lon']                # 288
_lat_ = mer_wind_data_1.dimensions['lat']                # 192
_lon_ = mer_wind_data_1.variables['lon'][:]              # longitude from 0° to 358.75°
_lat_ = mer_wind_data_1.variables['lat'][:]              # latitude from -90° to 90°
level = mer_wind_data_1.variables['plev'][:]             # pressure level in hPa from 100000 Pa to 100 Pa

print(_lon_)
print(_lat_)
print(level)

level = np.array(level/100.)
print(level)

mer_wind_data_1.close()
mer_wind_data_2.close()

mer_wind = np.concatenate((mer_wind_1, mer_wind_2), axis=0)

mer_wind_monthly_00 = mer_wind[:, :, :, :]
mer_wind_monthly_12 = mer_wind[:, :, :, :]

del mer_wind
gc.collect()

for n in range(len(mer_wind_monthly_00)):
    for p in range(len(pressure)):
        mer_wind_climate_model[2*n, p, :, :] = mer_wind_monthly_00[n, list(level).index(pressure[p]), ::-1, :]
        mer_wind_climate_model[2*n+1, p, :, :] = mer_wind_monthly_12[n, list(level).index(pressure[p]), ::-1, :]

del mer_wind_monthly_00, mer_wind_monthly_12
gc.collect()

lon = np.zeros(288, dtype=np.float64)
lat = np.zeros(192, dtype=np.float64)

# writing pressure, lon and lat values in right order
lat[:] = _lat_[::-1]
lon[:] = _lon_[:]

ds_climate_model = xarray.Dataset(
    {"v": (("time", "isobaricInhPa", "latitude", "longitude"), mer_wind_climate_model)},
    coords={
        "time": time_steps,
        "isobaricInhPa": pressure,
        "latitude": lat,
        "longitude": lon,
    },
)
print(ds_climate_model)
print(ds_climate_model.v)
xarray_to_grib.to_grib(ds_climate_model, "CESM2_data_regular.grib")

grid_lon, grid_lat = np.meshgrid(lon, lat)
print(grid_lon)
print(grid_lat)

np.save("meridional_wind_CESM2_1979_2024_monthly_means.npy", mer_wind_climate_model)
np.save("CESM2_grid_latitudes.npy", grid_lat)
np.save("CESM2_grid_longitudes.npy", grid_lon)
np.save("CESM2_latitudes.npy", lat)
np.save("CESM2_longitudes.npy", lon)

print("Computing monthly means for ERA5. ", ctime())

for year in range(1979, 2025):
    mer_wind_bg = np.load("meridional_wind_forecast_{0}.npy".format(int(year)))    # meridional wind background from ERA5 (1979-2024) in whole 3D grid
    mer_wind_an = np.load("meridional_wind_analysis_{0}.npy".format(int(year)))    # meridional wind background from ERA5 (1979-2024) in whole 3D grid
    mer_wind_ai = np.load("meridional_wind_increments_{0}.npy".format(int(year)))    # meridional wind background from ERA5 (1979-2024) in whole 3D grid
    if year == 1979:
        _lon_ = np.load("longitude_increments.npy")
        _lat_ = np.load("latitude_increments.npy")
        level = np.load("pressure_increments.npy")

        print(_lon_)
        print(_lat_)
        print(level)
    
    mer_wind_bg_mod_00 = mer_wind_bg[::2, :, :, :]
    mer_wind_bg_mod_12 = mer_wind_bg[1::2, :, :, :]
    mer_wind_an_mod_00 = mer_wind_an[::2, :, :, :]
    mer_wind_an_mod_12 = mer_wind_an[1::2, :, :, :]
    mer_wind_ai_mod_00 = mer_wind_ai[::2, :, :, :]
    mer_wind_ai_mod_12 = mer_wind_ai[1::2, :, :, :]

    del mer_wind_bg, mer_wind_an, mer_wind_ai
    gc.collect()

    if year % 4 == 0 and (year % 100 != 0 or year % 400 == 0):
        N_year = 366
        N_jan = 31
        N_feb = 60
        N_mar = 91
        N_apr = 121
        N_may = 152
        N_jun = 182
        N_jul = 213
        N_aug = 244
        N_sep = 274
        N_oct = 305
        N_nov = 335
    else:
        N_year = 365
        N_jan = 31
        N_feb = 59
        N_mar = 90
        N_apr = 120
        N_may = 151
        N_jun = 181
        N_jul = 212
        N_aug = 243
        N_sep = 273
        N_oct = 304
        N_nov = 334
    
    #for month in range(1, 13):
    mer_wind_bg_monthly_00_jan = np.mean(mer_wind_bg_mod_00[0:N_jan, :, :, :], axis=0)
    mer_wind_bg_monthly_12_jan = np.mean(mer_wind_bg_mod_12[0:N_jan, :, :, :], axis=0)
    mer_wind_bg_monthly_00_feb = np.mean(mer_wind_bg_mod_00[N_jan:N_feb, :, :, :], axis=0)
    mer_wind_bg_monthly_12_feb = np.mean(mer_wind_bg_mod_12[N_jan:N_feb, :, :, :], axis=0)
    mer_wind_bg_monthly_00_mar = np.mean(mer_wind_bg_mod_00[N_feb:N_mar, :, :, :], axis=0)
    mer_wind_bg_monthly_12_mar = np.mean(mer_wind_bg_mod_12[N_feb:N_mar, :, :, :], axis=0)
    mer_wind_bg_monthly_00_apr = np.mean(mer_wind_bg_mod_00[N_mar:N_apr, :, :, :], axis=0)
    mer_wind_bg_monthly_12_apr = np.mean(mer_wind_bg_mod_12[N_mar:N_apr, :, :, :], axis=0)
    mer_wind_bg_monthly_00_may = np.mean(mer_wind_bg_mod_00[N_apr:N_may, :, :, :], axis=0)
    mer_wind_bg_monthly_12_may = np.mean(mer_wind_bg_mod_12[N_apr:N_may, :, :, :], axis=0)
    mer_wind_bg_monthly_00_jun = np.mean(mer_wind_bg_mod_00[N_may:N_jun, :, :, :], axis=0)
    mer_wind_bg_monthly_12_jun = np.mean(mer_wind_bg_mod_12[N_may:N_jun, :, :, :], axis=0)
    mer_wind_bg_monthly_00_jul = np.mean(mer_wind_bg_mod_00[N_jun:N_jul, :, :, :], axis=0)
    mer_wind_bg_monthly_12_jul = np.mean(mer_wind_bg_mod_12[N_jun:N_jul, :, :, :], axis=0)
    mer_wind_bg_monthly_00_aug = np.mean(mer_wind_bg_mod_00[N_jul:N_aug, :, :, :], axis=0)
    mer_wind_bg_monthly_12_aug = np.mean(mer_wind_bg_mod_12[N_jul:N_aug, :, :, :], axis=0)
    mer_wind_bg_monthly_00_sep = np.mean(mer_wind_bg_mod_00[N_aug:N_sep, :, :, :], axis=0)
    mer_wind_bg_monthly_12_sep = np.mean(mer_wind_bg_mod_12[N_aug:N_sep, :, :, :], axis=0)
    mer_wind_bg_monthly_00_oct = np.mean(mer_wind_bg_mod_00[N_sep:N_oct, :, :, :], axis=0)
    mer_wind_bg_monthly_12_oct = np.mean(mer_wind_bg_mod_12[N_sep:N_oct, :, :, :], axis=0)
    mer_wind_bg_monthly_00_nov = np.mean(mer_wind_bg_mod_00[N_oct:N_nov, :, :, :], axis=0)
    mer_wind_bg_monthly_12_nov = np.mean(mer_wind_bg_mod_12[N_oct:N_nov, :, :, :], axis=0)
    mer_wind_bg_monthly_00_dec = np.mean(mer_wind_bg_mod_00[N_nov:, :, :, :], axis=0)
    mer_wind_bg_monthly_12_dec = np.mean(mer_wind_bg_mod_12[N_nov:, :, :, :], axis=0)
    
    if year == 1979:
        mer_wind_an_monthly_00_jan = np.mean(mer_wind_an_mod_00[1:N_jan, :, :, :], axis=0)
    else:
        mer_wind_an_monthly_00_jan = np.mean(mer_wind_an_mod_00[0:N_jan, :, :, :], axis=0)
    mer_wind_an_monthly_12_jan = np.mean(mer_wind_an_mod_12[0:N_jan, :, :, :], axis=0)
    mer_wind_an_monthly_00_feb = np.mean(mer_wind_an_mod_00[N_jan:N_feb, :, :, :], axis=0)
    mer_wind_an_monthly_12_feb = np.mean(mer_wind_an_mod_12[N_jan:N_feb, :, :, :], axis=0)
    mer_wind_an_monthly_00_mar = np.mean(mer_wind_an_mod_00[N_feb:N_mar, :, :, :], axis=0)
    mer_wind_an_monthly_12_mar = np.mean(mer_wind_an_mod_12[N_feb:N_mar, :, :, :], axis=0)
    mer_wind_an_monthly_00_apr = np.mean(mer_wind_an_mod_00[N_mar:N_apr, :, :, :], axis=0)
    mer_wind_an_monthly_12_apr = np.mean(mer_wind_an_mod_12[N_mar:N_apr, :, :, :], axis=0)
    mer_wind_an_monthly_00_may = np.mean(mer_wind_an_mod_00[N_apr:N_may, :, :, :], axis=0)
    mer_wind_an_monthly_12_may = np.mean(mer_wind_an_mod_12[N_apr:N_may, :, :, :], axis=0)
    mer_wind_an_monthly_00_jun = np.mean(mer_wind_an_mod_00[N_may:N_jun, :, :, :], axis=0)
    mer_wind_an_monthly_12_jun = np.mean(mer_wind_an_mod_12[N_may:N_jun, :, :, :], axis=0)
    mer_wind_an_monthly_00_jul = np.mean(mer_wind_an_mod_00[N_jun:N_jul, :, :, :], axis=0)
    mer_wind_an_monthly_12_jul = np.mean(mer_wind_an_mod_12[N_jun:N_jul, :, :, :], axis=0)
    mer_wind_an_monthly_00_aug = np.mean(mer_wind_an_mod_00[N_jul:N_aug, :, :, :], axis=0)
    mer_wind_an_monthly_12_aug = np.mean(mer_wind_an_mod_12[N_jul:N_aug, :, :, :], axis=0)
    mer_wind_an_monthly_00_sep = np.mean(mer_wind_an_mod_00[N_aug:N_sep, :, :, :], axis=0)
    mer_wind_an_monthly_12_sep = np.mean(mer_wind_an_mod_12[N_aug:N_sep, :, :, :], axis=0)
    mer_wind_an_monthly_00_oct = np.mean(mer_wind_an_mod_00[N_sep:N_oct, :, :, :], axis=0)
    mer_wind_an_monthly_12_oct = np.mean(mer_wind_an_mod_12[N_sep:N_oct, :, :, :], axis=0)
    mer_wind_an_monthly_00_nov = np.mean(mer_wind_an_mod_00[N_oct:N_nov, :, :, :], axis=0)
    mer_wind_an_monthly_12_nov = np.mean(mer_wind_an_mod_12[N_oct:N_nov, :, :, :], axis=0)
    mer_wind_an_monthly_00_dec = np.mean(mer_wind_an_mod_00[N_nov:, :, :, :], axis=0)
    mer_wind_an_monthly_12_dec = np.mean(mer_wind_an_mod_12[N_nov:, :, :, :], axis=0)

    if year == 1979:
        mer_wind_ai_monthly_00_jan = np.mean(mer_wind_ai_mod_00[1:N_jan, :, :, :], axis=0)
    else:
        mer_wind_ai_monthly_00_jan = np.mean(mer_wind_ai_mod_00[0:N_jan, :, :, :], axis=0)
    mer_wind_ai_monthly_12_jan = np.mean(mer_wind_ai_mod_12[0:N_jan, :, :, :], axis=0)
    mer_wind_ai_monthly_00_feb = np.mean(mer_wind_ai_mod_00[N_jan:N_feb, :, :, :], axis=0)
    mer_wind_ai_monthly_12_feb = np.mean(mer_wind_ai_mod_12[N_jan:N_feb, :, :, :], axis=0)
    mer_wind_ai_monthly_00_mar = np.mean(mer_wind_ai_mod_00[N_feb:N_mar, :, :, :], axis=0)
    mer_wind_ai_monthly_12_mar = np.mean(mer_wind_ai_mod_12[N_feb:N_mar, :, :, :], axis=0)
    mer_wind_ai_monthly_00_apr = np.mean(mer_wind_ai_mod_00[N_mar:N_apr, :, :, :], axis=0)
    mer_wind_ai_monthly_12_apr = np.mean(mer_wind_ai_mod_12[N_mar:N_apr, :, :, :], axis=0)
    mer_wind_ai_monthly_00_may = np.mean(mer_wind_ai_mod_00[N_apr:N_may, :, :, :], axis=0)
    mer_wind_ai_monthly_12_may = np.mean(mer_wind_ai_mod_12[N_apr:N_may, :, :, :], axis=0)
    mer_wind_ai_monthly_00_jun = np.mean(mer_wind_ai_mod_00[N_may:N_jun, :, :, :], axis=0)
    mer_wind_ai_monthly_12_jun = np.mean(mer_wind_ai_mod_12[N_may:N_jun, :, :, :], axis=0)
    mer_wind_ai_monthly_00_jul = np.mean(mer_wind_ai_mod_00[N_jun:N_jul, :, :, :], axis=0)
    mer_wind_ai_monthly_12_jul = np.mean(mer_wind_ai_mod_12[N_jun:N_jul, :, :, :], axis=0)
    mer_wind_ai_monthly_00_aug = np.mean(mer_wind_ai_mod_00[N_jul:N_aug, :, :, :], axis=0)
    mer_wind_ai_monthly_12_aug = np.mean(mer_wind_ai_mod_12[N_jul:N_aug, :, :, :], axis=0)
    mer_wind_ai_monthly_00_sep = np.mean(mer_wind_ai_mod_00[N_aug:N_sep, :, :, :], axis=0)
    mer_wind_ai_monthly_12_sep = np.mean(mer_wind_ai_mod_12[N_aug:N_sep, :, :, :], axis=0)
    mer_wind_ai_monthly_00_oct = np.mean(mer_wind_ai_mod_00[N_sep:N_oct, :, :, :], axis=0)
    mer_wind_ai_monthly_12_oct = np.mean(mer_wind_ai_mod_12[N_sep:N_oct, :, :, :], axis=0)
    mer_wind_ai_monthly_00_nov = np.mean(mer_wind_ai_mod_00[N_oct:N_nov, :, :, :], axis=0)
    mer_wind_ai_monthly_12_nov = np.mean(mer_wind_ai_mod_12[N_oct:N_nov, :, :, :], axis=0)
    mer_wind_ai_monthly_00_dec = np.mean(mer_wind_ai_mod_00[N_nov:, :, :, :], axis=0)
    mer_wind_ai_monthly_12_dec = np.mean(mer_wind_ai_mod_12[N_nov:, :, :, :], axis=0)

    del mer_wind_bg_mod_00, mer_wind_bg_mod_12, mer_wind_an_mod_00, mer_wind_an_mod_12, mer_wind_ai_mod_00, mer_wind_ai_mod_12
    gc.collect()

    for p in range(len(pressure)):
        mer_wind_background_ERA5[24*(year-1979)+0, p, :, :] = mer_wind_bg_monthly_00_jan[list(level).index(pressure[p]), :, :]
        mer_wind_background_ERA5[24*(year-1979)+1, p, :, :] = mer_wind_bg_monthly_12_jan[list(level).index(pressure[p]), :, :]
        mer_wind_background_ERA5[24*(year-1979)+2, p, :, :] = mer_wind_bg_monthly_00_feb[list(level).index(pressure[p]), :, :]
        mer_wind_background_ERA5[24*(year-1979)+3, p, :, :] = mer_wind_bg_monthly_12_feb[list(level).index(pressure[p]), :, :]
        mer_wind_background_ERA5[24*(year-1979)+4, p, :, :] = mer_wind_bg_monthly_00_mar[list(level).index(pressure[p]), :, :]
        mer_wind_background_ERA5[24*(year-1979)+5, p, :, :] = mer_wind_bg_monthly_12_mar[list(level).index(pressure[p]), :, :]
        mer_wind_background_ERA5[24*(year-1979)+6, p, :, :] = mer_wind_bg_monthly_00_apr[list(level).index(pressure[p]), :, :]
        mer_wind_background_ERA5[24*(year-1979)+7, p, :, :] = mer_wind_bg_monthly_12_apr[list(level).index(pressure[p]), :, :]
        mer_wind_background_ERA5[24*(year-1979)+8, p, :, :] = mer_wind_bg_monthly_00_may[list(level).index(pressure[p]), :, :]
        mer_wind_background_ERA5[24*(year-1979)+9, p, :, :] = mer_wind_bg_monthly_12_may[list(level).index(pressure[p]), :, :]
        mer_wind_background_ERA5[24*(year-1979)+10, p, :, :] = mer_wind_bg_monthly_00_jun[list(level).index(pressure[p]), :, :]
        mer_wind_background_ERA5[24*(year-1979)+11, p, :, :] = mer_wind_bg_monthly_12_jun[list(level).index(pressure[p]), :, :]
        mer_wind_background_ERA5[24*(year-1979)+12, p, :, :] = mer_wind_bg_monthly_00_jul[list(level).index(pressure[p]), :, :]
        mer_wind_background_ERA5[24*(year-1979)+13, p, :, :] = mer_wind_bg_monthly_12_jul[list(level).index(pressure[p]), :, :]
        mer_wind_background_ERA5[24*(year-1979)+14, p, :, :] = mer_wind_bg_monthly_00_aug[list(level).index(pressure[p]), :, :]
        mer_wind_background_ERA5[24*(year-1979)+15, p, :, :] = mer_wind_bg_monthly_12_aug[list(level).index(pressure[p]), :, :]
        mer_wind_background_ERA5[24*(year-1979)+16, p, :, :] = mer_wind_bg_monthly_00_sep[list(level).index(pressure[p]), :, :]
        mer_wind_background_ERA5[24*(year-1979)+17, p, :, :] = mer_wind_bg_monthly_12_sep[list(level).index(pressure[p]), :, :]
        mer_wind_background_ERA5[24*(year-1979)+18, p, :, :] = mer_wind_bg_monthly_00_oct[list(level).index(pressure[p]), :, :]
        mer_wind_background_ERA5[24*(year-1979)+19, p, :, :] = mer_wind_bg_monthly_12_oct[list(level).index(pressure[p]), :, :]
        mer_wind_background_ERA5[24*(year-1979)+20, p, :, :] = mer_wind_bg_monthly_00_nov[list(level).index(pressure[p]), :, :]
        mer_wind_background_ERA5[24*(year-1979)+21, p, :, :] = mer_wind_bg_monthly_12_nov[list(level).index(pressure[p]), :, :]
        mer_wind_background_ERA5[24*(year-1979)+22, p, :, :] = mer_wind_bg_monthly_00_dec[list(level).index(pressure[p]), :, :]
        mer_wind_background_ERA5[24*(year-1979)+23, p, :, :] = mer_wind_bg_monthly_12_dec[list(level).index(pressure[p]), :, :]

        mer_wind_analysis_ERA5[24*(year-1979)+0, p, :, :] = mer_wind_an_monthly_00_jan[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_ERA5[24*(year-1979)+1, p, :, :] = mer_wind_an_monthly_12_jan[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_ERA5[24*(year-1979)+2, p, :, :] = mer_wind_an_monthly_00_feb[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_ERA5[24*(year-1979)+3, p, :, :] = mer_wind_an_monthly_12_feb[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_ERA5[24*(year-1979)+4, p, :, :] = mer_wind_an_monthly_00_mar[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_ERA5[24*(year-1979)+5, p, :, :] = mer_wind_an_monthly_12_mar[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_ERA5[24*(year-1979)+6, p, :, :] = mer_wind_an_monthly_00_apr[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_ERA5[24*(year-1979)+7, p, :, :] = mer_wind_an_monthly_12_apr[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_ERA5[24*(year-1979)+8, p, :, :] = mer_wind_an_monthly_00_may[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_ERA5[24*(year-1979)+9, p, :, :] = mer_wind_an_monthly_12_may[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_ERA5[24*(year-1979)+10, p, :, :] = mer_wind_an_monthly_00_jun[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_ERA5[24*(year-1979)+11, p, :, :] = mer_wind_an_monthly_12_jun[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_ERA5[24*(year-1979)+12, p, :, :] = mer_wind_an_monthly_00_jul[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_ERA5[24*(year-1979)+13, p, :, :] = mer_wind_an_monthly_12_jul[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_ERA5[24*(year-1979)+14, p, :, :] = mer_wind_an_monthly_00_aug[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_ERA5[24*(year-1979)+15, p, :, :] = mer_wind_an_monthly_12_aug[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_ERA5[24*(year-1979)+16, p, :, :] = mer_wind_an_monthly_00_sep[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_ERA5[24*(year-1979)+17, p, :, :] = mer_wind_an_monthly_12_sep[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_ERA5[24*(year-1979)+18, p, :, :] = mer_wind_an_monthly_00_oct[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_ERA5[24*(year-1979)+19, p, :, :] = mer_wind_an_monthly_12_oct[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_ERA5[24*(year-1979)+20, p, :, :] = mer_wind_an_monthly_00_nov[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_ERA5[24*(year-1979)+21, p, :, :] = mer_wind_an_monthly_12_nov[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_ERA5[24*(year-1979)+22, p, :, :] = mer_wind_an_monthly_00_dec[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_ERA5[24*(year-1979)+23, p, :, :] = mer_wind_an_monthly_12_dec[list(level).index(pressure[p]), :, :]
        
        mer_wind_analysis_increments_ERA5[24*(year-1979)+0, p, :, :] = mer_wind_ai_monthly_00_jan[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_increments_ERA5[24*(year-1979)+1, p, :, :] = mer_wind_ai_monthly_12_jan[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_increments_ERA5[24*(year-1979)+2, p, :, :] = mer_wind_ai_monthly_00_feb[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_increments_ERA5[24*(year-1979)+3, p, :, :] = mer_wind_ai_monthly_12_feb[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_increments_ERA5[24*(year-1979)+4, p, :, :] = mer_wind_ai_monthly_00_mar[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_increments_ERA5[24*(year-1979)+5, p, :, :] = mer_wind_ai_monthly_12_mar[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_increments_ERA5[24*(year-1979)+6, p, :, :] = mer_wind_ai_monthly_00_apr[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_increments_ERA5[24*(year-1979)+7, p, :, :] = mer_wind_ai_monthly_12_apr[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_increments_ERA5[24*(year-1979)+8, p, :, :] = mer_wind_ai_monthly_00_may[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_increments_ERA5[24*(year-1979)+9, p, :, :] = mer_wind_ai_monthly_12_may[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_increments_ERA5[24*(year-1979)+10, p, :, :] = mer_wind_ai_monthly_00_jun[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_increments_ERA5[24*(year-1979)+11, p, :, :] = mer_wind_ai_monthly_12_jun[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_increments_ERA5[24*(year-1979)+12, p, :, :] = mer_wind_ai_monthly_00_jul[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_increments_ERA5[24*(year-1979)+13, p, :, :] = mer_wind_ai_monthly_12_jul[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_increments_ERA5[24*(year-1979)+14, p, :, :] = mer_wind_ai_monthly_00_aug[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_increments_ERA5[24*(year-1979)+15, p, :, :] = mer_wind_ai_monthly_12_aug[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_increments_ERA5[24*(year-1979)+16, p, :, :] = mer_wind_ai_monthly_00_sep[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_increments_ERA5[24*(year-1979)+17, p, :, :] = mer_wind_ai_monthly_12_sep[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_increments_ERA5[24*(year-1979)+18, p, :, :] = mer_wind_ai_monthly_00_oct[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_increments_ERA5[24*(year-1979)+19, p, :, :] = mer_wind_ai_monthly_12_oct[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_increments_ERA5[24*(year-1979)+20, p, :, :] = mer_wind_ai_monthly_00_nov[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_increments_ERA5[24*(year-1979)+21, p, :, :] = mer_wind_ai_monthly_12_nov[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_increments_ERA5[24*(year-1979)+22, p, :, :] = mer_wind_ai_monthly_00_dec[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_increments_ERA5[24*(year-1979)+23, p, :, :] = mer_wind_ai_monthly_12_dec[list(level).index(pressure[p]), :, :]
    
    del mer_wind_bg_monthly_00_jan, mer_wind_bg_monthly_12_jan, mer_wind_an_monthly_00_jan, mer_wind_an_monthly_12_jan, mer_wind_ai_monthly_00_jan, mer_wind_ai_monthly_12_jan
    del mer_wind_bg_monthly_00_feb, mer_wind_bg_monthly_12_feb, mer_wind_an_monthly_00_feb, mer_wind_an_monthly_12_feb, mer_wind_ai_monthly_00_feb, mer_wind_ai_monthly_12_feb
    del mer_wind_bg_monthly_00_mar, mer_wind_bg_monthly_12_mar, mer_wind_an_monthly_00_mar, mer_wind_an_monthly_12_mar, mer_wind_ai_monthly_00_mar, mer_wind_ai_monthly_12_mar
    del mer_wind_bg_monthly_00_apr, mer_wind_bg_monthly_12_apr, mer_wind_an_monthly_00_apr, mer_wind_an_monthly_12_apr, mer_wind_ai_monthly_00_apr, mer_wind_ai_monthly_12_apr
    del mer_wind_bg_monthly_00_may, mer_wind_bg_monthly_12_may, mer_wind_an_monthly_00_may, mer_wind_an_monthly_12_may, mer_wind_ai_monthly_00_may, mer_wind_ai_monthly_12_may
    del mer_wind_bg_monthly_00_jun, mer_wind_bg_monthly_12_jun, mer_wind_an_monthly_00_jun, mer_wind_an_monthly_12_jun, mer_wind_ai_monthly_00_jun, mer_wind_ai_monthly_12_jun
    del mer_wind_bg_monthly_00_jul, mer_wind_bg_monthly_12_jul, mer_wind_an_monthly_00_jul, mer_wind_an_monthly_12_jul, mer_wind_ai_monthly_00_jul, mer_wind_ai_monthly_12_jul
    del mer_wind_bg_monthly_00_aug, mer_wind_bg_monthly_12_aug, mer_wind_an_monthly_00_aug, mer_wind_an_monthly_12_aug, mer_wind_ai_monthly_00_aug, mer_wind_ai_monthly_12_aug
    del mer_wind_bg_monthly_00_sep, mer_wind_bg_monthly_12_sep, mer_wind_an_monthly_00_sep, mer_wind_an_monthly_12_sep, mer_wind_ai_monthly_00_sep, mer_wind_ai_monthly_12_sep
    del mer_wind_bg_monthly_00_oct, mer_wind_bg_monthly_12_oct, mer_wind_an_monthly_00_oct, mer_wind_an_monthly_12_oct, mer_wind_ai_monthly_00_oct, mer_wind_ai_monthly_12_oct
    del mer_wind_bg_monthly_00_nov, mer_wind_bg_monthly_12_nov, mer_wind_an_monthly_00_nov, mer_wind_an_monthly_12_nov, mer_wind_ai_monthly_00_nov, mer_wind_ai_monthly_12_nov
    del mer_wind_bg_monthly_00_dec, mer_wind_bg_monthly_12_dec, mer_wind_an_monthly_00_dec, mer_wind_an_monthly_12_dec, mer_wind_ai_monthly_00_dec, mer_wind_ai_monthly_12_dec
    gc.collect()

    print(year, ctime())

mer_wind_background_ERA5_mod = np.zeros((12*2*46, 13, 181, 360), dtype=np.float32)
mer_wind_analysis_ERA5_mod = np.zeros((12*2*46, 13, 181, 360), dtype=np.float32)
mer_wind_analysis_increments_ERA5_mod = np.zeros((12*2*46, 13, 181, 360), dtype=np.float32)

mer_wind_background_ERA5_mod[:, :, :, 0:int(len(_lon_)/2)] = mer_wind_background_ERA5[:, :, ::-1, int(len(_lon_)/2):]
mer_wind_background_ERA5_mod[:, :, :, int(len(_lon_)/2):] = mer_wind_background_ERA5[:, :, ::-1, 0:int(len(_lon_)/2)]
mer_wind_analysis_ERA5_mod[:, :, :, 0:int(len(_lon_)/2)] = mer_wind_analysis_ERA5[:, :, ::-1, int(len(_lon_)/2):]
mer_wind_analysis_ERA5_mod[:, :, :, int(len(_lon_)/2):] = mer_wind_analysis_ERA5[:, :, ::-1, 0:int(len(_lon_)/2)]
mer_wind_analysis_increments_ERA5_mod[:, :, :, 0:int(len(_lon_)/2)] = mer_wind_analysis_increments_ERA5[:, :, ::-1, int(len(_lon_)/2):]
mer_wind_analysis_increments_ERA5_mod[:, :, :, int(len(_lon_)/2):] = mer_wind_analysis_increments_ERA5[:, :, ::-1, 0:int(len(_lon_)/2)]

lon = np.zeros(360, dtype=np.float64)
lat = np.zeros(181, dtype=np.float64)

mer_wind_bg = np.load("meridional_wind_forecast_1979.npy")
mer_wind_an = np.load("meridional_wind_analysis_1979.npy")
mer_wind_ai = np.load("meridional_wind_increments_1979.npy")
_lon_ = np.load("longitude_increments.npy")
_lat_ = np.load("latitude_increments.npy")
level = np.load("pressure_increments.npy")

print(_lon_)
print(_lat_)
print(level)

# writing pressure, lon and lat values in right order
lat[:] = _lat_[::-1]
lon[0:int(len(_lon_)/2)] = _lon_[int(len(_lon_)/2):]
lon[int(len(_lon_)/2):] = _lon_[0:int(len(_lon_)/2)] + 360

print(lon)
print(lat)

ds_ERA5_bg = xarray.Dataset(
    {"v": (("time", "isobaricInhPa", "latitude", "longitude"), mer_wind_background_ERA5_mod)},
    coords={
        "time": time_steps,
        "isobaricInhPa": pressure,
        "latitude": lat,
        "longitude": lon,
    },
)
print(ds_ERA5_bg)
print(ds_ERA5_bg.v)
xarray_to_grib.to_grib(ds_ERA5_bg, "ERA5_background_data_regular.grib")

ds_ERA5_an = xarray.Dataset(
    {"v": (("time", "isobaricInhPa", "latitude", "longitude"), mer_wind_analysis_ERA5_mod)},
    coords={
        "time": time_steps,
        "isobaricInhPa": pressure,
        "latitude": lat,
        "longitude": lon,
    },
)
print(ds_ERA5_an)
print(ds_ERA5_an.v)
xarray_to_grib.to_grib(ds_ERA5_an, "ERA5_analysis_data_regular.grib")

ds_ERA5_ai = xarray.Dataset(
    {"v": (("time", "isobaricInhPa", "latitude", "longitude"), mer_wind_analysis_increments_ERA5_mod)},
    coords={
        "time": time_steps,
        "isobaricInhPa": pressure,
        "latitude": lat,
        "longitude": lon,
    },
)
print(ds_ERA5_ai)
print(ds_ERA5_ai.v)
xarray_to_grib.to_grib(ds_ERA5_ai, "ERA5_analysis_increments_data_regular.grib")

grid_lon, grid_lat = np.meshgrid(lon, lat)
print(grid_lon)
print(grid_lat)

np.save("meridional_wind_ERA5_background_1979_2024_monthly_means.npy", mer_wind_background_ERA5_mod)
np.save("meridional_wind_ERA5_analysis_1979_2024_monthly_means.npy", mer_wind_analysis_ERA5_mod)
np.save("meridional_wind_ERA5_analysis_increments_1979_2024_monthly_means.npy", mer_wind_analysis_increments_ERA5_mod)
np.save("ERA5_grid_latitudes.npy", grid_lat)
np.save("ERA5_grid_longitudes.npy", grid_lon)
np.save("ERA5_latitudes.npy", lat)
np.save("ERA5_longitudes.npy", lon)

print("Computing monthly means for JRA-3Q. ", ctime())

for year in range(1979, 2025):
    for month in range(1, 13):
        data_analysis = NetCDFFile("JRA3Q_mer_wind_analysis_6hours_{0}{1:02d}.nc".format(int(year), int(month)), "r")
        mer_wind_an = data_analysis.variables['v'][:,:,:,:]
        if year == 1979 and month == 1:
            _lon_ = data_analysis.variables['lon'][:]
            _lat_ = data_analysis.variables['lat'][:]
            level = data_analysis.variables['pressure_level'][:]

            print(_lon_)
            print(_lat_)
            print(level)
        data_analysis.close()

        mer_wind_analysis_mod_00 = mer_wind_an[::4, :, :, :]
        mer_wind_analysis_mod_12 = mer_wind_an[2::4, :, :, :]

        del mer_wind_an
        gc.collect()

        mer_wind_analysis_monthly_00 = np.mean(mer_wind_analysis_mod_00[:, :, :, :], axis=0)
        mer_wind_analysis_monthly_12 = np.mean(mer_wind_analysis_mod_12[:, :, :, :], axis=0)

        del mer_wind_analysis_mod_00, mer_wind_analysis_mod_12
        gc.collect()

        for p in range(len(pressure)):
            mer_wind_analysis_JRA3Q[24*(year-1979)+2*(month-1), p, :, :] = mer_wind_analysis_monthly_00[list(level).index(pressure[p]), :, :]
            mer_wind_analysis_JRA3Q[24*(year-1979)+2*(month-1)+1, p, :, :] = mer_wind_analysis_monthly_12[list(level).index(pressure[p]), :, :]
        
        del mer_wind_analysis_monthly_00, mer_wind_analysis_monthly_12
        gc.collect()

        print(year, month, ctime())

lon = np.zeros(288, dtype=np.float64)
lat = np.zeros(145, dtype=np.float64)

data_analysis = NetCDFFile("JRA3Q_mer_wind_analysis_6hours_197901.nc", "r")
#mer_wind_an = data_analysis.variables['v'][:,:,:,:]
_lon_ = data_analysis.variables['lon'][:]
_lat_ = data_analysis.variables['lat'][:]
level = data_analysis.variables['pressure_level'][:]

print(_lon_)
print(_lat_)
print(level)
data_analysis.close()

# writing pressure, lon and lat values in right order
lat[:] = _lat_[:]
lon[:] = _lon_[:]

ds_JRA3Q = xarray.Dataset(
    {"v": (("time", "isobaricInhPa", "latitude", "longitude"), mer_wind_analysis_JRA3Q)},
    coords={
        "time": time_steps,
        "isobaricInhPa": pressure,
        "latitude": lat,
        "longitude": lon,
    },
)
print(ds_JRA3Q)
print(ds_JRA3Q.v)
xarray_to_grib.to_grib(ds_JRA3Q, "JRA3Q_data_regular.grib")

grid_lon, grid_lat = np.meshgrid(lon, lat)
print(grid_lon)
print(grid_lat)

np.save("meridional_wind_JRA3Q_analysis_1979_2024_monthly_means.npy", mer_wind_analysis_JRA3Q)
np.save("JRA3Q_grid_latitudes.npy", grid_lat)
np.save("JRA3Q_grid_longitudes.npy", grid_lon)
np.save("JRA3Q_latitudes.npy", lat)
np.save("JRA3Q_longitudes.npy", lon)

print("Computing monthly means for JRA-55. ", ctime())

for year in range(1979, 2024):
    for month in range(1, 13):
        data_analysis = NetCDFFile("JRA55_mer_wind_analysis_6hours_{0}{1:02d}.nc".format(int(year), int(month)), "r")
        mer_wind_an = data_analysis.variables['v'][:,:,:,:]
        if year == 1979 and month == 1:
            _lon_ = data_analysis.variables['lon'][:]
            _lat_ = data_analysis.variables['lat'][:]
            level = data_analysis.variables['level'][:]

            print(_lon_)
            print(_lat_)
            print(level)
        data_analysis.close()

        mer_wind_analysis_mod_00 = mer_wind_an[::4, :, :, :]
        mer_wind_analysis_mod_12 = mer_wind_an[2::4, :, :, :]

        del mer_wind_an
        gc.collect()

        mer_wind_analysis_monthly_00 = np.mean(mer_wind_analysis_mod_00[:, :, :, :], axis=0)
        mer_wind_analysis_monthly_12 = np.mean(mer_wind_analysis_mod_12[:, :, :, :], axis=0)

        del mer_wind_analysis_mod_00, mer_wind_analysis_mod_12
        gc.collect()

        for p in range(len(pressure)):
            mer_wind_analysis_JRA55[24*(year-1979)+2*(month-1), p, :, :] = mer_wind_analysis_monthly_00[list(level).index(pressure[p]), :, :]
            mer_wind_analysis_JRA55[24*(year-1979)+2*(month-1)+1, p, :, :] = mer_wind_analysis_monthly_12[list(level).index(pressure[p]), :, :]
        
        del mer_wind_analysis_monthly_00, mer_wind_analysis_monthly_12
        gc.collect()

        print(year, month, ctime())

lon = np.zeros(288, dtype=np.float64)
lat = np.zeros(145, dtype=np.float64)

data_analysis = NetCDFFile("JRA55_mer_wind_analysis_6hours_197901.nc", "r")
#mer_wind_an = data_analysis.variables['v'][:,:,:,:]
_lon_ = data_analysis.variables['lon'][:]
_lat_ = data_analysis.variables['lat'][:]
level = data_analysis.variables['level'][:]

print(_lon_)
print(_lat_)
print(level)
data_analysis.close()

# writing pressure, lon and lat values in right order
lat[:] = _lat_[:]
lon[:] = _lon_[:]

ds_JRA55 = xarray.Dataset(
    {"v": (("time", "isobaricInhPa", "latitude", "longitude"), mer_wind_analysis_JRA55)},
    coords={
        "time": time_steps,
        "isobaricInhPa": pressure,
        "latitude": lat,
        "longitude": lon,
    },
)
print(ds_JRA55)
print(ds_JRA55.v)
xarray_to_grib.to_grib(ds_JRA55, "JRA55_data_regular.grib")

grid_lon, grid_lat = np.meshgrid(lon, lat)
print(grid_lon)
print(grid_lat)

np.save("meridional_wind_JRA55_analysis_1979_2024_monthly_means.npy", mer_wind_analysis_JRA55)
np.save("JRA55_grid_latitudes.npy", grid_lat)
np.save("JRA55_grid_longitudes.npy", grid_lon)
np.save("JRA55_latitudes.npy", lat)
np.save("JRA55_longitudes.npy", lon)

print("Computing monthly means for MERRA-2. ", ctime())

for year in range(1980, 2025):
    for month in range(1, 13):
        N_days_in_month = monthrange(year, month)[1]
        v_wind_00 = np.zeros((N_days_in_month, 21, 361, 576), dtype=np.float32)
        v_wind_12 = np.zeros((N_days_in_month, 21, 361, 576), dtype=np.float32)
        for day in range(N_days_in_month):
            data = NetCDFFile("MERRA2_{0}{1:02d}{2:02d}_00UTC.nc".format(int(year), int(month), int(day+1)), "r")
            meridion_wind = data.variables['v'][0,:,:,:]
            v_wind_00[day, :, :, :] = meridion_wind[:, :, :]
            data.close()
            
            data = NetCDFFile("MERRA2_{0}{1:02d}{2:02d}_12UTC.nc".format(int(year), int(month), int(day+1)), "r")
            meridion_wind = data.variables['v'][0,:,:,:]
            v_wind_12[day, :, :, :] = meridion_wind[:, :, :]
            data.close()
            
            print(day)

        print(int(year), int(month), len(meridion_wind), len(meridion_wind[0]), len(meridion_wind[0][0]))
        if year == 1980 and month == 1:
            data_analysis = NetCDFFile("MERRA2_{0}{1:02d}01_00UTC.nc".format(int(year), int(month)), "r")
            _lon_ = data_analysis.variables['lon'][:]
            _lat_ = data_analysis.variables['lat'][:]
            level = data_analysis.variables['lev'][:]

            print(_lon_)
            print(_lat_)
            print(level)
            data_analysis.close()

        mer_wind_analysis_monthly_00 = np.nanmean(v_wind_00[:, :, :, :], axis=0)
        mer_wind_analysis_monthly_12 = np.nanmean(v_wind_12[:, :, :, :], axis=0)

        del v_wind_00, v_wind_12
        gc.collect()

        for p in range(len(pressure)):
            mer_wind_analysis_MERRA2[24*(year-1979)+2*(month-1), p, :, :] = mer_wind_analysis_monthly_00[list(level).index(pressure[p]), :, :]
            mer_wind_analysis_MERRA2[24*(year-1979)+2*(month-1)+1, p, :, :] = mer_wind_analysis_monthly_12[list(level).index(pressure[p]), :, :]
        
        del mer_wind_analysis_monthly_00, mer_wind_analysis_monthly_12
        gc.collect()

        print(year, month, ctime())

mer_wind_analysis_MERRA2_mod = np.zeros((12*2*46, 13, 361, 576), dtype=np.float32)

mer_wind_analysis_MERRA2_mod[:, :, :, :int(len(mer_wind_analysis_MERRA2_mod[0][0][0])/2)] = mer_wind_analysis_MERRA2[:, :, ::-1, int(len(mer_wind_analysis_MERRA2_mod[0][0][0])/2):]
mer_wind_analysis_MERRA2_mod[:, :, :, int(len(mer_wind_analysis_MERRA2_mod[0][0][0])/2):] = mer_wind_analysis_MERRA2[:, :, ::-1, :int(len(mer_wind_analysis_MERRA2_mod[0][0][0])/2)]

lon = np.zeros(576, dtype=np.float64)
lat = np.zeros(361, dtype=np.float64)

data_analysis = NetCDFFile("MERRA2_19800101_00UTC.nc", "r")
#mer_wind_an = data_analysis.variables['v'][:,:,:,:]
_lon_ = data_analysis.variables['lon'][:]
_lat_ = data_analysis.variables['lat'][:]
level = data_analysis.variables['lev'][:]

print(_lon_)
print(_lat_)
print(level)
data_analysis.close()

# writing pressure, lon and lat values in right order
lat[:] = _lat_[::-1]
lon[:] = _lon_[:]
lon_ = np.where(lon < -0.1, lon + 360, lon)
lon[:int(len(lon_)/2)] = lon_[int(len(lon_)/2):]
lon[int(len(lon_)/2):] = lon_[:int(len(lon_)/2)]
lon[0] = 0.

ds_MERRA2 = xarray.Dataset(
    {"v": (("time", "isobaricInhPa", "latitude", "longitude"), mer_wind_analysis_MERRA2_mod)},
    coords={
        "time": time_steps,
        "isobaricInhPa": pressure,
        "latitude": lat,
        "longitude": lon,
    },
)
print(ds_MERRA2)
print(ds_MERRA2.v)
#xarray_to_grib.to_grib(ds_MERRA2, "MERRA2_data_regular.grib")

grid_lon, grid_lat = np.meshgrid(lon, lat)
print(grid_lon)
print(grid_lat)

np.save("meridional_wind_MERRA2_analysis_1979_2024_monthly_means.npy", mer_wind_analysis_MERRA2_mod)
np.save("MERRA2_grid_latitudes.npy", grid_lat)
np.save("MERRA2_grid_longitudes.npy", grid_lon)
np.save("MERRA2_latitudes.npy", lat)
np.save("MERRA2_longitudes.npy", lon)

print("Computing monthly means for NOAA 20CRv3. ", ctime())

for year in range(1979, 2016):
    data_analysis = NetCDFFile("vwnd.{0}.nc".format(int(year)), "r")
    mer_wind_an = data_analysis.variables['vwnd'][:,:,:,:]    # meridional wind from NOAA 20CRv3 (1979-2015) in whole 3D grid
    if year == 1979:
        _lon_ = data_analysis.variables['lon'][:]
        _lat_ = data_analysis.variables['lat'][:]
        level = data_analysis.variables['level'][:]

        print(_lon_)
        print(_lat_)
        print(level)
    data_analysis.close()

    mer_wind_analysis_mod_00 = mer_wind_an[::8, :, :, :]
    mer_wind_analysis_mod_12 = mer_wind_an[4::8, :, :, :]

    del mer_wind_an
    gc.collect()

    if year % 4 == 0 and (year % 100 != 0 or year % 400 == 0):
        N_year = 366
        N_jan = 31
        N_feb = 60
        N_mar = 91
        N_apr = 121
        N_may = 152
        N_jun = 182
        N_jul = 213
        N_aug = 244
        N_sep = 274
        N_oct = 305
        N_nov = 335
    else:
        N_year = 365
        N_jan = 31
        N_feb = 59
        N_mar = 90
        N_apr = 120
        N_may = 151
        N_jun = 181
        N_jul = 212
        N_aug = 243
        N_sep = 273
        N_oct = 304
        N_nov = 334
    
    #for month in range(1, 13):
    mer_wind_analysis_monthly_00_jan = np.mean(mer_wind_analysis_mod_00[0:N_jan, :, :, :], axis=0)
    mer_wind_analysis_monthly_12_jan = np.mean(mer_wind_analysis_mod_12[0:N_jan, :, :, :], axis=0)
    mer_wind_analysis_monthly_00_feb = np.mean(mer_wind_analysis_mod_00[N_jan:N_feb, :, :, :], axis=0)
    mer_wind_analysis_monthly_12_feb = np.mean(mer_wind_analysis_mod_12[N_jan:N_feb, :, :, :], axis=0)
    mer_wind_analysis_monthly_00_mar = np.mean(mer_wind_analysis_mod_00[N_feb:N_mar, :, :, :], axis=0)
    mer_wind_analysis_monthly_12_mar = np.mean(mer_wind_analysis_mod_12[N_feb:N_mar, :, :, :], axis=0)
    mer_wind_analysis_monthly_00_apr = np.mean(mer_wind_analysis_mod_00[N_mar:N_apr, :, :, :], axis=0)
    mer_wind_analysis_monthly_12_apr = np.mean(mer_wind_analysis_mod_12[N_mar:N_apr, :, :, :], axis=0)
    mer_wind_analysis_monthly_00_may = np.mean(mer_wind_analysis_mod_00[N_apr:N_may, :, :, :], axis=0)
    mer_wind_analysis_monthly_12_may = np.mean(mer_wind_analysis_mod_12[N_apr:N_may, :, :, :], axis=0)
    mer_wind_analysis_monthly_00_jun = np.mean(mer_wind_analysis_mod_00[N_may:N_jun, :, :, :], axis=0)
    mer_wind_analysis_monthly_12_jun = np.mean(mer_wind_analysis_mod_12[N_may:N_jun, :, :, :], axis=0)
    mer_wind_analysis_monthly_00_jul = np.mean(mer_wind_analysis_mod_00[N_jun:N_jul, :, :, :], axis=0)
    mer_wind_analysis_monthly_12_jul = np.mean(mer_wind_analysis_mod_12[N_jun:N_jul, :, :, :], axis=0)
    mer_wind_analysis_monthly_00_aug = np.mean(mer_wind_analysis_mod_00[N_jul:N_aug, :, :, :], axis=0)
    mer_wind_analysis_monthly_12_aug = np.mean(mer_wind_analysis_mod_12[N_jul:N_aug, :, :, :], axis=0)
    mer_wind_analysis_monthly_00_sep = np.mean(mer_wind_analysis_mod_00[N_aug:N_sep, :, :, :], axis=0)
    mer_wind_analysis_monthly_12_sep = np.mean(mer_wind_analysis_mod_12[N_aug:N_sep, :, :, :], axis=0)
    mer_wind_analysis_monthly_00_oct = np.mean(mer_wind_analysis_mod_00[N_sep:N_oct, :, :, :], axis=0)
    mer_wind_analysis_monthly_12_oct = np.mean(mer_wind_analysis_mod_12[N_sep:N_oct, :, :, :], axis=0)
    mer_wind_analysis_monthly_00_nov = np.mean(mer_wind_analysis_mod_00[N_oct:N_nov, :, :, :], axis=0)
    mer_wind_analysis_monthly_12_nov = np.mean(mer_wind_analysis_mod_12[N_oct:N_nov, :, :, :], axis=0)
    mer_wind_analysis_monthly_00_dec = np.mean(mer_wind_analysis_mod_00[N_nov:, :, :, :], axis=0)
    mer_wind_analysis_monthly_12_dec = np.mean(mer_wind_analysis_mod_12[N_nov:, :, :, :], axis=0)

    del mer_wind_analysis_mod_00, mer_wind_analysis_mod_12
    gc.collect()

    for p in range(len(pressure)):
        mer_wind_analysis_NOAA[24*(year-1979)+0, p, :, :] = mer_wind_analysis_monthly_00_jan[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_NOAA[24*(year-1979)+1, p, :, :] = mer_wind_analysis_monthly_12_jan[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_NOAA[24*(year-1979)+2, p, :, :] = mer_wind_analysis_monthly_00_feb[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_NOAA[24*(year-1979)+3, p, :, :] = mer_wind_analysis_monthly_12_feb[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_NOAA[24*(year-1979)+4, p, :, :] = mer_wind_analysis_monthly_00_mar[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_NOAA[24*(year-1979)+5, p, :, :] = mer_wind_analysis_monthly_12_mar[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_NOAA[24*(year-1979)+6, p, :, :] = mer_wind_analysis_monthly_00_apr[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_NOAA[24*(year-1979)+7, p, :, :] = mer_wind_analysis_monthly_12_apr[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_NOAA[24*(year-1979)+8, p, :, :] = mer_wind_analysis_monthly_00_may[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_NOAA[24*(year-1979)+9, p, :, :] = mer_wind_analysis_monthly_12_may[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_NOAA[24*(year-1979)+10, p, :, :] = mer_wind_analysis_monthly_00_jun[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_NOAA[24*(year-1979)+11, p, :, :] = mer_wind_analysis_monthly_12_jun[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_NOAA[24*(year-1979)+12, p, :, :] = mer_wind_analysis_monthly_00_jul[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_NOAA[24*(year-1979)+13, p, :, :] = mer_wind_analysis_monthly_12_jul[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_NOAA[24*(year-1979)+14, p, :, :] = mer_wind_analysis_monthly_00_aug[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_NOAA[24*(year-1979)+15, p, :, :] = mer_wind_analysis_monthly_12_aug[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_NOAA[24*(year-1979)+16, p, :, :] = mer_wind_analysis_monthly_00_sep[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_NOAA[24*(year-1979)+17, p, :, :] = mer_wind_analysis_monthly_12_sep[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_NOAA[24*(year-1979)+18, p, :, :] = mer_wind_analysis_monthly_00_oct[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_NOAA[24*(year-1979)+19, p, :, :] = mer_wind_analysis_monthly_12_oct[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_NOAA[24*(year-1979)+20, p, :, :] = mer_wind_analysis_monthly_00_nov[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_NOAA[24*(year-1979)+21, p, :, :] = mer_wind_analysis_monthly_12_nov[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_NOAA[24*(year-1979)+22, p, :, :] = mer_wind_analysis_monthly_00_dec[list(level).index(pressure[p]), :, :]
        mer_wind_analysis_NOAA[24*(year-1979)+23, p, :, :] = mer_wind_analysis_monthly_12_dec[list(level).index(pressure[p]), :, :]
    
    del mer_wind_analysis_monthly_00_jan, mer_wind_analysis_monthly_12_jan
    del mer_wind_analysis_monthly_00_feb, mer_wind_analysis_monthly_12_feb
    del mer_wind_analysis_monthly_00_mar, mer_wind_analysis_monthly_12_mar
    del mer_wind_analysis_monthly_00_apr, mer_wind_analysis_monthly_12_apr
    del mer_wind_analysis_monthly_00_may, mer_wind_analysis_monthly_12_may
    del mer_wind_analysis_monthly_00_jun, mer_wind_analysis_monthly_12_jun
    del mer_wind_analysis_monthly_00_jul, mer_wind_analysis_monthly_12_jul
    del mer_wind_analysis_monthly_00_aug, mer_wind_analysis_monthly_12_aug
    del mer_wind_analysis_monthly_00_sep, mer_wind_analysis_monthly_12_sep
    del mer_wind_analysis_monthly_00_oct, mer_wind_analysis_monthly_12_oct
    del mer_wind_analysis_monthly_00_nov, mer_wind_analysis_monthly_12_nov
    del mer_wind_analysis_monthly_00_dec, mer_wind_analysis_monthly_12_dec
    gc.collect()

    print(year, ctime())

mer_wind_analysis_NOAA_mod = np.zeros((12*2*46, 13, 181, 360), dtype=np.float32)

mer_wind_analysis_NOAA_mod[:, :, :, :] = mer_wind_analysis_NOAA[:, :, ::-1, :]

lon = np.zeros(360, dtype=np.float64)
lat = np.zeros(181, dtype=np.float64)

data_analysis = NetCDFFile("vwnd.1979.nc", "r")
#mer_wind_an = data_analysis.variables['v'][:,:,:,:]
_lon_ = data_analysis.variables['lon'][:]
_lat_ = data_analysis.variables['lat'][:]
level = data_analysis.variables['level'][:]

print(_lon_)
print(_lat_)
print(level)
data_analysis.close()

# writing pressure, lon and lat values in right order
lat[:] = _lat_[::-1]
lon[:] = _lon_[:]

ds_NOAA = xarray.Dataset(
    {"v": (("time", "isobaricInhPa", "latitude", "longitude"), mer_wind_analysis_NOAA_mod)},
    coords={
        "time": time_steps,
        "isobaricInhPa": pressure,
        "latitude": lat,
        "longitude": lon,
    },
)
print(ds_NOAA)
print(ds_NOAA.v)
xarray_to_grib.to_grib(ds_NOAA, "NOAA_20CRv3_data_regular.grib")

grid_lon, grid_lat = np.meshgrid(lon, lat)
print(grid_lon)
print(grid_lat)

np.save("meridional_wind_NOAA_20CRv3_analysis_1979_2024_monthly_means.npy", mer_wind_analysis_NOAA_mod)
np.save("NOAA_20CRv3_grid_latitudes.npy", grid_lat)
np.save("NOAA_20CRv3_grid_longitudes.npy", grid_lon)
np.save("NOAA_20CRv3_latitudes.npy", lat)
np.save("NOAA_20CRv3_longitudes.npy", lon)

print("End of reading, computation and writing data: "+ctime())

t2 = time.time()
t = t2 - t1
print("It lasted "+str(t)+" seconds or "+str(int(t/3600))+" h, "+str(int((t-3600*int(t/3600))/60))+" min and "+str(t-3600*int(t/3600)-60*int((t-3600*int(t/3600))/60))+" s.")