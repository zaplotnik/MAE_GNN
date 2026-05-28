#!/usr/bin/env python
# -*- coding: utf-8 -*-

import sys
import gc
import time
from time import ctime
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors
import matplotlib.cm as cm
from netCDF4 import Dataset as NetCDFFile

class increments():
    N_x = 360                       # number of grid points in zonal direction
    N_y = 181                       # number of grid points in meridional direction
    N_pressure = 37                 # number of pressure layers
    N_period = 46                   # number of years in time period 1979-2024
    N_year = 365                    # days in a year
    N_leap_year = 366               # days in leap year
    N_less = 0

    def __init__(self, reanalysis, start_year):
        self.reanalysis = reanalysis
        self.start_year = start_year
        
        self.data_wind_forecast_ERA5 = ["era5_horizontal_wind_forecast_12hours_{:4d}.nc".format(i) for i in range(1979, 2025)]          # NetCDF file with 1°x1° resolution data
        self.data_wind_analysis_ERA5 = ["era5_horizontal_wind_analysis_12hours_{:4d}.nc".format(i) for i in range(1979, 2025)]          # NetCDF file with 1°x1° resolution data
        
        return
                
    def computation(self):
        N_y = self.N_y
        N_x = self.N_x
        N_period = self.N_period
        angle_constant = np.pi/180.
            
        lon = np.zeros(N_x, dtype=np.float32)
        lat = np.zeros(N_y, dtype=np.float32)
        
        N_pressure = self.N_pressure
            
        pressure = np.zeros(N_pressure, dtype=np.float32)
        
        mer_wind_increments_yearly = np.zeros((N_period, N_pressure, N_y, N_x), dtype=np.float32)
        mer_wind_increments_relative_yearly = np.zeros((N_period, N_pressure, N_y, N_x), dtype=np.float32)
        mer_wind_increments_averaged_yearly = np.zeros((N_period, N_pressure), dtype=np.float32)
        mer_wind_increments_relative_averaged_yearly = np.zeros((N_period, N_pressure), dtype=np.float32)
        mer_wind_increments_zonally_averaged_yearly = np.zeros((N_period, N_pressure, N_y), dtype=np.float32)
        mer_wind_increments_relative_zonally_averaged_yearly = np.zeros((N_period, N_pressure, N_y), dtype=np.float32)
        mer_wind_analysis_zonally_averaged_yearly = np.zeros((N_period, N_pressure, N_y), dtype=np.float32)
        mer_wind_increments_zonally_averaged_distribution = np.zeros((N_period, N_pressure*N_y), dtype=np.float32)
        mer_wind_increments_relative_zonally_averaged_distribution = np.zeros((N_period, N_pressure*N_y), dtype=np.float32)
            
        year = [int(self.start_year)+k for k in range(N_period)]
        months = [k for k in range(1, 12*N_period+1)]
        
        print("preparation of meridional wind forecast data...")
        for m in range(N_period):
            if self.reanalysis == "ERA5" and self.start_year == "1979":
                data_forecast = NetCDFFile(self.data_wind_forecast_ERA5[m], "r")
                if m > 0:
                    data_previous_year = NetCDFFile(self.data_wind_forecast_ERA5[m-1], "r")
                    
            print(year[m])

            v_forecast = data_forecast.variables['v'][:,:,:,:]        # meridional wind forecast for every 12 hours (6 AM, 6 PM) in whole 3D grid
            
            if m > 0:
                v_forecast_previous = data_previous_year.variables['v'][-1,:,:,:]
                print(len(v_forecast_previous))
                data_previous_year.close()
            
            if m == 0:
                _lon_ = data_forecast.dimensions['longitude']                # 360
                _lat_ = data_forecast.dimensions['latitude']                 # 181
                _lon_ = data_forecast.variables['longitude'][:]              # longitude from 0° to 359°
                _lat_ = data_forecast.variables['latitude'][:]               # latitude from 90° to -90°
                level = data_forecast.variables['level'][:]                  # pressure level in hPa from 1 hPa to 1000 hPa
                
                # writing pressure, lon and lat values in right order
                pressure[:] = level[:]
                lat[:] = _lat_[::-1]
                lon[0:int(N_x/2)] = np.subtract(_lon_[int(N_x/2):], 360)
                lon[int(N_x/2):] = _lon_[0:int(N_x/2)]
            
                print(pressure)
                print(lat)
                print(lon)
                
                np.save("pressure_increments", pressure)
                np.save("latitude_increments", lat)
                np.save("longitude_increments", lon)

                del _lon_, _lat_, level
                
            data_forecast.close()
                
            print(len(v_forecast), len(v_forecast[0]), len(v_forecast[0][0]), len(v_forecast[0][0][0]))
            
            if year[m] % 4 == 0 and (year[m] % 100 != 0 or year[m] % 400 == 0):
                N_year = self.N_leap_year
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
                N_year = self.N_year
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
                
            mer_wind_forecast = np.zeros((2*N_year, N_pressure, N_y, N_x), dtype=np.float32)
            mer_wind_forecast[:, :, :, 0:int(N_x/2)] = v_forecast[:, :, ::-1, int(N_x/2):]
            mer_wind_forecast[:, :, :, int(N_x/2):] = v_forecast[:, :, ::-1, 0:int(N_x/2)]
            
            if m > 0:
                mer_wind_forecast_previous = np.zeros((N_pressure, N_y, N_x), dtype=np.float32)
                mer_wind_forecast_previous[:, :, 0:int(N_x/2)] = v_forecast_previous[:, ::-1, int(N_x/2):]
                mer_wind_forecast_previous[:, :, int(N_x/2):] = v_forecast_previous[:, ::-1, 0:int(N_x/2)]
                
                del v_forecast_previous
            
            print(len(mer_wind_forecast), len(mer_wind_forecast[0]), len(mer_wind_forecast[0][0]), len(mer_wind_forecast[0][0][0]))
            print(mer_wind_forecast[10, 0, 0, 0], v_forecast[10, 0, 180, 180])
                
            del v_forecast
            
            np.save("meridional_wind_forecast_"+str(int(year[m])), mer_wind_forecast)
            if m > 0:
                np.save("meridional_wind_forecast_previous_"+str(int(year[m])), mer_wind_forecast_previous)
            
            gc.collect()
            
            print("preparation of meridional wind analysis data...")   
            for m in range(N_period):
                print(year[m])
                if self.reanalysis == "ERA5" and self.start_year == "1979":
                    data_analysis = NetCDFFile(self.data_wind_analysis_ERA5[m], "r")
                
                v_analysis = data_analysis.variables['v'][:,:,:,:]        # meridional wind analysis for every 12 hours (12 AM, 12 PM) in whole 3D grid
                data_analysis.close()
                
                print(len(v_analysis), len(v_analysis[0]), len(v_analysis[0][0]), len(v_analysis[0][0][0]))
                
                if year[m] % 4 == 0 and (year[m] % 100 != 0 or year[m] % 400 == 0):
                    N_year = self.N_leap_year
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
                    N_year = self.N_year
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
                
                mer_wind_analysis = np.zeros((2*N_year, N_pressure, N_y, N_x), dtype=np.float32)
                mer_wind_analysis[:, :, :, 0:int(N_x/2)] = v_analysis[:, :, ::-1, int(N_x/2):]
                mer_wind_analysis[:, :, :, int(N_x/2):] = v_analysis[:, :, ::-1, 0:int(N_x/2)]
                
                print(len(mer_wind_analysis), len(mer_wind_analysis[0]), len(mer_wind_analysis[0][0]), len(mer_wind_analysis[0][0][0]))
                print(mer_wind_analysis[10, 0, 0, 0], v_analysis[10, 0, 180, 180])
                
                del v_analysis
                
                np.save("meridional_wind_analysis_"+str(int(year[m])), mer_wind_analysis)
                
                gc.collect()

        print("calculation of meridional wind increments and plotting of zonally averaged increments by years...")
        lat = np.load("latitude_increments.npy")
        pressure = np.load("pressure_increments.npy")
        increments_min = 0
        increments_max = 0
        #increments_rel_min = 0
        #increments_rel_max = 0
        increments_levels_min = np.zeros(5, dtype=np.float32)
        increments_levels_max = np.zeros(5, dtype=np.float32)
        
        for m in range(N_period):
            print(year[m])
            if year[m] % 4 == 0 and (year[m] % 100 != 0 or year[m] % 400 == 0):
                N_year = self.N_leap_year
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
                N_year = self.N_year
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
            
            mer_wind_forecast = np.load("meridional_wind_forecast_"+str(int(year[m]))+".npy")
            mer_wind_analysis = np.load("meridional_wind_analysis_"+str(int(year[m]))+".npy")
            if m > 0:
                mer_wind_forecast_previous = np.load("meridional_wind_forecast_previous_"+str(int(year[m]))+".npy")
                mer_wind_forecast_previous_mod = np.zeros((N_pressure, N_y, N_x), dtype=np.float32)
            
            mer_wind_forecast_mod = np.zeros((2*N_year, N_pressure, N_y, N_x), dtype=np.float32)
            for i in range(N_y):
                mer_wind_forecast_mod[:, :, i, :] = mer_wind_forecast[:, :, i, :]*np.cos(angle_constant*lat[i])
                if m > 0:
                    mer_wind_forecast_previous_mod[:, i, :] = mer_wind_forecast_previous[:, i, :]*np.cos(angle_constant*lat[i])
            mer_wind_forecast_weighted = np.sum(mer_wind_forecast_mod[:, :, :, :], axis=2)/np.sum(np.cos(angle_constant*lat[:]))
            if m > 0:
                mer_wind_forecast_previous_weighted = np.sum(mer_wind_forecast_previous_mod[:, :, :], axis=1)/np.sum(np.cos(angle_constant*lat[:]))
            
            print("calculation of increments for a given year...")
            mer_wind_increments = np.zeros((2*N_year, N_pressure, N_y, N_x), dtype=np.float32)
            mer_wind_increments_relative = np.zeros((2*N_year, N_pressure, N_y, N_x), dtype=np.float32)
            if m > 0:
                mer_wind_increments[0] = mer_wind_analysis[0] - mer_wind_forecast_previous
                for k in range(N_pressure):
                    mer_wind_increments_relative[0, k, :, :] = 100.*((mer_wind_analysis[0, k, :, :] - mer_wind_forecast_previous[k, :, :])/np.mean(mer_wind_forecast_previous_weighted[k, :], axis=0))
            else:
                mer_wind_increments[0] = -999.
                mer_wind_increments_relative[0] = -999.
                
            mer_wind_forecast_average = np.mean(mer_wind_forecast_weighted[0:-1, :, :], axis=(0, 2))    #orig
            print(mer_wind_forecast_average, np.mean(mer_wind_forecast[0:-1, :, :, :], axis=(0, 2, 3)))
                
            mer_wind_increments[1:] = mer_wind_analysis[1:] - mer_wind_forecast[0:-1]
            for k in range(N_pressure):
                mer_wind_increments_relative[1:, k, :, :] = 100.*((mer_wind_analysis[1:, k, :, :] - mer_wind_forecast[0:-1, k, :, :])/mer_wind_forecast_average[k])        #orig
            
            print(mer_wind_analysis[300, 10, 100, 300], mer_wind_forecast[299, 10, 100, 300], mer_wind_analysis[300, 10, 100, 300] - mer_wind_forecast[299, 10, 100, 300], mer_wind_increments[300, 10, 100, 300])
            print(mer_wind_analysis[300, 10, 100, 300], mer_wind_forecast[299, 10, 100, 300], (mer_wind_analysis[300, 10, 100, 300] - mer_wind_forecast[299, 10, 100, 300])/mer_wind_forecast[299, 10, 100, 300], mer_wind_increments_relative[300, 10, 100, 300])
            print(mer_wind_analysis[300, 10, 100, 300], mer_wind_forecast[299, 10, 100, 300], (mer_wind_analysis[300, 10, 100, 300] - mer_wind_forecast[299, 10, 100, 300])/np.mean(mer_wind_forecast[0:-1, 10, :, :], axis=(0, 1, 2)), mer_wind_increments_relative[300, 10, 100, 300])
            
            np.save("meridional_wind_increments_"+str(int(year[m])), mer_wind_increments)
            np.save("meridional_wind_increments_relative_"+str(int(year[m])), mer_wind_increments_relative)
            
            mer_wind_increments_averaged_monthly = np.zeros((12, N_pressure), dtype=np.float32)
            mer_wind_increments_relative_averaged_monthly = np.zeros((12, N_pressure), dtype=np.float32)
            
            mer_wind_increments_mod = np.zeros((2*N_year, N_pressure, N_y, N_x), dtype=np.float32)
            mer_wind_increments_relative_mod = np.zeros((2*N_year, N_pressure, N_y, N_x), dtype=np.float32)
            for i in range(N_y):
                mer_wind_increments_mod[:, :, i, :] = mer_wind_increments[:, :, i, :]*np.cos(angle_constant*lat[i])
                mer_wind_increments_relative_mod[:, :, i, :] = mer_wind_increments_relative[:, :, i, :]*np.cos(angle_constant*lat[i])
            mer_wind_increments_weighted = np.sum(mer_wind_increments_mod[:, :, :, :], axis=2)/np.sum(np.cos(angle_constant*lat[:]))
            mer_wind_increments_relative_weighted = np.sum(mer_wind_increments_relative_mod[:, :, :, :], axis=2)/np.sum(np.cos(angle_constant*lat[:]))
            
            mer_wind_increments_distribution_levels = [[] for k in range(4)]
            mer_wind_increments_relative_distribution_levels = [[] for k in range(4)]
            
            print("zonal/global and temporal averaging of increments for a given year (and months)...")
            if m > 0:
                mer_wind_increments_yearly[m] = mer_wind_increments[:, :, :, :].mean(axis=0)
                mer_wind_increments_relative_yearly[m] = mer_wind_increments_relative[:, :, :, :].mean(axis=0)
                mer_wind_increments_zonally_averaged_yearly[m] = mer_wind_increments[:, :, :, :].mean(axis=3).mean(axis=0)
                mer_wind_increments_relative_zonally_averaged_yearly[m] = mer_wind_increments_relative[:, :, :, :].mean(axis=3).mean(axis=0)
                mer_wind_increments_averaged_yearly[m] = mer_wind_increments_weighted[:, :, :].mean(axis=2).mean(axis=0)
                mer_wind_increments_relative_averaged_yearly[m] = mer_wind_increments_relative_weighted[:, :, :].mean(axis=2).mean(axis=0)
                mer_wind_increments_averaged_monthly[0] = mer_wind_increments_weighted[0:2*N_jan, :, :].mean(axis=2).mean(axis=0)
                mer_wind_increments_relative_averaged_monthly[0] = mer_wind_increments_relative_weighted[0:2*N_jan, :, :].mean(axis=2).mean(axis=0)
                print(mer_wind_increments_averaged_yearly[m], mer_wind_increments[:, :, :, :].mean(axis=3).mean(axis=2).mean(axis=0))
                mer_wind_increments_distribution_levels[0].append(mer_wind_increments[:, 17, :, :].mean(axis=0).flatten())                          # 300 hPa
                mer_wind_increments_relative_distribution_levels[0].append(mer_wind_increments_relative[:, 17, :, :].mean(axis=0).flatten())
                mer_wind_increments_distribution_levels[1].append(mer_wind_increments[:, 21, :, :].mean(axis=0).flatten())                          # 500 hPa
                mer_wind_increments_relative_distribution_levels[1].append(mer_wind_increments_relative[:, 21, :, :].mean(axis=0).flatten())
                mer_wind_increments_distribution_levels[2].append(mer_wind_increments[:, 25, :, :].mean(axis=0).flatten())                          # 700 hPa
                mer_wind_increments_relative_distribution_levels[2].append(mer_wind_increments_relative[:, 25, :, :].mean(axis=0).flatten())
                mer_wind_increments_distribution_levels[3].append(mer_wind_increments[:, 30, :, :].mean(axis=0).flatten())                          # 850 hPa
                mer_wind_increments_relative_distribution_levels[3].append(mer_wind_increments_relative[:, 30, :, :].mean(axis=0).flatten())
                mer_wind_increments_distribution_levels_mod = []
                mer_wind_increments_relative_distribution_levels_mod = []
                for j in range(4):
                    mer_wind_increments_distribution_levels_mod.append(mer_wind_increments_distribution_levels[j][0])
                    mer_wind_increments_relative_distribution_levels_mod.append(mer_wind_increments_relative_distribution_levels[j][0])
                print(len(mer_wind_increments[:, :, :, :].mean(axis=0).flatten()), 37*181*360)
                print(len(mer_wind_increments_distribution_levels), len(mer_wind_increments_distribution_levels[0]), len(mer_wind_increments_distribution_levels[0][0]), 181*360)
                print(len(mer_wind_increments_distribution_levels_mod), len(mer_wind_increments_distribution_levels_mod[0]))
                np.save("meridional_wind_increments_averaged_yearly_distribution_"+str(int(year[m])), mer_wind_increments[:, :, :, :].mean(axis=0).flatten())
                np.save("meridional_wind_increments_relative_averaged_yearly_distribution_"+str(int(year[m])), mer_wind_increments_relative[:, :, :, :].mean(axis=0).flatten())
                np.save("meridional_wind_increments_averaged_yearly_distribution_levels_"+str(int(year[m])), mer_wind_increments_distribution_levels_mod)
                np.save("meridional_wind_increments_relative_averaged_yearly_distribution_levels_"+str(int(year[m])), mer_wind_increments_relative_distribution_levels_mod)
            else:
                mer_wind_increments_yearly[m] = mer_wind_increments[1:, :, :, :].mean(axis=0)
                mer_wind_increments_relative_yearly[m] = mer_wind_increments_relative[1:, :, :, :].mean(axis=0)
                mer_wind_increments_zonally_averaged_yearly[m] = mer_wind_increments[1:, :, :, :].mean(axis=3).mean(axis=0)
                mer_wind_increments_relative_zonally_averaged_yearly[m] = mer_wind_increments_relative[1:, :, :, :].mean(axis=3).mean(axis=0)
                mer_wind_increments_averaged_yearly[m] = mer_wind_increments_weighted[1:, :, :].mean(axis=2).mean(axis=0)
                mer_wind_increments_relative_averaged_yearly[m] = mer_wind_increments_relative_weighted[1:, :, :].mean(axis=2).mean(axis=0)
                mer_wind_increments_averaged_monthly[0] = mer_wind_increments_weighted[1:2*N_jan, :, :].mean(axis=2).mean(axis=0)
                mer_wind_increments_relative_averaged_monthly[0] = mer_wind_increments_relative_weighted[1:2*N_jan, :, :].mean(axis=2).mean(axis=0)
                print(mer_wind_increments_averaged_yearly[m], mer_wind_increments[1:, :, :, :].mean(axis=3).mean(axis=2).mean(axis=0))
                mer_wind_increments_distribution_levels[0].append(mer_wind_increments[1:, 17, :, :].mean(axis=0).flatten())                          # 300 hPa
                mer_wind_increments_relative_distribution_levels[0].append(mer_wind_increments_relative[1:, 17, :, :].mean(axis=0).flatten())
                mer_wind_increments_distribution_levels[1].append(mer_wind_increments[1:, 21, :, :].mean(axis=0).flatten())                          # 500 hPa
                mer_wind_increments_relative_distribution_levels[1].append(mer_wind_increments_relative[1:, 21, :, :].mean(axis=0).flatten())
                mer_wind_increments_distribution_levels[2].append(mer_wind_increments[1:, 25, :, :].mean(axis=0).flatten())                          # 700 hPa
                mer_wind_increments_relative_distribution_levels[2].append(mer_wind_increments_relative[1:, 25, :, :].mean(axis=0).flatten())
                mer_wind_increments_distribution_levels[3].append(mer_wind_increments[1:, 30, :, :].mean(axis=0).flatten())                          # 850 hPa
                mer_wind_increments_relative_distribution_levels[3].append(mer_wind_increments_relative[1:, 30, :, :].mean(axis=0).flatten())
                mer_wind_increments_distribution_levels_mod = []
                mer_wind_increments_relative_distribution_levels_mod = []
                for j in range(4):
                    mer_wind_increments_distribution_levels_mod.append(mer_wind_increments_distribution_levels[j][0])
                    mer_wind_increments_relative_distribution_levels_mod.append(mer_wind_increments_relative_distribution_levels[j][0])
                print(len(mer_wind_increments[1:, :, :, :].mean(axis=0).flatten()), 37*181*360)
                print(len(mer_wind_increments_distribution_levels), len(mer_wind_increments_distribution_levels[0]), len(mer_wind_increments_distribution_levels[0][0]), 181*360)
                print(len(mer_wind_increments_distribution_levels_mod), len(mer_wind_increments_distribution_levels_mod[0]))
                np.save("meridional_wind_increments_averaged_yearly_distribution_"+str(int(year[m])), mer_wind_increments[1:, :, :, :].mean(axis=0).flatten())
                np.save("meridional_wind_increments_relative_averaged_yearly_distribution_"+str(int(year[m])), mer_wind_increments_relative[1:, :, :, :].mean(axis=0).flatten())
                np.save("meridional_wind_increments_averaged_yearly_distribution_levels_"+str(int(year[m])), mer_wind_increments_distribution_levels_mod)
                np.save("meridional_wind_increments_relative_averaged_yearly_distribution_levels_"+str(int(year[m])), mer_wind_increments_relative_distribution_levels_mod)
            mer_wind_increments_averaged_monthly[1] = mer_wind_increments_weighted[2*N_jan:2*N_feb, :, :].mean(axis=2).mean(axis=0)
            mer_wind_increments_relative_averaged_monthly[1] = mer_wind_increments_relative_weighted[2*N_jan:2*N_feb, :, :].mean(axis=2).mean(axis=0)
            mer_wind_increments_averaged_monthly[2] = mer_wind_increments_weighted[2*N_feb:2*N_mar, :, :].mean(axis=2).mean(axis=0)
            mer_wind_increments_relative_averaged_monthly[2] = mer_wind_increments_relative_weighted[2*N_feb:2*N_mar, :, :].mean(axis=2).mean(axis=0)
            mer_wind_increments_averaged_monthly[3] = mer_wind_increments_weighted[2*N_mar:2*N_apr, :, :].mean(axis=2).mean(axis=0)
            mer_wind_increments_relative_averaged_monthly[3] = mer_wind_increments_relative_weighted[2*N_mar:2*N_apr, :, :].mean(axis=2).mean(axis=0)
            mer_wind_increments_averaged_monthly[4] = mer_wind_increments_weighted[2*N_apr:2*N_may, :, :].mean(axis=2).mean(axis=0)
            mer_wind_increments_relative_averaged_monthly[4] = mer_wind_increments_relative_weighted[2*N_apr:2*N_may, :, :].mean(axis=2).mean(axis=0)
            mer_wind_increments_averaged_monthly[5] = mer_wind_increments_weighted[2*N_may:2*N_jun, :, :].mean(axis=2).mean(axis=0)
            mer_wind_increments_relative_averaged_monthly[5] = mer_wind_increments_relative_weighted[2*N_may:2*N_jun, :, :].mean(axis=2).mean(axis=0)
            mer_wind_increments_averaged_monthly[6] = mer_wind_increments_weighted[2*N_jun:2*N_jul, :, :].mean(axis=2).mean(axis=0)
            mer_wind_increments_relative_averaged_monthly[6] = mer_wind_increments_relative_weighted[2*N_jun:2*N_jul, :, :].mean(axis=2).mean(axis=0)
            mer_wind_increments_averaged_monthly[7] = mer_wind_increments_weighted[2*N_jul:2*N_aug, :, :].mean(axis=2).mean(axis=0)
            mer_wind_increments_relative_averaged_monthly[7] = mer_wind_increments_relative_weighted[2*N_jul:2*N_aug, :, :].mean(axis=2).mean(axis=0)
            mer_wind_increments_averaged_monthly[8] = mer_wind_increments_weighted[2*N_aug:2*N_sep, :, :].mean(axis=2).mean(axis=0)
            mer_wind_increments_relative_averaged_monthly[8] = mer_wind_increments_relative_weighted[2*N_aug:2*N_sep, :, :].mean(axis=2).mean(axis=0)
            mer_wind_increments_averaged_monthly[9] = mer_wind_increments_weighted[2*N_sep:2*N_oct, :, :].mean(axis=2).mean(axis=0)
            mer_wind_increments_relative_averaged_monthly[9] = mer_wind_increments_relative_weighted[2*N_sep:2*N_oct, :, :].mean(axis=2).mean(axis=0)
            mer_wind_increments_averaged_monthly[10] = mer_wind_increments_weighted[2*N_oct:2*N_nov, :, :].mean(axis=2).mean(axis=0)
            mer_wind_increments_relative_averaged_monthly[10] = mer_wind_increments_relative_weighted[2*N_oct:2*N_nov, :, :].mean(axis=2).mean(axis=0)
            mer_wind_increments_averaged_monthly[11] = mer_wind_increments_weighted[2*N_nov:, :, :].mean(axis=2).mean(axis=0)
            mer_wind_increments_relative_averaged_monthly[11] = mer_wind_increments_relative_weighted[2*N_nov:, :, :].mean(axis=2).mean(axis=0)
            mer_wind_analysis_zonally_averaged_yearly[m] = mer_wind_analysis[:, :, :, :].mean(axis=3).mean(axis=0)
            mer_wind_increments_zonally_averaged_distribution[m] = [j for sublist in mer_wind_increments_zonally_averaged_yearly[m] for j in sublist]
            mer_wind_increments_relative_zonally_averaged_distribution[m] = [j for sublist in mer_wind_increments_relative_zonally_averaged_yearly[m] for j in sublist]
            
            if m > 0:
                mer_wind_increments_flattened = mer_wind_increments[:, :, :, :].flatten()
                counts, bins = np.histogram(mer_wind_increments_flattened, bins=3400, range=[-132., 72.], density=True)
                print(len(mer_wind_increments_flattened))#, len(mer_wind_increments_relative_flattened))
                print(np.nanmin(mer_wind_increments_flattened), np.nanmax(mer_wind_increments_flattened))
                print(np.nanmin(counts), np.nanmax(counts))
                print(counts.sum(), np.sum(counts*np.diff(bins)))
                print(counts, type(counts))
                print(bins, type(bins))
                if np.nanmin(mer_wind_increments_flattened) < increments_min:
                    increments_min = np.nanmin(mer_wind_increments_flattened)
                if np.nanmax(mer_wind_increments_flattened) > increments_max:
                    increments_max = np.nanmax(mer_wind_increments_flattened)
                counts_levels = np.zeros((5, 3400), dtype=np.float32)
                extreme_index = 0
                for k in range(N_pressure):
                    if pressure[k] == 300. or pressure[k] == 500. or pressure[k] == 700. or pressure[k] == 850. or pressure[k] == 925.:
                        mer_wind_increments_flattened_levels = mer_wind_increments[:, k, :, :].flatten()
                        counts_p, bins_p = np.histogram(mer_wind_increments_flattened_levels, bins=3400, range=[-132., 72.], density=True)
                        print(counts_p.sum(), np.sum(counts_p*np.diff(bins_p)))
                        counts_levels[extreme_index] = counts_p
                        print(len(mer_wind_increments_flattened_levels))
                        print(np.nanmin(mer_wind_increments_flattened_levels), np.nanmax(mer_wind_increments_flattened_levels))
                        print(np.nanmin(counts_p), np.nanmax(counts_p))
                        if np.nanmin(mer_wind_increments_flattened_levels) < increments_levels_min[extreme_index]:
                            increments_levels_min[extreme_index] = np.nanmin(mer_wind_increments_flattened_levels)
                        if np.nanmax(mer_wind_increments_flattened_levels) > increments_levels_max[extreme_index]:
                            increments_levels_max[extreme_index] = np.nanmax(mer_wind_increments_flattened_levels)
                        extreme_index = extreme_index + 1
            else:
                mer_wind_increments_flattened = mer_wind_increments[1:, :, :, :].flatten()
                counts, bins = np.histogram(mer_wind_increments_flattened, bins=3400, range=[-132., 72.], density=True)
                print(len(mer_wind_increments_flattened))#, len(mer_wind_increments_relative_flattened))
                print(np.nanmin(mer_wind_increments_flattened), np.nanmax(mer_wind_increments_flattened))
                print(np.nanmin(counts), np.nanmax(counts))
                print(counts.sum(), np.sum(counts*np.diff(bins)))
                print(counts, type(counts))
                print(bins, type(bins))
                if np.nanmin(mer_wind_increments_flattened) < increments_min:
                    increments_min = np.nanmin(mer_wind_increments_flattened)
                if np.nanmax(mer_wind_increments_flattened) > increments_max:
                    increments_max = np.nanmax(mer_wind_increments_flattened)
                counts_levels = np.zeros((5, 3400), dtype=np.float32)
                extreme_index = 0
                for k in range(N_pressure):
                    if pressure[k] == 300. or pressure[k] == 500. or pressure[k] == 700. or pressure[k] == 850. or pressure[k] == 925.:
                        mer_wind_increments_flattened_levels = mer_wind_increments[1:, k, :, :].flatten()
                        counts_p, bins_p = np.histogram(mer_wind_increments_flattened_levels, bins=3400, range=[-132., 72.], density=True)
                        print(counts_p.sum(), np.sum(counts_p*np.diff(bins_p)))
                        counts_levels[extreme_index] = counts_p
                        print(len(mer_wind_increments_flattened_levels))
                        print(np.nanmin(mer_wind_increments_flattened_levels), np.nanmax(mer_wind_increments_flattened_levels))
                        print(np.nanmin(counts_p), np.nanmax(counts_p))
                        if np.nanmin(mer_wind_increments_flattened_levels) < increments_levels_min[extreme_index]:
                            increments_levels_min[extreme_index] = np.nanmin(mer_wind_increments_flattened_levels)
                        if np.nanmax(mer_wind_increments_flattened_levels) > increments_levels_max[extreme_index]:
                            increments_levels_max[extreme_index] = np.nanmax(mer_wind_increments_flattened_levels)
                        extreme_index = extreme_index + 1
                    
            print(len(counts), len(counts_levels), len(counts_levels[0]))
            print(increments_min, increments_max, increments_levels_min, increments_levels_max)
            
            np.save("meridional_wind_increments_yearly_"+str(int(year[m])), mer_wind_increments_yearly[m])
            np.save("meridional_wind_increments_relative_yearly_"+str(int(year[m])), mer_wind_increments_relative_yearly[m])
            np.save("meridional_wind_increments_averaged_monthly_"+str(int(year[m])), mer_wind_increments_averaged_monthly)
            np.save("meridional_wind_increments_relative_averaged_monthly_"+str(int(year[m])), mer_wind_increments_relative_averaged_monthly)
            np.save("meridional_wind_increments_averaged_yearly_"+str(int(year[m])), mer_wind_increments_averaged_yearly[m])
            np.save("meridional_wind_increments_relative_averaged_yearly_"+str(int(year[m])), mer_wind_increments_relative_averaged_yearly[m])
            np.save("meridional_wind_increments_zonally_averaged_yearly_"+str(int(year[m])), mer_wind_increments_zonally_averaged_yearly[m])
            np.save("meridional_wind_increments_relative_zonally_averaged_yearly_"+str(int(year[m])), mer_wind_increments_relative_zonally_averaged_yearly[m])
            np.save("meridional_wind_analysis_zonally_averaged_yearly_"+str(int(year[m])), mer_wind_analysis_zonally_averaged_yearly[m])
            np.save("meridional_wind_increments_zonally_averaged_yearly_distribution_"+str(int(year[m])), mer_wind_increments_zonally_averaged_distribution[m])
            np.save("meridional_wind_increments_relative_zonally_averaged_yearly_distribution_"+str(int(year[m])), mer_wind_increments_relative_zonally_averaged_distribution[m])
            np.save("meridional_wind_increments_yearly_distribution_"+str(int(year[m])), counts)
            #np.save("meridional_wind_increments_relative_yearly_distribution_"+str(int(year[m])), counts_rel)
            np.save("meridional_wind_increments_yearly_distribution_levels_"+str(int(year[m])), counts_levels)
            
            cmap_two_way = cm.get_cmap('bwr_r', 13)
            
            plt.figure(figsize=(10., 5.))
            sub_plot = plt.subplot()
            _min = np.nanmin(mer_wind_increments_zonally_averaged_yearly[m])
            _max = np.nanmax(mer_wind_increments_zonally_averaged_yearly[m])
            print(_min, _max)
            #plt_range = [-0.3, -0.2, -0.15, -0.1, -0.05, -0.02, -0.01, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3]
            plt_range = [-0.6, -0.4, -0.3, -0.2, -0.1, -0.04, -0.02, 0.02, 0.04, 0.1, 0.2, 0.3, 0.4, 0.6]
            #contour_range = [-0.7, -0.6, -0.5, -0.4, -0.3, -0.2, -0.15, -0.1, -0.05, -0.02, -0.01, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
            contour_range = [-1.4, -1.2, -1., -0.8, -0.6, -0.4, -0.3, -0.2, -0.1, -0.04, -0.02, 0.02, 0.04, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1., 1.2, 1.4]
            #plt_range = np.linspace(_min, _max, 11)
            plt_ticks = plt_range
            norm = matplotlib.colors.BoundaryNorm(plt_range, cmap_two_way.N)
            plot = plt.contourf(lat, pressure, mer_wind_increments_zonally_averaged_yearly[m], plt_range, cmap=cmap_two_way, norm=norm, extend='both', levels=plt_range)
            plt.contour(lat, pressure, mer_wind_increments_zonally_averaged_yearly[m], contour_range, colors='purple', linewidths=1.2, linestyles='dashed', extend='both')
            plot.cmap.set_under(plot.cmap(0))  # set the colors below limit
            plot.cmap.set_over(plot.cmap(255))  # set the colors above limit
            #plot.cmap.set_under("lime")  # set the colors below limit
            #plot.cmap.set_over("hotpink")  # set the colors above limit
            cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.03)
            cbar.set_label("[m/s]", fontsize=13)
            axis_x = u"latitude [$\degree$]"
            axis_y = u"pressure [hPa]"
            sub_plot.set_xlabel(axis_x, fontsize=13)
            sub_plot.set_ylabel(axis_y, fontsize=13)
            #sub_plot.set_ylim(1000, 0)
            sub_plot.set_ylim(1000, 50)
            sub_plot.set_yscale('log')
            sub_plot.set_xticks(np.linspace(-90, 90, 7))
            sub_plot.set_xticks(np.linspace(-90, 90, 19), minor=True)
            #sub_plot.set_yticks(np.linspace(1000, 0, 11))
            #sub_plot.set_yticks(np.linspace(1000, 0, 21), minor=True)
            sub_plot.set_yticks(np.linspace(1000, 100, 10))
            sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
            sub_plot.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
            sub_plot.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            sub_plot.set_yticklabels([1000, ' ', ' ', 700, ' ', ' ', 400, ' ', ' ', 100])
            sub_plot.xaxis.grid(which='major', color='grey', linestyle='--', linewidth=0.2)
            sub_plot.yaxis.grid(which='major', color='navy', linestyle='--', linewidth=0.2)
            sub_plot.tick_params(labelsize=12)
            cbar.ax.tick_params(labelsize=12)
            title = u"Yearly and zonally averaged increments of meridional wind, {0} ({1})".format(self.reanalysis, int(year[m]))
            sub_plot.set_title(title, fontsize=15, y=1.02)
            plt.savefig("increments_meridional_wind_{0}_{1}_zonally_yearly.png".format(self.reanalysis, int(year[m])), dpi=300)
                
            plt.figure(figsize=(10., 5.))
            sub_plot = plt.subplot()
            _min = np.nanmin(mer_wind_increments_relative_zonally_averaged_yearly[m])
            _max = np.nanmax(mer_wind_increments_relative_zonally_averaged_yearly[m])
            print(_min, _max)
            plt_range = [-600., -400., -300., -200., -100., -40., -20., 20., 40., 100., 200., 300., 400., 600.]
            #plt_range = [-0.3, -0.2, -0.15, -0.1, -0.05, -0.02, -0.01, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3]
            contour_range = [-1400., -1200., -1000., -800., -600., -400., -300., -200., -100., -40., -20., 20., 40., 100., 200., 300., 400., 600., 800., 1000., 1200., 1400.]
            #contour_range = [-0.7, -0.6, -0.5, -0.4, -0.3, -0.2, -0.15, -0.1, -0.05, -0.02, -0.01, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
            #plt_range = np.linspace(_min, _max, 11)
            plt_ticks = plt_range
            norm = matplotlib.colors.BoundaryNorm(plt_range, cmap_two_way.N)
            plot = plt.contourf(lat, pressure, mer_wind_increments_relative_zonally_averaged_yearly[m], plt_range, cmap=cmap_two_way, norm=norm, extend='both', levels=plt_range)
            plt.contour(lat, pressure, mer_wind_increments_relative_zonally_averaged_yearly[m], contour_range, colors='purple', linewidths=1.2, linestyles='dashed', extend='both')
            plot.cmap.set_under(plot.cmap(0))  # set the colors below limit
            plot.cmap.set_over(plot.cmap(255))  # set the colors above limit
            #plot.cmap.set_under("lime")  # set the colors below limit
            #plot.cmap.set_over("hotpink")  # set the colors above limit
            cbar = plt.colorbar(plot, ticks=plt_ticks, spacing='uniform', fraction=0.05, pad=0.03)
            cbar.set_label("[%]", fontsize=13)
            axis_x = u"latitude [$\degree$]"
            axis_y = u"pressure [hPa]"
            sub_plot.set_xlabel(axis_x, fontsize=13)
            sub_plot.set_ylabel(axis_y, fontsize=13)
            sub_plot.set_ylim(1000, 50)
            sub_plot.set_yscale('log')
            sub_plot.set_xticks(np.linspace(-90, 90, 7))
            sub_plot.set_xticks(np.linspace(-90, 90, 19), minor=True)
            sub_plot.set_yticks(np.linspace(1000, 100, 10))
            sub_plot.set_yticks(np.linspace(1000, 50, 20), minor=True)
            sub_plot.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
            sub_plot.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            sub_plot.set_yticklabels([1000, ' ', ' ', 700, ' ', ' ', 400, ' ', ' ', 100])
            sub_plot.xaxis.grid(which='major', color='grey', linestyle='--', linewidth=0.2)
            sub_plot.yaxis.grid(which='major', color='navy', linestyle='--', linewidth=0.2)
            sub_plot.tick_params(labelsize=12)
            cbar.ax.tick_params(labelsize=12)
            title = u"Yearly and zonally averaged increments of meridional wind - relative, {0} ({1})".format(self.reanalysis, int(year[m]))
            sub_plot.set_title(title, fontsize=15, y=1.02)
            plt.savefig("increments_meridional_wind_relative_{0}_{1}_zonally_yearly.png".format(self.reanalysis, int(year[m])), dpi=300)
            
            del mer_wind_forecast, mer_wind_analysis, mer_wind_increments, mer_wind_increments_relative, mer_wind_forecast_mod, mer_wind_forecast_weighted
            del mer_wind_increments_mod, mer_wind_increments_relative_mod, mer_wind_increments_weighted, mer_wind_increments_relative_weighted
            del mer_wind_increments_distribution_levels, mer_wind_increments_relative_distribution_levels, mer_wind_increments_distribution_levels_mod
            del mer_wind_increments_relative_distribution_levels_mod, mer_wind_increments_flattened, mer_wind_increments_flattened_levels, counts_levels
            #del mer_wind_increments_relative_flattened, bins_edges, bins_rel_edges
            if m > 0:
                del mer_wind_forecast_previous, mer_wind_forecast_previous_mod, mer_wind_forecast_previous_weighted
            gc.collect()
        
        return year, months
        
def increments_vwind(reanalysis, start_year):
    t1 = time.time()

    print("Start of computations: "+ctime())

    if reanalysis == "ERA5" and start_year == "1979":
        start_period = 1979
        end_period = 2024
    print(start_period, end_period)
    
    f = increments(reanalysis, start_year)
    
    year, months = f.computation()
    
    print("End of computations: "+ctime())

    t2 = time.time()
    t = t2 - t1
    print("Computations lasted "+str(t)+" seconds or "+str(int(t/3600))+" h, "+str(int((t-3600*int(t/3600))/60))+" min and "+str(t-3600*int(t/3600)-60*int((t-3600*int(t/3600))/60))+" s.")

    return plt.show()

reanalysis = sys.argv[1]
start_year = sys.argv[2]

increments_vwind(reanalysis, start_year)