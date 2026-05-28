import gc
import time
from time import ctime
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import SphericalVoronoi
from netCDF4 import Dataset as NetCDFFile
import pandas as pd
import pygplates
import cartopy.crs as ccrs
from shapely.geometry import Polygon
from cartopy.feature import ShapelyFeature
from calendar import monthrange

station_data = "igra2-station-list.txt"
data_txt = ["vwnd_00z-mly.txt", "vwnd_12z-mly.txt"]

t1 = time.time()

print("Start of reading and writing data: "+ctime())

print("Reading station meta data... "+ctime())

df_station = pd.read_fwf(station_data, header=None, names=['ID', 'LAT', 'LON', 'ELEVATION', 'STATION NAME', 'START YEAR', 'END YEAR', 'NUMBER OF OBS'])

print(df_station)

df_station_sorted = df_station.sort_values(by=['LAT'], axis=0, ascending=[True], inplace=False, kind='quicksort', na_position='first', ignore_index=True, key=None)
print(df_station_sorted)

del df_station
gc.collect()

station_id = np.zeros(len(df_station_sorted['ID']), dtype='<U12')
station_lat = np.zeros(len(df_station_sorted['LAT']), dtype=np.float32)
station_lon = np.zeros(len(df_station_sorted['LON']), dtype=np.float32)
#station_elev = np.zeros(len(df_station_sorted['ELEVATION']), dtype=np.float32)
station_name = np.zeros(len(df_station_sorted['STATION NAME']), dtype='<U32')
start_year = np.zeros(len(df_station_sorted['START YEAR']), dtype=np.float32)
end_year = np.zeros(len(df_station_sorted['END YEAR']), dtype=np.float32)
station_obs = np.zeros(len(df_station_sorted['NUMBER OF OBS']), dtype=np.float32)
  
for i in range(len(df_station_sorted['ID'])):
    station_id[i] = str(df_station_sorted['ID'][i])
    station_lat[i] = float(df_station_sorted['LAT'][i])
    station_lon[i] = float(df_station_sorted['LON'][i])
    station_name[i] = str(df_station_sorted['STATION NAME'][i])
    start_year[i] = int(df_station_sorted['START YEAR'][i])
    end_year[i] = int(df_station_sorted['END YEAR'][i])
    station_obs[i] = int(df_station_sorted['NUMBER OF OBS'][i])
          
#print(station_id)
#print(station_lat)
#print(station_lon)
#print(station_name)
#print(start_year)
#print(end_year)
#print(station_obs)
print(len(station_id), len(station_lat), len(station_lon), len(station_name), len(start_year), len(end_year), len(station_obs))

print("Radiosondes data reading... "+ctime())

lat_1980_2024 = []#np.zeros(len(df_station_sorted['LAT']), dtype=np.float32)
lon_1980_2024 = []#np.zeros(len(df_station_sorted['LON']), dtype=np.float32)
location_id_1980_2024 = []

lat_1980_2024_upper = []
lon_1980_2024_upper = []
lat_1980_2024_lower = []
lon_1980_2024_lower = []
location_id_1980_2024_upper = []
location_id_1980_2024_lower = []

lat_1979_2001 = []
lon_1979_2001 = []
lat_2002_2024 = []
lon_2002_2024 = []
lat_1979_2001_upper = []
lon_1979_2001_upper = []
lat_1979_2001_lower = []
lon_1979_2001_lower = []
lat_2002_2024_upper = []
lon_2002_2024_upper = []
lat_2002_2024_lower = []
lon_2002_2024_lower = []
location_id_1979_2001 = []
location_id_2002_2024 = []
location_id_1979_2001_upper = []
location_id_1979_2001_lower = []
location_id_2002_2024_upper = []
location_id_2002_2024_lower = []

lat_years_500hPa = []
lon_years_500hPa = []
location_id_years_500hPa = []

for n in range(len(data_txt)):
    print("Reading file: "+data_txt[n])
    df_data = pd.read_fwf(data_txt[n], header=None, infer_nrows=3000, names=['LOCATION ID', 'YEAR', 'MONTH', 'PRESSURE LEVEL', 'ORIGINAL DATA', 'NUMBER OF OBS'])
    print(df_data)
    
    df_data_sorted = df_data.sort_values(by=['YEAR', 'MONTH', 'PRESSURE LEVEL'], axis=0, ascending=[True, True, False], inplace=False, kind='quicksort', na_position='first', ignore_index=True, key=None)
    print(df_data_sorted)
    
    variable = "meridional_wind"
    quantity = "meridional wind"
    
    del df_data
    gc.collect()
    
    print(min(df_data_sorted['NUMBER OF OBS']), max(df_data_sorted['NUMBER OF OBS']))
        
    all_levels = np.zeros(len(df_data_sorted['PRESSURE LEVEL']), dtype=np.float32)
    exact_value = np.zeros(len(df_data_sorted['ORIGINAL DATA']), dtype=np.float32)
    lat = []#np.zeros(len(df_station_sorted['LAT']), dtype=np.float32)
    lon = []#np.zeros(len(df_station_sorted['LON']), dtype=np.float32)
    location_id = []
    
    all_latitudes = [df_station_sorted['LAT'][list(df_station_sorted['ID']).index(df_data_sorted['LOCATION ID'][k])] for k in range(len(df_data_sorted['PRESSURE LEVEL']))]
    print("All latitudes prepared. "+ctime())
    all_longitudes = [df_station_sorted['LON'][list(df_station_sorted['ID']).index(df_data_sorted['LOCATION ID'][k])] for k in range(len(df_data_sorted['PRESSURE LEVEL']))]
    print("All longitudes prepared. "+ctime())
    all_names = [df_station_sorted['STATION NAME'][list(df_station_sorted['ID']).index(df_data_sorted['LOCATION ID'][k])] for k in range(len(df_data_sorted['PRESSURE LEVEL']))]
    print("All station names prepared. "+ctime())
    obs_time = [str(data_txt[n][5:7]) for k in range(len(df_data_sorted['PRESSURE LEVEL']))]
    print("All observation times prepared. "+ctime())
    
    filtered_df = df_data_sorted[(df_data_sorted['YEAR'] >= 1980) & (df_data_sorted['YEAR'] <= 2024) & (df_data_sorted['PRESSURE LEVEL'] >= 200.) & (df_data_sorted['PRESSURE LEVEL'] <= 300.)]
    df_mod = filtered_df.reset_index(drop=True)
    all_latitudes_upper_1980_2024 = [df_station_sorted['LAT'][list(df_station_sorted['ID']).index(df_mod['LOCATION ID'][k])] for k in range(len(df_mod['PRESSURE LEVEL']))]
    print("All latitudes 1980-2024 for 200-300 hPa prepared. "+ctime())
    all_longitudes_upper_1980_2024 = [df_station_sorted['LON'][list(df_station_sorted['ID']).index(df_mod['LOCATION ID'][k])] for k in range(len(df_mod['PRESSURE LEVEL']))]
    print("All longitudes 1980-2024 for 200-300 hPa prepared. "+ctime())
    all_latitudes_upper_1980_2024_NHC = [df_station_sorted['LAT'][list(df_station_sorted['ID']).index(df_mod['LOCATION ID'][k])] for k in range(len(df_mod['PRESSURE LEVEL'])) if df_station_sorted['LAT'][list(df_station_sorted['ID']).index(df_mod['LOCATION ID'][k])] >= 6. and df_station_sorted['LAT'][list(df_station_sorted['ID']).index(df_mod['LOCATION ID'][k])] <= 31.]
    print("All latitudes 1980-2024 for NHC 200-300 hPa prepared. "+ctime())
    all_longitudes_upper_1980_2024_NHC = [df_station_sorted['LON'][list(df_station_sorted['ID']).index(df_mod['LOCATION ID'][k])] for k in range(len(df_mod['PRESSURE LEVEL'])) if df_station_sorted['LAT'][list(df_station_sorted['ID']).index(df_mod['LOCATION ID'][k])] >= 6. and df_station_sorted['LAT'][list(df_station_sorted['ID']).index(df_mod['LOCATION ID'][k])] <= 31.]
    print("All longitudes 1980-2024 for NHC 200-300 hPa prepared. "+ctime())
    filtered_df = df_data_sorted[(df_data_sorted['YEAR'] >= 1980) & (df_data_sorted['YEAR'] <= 2024) & (df_data_sorted['PRESSURE LEVEL'] >= 700.) & (df_data_sorted['PRESSURE LEVEL'] <= 850.)]
    df_mod = filtered_df.reset_index(drop=True)
    all_latitudes_lower_1980_2024 = [df_station_sorted['LAT'][list(df_station_sorted['ID']).index(df_mod['LOCATION ID'][k])] for k in range(len(df_mod['PRESSURE LEVEL']))]
    print("All latitudes 1980-2024 for 700-850 hPa prepared. "+ctime())
    all_longitudes_lower_1980_2024 = [df_station_sorted['LON'][list(df_station_sorted['ID']).index(df_mod['LOCATION ID'][k])] for k in range(len(df_mod['PRESSURE LEVEL']))]
    print("All longitudes 1980-2024 for 700-850 hPa prepared. "+ctime())
    all_latitudes_lower_1980_2024_NHC = [df_station_sorted['LAT'][list(df_station_sorted['ID']).index(df_mod['LOCATION ID'][k])] for k in range(len(df_mod['PRESSURE LEVEL'])) if df_station_sorted['LAT'][list(df_station_sorted['ID']).index(df_mod['LOCATION ID'][k])] >= 6. and df_station_sorted['LAT'][list(df_station_sorted['ID']).index(df_mod['LOCATION ID'][k])] <= 31.]
    print("All latitudes 1980-2024 for NHC 700-850 hPa prepared. "+ctime())
    all_longitudes_lower_1980_2024_NHC = [df_station_sorted['LON'][list(df_station_sorted['ID']).index(df_mod['LOCATION ID'][k])] for k in range(len(df_mod['PRESSURE LEVEL'])) if df_station_sorted['LAT'][list(df_station_sorted['ID']).index(df_mod['LOCATION ID'][k])] >= 6. and df_station_sorted['LAT'][list(df_station_sorted['ID']).index(df_mod['LOCATION ID'][k])] <= 31.]
    print("All longitudes 1980-2024 for NHC 700-850 hPa prepared. "+ctime())
    
    filtered_df = df_data_sorted[(df_data_sorted['YEAR'] >= 1979) & (df_data_sorted['YEAR'] <= 2001) & (df_data_sorted['PRESSURE LEVEL'] >= 200.) & (df_data_sorted['PRESSURE LEVEL'] <= 300.)]
    df_mod = filtered_df.reset_index(drop=True)
    all_latitudes_upper_1979_2001 = [df_station_sorted['LAT'][list(df_station_sorted['ID']).index(df_mod['LOCATION ID'][k])] for k in range(len(df_mod['PRESSURE LEVEL']))]
    print("All latitudes 1979-2001 for 200-300 hPa prepared. "+ctime())
    all_longitudes_upper_1979_2001 = [df_station_sorted['LON'][list(df_station_sorted['ID']).index(df_mod['LOCATION ID'][k])] for k in range(len(df_mod['PRESSURE LEVEL']))]
    print("All longitudes 1979-2001 for 200-300 hPa prepared. "+ctime())
    filtered_df = df_data_sorted[(df_data_sorted['YEAR'] >= 1979) & (df_data_sorted['YEAR'] <= 2001) & (df_data_sorted['PRESSURE LEVEL'] >= 700.) & (df_data_sorted['PRESSURE LEVEL'] <= 850.)]
    df_mod = filtered_df.reset_index(drop=True)
    all_latitudes_lower_1979_2001 = [df_station_sorted['LAT'][list(df_station_sorted['ID']).index(df_mod['LOCATION ID'][k])] for k in range(len(df_mod['PRESSURE LEVEL']))]
    print("All latitudes 1979-2001 for 700-850 hPa prepared. "+ctime())
    all_longitudes_lower_1979_2001 = [df_station_sorted['LON'][list(df_station_sorted['ID']).index(df_mod['LOCATION ID'][k])] for k in range(len(df_mod['PRESSURE LEVEL']))]
    print("All longitudes 1979-2001 for 700-850 hPa prepared. "+ctime())
    
    filtered_df = df_data_sorted[(df_data_sorted['YEAR'] >= 2002) & (df_data_sorted['YEAR'] <= 2024) & (df_data_sorted['PRESSURE LEVEL'] >= 200.) & (df_data_sorted['PRESSURE LEVEL'] <= 300.)]
    df_mod = filtered_df.reset_index(drop=True)
    all_latitudes_upper_2002_2024 = [df_station_sorted['LAT'][list(df_station_sorted['ID']).index(df_mod['LOCATION ID'][k])] for k in range(len(df_mod['PRESSURE LEVEL']))]
    print("All latitudes 2002-2024 for 200-300 hPa prepared. "+ctime())
    all_longitudes_upper_2002_2024 = [df_station_sorted['LON'][list(df_station_sorted['ID']).index(df_mod['LOCATION ID'][k])] for k in range(len(df_mod['PRESSURE LEVEL']))]
    print("All longitudes 2002-2024 for 200-300 hPa prepared. "+ctime())
    filtered_df = df_data_sorted[(df_data_sorted['YEAR'] >= 2002) & (df_data_sorted['YEAR'] <= 2024) & (df_data_sorted['PRESSURE LEVEL'] >= 700.) & (df_data_sorted['PRESSURE LEVEL'] <= 850.)]
    df_mod = filtered_df.reset_index(drop=True)
    all_latitudes_lower_2002_2024 = [df_station_sorted['LAT'][list(df_station_sorted['ID']).index(df_mod['LOCATION ID'][k])] for k in range(len(df_mod['PRESSURE LEVEL']))]
    print("All latitudes 2002-2024 for 700-850 hPa prepared. "+ctime())
    all_longitudes_lower_2002_2024 = [df_station_sorted['LON'][list(df_station_sorted['ID']).index(df_mod['LOCATION ID'][k])] for k in range(len(df_mod['PRESSURE LEVEL']))]
    print("All longitudes 2002-2024 for 700-850 hPa prepared. "+ctime())
    
    for year in range(1980, 2025):
        if data_txt[n][5:8] == "00z":
            lat_years_500hPa.append([])
            lon_years_500hPa.append([])
            location_id_years_500hPa.append([])
        filtered_df = df_data_sorted[(df_data_sorted['YEAR'] == year) & (df_data_sorted['PRESSURE LEVEL'] == 500)]
        df_mod = filtered_df.reset_index(drop=True)
        print(df_mod)
        if len(df_mod['YEAR']):
            for k in range(len(df_mod['PRESSURE LEVEL'])):
                if (len(location_id_years_500hPa[year-1980]) == 0 or df_mod['LOCATION ID'][k] not in location_id_years_500hPa[year-1980]):
                    location_id_years_500hPa[year-1980].append(df_mod['LOCATION ID'][k])
                if df_station_sorted['LAT'][list(df_station_sorted['ID']).index(df_mod['LOCATION ID'][k])] >= -90.:
                    lat_years_500hPa[year-1980].append(df_station_sorted['LAT'][list(df_station_sorted['ID']).index(df_mod['LOCATION ID'][k])])
                if df_station_sorted['LON'][list(df_station_sorted['ID']).index(df_mod['LOCATION ID'][k])] >= -180.:
                    lon_years_500hPa[year-1980].append(df_station_sorted['LON'][list(df_station_sorted['ID']).index(df_mod['LOCATION ID'][k])])
        print(year)
        print(len(lat_years_500hPa), len(lat_years_500hPa[year-1980]))
    print("All latitudes and longitudes 1980-2024 for 500 hPa prepared. "+ctime())

    filtered_df = df_data_sorted[(df_data_sorted['YEAR'] >= 1980) & (df_data_sorted['YEAR'] <= 2024)]# & (df_data_sorted['PRESSURE LEVEL'] != 9999.)]
    df_mod = filtered_df.reset_index(drop=True)
    print(df_mod)
    
    m = 0
    p = 0
    
    for k in range(len(df_data_sorted['PRESSURE LEVEL'])):
        if int(df_data_sorted['YEAR'][k]) >= 1980 and int(df_data_sorted['YEAR'][k] <= 2024):
            p = p + 1
            all_levels[k] = int(df_data_sorted['PRESSURE LEVEL'][k])
        
        exact_value[k] = float(df_data_sorted['ORIGINAL DATA'][k]/10.)
        if len(location_id) == 0 or df_data_sorted['LOCATION ID'][k] not in location_id:
            location_id.append(df_data_sorted['LOCATION ID'][k])
            lat.append(df_station_sorted['LAT'][list(df_station_sorted['ID']).index(df_data_sorted['LOCATION ID'][k])])
            lon.append(df_station_sorted['LON'][list(df_station_sorted['ID']).index(df_data_sorted['LOCATION ID'][k])])
            m = m + 1
        if (len(location_id_1980_2024) == 0 or df_data_sorted['LOCATION ID'][k] not in location_id_1980_2024) and df_data_sorted['YEAR'][k] >= 1980 and df_data_sorted['YEAR'][k] <= 2024:
            location_id_1980_2024.append(df_data_sorted['LOCATION ID'][k])
            if df_station_sorted['LAT'][list(df_station_sorted['ID']).index(df_data_sorted['LOCATION ID'][k])] >= -90.:
                lat_1980_2024.append(df_station_sorted['LAT'][list(df_station_sorted['ID']).index(df_data_sorted['LOCATION ID'][k])])
            if df_station_sorted['LON'][list(df_station_sorted['ID']).index(df_data_sorted['LOCATION ID'][k])] >= -180.:
                lon_1980_2024.append(df_station_sorted['LON'][list(df_station_sorted['ID']).index(df_data_sorted['LOCATION ID'][k])])
        if (len(location_id_1980_2024_upper) == 0 or df_data_sorted['LOCATION ID'][k] not in location_id_1980_2024_upper) and df_data_sorted['YEAR'][k] >= 1980 and df_data_sorted['YEAR'][k] <= 2024 and (int(df_data_sorted['PRESSURE LEVEL'][k]) >= 200 and int(df_data_sorted['PRESSURE LEVEL'][k]) <= 300):
            location_id_1980_2024_upper.append(df_data_sorted['LOCATION ID'][k])
            if df_station_sorted['LAT'][list(df_station_sorted['ID']).index(df_data_sorted['LOCATION ID'][k])] >= -90.:
                lat_1980_2024_upper.append(df_station_sorted['LAT'][list(df_station_sorted['ID']).index(df_data_sorted['LOCATION ID'][k])])
            if df_station_sorted['LON'][list(df_station_sorted['ID']).index(df_data_sorted['LOCATION ID'][k])] >= -180.:
                lon_1980_2024_upper.append(df_station_sorted['LON'][list(df_station_sorted['ID']).index(df_data_sorted['LOCATION ID'][k])])
        if (len(location_id_1980_2024_lower) == 0 or df_data_sorted['LOCATION ID'][k] not in location_id_1980_2024_lower) and df_data_sorted['YEAR'][k] >= 1980 and df_data_sorted['YEAR'][k] <= 2024 and (int(df_data_sorted['PRESSURE LEVEL'][k]) >= 700 and int(df_data_sorted['PRESSURE LEVEL'][k]) <= 850):
            location_id_1980_2024_lower.append(df_data_sorted['LOCATION ID'][k])
            if df_station_sorted['LAT'][list(df_station_sorted['ID']).index(df_data_sorted['LOCATION ID'][k])] >= -90.:
                lat_1980_2024_lower.append(df_station_sorted['LAT'][list(df_station_sorted['ID']).index(df_data_sorted['LOCATION ID'][k])])
            if df_station_sorted['LON'][list(df_station_sorted['ID']).index(df_data_sorted['LOCATION ID'][k])] >= -180.:
                lon_1980_2024_lower.append(df_station_sorted['LON'][list(df_station_sorted['ID']).index(df_data_sorted['LOCATION ID'][k])])
        
        if (len(location_id_1979_2001) == 0 or df_data_sorted['LOCATION ID'][k] not in location_id_1979_2001) and df_data_sorted['YEAR'][k] >= 1979 and df_data_sorted['YEAR'][k] <= 2001:
            location_id_1979_2001.append(df_data_sorted['LOCATION ID'][k])
            if df_station_sorted['LAT'][list(df_station_sorted['ID']).index(df_data_sorted['LOCATION ID'][k])] >= -90.:
                lat_1979_2001.append(df_station_sorted['LAT'][list(df_station_sorted['ID']).index(df_data_sorted['LOCATION ID'][k])])
            if df_station_sorted['LON'][list(df_station_sorted['ID']).index(df_data_sorted['LOCATION ID'][k])] >= -180.:
                lon_1979_2001.append(df_station_sorted['LON'][list(df_station_sorted['ID']).index(df_data_sorted['LOCATION ID'][k])])
        if (len(location_id_1979_2001_upper) == 0 or df_data_sorted['LOCATION ID'][k] not in location_id_1979_2001_upper) and df_data_sorted['YEAR'][k] >= 1979 and df_data_sorted['YEAR'][k] <= 2001 and (int(df_data_sorted['PRESSURE LEVEL'][k]) >= 200 and int(df_data_sorted['PRESSURE LEVEL'][k]) <= 300):
            location_id_1979_2001_upper.append(df_data_sorted['LOCATION ID'][k])
            if df_station_sorted['LAT'][list(df_station_sorted['ID']).index(df_data_sorted['LOCATION ID'][k])] >= -90.:
                lat_1979_2001_upper.append(df_station_sorted['LAT'][list(df_station_sorted['ID']).index(df_data_sorted['LOCATION ID'][k])])
            if df_station_sorted['LON'][list(df_station_sorted['ID']).index(df_data_sorted['LOCATION ID'][k])] >= -180.:
                lon_1979_2001_upper.append(df_station_sorted['LON'][list(df_station_sorted['ID']).index(df_data_sorted['LOCATION ID'][k])])
        if (len(location_id_1979_2001_lower) == 0 or df_data_sorted['LOCATION ID'][k] not in location_id_1979_2001_lower) and df_data_sorted['YEAR'][k] >= 1979 and df_data_sorted['YEAR'][k] <= 2001 and (int(df_data_sorted['PRESSURE LEVEL'][k]) >= 700 and int(df_data_sorted['PRESSURE LEVEL'][k]) <= 850):
            location_id_1979_2001_lower.append(df_data_sorted['LOCATION ID'][k])
            if df_station_sorted['LAT'][list(df_station_sorted['ID']).index(df_data_sorted['LOCATION ID'][k])] >= -90.:
                lat_1979_2001_lower.append(df_station_sorted['LAT'][list(df_station_sorted['ID']).index(df_data_sorted['LOCATION ID'][k])])
            if df_station_sorted['LON'][list(df_station_sorted['ID']).index(df_data_sorted['LOCATION ID'][k])] >= -180.:
                lon_1979_2001_lower.append(df_station_sorted['LON'][list(df_station_sorted['ID']).index(df_data_sorted['LOCATION ID'][k])])
        
        if (len(location_id_2002_2024) == 0 or df_data_sorted['LOCATION ID'][k] not in location_id_2002_2024) and df_data_sorted['YEAR'][k] >= 2002 and df_data_sorted['YEAR'][k] <= 2024:
            location_id_2002_2024.append(df_data_sorted['LOCATION ID'][k])
            if df_station_sorted['LAT'][list(df_station_sorted['ID']).index(df_data_sorted['LOCATION ID'][k])] >= -90.:
                lat_2002_2024.append(df_station_sorted['LAT'][list(df_station_sorted['ID']).index(df_data_sorted['LOCATION ID'][k])])
            if df_station_sorted['LON'][list(df_station_sorted['ID']).index(df_data_sorted['LOCATION ID'][k])] >= -180.:
                lon_2002_2024.append(df_station_sorted['LON'][list(df_station_sorted['ID']).index(df_data_sorted['LOCATION ID'][k])])
        if (len(location_id_2002_2024_upper) == 0 or df_data_sorted['LOCATION ID'][k] not in location_id_2002_2024_upper) and df_data_sorted['YEAR'][k] >= 2002 and df_data_sorted['YEAR'][k] <= 2024 and (int(df_data_sorted['PRESSURE LEVEL'][k]) >= 200 and int(df_data_sorted['PRESSURE LEVEL'][k]) <= 300):
            location_id_2002_2024_upper.append(df_data_sorted['LOCATION ID'][k])
            if df_station_sorted['LAT'][list(df_station_sorted['ID']).index(df_data_sorted['LOCATION ID'][k])] >= -90.:
                lat_2002_2024_upper.append(df_station_sorted['LAT'][list(df_station_sorted['ID']).index(df_data_sorted['LOCATION ID'][k])])
            if df_station_sorted['LON'][list(df_station_sorted['ID']).index(df_data_sorted['LOCATION ID'][k])] >= -180.:
                lon_2002_2024_upper.append(df_station_sorted['LON'][list(df_station_sorted['ID']).index(df_data_sorted['LOCATION ID'][k])])
        if (len(location_id_2002_2024_lower) == 0 or df_data_sorted['LOCATION ID'][k] not in location_id_2002_2024_lower) and df_data_sorted['YEAR'][k] >= 2002 and df_data_sorted['YEAR'][k] <= 2024 and (int(df_data_sorted['PRESSURE LEVEL'][k]) >= 700 and int(df_data_sorted['PRESSURE LEVEL'][k]) <= 850):
            location_id_2002_2024_lower.append(df_data_sorted['LOCATION ID'][k])
            if df_station_sorted['LAT'][list(df_station_sorted['ID']).index(df_data_sorted['LOCATION ID'][k])] >= -90.:
                lat_2002_2024_lower.append(df_station_sorted['LAT'][list(df_station_sorted['ID']).index(df_data_sorted['LOCATION ID'][k])])
            if df_station_sorted['LON'][list(df_station_sorted['ID']).index(df_data_sorted['LOCATION ID'][k])] >= -180.:
                lon_2002_2024_lower.append(df_station_sorted['LON'][list(df_station_sorted['ID']).index(df_data_sorted['LOCATION ID'][k])])
        
        if k % 100000 == 0:
            print(k)
            print(all_levels[k], all_latitudes[k], all_longitudes[k], all_names[k], exact_value[k])
    print("Number of all locations: ", m, len(location_id))
    
    print(location_id)
    print(lat)
    print(lon)
    print(len(location_id_1980_2024), len(lat_1980_2024), len(lon_1980_2024), len(location_id_1980_2024_upper), len(lat_1980_2024_upper), len(lon_1980_2024_upper), len(location_id_1980_2024_lower), len(lat_1980_2024_lower), len(lon_1980_2024_lower))
    print(len(location_id_1979_2001), len(lat_1979_2001), len(lon_1979_2001), len(location_id_1979_2001_upper), len(lat_1979_2001_upper), len(lon_1979_2001_upper), len(location_id_1979_2001_lower), len(lat_1979_2001_lower), len(lon_1979_2001_lower))
    print(len(location_id_2002_2024), len(lat_2002_2024), len(lon_2002_2024), len(location_id_2002_2024_upper), len(lat_2002_2024_upper), len(lon_2002_2024_upper), len(location_id_2002_2024_lower), len(lat_2002_2024_lower), len(lon_2002_2024_lower))
    
    quantity_values = [exact_value[k] for k in range(len(df_data_sorted['ORIGINAL DATA']))]
    print("All meridional wind values prepared. "+ctime())
    
    df_data_sorted['LATITUDE'] = all_latitudes
    df_data_sorted['LONGITUDE'] = all_longitudes
    df_data_sorted['STATION NAME'] = all_names
    df_data_sorted['TIME'] = obs_time
    df_data_sorted['OBSERVATION VALUE'] = quantity_values
    
    df_data_sorted = df_data_sorted.sort_values(by=['YEAR', 'MONTH', 'TIME', 'PRESSURE LEVEL', 'LATITUDE'], axis=0, ascending=[True, True, True, False, True], inplace=False, kind='quicksort', na_position='first', ignore_index=True, key=None)
    print(df_data_sorted)
    
    del all_latitudes, all_longitudes, all_names, obs_time, quantity_values, exact_value
    gc.collect()
        
    print(p)
    
    np.save(variable+"_observations_pressure_levels_{0}_1980_2024.npy".format(data_txt[n][5:8]), all_levels)
  
    bin_edges = [1., 2., 3., 5., 7., 10., 20., 30., 50., 70., 100., 150., 200., 250., 300., 400., 500., 700., 850., 925., 1000., 9999., 11000.]
    
    counts, bins = np.histogram(all_levels, bins=bin_edges, range=[1., 11000.], density=False)
    print(counts.sum(), np.sum(counts*np.diff(bins)))
    print(counts)
    print(bins)
    
    bin_labels = [str(int(bin_edges[i])) for i in range(len(bin_edges[:-1]))]
    bin_values = [k for k in range(len(bin_edges[:-1]))]
    print(bin_values)

    del all_levels, bin_edges, bins, counts, bin_labels, bin_values
    gc.collect()
    
    np.save(variable+"_observations_latitudes_{0}_until_2024.npy".format(data_txt[n][5:8]), df_data_sorted['LATITUDE'])
    np.save(variable+"_observations_longitudes_{0}_until_2024.npy".format(data_txt[n][5:8]), df_data_sorted['LONGITUDE'])
    np.save(variable+"_observations_latitudes_{0}_1980_2024_200hPa_300hPa.npy".format(data_txt[n][5:8]), all_latitudes_upper_1980_2024)
    np.save(variable+"_observations_longitudes_{0}_1980_2024_200hPa_300hPa.npy".format(data_txt[n][5:8]), all_longitudes_upper_1980_2024)
    np.save(variable+"_observations_latitudes_{0}_1980_2024_700hPa_850hPa.npy".format(data_txt[n][5:8]), all_latitudes_lower_1980_2024)
    np.save(variable+"_observations_longitudes_{0}_1980_2024_700hPa_850hPa.npy".format(data_txt[n][5:8]), all_longitudes_lower_1980_2024)
    np.save(variable+"_observations_latitudes_{0}_1980_2024_200hPa_300hPa_NHC.npy".format(data_txt[n][5:8]), all_latitudes_upper_1980_2024_NHC)
    np.save(variable+"_observations_longitudes_{0}_1980_2024_200hPa_300hPa_NHC.npy".format(data_txt[n][5:8]), all_longitudes_upper_1980_2024_NHC)
    np.save(variable+"_observations_latitudes_{0}_1980_2024_700hPa_850hPa_NHC.npy".format(data_txt[n][5:8]), all_latitudes_lower_1980_2024_NHC)
    np.save(variable+"_observations_longitudes_{0}_1980_2024_700hPa_850hPa_NHC.npy".format(data_txt[n][5:8]), all_longitudes_lower_1980_2024_NHC)
    np.save(variable+"_observations_latitudes_{0}_1979_2001_200hPa_300hPa.npy".format(data_txt[n][5:8]), all_latitudes_upper_1979_2001)
    np.save(variable+"_observations_longitudes_{0}_1979_2001_200hPa_300hPa.npy".format(data_txt[n][5:8]), all_longitudes_upper_1979_2001)
    np.save(variable+"_observations_latitudes_{0}_1979_2001_700hPa_850hPa.npy".format(data_txt[n][5:8]), all_latitudes_lower_1979_2001)
    np.save(variable+"_observations_longitudes_{0}_1979_2001_700hPa_850hPa.npy".format(data_txt[n][5:8]), all_longitudes_lower_1979_2001)
    np.save(variable+"_observations_latitudes_{0}_2002_2024_200hPa_300hPa.npy".format(data_txt[n][5:8]), all_latitudes_upper_2002_2024)
    np.save(variable+"_observations_longitudes_{0}_2002_2024_200hPa_300hPa.npy".format(data_txt[n][5:8]), all_longitudes_upper_2002_2024)
    np.save(variable+"_observations_latitudes_{0}_2002_2024_700hPa_850hPa.npy".format(data_txt[n][5:8]), all_latitudes_lower_2002_2024)
    np.save(variable+"_observations_longitudes_{0}_2002_2024_700hPa_850hPa.npy".format(data_txt[n][5:8]), all_longitudes_lower_2002_2024)
        
    all_latitudes = np.load(variable+"_observations_latitudes_{0}_until_2024.npy".format(data_txt[n][5:8]))
    all_longitudes = np.load(variable+"_observations_longitudes_{0}_until_2024.npy".format(data_txt[n][5:8]))
    all_latitudes_upper_1980_2024 = np.load(variable+"_observations_latitudes_{0}_1980_2024_200hPa_300hPa.npy".format(data_txt[n][5:8]))
    all_longitudes_upper_1980_2024 = np.load(variable+"_observations_longitudes_{0}_1980_2024_200hPa_300hPa.npy".format(data_txt[n][5:8]))
    all_latitudes_lower_1980_2024 = np.load(variable+"_observations_latitudes_{0}_1980_2024_700hPa_850hPa.npy".format(data_txt[n][5:8]))
    all_longitudes_lower_1980_2024 = np.load(variable+"_observations_longitudes_{0}_1980_2024_700hPa_850hPa.npy".format(data_txt[n][5:8]))
  
    bin_edges_lat = [-90., -80., -70., -60., -50., -40., -30., -20., -10., 0., 10., 20., 30., 40., 50., 60., 70., 80., 90.]
    #bin_edges_lon = [-180., -165., -150., -135., -120., -105., -90., -75., -60., -45., -30., -15., 0., 15., 30., 45., 60., 75., 90., 105., 120., 135., 150., 165., 180.]
    bin_edges_lon = [-180., -150., -120., -90., -60., -30., 0., 30., 60., 90., 120., 150., 180.]
    
    #counts_lat, bins_lat = np.histogram(df_data_sorted['LATITUDE'], bins=bin_edges_lat, range=[-90., 90.], density=False)
    counts_lat, bins_lat = np.histogram(all_latitudes, bins=bin_edges_lat, range=[-90., 90.], density=False)
    print(counts_lat.sum(), np.sum(counts_lat*np.diff(bins_lat)))
    print(counts_lat)
    print(bins_lat)
    
    #counts_lon, bins_lon = np.histogram(df_data_sorted['LONGITUDE'], bins=bin_edges_lon, range=[-180., 180.], density=False)
    counts_lon, bins_lon = np.histogram(all_longitudes, bins=bin_edges_lon, range=[-180., 180.], density=False)
    print(counts_lon.sum(), np.sum(counts_lon*np.diff(bins_lon)))
    print(counts_lon)
    print(bins_lon)
    
    bin_labels_lat = [str(int(bin_edges_lat[i])) for i in range(len(bin_edges_lat))]
    bin_values_lat = [k for k in range(len(bin_edges_lat[:-1]))]
    print(bin_values_lat)
    
    bin_labels_lon = [str(int(bin_edges_lon[i])) for i in range(len(bin_edges_lon))]
    bin_values_lon = [k for k in range(len(bin_edges_lon[:-1]))]
    print(bin_values_lon)
    
    counts_lat, bins_lat = np.histogram(all_latitudes_upper_1980_2024, bins=bin_edges_lat, range=[-90., 90.], density=False)
    print(counts_lat.sum(), np.sum(counts_lat*np.diff(bins_lat)))
    print(counts_lat)
    print(bins_lat)
    
    counts_lon, bins_lon = np.histogram(all_longitudes_upper_1980_2024, bins=bin_edges_lon, range=[-180., 180.], density=False)
    print(counts_lon.sum(), np.sum(counts_lon*np.diff(bins_lon)))
    print(counts_lon)
    print(bins_lon)
    
    counts_lat, bins_lat = np.histogram(all_latitudes_lower_1980_2024, bins=bin_edges_lat, range=[-90., 90.], density=False)
    print(counts_lat.sum(), np.sum(counts_lat*np.diff(bins_lat)))
    print(counts_lat)
    print(bins_lat)
    
    counts_lon, bins_lon = np.histogram(all_longitudes_lower_1980_2024, bins=bin_edges_lon, range=[-180., 180.], density=False)
    print(counts_lon.sum(), np.sum(counts_lon*np.diff(bins_lon)))
    print(counts_lon)
    print(bins_lon)

    del all_latitudes, all_longitudes, bin_edges_lat, bin_edges_lon, bins_lat, bins_lon, counts_lat, counts_lon, bin_labels_lat, bin_labels_lon, bin_values_lat, bin_values_lon
    gc.collect()
    
    print("Computing values for quantity "+quantity+". "+ctime())
    
    latitude = np.load("latitude_increments.npy")
    longitude = np.load("longitude_increments.npy")
    pressure = np.load("pressure_increments.npy")
    print(latitude)
    print(longitude)
    print(pressure)
    
    longitude_mod = np.zeros(len(longitude)+1, dtype=np.float32)
    longitude_mod[:-1] = longitude[:]
    longitude_mod[-1] = longitude[0] + 360.
    
    data_file = open("observations_departures_increments_ERA5_{0}_{1}_monthly_1979_2024.txt".format(variable, data_txt[n][5:8]), "w+")
        
    data_file.write("{0:8}{1:8}{2:8}{3:24}{4:16}{5:16}{6:32}{7:24}{8:36}{9:36}{10:36}{11:36}{12:36}\n".format("YEAR", "MONTH", "TIME", "PRESSURE_LEVEL_[hPa]", "LATITUDE", "LONGITUDE", "STATION_NAME", "OBSERVATION_[m/s]", "FORECAST_INTERPOLATED_[m/s]", "OBSERVATION_DEPARTURE_[m/s]", "ANALYSIS_INTERPOLATED_[m/s]", "ANALYSIS_DEPARTURE_[m/s]", "INCREMENT_INTERPOLATED_[m/s]"))
        
    previous_year = 0
    previous_month = 0
    previous_name = 'RADIOSONDE STATION'
    previous_time = -9
    previous_pressure = -999
    
    def latlon_to_cartesian(lon, lat, radius=1):
        """Converts latitude, longitude to Cartesian coordinates."""
        x = np.cos(np.deg2rad(lat))*np.cos(np.deg2rad(lon))
        y = np.cos(np.deg2rad(lat))*np.sin(np.deg2rad(lon))
        z = np.sin(np.deg2rad(lat))
        
        return np.vstack((x, y, z)).T#(x, y, z)
    
    grid_lon, grid_lat = np.meshgrid(longitude_mod, latitude)
    print(grid_lon)
    print(grid_lat)

    xyz_coords = latlon_to_cartesian(grid_lon.flatten(), grid_lat.flatten())
    
    for year in range(1979, 2025):
        if previous_year != year:
            mer_wind_fc = np.load("meridional_wind_forecast_{0}.npy".format(int(year)))
            mer_wind_forecast = np.zeros((len(mer_wind_fc), len(mer_wind_fc[0]), len(mer_wind_fc[0][0]), len(mer_wind_fc[0][0][0])+1), dtype=np.float32)
            mer_wind_forecast[:, :, :, :-1] = mer_wind_fc[:, :, :, :]
            mer_wind_forecast[:, :, :, -1] = mer_wind_fc[:, :, :, 0]
            if year != 1979 and data_txt[n][5:8] == "00z":
                mer_wind_fc_previous = np.load("meridional_wind_forecast_previous_{0}.npy".format(int(year)))
                mer_wind_forecast_previous = np.zeros((1, len(mer_wind_fc_previous), len(mer_wind_fc_previous[0]), len(mer_wind_fc_previous[0][0])+1), dtype=np.float32)
                mer_wind_forecast_previous[0, :, :, :-1] = mer_wind_fc_previous[:, :, :]
                mer_wind_forecast_previous[0, :, :, -1] = mer_wind_fc_previous[:, :, 0]
            mer_wind_an = np.load("meridional_wind_analysis_{0}.npy".format(int(year)))
            mer_wind_analysis = np.zeros((len(mer_wind_an), len(mer_wind_an[0]), len(mer_wind_an[0][0]), len(mer_wind_an[0][0][0])+1), dtype=np.float32)
            mer_wind_analysis[:, :, :, :-1] = mer_wind_an[:, :, :, :]
            mer_wind_analysis[:, :, :, -1] = mer_wind_an[:, :, :, 0]
            mer_wind_inc = np.load("meridional_wind_increments_{0}.npy".format(int(year)))
            mer_wind_increments = np.zeros((len(mer_wind_inc), len(mer_wind_inc[0]), len(mer_wind_inc[0][0]), len(mer_wind_inc[0][0][0])+1), dtype=np.float32)
            mer_wind_increments[:, :, :, :-1] = mer_wind_inc[:, :, :, :]
            mer_wind_increments[:, :, :, -1] = mer_wind_inc[:, :, :, 0]
        else:
            mer_wind_forecast = mer_wind_forecast
            if year != 1979 and data_txt[n][5:8] == "00z":
                mer_wind_forecast_previous = mer_wind_forecast_previous
            mer_wind_analysis = mer_wind_analysis
            mer_wind_increments = mer_wind_increments
            
        if previous_year != year:
            del mer_wind_fc, mer_wind_an, mer_wind_inc#, mer_wind_forecast, mer_wind_analysis, mer_wind_increments
            if year != 1979 and data_txt[n][5:8] == "00z":
                del mer_wind_fc_previous, #mer_wind_forecast_previous
        
        for month in range(1, 13):
            for p in range(len(pressure)):
                filtered_df = df_data_sorted[(df_data_sorted['YEAR'] == year) & (df_data_sorted['MONTH'] == month) & (df_data_sorted['TIME'] == str(data_txt[n][5:7])) & (df_data_sorted['PRESSURE LEVEL'] == int(pressure[-1-p])) & (df_data_sorted['LATITUDE'] >= -90.) & (df_data_sorted['LONGITUDE'] >= -180.)]
                df_mod = filtered_df.reset_index(drop=True)
                print(df_mod)
            
                if not filtered_df.empty:
                    current_pressure_index = list(pressure).index(pressure[-1-p])
                    
                    lon_min_index = 0
                    lon_max_index = 360
                    lat_min_index = 0
                    lat_max_index = 180
                    lon_min = -180.
                    lon_max = 180.
                    lat_min = -90.
                    lat_max = 90.
                    
                    print(df_data_sorted['PRESSURE LEVEL'][k], current_pressure_index, pressure[current_pressure_index])
        
                    if data_txt[n][5:8] == "00z":
                        mer_wind_forecast_mod = mer_wind_forecast[1::2, current_pressure_index, lat_min_index:lat_max_index+1, lon_min_index:lon_max_index+1]
                        if year != 1979:
                            mer_wind_forecast_previous_mod = mer_wind_forecast_previous[:, current_pressure_index, lat_min_index:lat_max_index+1, lon_min_index:lon_max_index+1]
                            mer_wind_forecast_mod = np.concatenate((mer_wind_forecast_previous_mod, mer_wind_forecast_mod), axis=0)
                        mer_wind_analysis_mod = mer_wind_analysis[::2, current_pressure_index, lat_min_index:lat_max_index+1, lon_min_index:lon_max_index+1]
                        mer_wind_increments_mod = mer_wind_increments[::2, current_pressure_index, lat_min_index:lat_max_index+1, lon_min_index:lon_max_index+1]
                    if data_txt[n][5:8] == "12z":
                        mer_wind_forecast_mod = mer_wind_forecast[::2, current_pressure_index, lat_min_index:lat_max_index+1, lon_min_index:lon_max_index+1]
                        mer_wind_analysis_mod = mer_wind_analysis[1::2, current_pressure_index, lat_min_index:lat_max_index+1, lon_min_index:lon_max_index+1]
                        mer_wind_increments_mod = mer_wind_increments[1::2, current_pressure_index, lat_min_index:lat_max_index+1, lon_min_index:lon_max_index+1]
        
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
                    
                    if month == 1:
                        if year == 1979 and data_txt[n][5:8] == "00z":
                            mer_wind_forecast_monthly = np.mean(mer_wind_forecast_mod[0:N_jan-1, :, :], axis=0)
                            mer_wind_analysis_monthly = np.mean(mer_wind_analysis_mod[1:N_jan, :, :], axis=0)
                            mer_wind_increments_monthly = np.mean(mer_wind_increments_mod[1:N_jan, :, :], axis=0)
                        else:
                            mer_wind_forecast_monthly = np.mean(mer_wind_forecast_mod[0:N_jan, :, :], axis=0)
                            mer_wind_analysis_monthly = np.mean(mer_wind_analysis_mod[0:N_jan, :, :], axis=0)
                            mer_wind_increments_monthly = np.mean(mer_wind_increments_mod[0:N_jan, :, :], axis=0)
                    if month == 2:
                        if year == 1979 and data_txt[n][5:8] == "00z":
                            mer_wind_forecast_monthly = np.mean(mer_wind_forecast_mod[N_jan-1:N_feb-1, :, :], axis=0)
                        else:
                            mer_wind_forecast_monthly = np.mean(mer_wind_forecast_mod[N_jan:N_feb, :, :], axis=0)
                        mer_wind_analysis_monthly = np.mean(mer_wind_analysis_mod[N_jan:N_feb, :, :], axis=0)
                        mer_wind_increments_monthly = np.mean(mer_wind_increments_mod[N_jan:N_feb, :, :], axis=0)
                    if month == 3:
                        if year == 1979 and data_txt[n][5:8] == "00z":
                            mer_wind_forecast_monthly = np.mean(mer_wind_forecast_mod[N_feb-1:N_mar-1, :, :], axis=0)
                        else:
                            mer_wind_forecast_monthly = np.mean(mer_wind_forecast_mod[N_feb:N_mar, :, :], axis=0)
                        mer_wind_analysis_monthly = np.mean(mer_wind_analysis_mod[N_feb:N_mar, :, :], axis=0)
                        mer_wind_increments_monthly = np.mean(mer_wind_increments_mod[N_feb:N_mar, :, :], axis=0)
                    if month == 4:
                        if year == 1979 and data_txt[n][5:8] == "00z":
                            mer_wind_forecast_monthly = np.mean(mer_wind_forecast_mod[N_mar-1:N_apr-1, :, :], axis=0)
                        else:
                            mer_wind_forecast_monthly = np.mean(mer_wind_forecast_mod[N_mar:N_apr, :, :], axis=0)
                        mer_wind_analysis_monthly = np.mean(mer_wind_analysis_mod[N_mar:N_apr, :, :], axis=0)
                        mer_wind_increments_monthly = np.mean(mer_wind_increments_mod[N_mar:N_apr, :, :], axis=0)
                    if month == 5:
                        if year == 1979 and data_txt[n][5:8] == "00z":
                            mer_wind_forecast_monthly = np.mean(mer_wind_forecast_mod[N_apr-1:N_may-1, :, :], axis=0)
                        else:
                            mer_wind_forecast_monthly = np.mean(mer_wind_forecast_mod[N_apr:N_may, :, :], axis=0)
                        mer_wind_analysis_monthly = np.mean(mer_wind_analysis_mod[N_apr:N_may, :, :], axis=0)
                        mer_wind_increments_monthly = np.mean(mer_wind_increments_mod[N_apr:N_may, :, :], axis=0)
                    if month == 6:
                        if year == 1979 and data_txt[n][5:8] == "00z":
                            mer_wind_forecast_monthly = np.mean(mer_wind_forecast_mod[N_may-1:N_jun-1, :, :], axis=0)
                        else:
                            mer_wind_forecast_monthly = np.mean(mer_wind_forecast_mod[N_may:N_jun, :, :], axis=0)
                        mer_wind_analysis_monthly = np.mean(mer_wind_analysis_mod[N_may:N_jun, :, :], axis=0)
                        mer_wind_increments_monthly = np.mean(mer_wind_increments_mod[N_may:N_jun, :, :], axis=0)
                    if month == 7:
                        if year == 1979 and data_txt[n][5:8] == "00z":
                            mer_wind_forecast_monthly = np.mean(mer_wind_forecast_mod[N_jun-1:N_jul-1, :, :], axis=0)
                        else:
                            mer_wind_forecast_monthly = np.mean(mer_wind_forecast_mod[N_jun:N_jul, :, :], axis=0)
                        mer_wind_analysis_monthly = np.mean(mer_wind_analysis_mod[N_jun:N_jul, :, :], axis=0)
                        mer_wind_increments_monthly = np.mean(mer_wind_increments_mod[N_jun:N_jul, :, :], axis=0)
                    if month == 8:
                        if year == 1979 and data_txt[n][5:8] == "00z":
                            mer_wind_forecast_monthly = np.mean(mer_wind_forecast_mod[N_jul-1:N_aug-1, :, :], axis=0)
                        else:
                            mer_wind_forecast_monthly = np.mean(mer_wind_forecast_mod[N_jul:N_aug, :, :], axis=0)
                        mer_wind_analysis_monthly = np.mean(mer_wind_analysis_mod[N_jul:N_aug, :, :], axis=0)
                        mer_wind_increments_monthly = np.mean(mer_wind_increments_mod[N_jul:N_aug, :, :], axis=0)
                    if month == 9:
                        if year == 1979 and data_txt[n][5:8] == "00z":
                            mer_wind_forecast_monthly = np.mean(mer_wind_forecast_mod[N_aug-1:N_sep-1, :, :], axis=0)
                        else:
                            mer_wind_forecast_monthly = np.mean(mer_wind_forecast_mod[N_aug:N_sep, :, :], axis=0)
                        mer_wind_analysis_monthly = np.mean(mer_wind_analysis_mod[N_aug:N_sep, :, :], axis=0)
                        mer_wind_increments_monthly = np.mean(mer_wind_increments_mod[N_aug:N_sep, :, :], axis=0)
                    if month == 10:
                        if year == 1979 and data_txt[n][5:8] == "00z":
                            mer_wind_forecast_monthly = np.mean(mer_wind_forecast_mod[N_sep-1:N_oct-1, :, :], axis=0)
                        else:
                            mer_wind_forecast_monthly = np.mean(mer_wind_forecast_mod[N_sep:N_oct, :, :], axis=0)
                        mer_wind_analysis_monthly = np.mean(mer_wind_analysis_mod[N_sep:N_oct, :, :], axis=0)
                        mer_wind_increments_monthly = np.mean(mer_wind_increments_mod[N_sep:N_oct, :, :], axis=0)
                    if month == 11:
                        if year == 1979 and data_txt[n][5:8] == "00z":
                            mer_wind_forecast_monthly = np.mean(mer_wind_forecast_mod[N_oct-1:N_nov-1, :, :], axis=0)
                        else:
                            mer_wind_forecast_monthly = np.mean(mer_wind_forecast_mod[N_oct:N_nov, :, :], axis=0)
                        mer_wind_analysis_monthly = np.mean(mer_wind_analysis_mod[N_oct:N_nov, :, :], axis=0)
                        mer_wind_increments_monthly = np.mean(mer_wind_increments_mod[N_oct:N_nov, :, :], axis=0)
                    if month == 12:
                        if year == 1979 and data_txt[n][5:8] == "00z":
                            mer_wind_forecast_monthly = np.mean(mer_wind_forecast_mod[N_nov-1:-1, :, :], axis=0)
                        else:
                            mer_wind_forecast_monthly = np.mean(mer_wind_forecast_mod[N_nov:, :, :], axis=0)
                        mer_wind_analysis_monthly = np.mean(mer_wind_analysis_mod[N_nov:, :, :], axis=0)
                        mer_wind_increments_monthly = np.mean(mer_wind_increments_mod[N_nov:, :, :], axis=0)
        
                    print(mer_wind_forecast_monthly, ctime())
                    print(mer_wind_analysis_monthly, ctime())
                    print(mer_wind_increments_monthly, ctime())
    
                    observation_locations = np.array([[df_mod['LATITUDE'][k], df_mod['LONGITUDE'][k]] for k in range(len(df_mod['LATITUDE']))])
    
                    if previous_year == year and previous_month == month and previous_time == str(data_txt[n][5:7]) and previous_pressure == int(pressure[-1-p]):
                        f_interp_fc = f_interp_fc
                    else:
                        f_interp_fc = RegularGridInterpolator((latitude, longitude_mod), mer_wind_forecast_monthly, method='linear', bounds_error=False, fill_value=None)
                    interp_values_fc = f_interp_fc((observation_locations))
                    print(interp_values_fc, df_mod['OBSERVATION VALUE'])
                    
                    if previous_year == year and previous_month == month and previous_time == str(data_txt[n][5:7]) and previous_pressure == int(pressure[-1-p]):
                        f_interp_an = f_interp_an
                    else:
                        f_interp_an = RegularGridInterpolator((latitude, longitude_mod), mer_wind_analysis_monthly, method='linear', bounds_error=False, fill_value=None)
                    interp_values_an = f_interp_an((observation_locations))
                    print(interp_values_an, df_mod['OBSERVATION VALUE'])
                    
                    if previous_year == year and previous_month == month and previous_time == str(data_txt[n][5:7]) and previous_pressure == int(pressure[-1-p]):
                        f_interp_inc = f_interp_inc
                    else:
                        f_interp_inc = RegularGridInterpolator((latitude, longitude_mod), mer_wind_increments_monthly, method='linear', bounds_error=False, fill_value=None)
                    interp_values_inc = f_interp_inc((observation_locations))
                    print(interp_values_inc, df_mod['OBSERVATION VALUE'])
                        
                    for k in range(len(df_mod['YEAR'])):
                        data_file.write("{:<8}".format(df_mod['YEAR'][k]))
                        data_file.write("{:<8}".format(df_mod['MONTH'][k]))
                        data_file.write("{:<8}".format(df_mod['TIME'][k]))
                        data_file.write("{:<24}".format(df_mod['PRESSURE LEVEL'][k]))
                        data_file.write("{:<16.4f}".format(df_mod['LATITUDE'][k]))
                        data_file.write("{:<16.4f}".format(df_mod['LONGITUDE'][k]))
                        data_file.write("{:32}".format(df_mod['STATION NAME'][k]))
                        data_file.write("{:<24.8f}".format(df_mod['OBSERVATION VALUE'][k]))
                        data_file.write("{:<36.8f}".format(interp_values_fc[k]))
                        data_file.write("{:<36.8f}".format(df_mod['OBSERVATION VALUE'][k] - interp_values_fc[k]))
                        data_file.write("{:<36.8f}".format(interp_values_an[k]))
                        data_file.write("{:<36.8f}".format(df_mod['OBSERVATION VALUE'][k] - interp_values_an[k]))
                        data_file.write("{:<36.8f}\n".format(interp_values_inc[k]))
                    
                    del interp_values_fc, interp_values_an, interp_values_inc
                    del mer_wind_forecast_mod, mer_wind_analysis_mod, mer_wind_increments_mod, mer_wind_forecast_monthly, mer_wind_analysis_monthly, mer_wind_increments_monthly
                    if year != 1979 and data_txt[n][5:8] == "00z":
                        del mer_wind_forecast_previous_mod
                    gc.collect()
                        
                previous_year = year
                previous_month = month
                previous_time = str(data_txt[n][5:7])
                previous_pressure = int(pressure[-1-p])
                
                print(year, month, str(data_txt[n][5:7]), int(pressure[-1-p]))
                            
    data_file.close()

data_00 = "observations_departures_increments_ERA5_meridional_wind_00z_monthly_1979_2024.txt"
data_12 = "observations_departures_increments_ERA5_meridional_wind_12z_monthly_1979_2024.txt"

df_00 = pd.read_fwf(data_00)
print(df_00)

df_12 = pd.read_fwf(data_12)
print(df_12)

merged_data = pd.concat([df_00, df_12], axis=0)
print(merged_data)
print(len(merged_data['YEAR']))

merged_data_sorted = merged_data.sort_values(by=['YEAR', 'MONTH', 'TIME', 'PRESSURE_LEVEL_[hPa]', 'LATITUDE'], axis=0, ascending=[True, True, True, False, True], inplace=False, kind='quicksort', na_position='first', ignore_index=True, key=None)
print(merged_data_sorted)

merged_file = open("observations_departures_increments_ERA5_{0}_monthly_1979_2024.txt".format("meridional_wind"), "w+")
merged_file.write("{0:8}{1:8}{2:8}{3:24}{4:16}{5:16}{6:32}{7:24}{8:36}{9:36}{10:36}{11:36}{12:36}\n".format("YEAR", "MONTH", "TIME", "PRESSURE_LEVEL_[hPa]", "LATITUDE", "LONGITUDE", "STATION_NAME", "OBSERVATION_[m/s]", "FORECAST_INTERPOLATED_[m/s]", "OBSERVATION_DEPARTURE_[m/s]", "ANALYSIS_INTERPOLATED_[m/s]", "ANALYSIS_DEPARTURE_[m/s]", "INCREMENT_INTERPOLATED_[m/s]"))

for k in range(len(merged_data_sorted['YEAR'])):
    merged_file.write("{:<8}".format(merged_data_sorted['YEAR'][k]))
    merged_file.write("{:<8}".format(merged_data_sorted['MONTH'][k]))
    merged_file.write("{:<8}".format(merged_data_sorted['TIME'][k]))
    merged_file.write("{:<24}".format(merged_data_sorted['PRESSURE_LEVEL_[hPa]'][k]))
    merged_file.write("{:<16.4f}".format(merged_data_sorted['LATITUDE'][k]))
    merged_file.write("{:<16.4f}".format(merged_data_sorted['LONGITUDE'][k]))
    merged_file.write("{:32}".format(merged_data_sorted['STATION_NAME'][k]))
    merged_file.write("{:<24.8f}".format(merged_data_sorted['OBSERVATION_[m/s]'][k]))
    merged_file.write("{:<36.8f}".format(merged_data_sorted['FORECAST_INTERPOLATED_[m/s]'][k]))
    merged_file.write("{:<36.8f}".format(merged_data_sorted['OBSERVATION_DEPARTURE_[m/s]'][k]))
    merged_file.write("{:<36.8f}".format(merged_data_sorted['ANALYSIS_INTERPOLATED_[m/s]'][k]))
    merged_file.write("{:<36.8f}".format(merged_data_sorted['ANALYSIS_DEPARTURE_[m/s]'][k]))
    merged_file.write("{:<36.8f}\n".format(merged_data_sorted['INCREMENT_INTERPOLATED_[m/s]'][k]))
merged_file.close()

print("End of reading and writing data: "+ctime())

#######################################################################################################################################################################################

np.save(variable+"_location_id_radiosonde_observations_1980_2024", location_id_1980_2024)
np.save(variable+"_location_latitude_radiosonde_observations_1980_2024", lat_1980_2024)
np.save(variable+"_location_longitude_radiosonde_observations_1980_2024", lon_1980_2024)
np.save(variable+"_location_latitude_radiosonde_observations_1980_2024_200hPa_300hPa", lat_1980_2024_upper)
np.save(variable+"_location_longitude_radiosonde_observations_1980_2024_200hPa_300hPa", lon_1980_2024_upper)
np.save(variable+"_location_latitude_radiosonde_observations_1980_2024_700hPa_850hPa", lat_1980_2024_lower)
np.save(variable+"_location_longitude_radiosonde_observations_1980_2024_700hPa_850hPa", lon_1980_2024_lower)
np.save(variable+"_location_id_radiosonde_observations_1979_2001", location_id_1979_2001)
np.save(variable+"_location_latitude_radiosonde_observations_1979_2001", lat_1979_2001)
np.save(variable+"_location_longitude_radiosonde_observations_1979_2001", lon_1979_2001)
np.save(variable+"_location_latitude_radiosonde_observations_1979_2001_200hPa_300hPa", lat_1979_2001_upper)
np.save(variable+"_location_longitude_radiosonde_observations_1979_2001_200hPa_300hPa", lon_1979_2001_upper)
np.save(variable+"_location_latitude_radiosonde_observations_1979_2001_700hPa_850hPa", lat_1979_2001_lower)
np.save(variable+"_location_longitude_radiosonde_observations_1979_2001_700hPa_850hPa", lon_1979_2001_lower)
np.save(variable+"_location_id_radiosonde_observations_2002_2024", location_id_2002_2024)
np.save(variable+"_location_latitude_radiosonde_observations_2002_2024", lat_2002_2024)
np.save(variable+"_location_longitude_radiosonde_observations_2002_2024", lon_2002_2024)
np.save(variable+"_location_latitude_radiosonde_observations_2002_2024_200hPa_300hPa", lat_2002_2024_upper)
np.save(variable+"_location_longitude_radiosonde_observations_2002_2024_200hPa_300hPa", lon_2002_2024_upper)
np.save(variable+"_location_latitude_radiosonde_observations_2002_2024_700hPa_850hPa", lat_2002_2024_lower)
np.save(variable+"_location_longitude_radiosonde_observations_2002_2024_700hPa_850hPa", lon_2002_2024_lower)
np.save(variable+"_location_id_radiosonde_observations_1980_2024_500hPa", location_id_years_500hPa)
np.save(variable+"_location_latitude_radiosonde_observations_1980_2024_500hPa", lat_years_500hPa)
np.save(variable+"_location_longitude_radiosonde_observations_1980_2024_500hPa", lon_years_500hPa)

print(variable, quantity)

data = "observations_departures_increments_ERA5_meridional_wind_monthly_1979_2024.txt"

print("Start of reading, computation and plotting data: "+ctime())

lat_border = 90.

if lat_border == 90.:
    area = "global"
    area_name = "global"
if lat_border <= 30.:
    area = "["+str(int(lat_border))+r"$\degree$S-"+str(int(lat_border))+r"$\degree$N]"
    area_name = "tropics_"+str(int(lat_border))
print(area, quantity)

latitude = np.load("latitude_increments.npy")
longitude = np.load("longitude_increments.npy")

data_type = "original"  # "absolute"
print(data_type)

all_analyses_yearly_NHC_fix = [[[] for k in range(21)] for j in range(2024-1979+1)]
all_analyses_yearly_NHC_mod_fix = [[[[] for m in range(6)] for k in range(21)] for j in range(2024-1979+1)]

all_forecasts_yearly_NHC_Voronoi = [[[] for k in range(21)] for j in range(2024-1979+1)]
all_analyses_yearly_NHC_Voronoi = [[[] for k in range(21)] for j in range(2024-1979+1)]
all_observations_yearly_NHC_Voronoi = [[[] for k in range(21)] for j in range(2024-1979+1)]

all_forecasts_yearly_Voronoi = [[[[] for i in range(len(latitude))] for k in range(21)] for j in range(2024-1979+1)]
all_analyses_yearly_Voronoi = [[[[] for i in range(len(latitude))] for k in range(21)] for j in range(2024-1979+1)]
all_observations_yearly_Voronoi = [[[[] for i in range(len(latitude))] for k in range(21)] for j in range(2024-1979+1)]
#all_forecasts_yearly_Voronoi = [[[[] for i in range(61)] for k in range(21)] for j in range(2024-1979+1)]
#all_analyses_yearly_Voronoi = [[[[] for i in range(61)] for k in range(21)] for j in range(2024-1979+1)]
#all_observations_yearly_Voronoi = [[[[] for i in range(61)] for k in range(21)] for j in range(2024-1979+1)]
all_departures_yearly_Voronoi = [[[[] for i in range(len(latitude))] for k in range(21)] for j in range(2024-1979+1)]
all_analysis_departures_yearly_Voronoi = [[[[] for i in range(len(latitude))] for k in range(21)] for j in range(2024-1979+1)]
all_increments_yearly_Voronoi = [[[[] for i in range(len(latitude))] for k in range(21)] for j in range(2024-1979+1)]

all_values_yearly_zonally = np.zeros((46, 21, 181), dtype=np.float32)
all_values_yearly_zonally_mod = np.zeros((46, 21, 37, 6), dtype=np.float32)

all_stations_NHC = [[] for k in range(21)]
full_data_stations_NHC = [[] for k in range(21)]
full_data_stations_NHC_mod = [[] for k in range(21)]
full_data_stations = np.zeros(21, dtype=np.float32)
all_stations_NHC_Voronoi = [[] for k in range(21)]
full_data_stations_NHC_Voronoi = [[] for k in range(21)]

pressure_levels = [1000, 925, 850, 700, 500, 400, 300, 250, 200, 150, 100, 70, 50, 30, 20, 10, 7, 5, 3, 2, 1]

df = pd.read_fwf(data)
print(df)

if variable == "meridional_wind":
    for k in range(len(df['YEAR'])):
        NHC_min = 6.    # yearly
        NHC_max = 31.   # yearly
        SHC_min = -32.  # yearly
        SHC_max = 6.    # yearly
        if df['LATITUDE'][k] >= NHC_min and df['LATITUDE'][k] <= NHC_max and float(df['ANALYSIS_INTERPOLATED_[m/s]'][k]) < 10000.:
            if data_type == "original":
                all_analyses_yearly_NHC_fix[int(df['YEAR'][k])-1979][list(pressure_levels).index(int(df['PRESSURE_LEVEL_[hPa]'][k]))].append(float(df['ANALYSIS_INTERPOLATED_[m/s]'][k]))
                if int(df['LONGITUDE'][k]) < 150:
                    all_analyses_yearly_NHC_mod_fix[int(df['YEAR'][k])-1979][list(pressure_levels).index(int(df['PRESSURE_LEVEL_[hPa]'][k]))][int(((df['LONGITUDE'][k]+0.5*(longitude[60]-longitude[0])) - longitude[0])//(longitude[60]-longitude[0]))].append(float(df['ANALYSIS_INTERPOLATED_[m/s]'][k]))
                else:
                    all_analyses_yearly_NHC_mod_fix[int(df['YEAR'][k])-1979][list(pressure_levels).index(int(df['PRESSURE_LEVEL_[hPa]'][k]))][0].append(float(df['ANALYSIS_INTERPOLATED_[m/s]'][k]))
            if data_type == "absolute":
                all_analyses_yearly_NHC_fix[int(df['YEAR'][k])-1979][list(pressure_levels).index(int(df['PRESSURE_LEVEL_[hPa]'][k]))].append(float(abs(df['ANALYSIS_INTERPOLATED_[m/s]'][k])))
                if int(df['LONGITUDE'][k]) < 150:
                    all_analyses_yearly_NHC_mod_fix[int(df['YEAR'][k])-1979][list(pressure_levels).index(int(df['PRESSURE_LEVEL_[hPa]'][k]))][int(((df['LONGITUDE'][k]+0.5*(longitude[60]-longitude[0])) - longitude[0])//(longitude[60]-longitude[0]))].append(float(abs(df['ANALYSIS_INTERPOLATED_[m/s]'][k])))
                else:
                    all_analyses_yearly_NHC_mod_fix[int(df['YEAR'][k])-1979][list(pressure_levels).index(int(df['PRESSURE_LEVEL_[hPa]'][k]))][0].append(float(abs(df['ANALYSIS_INTERPOLATED_[m/s]'][k])))

        #if df['LATITUDE'][k] >= NHC_min and df['LATITUDE'][k] <= NHC_max:
        if not all_stations_NHC[list(pressure_levels).index(int(df['PRESSURE_LEVEL_[hPa]'][k]))]:
            all_stations_NHC[list(pressure_levels).index(int(df['PRESSURE_LEVEL_[hPa]'][k]))].append(df['STATION_NAME'][k])
        elif df['STATION_NAME'][k] not in all_stations_NHC[list(pressure_levels).index(int(df['PRESSURE_LEVEL_[hPa]'][k]))]:
            all_stations_NHC[list(pressure_levels).index(int(df['PRESSURE_LEVEL_[hPa]'][k]))].append(df['STATION_NAME'][k])
        if not full_data_stations_NHC[list(pressure_levels).index(int(df['PRESSURE_LEVEL_[hPa]'][k]))] and int(df['YEAR'][k]) == 1979 and int(df['MONTH'][k]) == 1 and int(df['TIME'][k]) == 0:
            full_data_stations_NHC[list(pressure_levels).index(int(df['PRESSURE_LEVEL_[hPa]'][k]))].append(df['STATION_NAME'][k])
            full_data_stations_NHC_mod[list(pressure_levels).index(int(df['PRESSURE_LEVEL_[hPa]'][k]))].append([])
            full_data_stations_NHC_mod[list(pressure_levels).index(int(df['PRESSURE_LEVEL_[hPa]'][k]))][-1].append(df['STATION_NAME'][k])
        elif full_data_stations_NHC[list(pressure_levels).index(int(df['PRESSURE_LEVEL_[hPa]'][k]))] and df['STATION_NAME'][k] in full_data_stations_NHC[list(pressure_levels).index(int(df['PRESSURE_LEVEL_[hPa]'][k]))]:
            full_data_stations_NHC_mod[list(pressure_levels).index(int(df['PRESSURE_LEVEL_[hPa]'][k]))][list(full_data_stations_NHC[list(pressure_levels).index(int(df['PRESSURE_LEVEL_[hPa]'][k]))]).index(df['STATION_NAME'][k])].append(df['STATION_NAME'][k])
        if k % 100000 == 0:
            print(k, int(df['YEAR'][k]), int(df['MONTH'][k]), int(df['TIME'][k]), int(df['PRESSURE_LEVEL_[hPa]'][k]), float(df['LATITUDE'][k]), float(df['LONGITUDE'][k]), str(df['STATION_NAME'][k]))
    
    time_steps = 46*12*2
    for k in range(len(pressure_levels)):
        print(pressure_levels[k], len(all_stations_NHC[k]), len(full_data_stations_NHC[k]))
        for n in range(len(full_data_stations_NHC_mod[k])):
            print(pressure_levels[k], time_steps, len(full_data_stations_NHC_mod[k]), len(full_data_stations_NHC_mod[k][n]))
            if len(full_data_stations_NHC_mod[k][n]) == time_steps:
                full_data_stations[k] = full_data_stations[k] + 1
        print(pressure_levels[k], full_data_stations[k], len(all_stations_NHC[k]), len(full_data_stations_NHC[k]))

if variable == "meridional_wind":
    def latlon_to_cartesian(lat, lon, radius=1):
        """Converts latitude, longitude to Cartesian coordinates."""
        lat_rad = np.radians(lat)
        lon_rad = np.radians(lon)
        x = radius*np.cos(lat_rad)*np.cos(lon_rad)
        y = radius*np.cos(lat_rad)*np.sin(lon_rad)
        z = radius*np.sin(lat_rad)
        
        return np.array([x, y, z])
        
    def cartesian_to_latlon(cartesian_coords):
        x, y, z = cartesian_coords
        # Latitude: arcsin(z/R), where R = 1 for unit sphere
        latitude = np.degrees(np.arcsin(z))
        # Longitude: arctan2(y, x)
        longitude = np.degrees(np.arctan2(y, x))
        
        return latitude, longitude
    
    def get_intersection_point(p1, p2, threshold_lat):
        """
        This function checks if a line between two points crosses a specified latitude (threshold_lat).
        If it does, it returns the intersection point; otherwise, returns None.
        p1 and p2 are tuples of (latitude, longitude).
        """
        lat1, lon1 = p1
        lat2, lon2 = p2
        
        # Check if the line crosses the threshold
        if (lat1 < threshold_lat and lat2 > threshold_lat) or (lat1 > threshold_lat and lat2 < threshold_lat):
            # Interpolate to find the intersection point
            # Linearly interpolate based on latitudes
            t = (threshold_lat - lat1)/(lat2 - lat1)
            intersection_lon = lon1 + t*(lon2 - lon1)
            #return (threshold_lat+10**-2*np.random.random(), intersection_lon) # tu dodam manjsi sum, ki rezultata ne spremeni, pomeni pa robusten izracun
            return [threshold_lat, intersection_lon]      #(threshold_lat, intersection_lon)
        
        return None
    
    def weights_voronoi(obs_locations, lat_min, lat_max, pressure_level, threshold_Voronoi, year, month, time):
        """Perform Voronoi tesselation of the sphere given the locations of observations.
        Compute weights of each observation given the fraction of the area of the
        associated Voronoi face in the [min_lat, max_lat] region."""
    
        # Spherical Voronoi calculation
        radius = 1  # Sphere radius, you can change it if needed
        center = np.array([0, 0, 0])  # The center of the sphere (the origin)
        sv = SphericalVoronoi(obs_locations, radius, center)
        precomputed_areas = sv.calculate_areas()
    
        # Calculate and print the areas of clipped Voronoi cells
        areas = []
        #full_regions = []
        #reduced_regions = []
        #combined_regions = []
        #reduced_locations = []
        #reduced_areas = []
        NHC_regions = []
        NHC_regions_full_polygon = []
        NHC_locations = []
        
        # Iterate over each Voronoi cell
        for i, region in enumerate(sv.regions):
            if -1 in region:  # Skip infinite cells
                continue
            
            # Get the vertices of the Voronoi region
            region_vertices = sv.vertices[region]
            latlon_region_vertices = np.array([cartesian_to_latlon(vertex) for vertex in region_vertices])
            latitudes = latlon_region_vertices[:, 0]
            longitudes = latlon_region_vertices[:, 1]
    
            # Check if all vertices are between NHC_min and NHC_max
            #latitudes = [np.degrees(np.arcsin(vertex[2])) for vertex in region_vertices]  # Extract latitudes from Cartesian coordinates
            all_within_bounds = all(lat_min <= lat <= lat_max for lat in latlon_region_vertices[:, 0])
            #all_outside_bounds = all(lat < lat_min or lat > lat_max for lat in latlon_region_vertices[:, 0])
            all_outside_bounds = all(lat < lat_min for lat in latlon_region_vertices[:, 0]) or all(lat > lat_max for lat in latlon_region_vertices[:, 0])
            
            if all_within_bounds:
                # If all vertices are within the latitudinal bounds, append precomputed area values
                areas.append(precomputed_areas[i])
                NHC_regions.append(latlon_region_vertices)
                NHC_regions_full_polygon.append(latlon_region_vertices)
                NHC_locations.append(cartesian_to_latlon(obs_locations[i]))
                
            elif all_outside_bounds:
                # If all vertices are outside the latitudinal bounds, append area value of 0
                areas.append(0)
           
            else:
                # Some of the vertices are inside the latitudinal bounds, some are outside.
                # Only take parts of the Voronoi face, which are inside the latitudinal bounds.
    
                # Create a list to store the new set of vertices
                new_vertices = []
                # Loop through pairs of adjacent vertices
                for j in range(len(latlon_region_vertices)):
                    p1 = latlon_region_vertices[j]
                    p2 = latlon_region_vertices[(j + 1) % len(latlon_region_vertices)]
                    
                    # treat the dateline
                    if abs(p1[1] - p2[1]) > 180:
                        p1[1] = p1[1] + 360 if p1[1] < 0 else p1[1]
                        p2[1] = p2[1] + 360 if p2[1] < 0 else p2[1]
                    
                    # Check if the segment crosses the NHC_min or NHC_max latitude line
                    intersection_min = get_intersection_point(p1, p2, lat_min)
                    intersection_max = get_intersection_point(p1, p2, lat_max)

                    # treat the dateline
                    if intersection_min:
                        if intersection_min[1] > 180:
                            intersection_min[1] -= 360
                    if intersection_max:
                        if intersection_max[1] > 180:
                            intersection_max[1] -= 360
        
                    if (intersection_max is not None) and (intersection_min is not None):
                        if p1[0] > p2[0]:
                            intersections = [intersection_max, intersection_min]
                        else: 
                            intersections = [intersection_min, intersection_max]
                    elif intersection_min is not None:
                        intersections = [intersection_min]
                    elif intersection_max is not None:
                        intersections = [intersection_max]
                    else:
                        intersections = None
    
                    # Append the first point of polygon segment, if not in the list yet
                    is_in_list_p1 = any(np.array_equal(p1, item) for item in new_vertices)
                    if lat_max > p1[0] > lat_min and not is_in_list_p1:
                        new_vertices.append(p1)
    
                    # If intersection exists, append the intersection point           
                    if intersections:  # If intersection exists, add the intersection point
                        for intersection in intersections:
                            new_vertices.append(intersection)
    
                    # Append the last point of polygon segment, if not in the list yet
                    is_in_list_p2 = any(np.array_equal(p2, item) for item in new_vertices)
                    if lat_max > p2[0] > lat_min and not is_in_list_p2:
                        new_vertices.append(p2)
    
                new_vertices = np.array(new_vertices)
                # Form a closed loop of polygons
                new_vertices = np.vstack([new_vertices, new_vertices[0, :]])
                polygon = pygplates.PolygonOnSphere(new_vertices)
                area = polygon.get_area()
                #areas.append(area)
                NHC_regions.append(new_vertices)
                NHC_regions_full_polygon.append(latlon_region_vertices)
                NHC_locations.append(cartesian_to_latlon(obs_locations[i]))

                if area < 1.02*precomputed_areas[i]:
                    areas.append(area)
                #reduced_areas.append(area)
                
                #if any(new_vertices[:, 1] > 180):
                #    print("XXXXXXXXXXXXXXXX - out of bounds")
                #    print(new_vertices)
                #elif any(new_vertices[:, 1] < -180):
                #    print("XXXXXXXXXXXXXXXX - out of bounds")
                #    print(new_vertices)
                    
                #full_regions.append(latlon_region_vertices)
                #reduced_regions.append(new_vertices)
                #reduced_locations.append(cartesian_to_latlon(obs_locations[i]))
                
        areas = np.array(areas)
        print("Total area (Voronoi cells): ", np.array(areas).sum(), " steradians")
        print("Total area (integral): ", 2*np.pi*(np.sin(lat_max*np.pi/180) - np.sin(lat_min*np.pi/180)), " steradians")
        
        if (np.array(areas).sum()/(2*np.pi*(np.sin(lat_max*np.pi/180) - np.sin(lat_min*np.pi/180))) < 0.97 or np.array(areas).sum()/(2*np.pi*(np.sin(lat_max*np.pi/180) - np.sin(lat_min*np.pi/180))) > 1.03) and pressure_level >= 10:
            print(pressure_level, np.array(areas).sum()/(2*np.pi*(np.sin(lat_max*np.pi/180) - np.sin(lat_min*np.pi/180))))
            if lat_min >= 6. and lat_min <= 31.:
                threshold_Voronoi.append([year, month, time, pressure_level, lat_min, np.array(areas).sum()/(2*np.pi*(np.sin(lat_max*np.pi/180) - np.sin(lat_min*np.pi/180)))])
        print(threshold_Voronoi)
    
        return areas/np.sum(areas), NHC_regions, NHC_regions_full_polygon, NHC_locations, threshold_Voronoi
    
    sum_values = 0
    sum_values_mod = 0
    
    latlon_file = open("observations_radiosondes_ERA5_{0}_stations_lat_lon_00z_monthly.txt".format("meridional_wind"), "w+")
    latlon_file.write("{0:8}{1:8}{2:8}{3:24}{4:16}{5:16}{6:32}\n".format("YEAR", "MONTH", "TIME", "PRESSURE_LEVEL_[hPa]", "LATITUDE", "LONGITUDE", "STATION_NAME"))
    
    threshold_Voronoi = []
    #threshold_Voronoi_full = []
    
    for n in range(1979, 2025):
        for m in range(1, 13):
            for t in range(2):
                for k in range(len(pressure_levels)):
                    if t == 0:
                        filtered_df = df[(df['YEAR'] == n) & (df['MONTH'] == m) & (df['TIME'] == 0) & (df['PRESSURE_LEVEL_[hPa]'] == pressure_levels[k]) & (df['ANALYSIS_INTERPOLATED_[m/s]'] < 10000.)]
                    elif t == 1:
                        filtered_df = df[(df['YEAR'] == n) & (df['MONTH'] == m) & (df['TIME'] == 12) & (df['PRESSURE_LEVEL_[hPa]'] == pressure_levels[k]) & (df['ANALYSIS_INTERPOLATED_[m/s]'] < 10000.)]
                    #print(filtered_df)
                    #print(filtered_df['LATITUDE'])
                    #print(filtered_df['LONGITUDE'])
                    df_mod = filtered_df.reset_index(drop=True)
                    #print(df_mod)
                    NHC_locations = []
                    if not filtered_df.empty:
                        obs_locations = np.array([latlon_to_cartesian(lat, lon) for lat, lon in zip(df_mod['LATITUDE'], df_mod['LONGITUDE'])])
                        #obs_locations = np.array([latlon_to_cartesian(lat, lon) for lat, lon in zip(filtered_df['LATITUDE'], filtered_df['LONGITUDE'])])
                        #print(obs_locations)
                        print(len(obs_locations))
                        print(n, m, t, pressure_levels[k])
                        NHC_min = 6.    # yearly
                        NHC_max = 31.   # yearly
                        if len(obs_locations) > 3:
                            weights, NHC_regions, NHC_regions_full_polygon, NHC_locations, threshold_Voronoi = weights_voronoi(obs_locations, NHC_min, NHC_max, pressure_levels[k], threshold_Voronoi, n, m, t)      # perform Voronoi teselation
                            #print(weights)
                            #print(len(weights))
                            
                            NHC_locations = np.array(NHC_locations)
                            points_latlon = np.column_stack((df_mod['LATITUDE'], df_mod['LONGITUDE']))
                            
                            if n == 1979 and m == 1 and t == 0:
                                #latlon_file = open("observations_radiosondes_ERA5_{0}_stations_lat_lon_00z_monthly.txt".format("meridional_wind"), "w+")
                                #latlon_file.write("{0:8}{1:8}{2:8}{3:24}{4:16}{5:16}{6:32}\n".format("YEAR", "MONTH", "TIME", "PRESSURE_LEVEL_[hPa]", "LATITUDE", "LONGITUDE", "STATION_NAME"))
                        
                                for j in range(len(df_mod['YEAR'])):
                                #if int(df_mod['YEAR'][j]) == 1979 and int(df_mod['MONTH'][j]) == 1 and int(df_mod['TIME'][j]) == 0:
                                    latlon_file.write("{:<8}".format(int(df_mod['YEAR'][j])))
                                    latlon_file.write("{:<8}".format(int(df_mod['MONTH'][j])))
                                    latlon_file.write("{:<8}".format(int(df_mod['TIME'][j])))
                                    latlon_file.write("{:<24}".format(int(df_mod['PRESSURE_LEVEL_[hPa]'][j])))
                                    latlon_file.write("{:<16.4f}".format(float(df_mod['LATITUDE'][j])))
                                    latlon_file.write("{:<16.4f}".format(float(df_mod['LONGITUDE'][j])))
                                    latlon_file.write("{:32}\n".format(str(df_mod['STATION_NAME'][j])))
                                    if j % 100000 == 0:
                                        print(int(df_mod['YEAR'][j]), int(df_mod['MONTH'][j]), int(df_mod['TIME'][j]), int(df_mod['PRESSURE_LEVEL_[hPa]'][j]), float(df_mod['LATITUDE'][j]), float(df_mod['LONGITUDE'][j]), str(df_mod['STATION_NAME'][j]))
                                #latlon_file.close()
                            if n == 1979 and m == 1 and t == 1:
                                latlon_file.close()
                            
                            if n == 2002 and m == 5 and pressure_levels[k] == 850 and t == 0:
                                plt.figure(figsize=(10., 7.))
                                map_proj = ccrs.Orthographic(central_latitude=10.0, central_longitude=60.0)
                                map_proj._threshold /= 100.  # the default values is bad, users need to set them manually
                                sub_plot = plt.axes(projection=map_proj)
                                sub_plot.coastlines(resolution='110m', linewidth=0.5)    # (resolution can be '110m', '50m', or '10m')
                                #gl = sub_plot.gridlines(color='black', alpha=0.5, linewidth=0.2, draw_labels=False)
                                
                                # Define a filled polygon using Shapely's Polygon
                                for p in range(len(NHC_regions_full_polygon)):
                                    longitudes = NHC_regions_full_polygon[p][:, 1]
                                    has_both = np.any(longitudes > 120) and np.any(longitudes < -120)
                                    if has_both:
                                        continue
                                    
                                    polygon_coords = (NHC_regions_full_polygon[p])[:, ::-1]  # Define a square polygon (longitude, latitude)
                                    polygon = Polygon(polygon_coords)
                                
                                    # Create a ShapelyFeature for the polygon and add it to the map
                                    polygon_feature = ShapelyFeature([polygon], ccrs.PlateCarree(), facecolor='black', edgecolor='black')
                                    sub_plot.add_feature(polygon_feature, alpha=0.3)
                                    
                                    polygon_coords = (NHC_regions[p])[:, ::-1]  # Define a square polygon (longitude, latitude)
                                    polygon = Polygon(polygon_coords)
                                
                                    # Create a ShapelyFeature for the polygon and add it to the map
                                    polygon_feature = ShapelyFeature([polygon], ccrs.PlateCarree(), facecolor='fuchsia', edgecolor='black')
                                    sub_plot.add_feature(polygon_feature, alpha=0.3)
                                
                                sub_plot.scatter(points_latlon[:, 1], points_latlon[:, 0], marker='o', color='black', s=10, transform=ccrs.PlateCarree())    
                                sub_plot.scatter(NHC_locations[:, 1], NHC_locations[:, 0], marker='o', color='fuchsia', s=20, transform=ccrs.PlateCarree())
                                
                                longitudes = np.linspace(-180, 180, 181)
                                latitude_min = np.full_like(longitudes, NHC_min)
                                latitude_max = np.full_like(longitudes, NHC_max)
                                
                                sub_plot.plot(longitudes, latitude_min, transform=ccrs.PlateCarree(), linestyle='--', color='fuchsia', linewidth=1.5, label='6°N')
                                sub_plot.plot(longitudes, latitude_max, transform=ccrs.PlateCarree(), linestyle='--', color='fuchsia', linewidth=1.5, label='31°N')
                                sub_plot.set_global()
                                # Optionally, you can add gridlines to the map
                                sub_plot.gridlines(draw_labels=True)
                                title = "Voronoi tessellation, NHC, May 2002, 00 UTC, 850 hPa"
                                sub_plot.set_title(title, fontsize=15, y=1.02)
                                #plt.savefig("NHC_locations_Voronoi.png", dpi=300, bbox_inches='tight')
                                plt.savefig("ERA5_NHC_locations_Voronoi_may_2002_850hPa.png", dpi=300, bbox_inches='tight')
                            
                            mer_wind_forecasts_averaged = 0
                            mer_wind_analyses_averaged = 0
                            mer_wind_observations_averaged = 0
                            
                            for i in range(len(weights)):
                                mer_wind_forecasts_averaged = mer_wind_forecasts_averaged + weights[i]*float(df_mod['FORECAST_INTERPOLATED_[m/s]'][i])
                                mer_wind_analyses_averaged = mer_wind_analyses_averaged + weights[i]*float(df_mod['ANALYSIS_INTERPOLATED_[m/s]'][i])
                                mer_wind_observations_averaged = mer_wind_observations_averaged + weights[i]*float(df_mod['OBSERVATION_[m/s]'][i])
                                #mer_wind_forecasts_averaged = mer_wind_forecasts_averaged + weights[i]*float(filtered_df['FORECAST_INTERPOLATED_[m/s]'][sum_values+i])
                                #mer_wind_analyses_averaged = mer_wind_analyses_averaged + weights[i]*float(filtered_df['ANALYSIS_INTERPOLATED_[m/s]'][sum_values+i])
                                #mer_wind_observations_averaged = mer_wind_observations_averaged + weights[i]*float(filtered_df['OBSERVATION_[m/s]'][sum_values+i])
                            all_forecasts_yearly_NHC_Voronoi[n-1979][k].append(mer_wind_forecasts_averaged)
                            all_analyses_yearly_NHC_Voronoi[n-1979][k].append(mer_wind_analyses_averaged)
                            all_observations_yearly_NHC_Voronoi[n-1979][k].append(mer_wind_observations_averaged)
                            print(mer_wind_forecasts_averaged, mer_wind_analyses_averaged, mer_wind_observations_averaged)
                            
                            sum_values_mod = sum_values_mod + len(weights)
                        sum_values = sum_values + len(filtered_df['YEAR'])
                        
#                        for j in range(len(latitude)):
#                        #for j in range(61):
#                            if j < (len(latitude) - 1):
#                                border_min = latitude[j]
#                                border_max = latitude[j+1] - 0.0001
#                            else:
#                                border_min = latitude[j]
#                                border_max = latitude[j]
#                            #if j < 60:
#                            #    border_min = latitude[3*j]
#                            #    border_max = latitude[3*(j+1)] - 0.0001
#                            #else:
#                            #    border_min = latitude[3*j]
#                            #    border_max = latitude[3*j]
#                            if len(obs_locations) > 3:
#                                weights, NHC_regions, NHC_regions_full_polygon, NHC_locations, threshold_Voronoi_full = weights_voronoi(obs_locations, border_min, border_max, pressure_levels[k], threshold_Voronoi_full, n, m, t)      # perform Voronoi teselation
#                                #print(weights)
#                                #print(len(weights))
#                                
#                                mer_wind_forecasts_averaged = 0
#                                mer_wind_analyses_averaged = 0
#                                mer_wind_observations_averaged = 0
#                                mer_wind_departures_averaged = 0
#                                mer_wind_analysis_departures_averaged = 0
#                                mer_wind_increments_averaged = 0
#                                
#                                for i in range(len(weights)):
#                                    mer_wind_forecasts_averaged = mer_wind_forecasts_averaged + weights[i]*float(df_mod['FORECAST_INTERPOLATED_[m/s]'][i])
#                                    mer_wind_analyses_averaged = mer_wind_analyses_averaged + weights[i]*float(df_mod['ANALYSIS_INTERPOLATED_[m/s]'][i])
#                                    mer_wind_observations_averaged = mer_wind_observations_averaged + weights[i]*float(df_mod['OBSERVATION_[m/s]'][i])
#                                    #mer_wind_forecasts_averaged = mer_wind_forecasts_averaged + weights[i]*float(filtered_df['FORECAST_INTERPOLATED_[m/s]'][sum_values+i])
#                                    #mer_wind_analyses_averaged = mer_wind_analyses_averaged + weights[i]*float(filtered_df['ANALYSIS_INTERPOLATED_[m/s]'][sum_values+i])
#                                    #mer_wind_observations_averaged = mer_wind_observations_averaged + weights[i]*float(filtered_df['OBSERVATION_[m/s]'][sum_values+i])
#                                    mer_wind_departures_averaged = mer_wind_departures_averaged + weights[i]*float(df_mod['OBSERVATION_DEPARTURE_[m/s]'][i])
#                                    mer_wind_analysis_departures_averaged = mer_wind_analysis_departures_averaged + weights[i]*float(df_mod['ANALYSIS_DEPARTURE_[m/s]'][i])
#                                    mer_wind_increments_averaged = mer_wind_increments_averaged + weights[i]*float(df_mod['INCREMENT_INTERPOLATED_[m/s]'][i])
#                                all_forecasts_yearly_Voronoi[n-1979][k][j].append(mer_wind_forecasts_averaged)
#                                all_analyses_yearly_Voronoi[n-1979][k][j].append(mer_wind_analyses_averaged)
#                                all_observations_yearly_Voronoi[n-1979][k][j].append(mer_wind_observations_averaged)
#                                all_departures_yearly_Voronoi[n-1979][k][j].append(mer_wind_departures_averaged)
#                                all_analysis_departures_yearly_Voronoi[n-1979][k][j].append(mer_wind_analysis_departures_averaged)
#                                all_increments_yearly_Voronoi[n-1979][k][j].append(mer_wind_increments_averaged)
#                                print(latitude[j], pressure_levels[k], mer_wind_forecasts_averaged, mer_wind_analyses_averaged, mer_wind_observations_averaged)
#                                #print(latitude[3*j], pressure_levels[k], mer_wind_forecasts_averaged, mer_wind_analyses_averaged, mer_wind_observations_averaged)
                    else:
                        print(filtered_df, n, m, t, pressure_levels[k])
                    if m == 1 and t == 0 and k == 0:
                        print(n, m, t, pressure_levels[k], all_forecasts_yearly_NHC_Voronoi[n-1979][k], all_analyses_yearly_NHC_Voronoi[n-1979][k], all_observations_yearly_NHC_Voronoi[n-1979][k])
                        #print(n, m, t, pressure_levels[k], all_forecasts_yearly_Voronoi[n-1979][k], all_analyses_yearly_Voronoi[n-1979][k], all_observations_yearly_Voronoi[n-1979][k], all_departures_yearly_Voronoi[n-1979][k], all_analysis_departures_yearly_Voronoi[n-1979][k], all_increments_yearly_Voronoi[n-1979][k])
    
    print(sum_values)
    print(sum_values_mod)
    print(threshold_Voronoi)
    #print(threshold_Voronoi_full)

for k in range(len(df['YEAR'])):
    if df['LATITUDE'][k] >= -1.*lat_border and df['LATITUDE'][k] <= lat_border:
        if variable == "meridional_wind" and float(df['ANALYSIS_INTERPOLATED_[m/s]'][k]) < 10000.:
            if int(df['LONGITUDE'][k]) < 150:
                all_values_yearly_zonally_mod[int(df['YEAR'][k])-1979, list(pressure_levels).index(int(df['PRESSURE_LEVEL_[hPa]'][k])), int((df['LATITUDE'][k] - latitude[0])//(latitude[5]-latitude[0])), int(((df['LONGITUDE'][k]+0.5*(longitude[60]-longitude[0])) - longitude[0])//(longitude[60]-longitude[0]))] = all_values_yearly_zonally_mod[int(df['YEAR'][k])-1979, list(pressure_levels).index(int(df['PRESSURE_LEVEL_[hPa]'][k])), int((df['LATITUDE'][k] - latitude[0])//(latitude[5]-latitude[0])), int(((df['LONGITUDE'][k]+0.5*(longitude[60]-longitude[0])) - longitude[0])//(longitude[60]-longitude[0]))] + 1
                #all_values_yearly_zonally_mod[int(df['YEAR'][k])-1979, list(pressure_levels).index(int(df['PRESSURE_LEVEL_[hPa]'][k])), int(((df['LATITUDE'][k]+0.5*(latitude[5]-latitude[0])) - latitude[0])//(latitude[5]-latitude[0])), int(((df['LONGITUDE'][k]+0.5*(longitude[60]-longitude[0])) - longitude[0])//(longitude[60]-longitude[0]))] = all_values_yearly_zonally_mod[int(df['YEAR'][k])-1979, list(pressure_levels).index(int(df['PRESSURE_LEVEL_[hPa]'][k])), int(((df['LATITUDE'][k]+0.5*(latitude[5]-latitude[0])) - latitude[0])//(latitude[5]-latitude[0])), int(((df['LONGITUDE'][k]+0.5*(longitude[60]-longitude[0])) - longitude[0])//(longitude[60]-longitude[0]))] + 1
            else:
                all_values_yearly_zonally_mod[int(df['YEAR'][k])-1979, list(pressure_levels).index(int(df['PRESSURE_LEVEL_[hPa]'][k])), int((df['LATITUDE'][k] - latitude[0])//(latitude[5]-latitude[0])), 0] = all_values_yearly_zonally_mod[int(df['YEAR'][k])-1979, list(pressure_levels).index(int(df['PRESSURE_LEVEL_[hPa]'][k])), int((df['LATITUDE'][k] - latitude[0])//(latitude[5]-latitude[0])), 0] + 1
                #all_values_yearly_zonally_mod[int(df['YEAR'][k])-1979, list(pressure_levels).index(int(df['PRESSURE_LEVEL_[hPa]'][k])), int(((df['LATITUDE'][k]+0.5*(latitude[5]-latitude[0])) - latitude[0])//(latitude[5]-latitude[0])), 0] = all_values_yearly_zonally_mod[int(df['YEAR'][k])-1979, list(pressure_levels).index(int(df['PRESSURE_LEVEL_[hPa]'][k])), int(((df['LATITUDE'][k]+0.5*(latitude[5]-latitude[0])) - latitude[0])//(latitude[5]-latitude[0])), 0] + 1

            all_values_yearly_zonally[int(df['YEAR'][k])-1979, list(pressure_levels).index(int(df['PRESSURE_LEVEL_[hPa]'][k])), int(((df['LATITUDE'][k]+0.5*(latitude[1]-latitude[0])) - latitude[0])//(latitude[1]-latitude[0]))] = all_values_yearly_zonally[int(df['YEAR'][k])-1979, list(pressure_levels).index(int(df['PRESSURE_LEVEL_[hPa]'][k])), int(((df['LATITUDE'][k]+0.5*(latitude[1]-latitude[0])) - latitude[0])//(latitude[1]-latitude[0]))] + 1

years = [1979+i for i in range(46)]

np.save(variable+"_ERA5_number_of_values_time_series_1979_2024_"+area_name+"_observation_space", all_values_yearly_zonally)
np.save(variable+"_ERA5_number_of_values_time_series_1979_2024_"+area_name+"_observation_space_modified", all_values_yearly_zonally_mod)

if variable == "meridional_wind":
    averaged_analyses_yearly_NHC_mod_fix = np.zeros((len(years), len(pressure_levels), 6), dtype=np.float32)

    averaged_analyses_yearly_NHC_fix = np.zeros((len(pressure_levels), len(years)), dtype=np.float32)
    averaged_analyses_yearly_NHC_modified_fix = np.zeros((len(pressure_levels), len(years)), dtype=np.float32)

    averaged_forecasts_yearly_NHC_Voronoi = np.zeros((len(pressure_levels), len(years)), dtype=np.float32)
    averaged_analyses_yearly_NHC_Voronoi = np.zeros((len(pressure_levels), len(years)), dtype=np.float32)
    averaged_observations_yearly_NHC_Voronoi = np.zeros((len(pressure_levels), len(years)), dtype=np.float32)
    
    #averaged_departures_yearly_Voronoi = np.zeros((len(years), len(pressure_levels), len(latitude)), dtype=np.float32)
    #averaged_analysis_departures_yearly_Voronoi = np.zeros((len(years), len(pressure_levels), len(latitude)), dtype=np.float32)
    #averaged_increments_yearly_Voronoi = np.zeros((len(years), len(pressure_levels), len(latitude)), dtype=np.float32)
    #averaged_forecasts_yearly_Voronoi = np.zeros((len(years), len(pressure_levels), len(latitude)), dtype=np.float32)
    #averaged_analyses_yearly_Voronoi = np.zeros((len(years), len(pressure_levels), len(latitude)), dtype=np.float32)
    #averaged_observations_yearly_Voronoi = np.zeros((len(years), len(pressure_levels), len(latitude)), dtype=np.float32)

    for j in range(len(years)):
        for k in range(len(pressure_levels)):
            for m in range(6):
                analyses_NHC = np.array(all_analyses_yearly_NHC_mod_fix[j][k][m])
                averaged_analyses_yearly_NHC_mod_fix[j, k, m] = np.nanmean(analyses_NHC)
            
            print(j, years[j], k, pressure_levels[k])
            
            analyses_NHC = np.array(all_analyses_yearly_NHC_fix[j][k])
            averaged_analyses_yearly_NHC_fix[k, j] = np.mean(analyses_NHC)

            analyses_NHC = np.array(averaged_analyses_yearly_NHC_mod_fix[j][k])
            averaged_analyses_yearly_NHC_modified_fix[k, j] = np.nanmean(analyses_NHC)

            forecasts_NHC = np.array(all_forecasts_yearly_NHC_Voronoi[j][k])
            averaged_forecasts_yearly_NHC_Voronoi[k, j] = np.nanmean(forecasts_NHC)
            analyses_NHC = np.array(all_analyses_yearly_NHC_Voronoi[j][k])
            averaged_analyses_yearly_NHC_Voronoi[k, j] = np.nanmean(analyses_NHC)
            observations_NHC = np.array(all_observations_yearly_NHC_Voronoi[j][k])
            averaged_observations_yearly_NHC_Voronoi[k, j] = np.nanmean(observations_NHC)
            
            #for i in range(len(latitude)):
            #    departures = np.array(all_departures_yearly_Voronoi[j][k][i])
            #    averaged_departures_yearly_Voronoi[j, k, i] = np.nanmean(departures)
            #    analysis_departures = np.array(all_analysis_departures_yearly_Voronoi[j][k][i])
            #    averaged_analysis_departures_yearly_Voronoi[j, k, i] = np.nanmean(analysis_departures)
            #    increments = np.array(all_increments_yearly_Voronoi[j][k][i])
            #    averaged_increments_yearly_Voronoi[j, k, i] = np.nanmean(increments)
            #    
            #    forecasts = np.array(all_forecasts_yearly_Voronoi[j][k][i])
            #    averaged_forecasts_yearly_Voronoi[j, k, i] = np.nanmean(forecasts)
            #    analyses = np.array(all_analyses_yearly_Voronoi[j][k][i])
            #    averaged_analyses_yearly_Voronoi[j, k, i] = np.nanmean(analyses)
            #    observations = np.array(all_observations_yearly_Voronoi[j][k][i])
            #    averaged_observations_yearly_Voronoi[j, k, i] = np.nanmean(observations)
    
    np.save("meridional_wind_ERA5_averaged_analyses_yearly_1979_2024_NHC_fixed", averaged_analyses_yearly_NHC_fix)
    np.save("meridional_wind_ERA5_averaged_analyses_yearly_1979_2024_NHC_modified_fixed", averaged_analyses_yearly_NHC_modified_fix)

    np.save("meridional_wind_ERA5_averaged_forecasts_yearly_1979_2024_NHC_Voronoi", averaged_forecasts_yearly_NHC_Voronoi)
    np.save("meridional_wind_ERA5_averaged_analyses_yearly_1979_2024_NHC_Voronoi", averaged_analyses_yearly_NHC_Voronoi)
    np.save("meridional_wind_ERA5_averaged_observations_yearly_1979_2024_NHC_Voronoi", averaged_observations_yearly_NHC_Voronoi)
    
    #np.save("meridional_wind_ERA5_averaged_observation_departures_yearly_1979_2024_Voronoi", averaged_departures_yearly_Voronoi)
    #np.save("meridional_wind_ERA5_averaged_analysis_departures_yearly_1979_2024_Voronoi", averaged_analysis_departures_yearly_Voronoi)
    #np.save("meridional_wind_ERA5_averaged_analysis_increments_yearly_1979_2024_Voronoi", averaged_increments_yearly_Voronoi)
    #np.save("meridional_wind_ERA5_averaged_forecasts_yearly_1979_2024_Voronoi", averaged_forecasts_yearly_Voronoi)
    #np.save("meridional_wind_ERA5_averaged_analyses_yearly_1979_2024_Voronoi", averaged_analyses_yearly_Voronoi)
    #np.save("meridional_wind_ERA5_averaged_observations_yearly_1979_2024_Voronoi", averaged_observations_yearly_Voronoi)

lat_ERA5 = np.zeros(181, dtype=np.float32)
lon_ERA5 = np.zeros(360, dtype=np.float32)
pressure_ERA5 = np.zeros(37, dtype=np.float32)
meridion_wind_ERA5 = np.zeros((46, 13, 181, 360), dtype=np.float32)
meridion_wind_ERA5_upper = np.zeros((46, 181, 360), dtype=np.float32)
meridion_wind_ERA5_middle = np.zeros((46, 181, 360), dtype=np.float32)
meridion_wind_ERA5_lower = np.zeros((46, 181, 360), dtype=np.float32)
meridion_wind_ERA5_500hPa = np.zeros((46, 181, 360), dtype=np.float32)

for m in range(46):
    data = np.load("meridional_wind_analysis_{0}.npy".format(int(1979+m)))
    print(1979+m)
    
    if m == 0:
        _lon_ = np.load("longitude_increments.npy")
        _lat_ = np.load("latitude_increments.npy")
        level = np.load("pressure_increments.npy")
        MAE_levels = np.array([1000, 925, 850, 700, 500, 400, 300, 250, 200, 150, 100, 70, 50])#np.load("pressure_levels_ERA5_masked_AE.npy")
        grid_lats = np.load("additional_files/grid_lats.npy")
        grid_lons = np.load("additional_files/grid_lons.npy")
        
        pressure_ERA5[:] = level[:]
        lat_ERA5[:] = _lat_[:]
        lon_ERA5[:] = _lon_[:]
        
        print(pressure_ERA5)
        print(pressure_ERA5[14:18], pressure_ERA5[19:22], pressure_ERA5[25:31], pressure_ERA5[21])
        print(lat_ERA5)
        print(lon_ERA5)
        
        del _lon_, _lat_, level
        
    print(data.shape)
    print(MAE_levels)
    print(grid_lats)
    print(grid_lons)
    
    meridion_wind = np.zeros((len(data), 37, 181, 360), dtype=np.float32)
    meridion_wind[:, :, :, :] = data[:, :, :, :]
    
    gc.collect()
    
    meridional_wind = np.zeros((len(meridion_wind), 13, 181, 360), dtype=np.float32)
    for k in range(len(MAE_levels)):
        meridional_wind[:, k, :, :] = meridion_wind[:, list(pressure_ERA5).index(MAE_levels[k]), :, :]
    meridion_wind_ERA5[m, :, :, :] = meridional_wind[:, :, :, :].mean(axis=0)
    
    meridional_wind = np.zeros((len(meridion_wind), 3, 181, 360), dtype=np.float32)
    meridional_wind[:, 0, :, :] = meridion_wind[:, 14, :, :]
    meridional_wind[:, 1, :, :] = meridion_wind[:, 16, :, :]
    meridional_wind[:, 2, :, :] = meridion_wind[:, 17, :, :]
    
    meridion_wind_ERA5_upper[m, :, :] = meridional_wind[:, :, :, :].mean(axis=1).mean(axis=0)
    
    meridional_wind = np.zeros((len(meridion_wind), 2, 181, 360), dtype=np.float32)
    meridional_wind[:, 0, :, :] = meridion_wind[:, 19, :, :]
    meridional_wind[:, 1, :, :] = meridion_wind[:, 21, :, :]
    
    meridion_wind_ERA5_middle[m, :, :] = meridional_wind[:, :, :, :].mean(axis=1).mean(axis=0)
    
    meridional_wind = np.zeros((len(meridion_wind), 2, 181, 360), dtype=np.float32)
    meridional_wind[:, 0, :, :] = meridion_wind[:, 25, :, :]
    meridional_wind[:, 1, :, :] = meridion_wind[:, 30, :, :]
    
    meridion_wind_ERA5_lower[m, :, :] = meridional_wind[:, :, :, :].mean(axis=1).mean(axis=0)
    
    meridional_wind = np.zeros((len(meridion_wind), 181, 360), dtype=np.float32)
    meridional_wind[:, :, :] = meridion_wind[:, 21, :, :]
    
    meridion_wind_ERA5_500hPa[m, :, :] = meridional_wind[:, :, :].mean(axis=0)

np.save("meridional_wind_ERA5_1979_2024_200hPa_300hPa", meridion_wind_ERA5_upper)
np.save("meridional_wind_ERA5_1979_2024_400hPa_500hPa", meridion_wind_ERA5_middle)
np.save("meridional_wind_ERA5_1979_2024_700hPa_850hPa", meridion_wind_ERA5_lower)
np.save("meridional_wind_ERA5_1979_2024_500hPa", meridion_wind_ERA5_500hPa)
np.save("meridional_wind_ERA5_1979_2024", meridion_wind_ERA5)

print("End of reading, computation and plotting data: "+ctime())

t2 = time.time()
t = t2 - t1
print("It lasted "+str(t)+" seconds or "+str(int(t/3600))+" h, "+str(int((t-3600*int(t/3600))/60))+" min and "+str(t-3600*int(t/3600)-60*int((t-3600*int(t/3600))/60))+" s.")