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

climate_model = "CESM2"           # USA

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
    
    m = 0
    
    for k in range(len(df_data_sorted['PRESSURE LEVEL'])):
        all_levels[k] = int(df_data_sorted['PRESSURE LEVEL'][k])
        exact_value[k] = float(df_data_sorted['ORIGINAL DATA'][k]/10.)
        if len(location_id) == 0 or df_data_sorted['LOCATION ID'][k] not in location_id:
            location_id.append(df_data_sorted['LOCATION ID'][k])
            lat.append(df_station_sorted['LAT'][list(df_station_sorted['ID']).index(df_data_sorted['LOCATION ID'][k])])
            lon.append(df_station_sorted['LON'][list(df_station_sorted['ID']).index(df_data_sorted['LOCATION ID'][k])])
            m = m + 1
        if k % 100000 == 0:
            print(k)
            print(all_levels[k], all_latitudes[k], all_longitudes[k], all_names[k], exact_value[k])
    print("Number of all locations: ", m, len(location_id))
    
    print(location_id)
    print(lat)
    print(lon)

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
    
    print("Computing values for quantity "+quantity+". "+ctime())

    if climate_model == "CESM2":
        N_period_1 = 432
        N_period_2 = 120
        N_x = 288
        N_y = 192
        N_pressure = 19
    
    longitude = np.zeros(N_x, dtype=np.float32)
    latitude = np.zeros(N_y, dtype=np.float32)
    pressure = np.zeros(N_pressure, dtype=np.float32)
    
    if climate_model == "CESM2":
        #filename_1 = "va_Amon_CESM2_historical_r1i1p1f1_gn_19790115-20141215.nc"
        #filename_2 = "va_Amon_CESM2_ssp245_r4i1p1f1_gn_20150115-20241215.nc"
    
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
        
        # writing pressure, lon and lat values in right order
        pressure[:] = level[::-1]/100.
        latitude[:] = _lat_[:]
        longitude[0:int(N_x/2)] = np.subtract(_lon_[int(N_x/2):], 360)
        longitude[int(N_x/2):] = _lon_[0:int(N_x/2)]
    
        print(pressure)
        print(latitude)
        print(longitude)
        print(time_1)
        
        np.save("pressure_"+climate_model, pressure)
        
        print(len(mer_wind_1), len(mer_wind_1[0]), len(mer_wind_1[0][0]), len(mer_wind_1[0][0][0]))
        print(len(mer_wind_2), len(mer_wind_2[0]), len(mer_wind_2[0][0]), len(mer_wind_2[0][0][0]))
        
        meridional_wind = np.zeros((N_period_1+N_period_2, N_pressure, N_y, N_x+1), dtype=np.float32)
        meridional_wind[:len(mer_wind_1), :, :, 0:int(N_x/2)] = mer_wind_1[:, ::-1, :, int(N_x/2):]
        meridional_wind[:len(mer_wind_1), :, :, int(N_x/2):-1] = mer_wind_1[:, ::-1, :, 0:int(N_x/2)]
        meridional_wind[:len(mer_wind_1), :, :, -1] = mer_wind_1[:, ::-1, :, int(N_x/2)]
        meridional_wind[len(mer_wind_1):, :, :, 0:int(N_x/2)] = mer_wind_2[:, ::-1, :, int(N_x/2):]
        meridional_wind[len(mer_wind_1):, :, :, int(N_x/2):-1] = mer_wind_2[:, ::-1, :, 0:int(N_x/2)]
        meridional_wind[len(mer_wind_1):, :, :, -1] = mer_wind_2[:, ::-1, :, int(N_x/2)]

        print(len(meridional_wind), len(meridional_wind[0]), len(meridional_wind[0][0]), len(meridional_wind[0][0][0]))
        
        mer_wind_data_1.close()
        mer_wind_data_2.close()
        del _lon_, _lat_, level, time_1, mer_wind_1, mer_wind_2
        gc.collect()
    
    longitude_mod = np.zeros(len(longitude)+1, dtype=np.float32)
    longitude_mod[:-1] = longitude[:]
    longitude_mod[-1] = longitude[0] + 360.

    data_file = open("climate_model_observations_{0}_{1}_{2}_monthly_1979_2024.txt".format(climate_model, variable, data_txt[n][5:8]), "w+")
    
    data_file.write("{0:8}{1:8}{2:8}{3:24}{4:16}{5:16}{6:32}{7:24}{8:36}{9:36}\n".format("YEAR", "MONTH", "TIME", "PRESSURE_LEVEL_[hPa]", "LATITUDE", "LONGITUDE", "STATION_NAME", "OBSERVATION_[m/s]", "MODEL_INTERPOLATED_[m/s]", "MODEL_DEPARTURE_[m/s]"))
        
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
        for month in range(1, 13):
            for p in range(len(pressure)):
                filtered_df = df_data_sorted[(df_data_sorted['YEAR'] == year) & (df_data_sorted['MONTH'] == month) & (df_data_sorted['TIME'] == str(data_txt[n][5:7])) & (df_data_sorted['PRESSURE LEVEL'] == int(pressure[-1-p])) & (df_data_sorted['LATITUDE'] >= -90.) & (df_data_sorted['LONGITUDE'] >= -180.)]
                df_mod = filtered_df.reset_index(drop=True)
                print(df_mod)
                
                if not filtered_df.empty:
                    current_pressure_index = list(pressure).index(pressure[-1-p])
                    
                    if climate_model == "CESM2":
                        lon_min_index = 0
                        lon_max_index = 288
                        lat_min_index = 0
                        lat_max_index = 191
                    lon_min = -180.
                    lon_max = 180.
                    lat_min = -90.
                    lat_max = 90.
                    
                    print(df_mod['PRESSURE LEVEL'], current_pressure_index, pressure[current_pressure_index])
                    
                    if data_txt[n][5:8] == "00z":
                        meridional_wind_monthly = meridional_wind[12*(year-1979)+month-1, current_pressure_index, lat_min_index:lat_max_index+1, lon_min_index:lon_max_index+1]
                    if data_txt[n][5:8] == "12z":
                        meridional_wind_monthly = meridional_wind[12*(year-1979)+month-1, current_pressure_index, lat_min_index:lat_max_index+1, lon_min_index:lon_max_index+1]
                    
                    print(meridional_wind_monthly, ctime())
                    print(len(meridional_wind_monthly), len(meridional_wind_monthly[0]))
                    
                    #observation_lons = np.array([df_mod['LONGITUDE'][k] for k in range(len(df_mod['LONGITUDE']))])
                    #observation_lats = np.array([df_mod['LATITUDE'][k] for k in range(len(df_mod['LATITUDE']))])
                    observation_locations = np.array([[df_mod['LATITUDE'][k], df_mod['LONGITUDE'][k]] for k in range(len(df_mod['LATITUDE']))])
                    
                    if previous_year == year and previous_month == month and previous_time == str(data_txt[n][5:7]) and previous_pressure == int(pressure[-1-p]):
                        f_interp = f_interp
                    else:
                        f_interp = RegularGridInterpolator((latitude, longitude_mod), meridional_wind_monthly, method='linear', bounds_error=False, fill_value=None)
                    interp_values = f_interp((observation_locations))
                        
                    print(interp_values, df_mod['OBSERVATION VALUE'])
                    
                    for k in range(len(df_mod['YEAR'])):
                        data_file.write("{:<8}".format(df_mod['YEAR'][k]))
                        data_file.write("{:<8}".format(df_mod['MONTH'][k]))
                        data_file.write("{:<8}".format(df_mod['TIME'][k]))
                        data_file.write("{:<24}".format(df_mod['PRESSURE LEVEL'][k]))
                        data_file.write("{:<16.4f}".format(df_mod['LATITUDE'][k]))
                        data_file.write("{:<16.4f}".format(df_mod['LONGITUDE'][k]))
                        data_file.write("{:32}".format(df_mod['STATION NAME'][k]))
                        data_file.write("{:<24.8f}".format(df_mod['OBSERVATION VALUE'][k]))
                        data_file.write("{:<36.8f}".format(interp_values[k]))
                        data_file.write("{:<36.8f}\n".format(df_mod['OBSERVATION VALUE'][k] - interp_values[k]))
                    
                    del interp_values, meridional_wind_monthly
                    gc.collect()
                        
                previous_year = year
                previous_month = month
                previous_time = str(data_txt[n][5:7])
                previous_pressure = int(pressure[-1-p])
                
                print(year, month, str(data_txt[n][5:7]), int(pressure[-1-p]))
                            
    data_file.close()

data_00 = "climate_model_observations_{0}_meridional_wind_00z_monthly_1979_2024.txt".format(climate_model)
data_12 = "climate_model_observations_{0}_meridional_wind_12z_monthly_1979_2024.txt".format(climate_model)

df_00 = pd.read_fwf(data_00)
print(df_00)

df_12 = pd.read_fwf(data_12)
print(df_12)

merged_data = pd.concat([df_00, df_12], axis=0)
print(merged_data)
print(len(merged_data['YEAR']))

merged_data_sorted = merged_data.sort_values(by=['YEAR', 'MONTH', 'TIME', 'PRESSURE_LEVEL_[hPa]', 'LATITUDE'], axis=0, ascending=[True, True, True, False, True], inplace=False, kind='quicksort', na_position='first', ignore_index=True, key=None)
print(merged_data_sorted)

merged_file = open("climate_model_observations_{0}_{1}_monthly_1979_2024.txt".format(climate_model, "meridional_wind"), "w+")
merged_file.write("{0:8}{1:8}{2:8}{3:24}{4:16}{5:16}{6:32}{7:24}{8:36}{9:36}\n".format("YEAR", "MONTH", "TIME", "PRESSURE_LEVEL_[hPa]", "LATITUDE", "LONGITUDE", "STATION_NAME", "OBSERVATION_[m/s]", "MODEL_INTERPOLATED_[m/s]", "MODEL_DEPARTURE_[m/s]"))

for k in range(len(merged_data_sorted['YEAR'])):
    merged_file.write("{:<8}".format(merged_data_sorted['YEAR'][k]))
    merged_file.write("{:<8}".format(merged_data_sorted['MONTH'][k]))
    merged_file.write("{:<8}".format(merged_data_sorted['TIME'][k]))
    merged_file.write("{:<24}".format(merged_data_sorted['PRESSURE_LEVEL_[hPa]'][k]))
    merged_file.write("{:<16.4f}".format(merged_data_sorted['LATITUDE'][k]))
    merged_file.write("{:<16.4f}".format(merged_data_sorted['LONGITUDE'][k]))
    merged_file.write("{:32}".format(merged_data_sorted['STATION_NAME'][k]))
    merged_file.write("{:<24.8f}".format(merged_data_sorted['OBSERVATION_[m/s]'][k]))
    merged_file.write("{:<36.8f}".format(merged_data_sorted['MODEL_INTERPOLATED_[m/s]'][k]))
    merged_file.write("{:<36.8f}\n".format(merged_data_sorted['MODEL_DEPARTURE_[m/s]'][k]))
merged_file.close()

print("End of reading and writing data: "+ctime())

########################################################################################################################################################################################

print(variable, quantity)

data = "climate_model_observations_"+climate_model+"_meridional_wind_monthly_1979_2022.txt"

print("Start of reading, computation and plotting data: "+ctime())

lat_border = 90.

if lat_border == 90.:
    area = "global"
    area_name = "global"
if lat_border <= 30.:
    area = "["+str(int(lat_border))+r"$\degree$S-"+str(int(lat_border))+r"$\degree$N]"
    area_name = "tropics_"+str(int(lat_border))
print(area, climate_model)

mer_wind_data = NetCDFFile("va_Amon_CESM2_historical_r1i1p1f1_gn_19790115-20141215.nc")
_lat_ = mer_wind_data.variables['lat'][:]
latitude = _lat_[:]
mer_wind_data.close()
del _lat_
gc.collect()

latitude_modified = np.load("/home/pikovnik/doktorat/inkrementi_analize/latitude_increments.npy")
longitude_modified = np.load("/home/pikovnik/doktorat/inkrementi_analize/longitude_increments.npy")

data_type = "original"  # "absolute"
print(data_type)

all_values_yearly_zonally = np.zeros((46, 21, 192), dtype=np.float32)

all_model_values_yearly_NHC_Voronoi = [[[] for k in range(21)] for j in range(2022-1979+1)]
all_observations_yearly_NHC_Voronoi = [[[] for k in range(21)] for j in range(2022-1979+1)]

pressure_levels = [1000, 925, 850, 700, 500, 400, 300, 250, 200, 150, 100, 70, 50, 30, 20, 10, 7, 5, 3, 2, 1]

df = pd.read_fwf(data)
print(df)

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
                threshold_Voronoi.append([year, month, time, pressure_level, np.array(areas).sum()/(2*np.pi*(np.sin(lat_max*np.pi/180) - np.sin(lat_min*np.pi/180)))])
        print(threshold_Voronoi)
    
        return areas/np.sum(areas), NHC_regions, NHC_regions_full_polygon, NHC_locations, threshold_Voronoi
    
    sum_values = 0
    sum_values_mod = 0
    
    threshold_Voronoi = []
   
    for n in range(1979, 2025):
        for m in range(1, 13):
            for t in range(2):
                for k in range(len(pressure_levels)):
                    if t == 0:
                        filtered_df = df[(df['YEAR'] == n) & (df['MONTH'] == m) & (df['TIME'] == 0) & (df['PRESSURE_LEVEL_[hPa]'] == pressure_levels[k]) & (df['MODEL_INTERPOLATED_[m/s]'] < 10000.)]
                    elif t == 1:
                        filtered_df = df[(df['YEAR'] == n) & (df['MONTH'] == m) & (df['TIME'] == 12) & (df['PRESSURE_LEVEL_[hPa]'] == pressure_levels[k]) & (df['MODEL_INTERPOLATED_[m/s]'] < 10000.)]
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
#                        if climate_model == "CESM2":
#                            NHC_min = 6.    # yearly
#                            NHC_max = 31.   # yearly
                        NHC_min = 6.    # yearly
                        NHC_max = 31.   # yearly
                        if len(obs_locations) > 3:
                            weights, NHC_regions, NHC_regions_full_polygon, NHC_locations, threshold_Voronoi = weights_voronoi(obs_locations, NHC_min, NHC_max, pressure_levels[k], threshold_Voronoi, n, m, t)      # perform Voronoi teselation
                            #print(weights)
                            #print(len(weights))
                            
                            NHC_locations = np.array(NHC_locations)
                            points_latlon = np.column_stack((df_mod['LATITUDE'], df_mod['LONGITUDE']))
                            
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
                                plt.savefig(climate_model+"_NHC_locations_Voronoi_may_2002_850hPa.png", dpi=300, bbox_inches='tight')

                            mer_wind_model_values_averaged = 0
                            mer_wind_observations_averaged = 0
                            
                            for i in range(len(weights)):
                                mer_wind_model_values_averaged = mer_wind_model_values_averaged + weights[i]*float(df_mod['MODEL_INTERPOLATED_[m/s]'][i])
                                mer_wind_observations_averaged = mer_wind_observations_averaged + weights[i]*float(df_mod['OBSERVATION_[m/s]'][i])
                                #mer_wind_model_values_averaged = mer_wind_model_values_averaged + weights[i]*float(filtered_df['MODEL_INTERPOLATED_[m/s]'][sum_values+i])
                                #mer_wind_observations_averaged = mer_wind_observations_averaged + weights[i]*float(filtered_df['OBSERVATION_[m/s]'][sum_values+i])
                            all_model_values_yearly_NHC_Voronoi[n-1979][k].append(mer_wind_model_values_averaged)
                            all_observations_yearly_NHC_Voronoi[n-1979][k].append(mer_wind_observations_averaged)
                            print(mer_wind_model_values_averaged, mer_wind_observations_averaged)
                            
                            sum_values_mod = sum_values_mod + len(weights)
                        sum_values = sum_values + len(filtered_df['YEAR'])
                    else:
                        print(filtered_df, n, m, t, pressure_levels[k])
                    if m == 1 and t == 0 and k == 0:
                        print(n, m, t, pressure_levels[k], all_model_values_yearly_NHC_Voronoi[n-1979][k], all_observations_yearly_NHC_Voronoi[n-1979][k])
                        
    print(sum_values)
    print(sum_values_mod)
    print(threshold_Voronoi)
    
for k in range(len(df['YEAR'])):
    if df['LATITUDE'][k] >= -1.*lat_border and df['LATITUDE'][k] <= lat_border:
        if variable == "meridional_wind":# and float(df['MODEL_INTERPOLATED_[m/s]'][k]) < 10000.:
            all_values_yearly_zonally[int(df['YEAR'][k])-1979, list(pressure_levels).index(int(df['PRESSURE_LEVEL_[hPa]'][k])), int(((df['LATITUDE'][k]+0.5*(latitude[1]-latitude[0])) - latitude[0])//(latitude[1]-latitude[0]))] = all_values_yearly_zonally[int(df['YEAR'][k])-1979, list(pressure_levels).index(int(df['PRESSURE_LEVEL_[hPa]'][k])), int(((df['LATITUDE'][k]+0.5*(latitude[1]-latitude[0])) - latitude[0])//(latitude[1]-latitude[0]))] + 1

years = [1979+i for i in range(46)]

np.save(variable+"_"+climate_model+"_number_of_values_time_series_1979_2022_"+area_name+"_observation_space", all_values_yearly_zonally)

if variable == "meridional_wind":
    averaged_model_values_yearly_NHC_Voronoi = np.zeros((len(pressure_levels), len(years)), dtype=np.float32)
    averaged_observations_yearly_NHC_Voronoi = np.zeros((len(pressure_levels), len(years)), dtype=np.float32)

    for j in range(len(years)):
        for k in range(len(pressure_levels)):
            print(j, years[j], k, pressure_levels[k])
            model_values_NHC = np.array(all_model_values_yearly_NHC_Voronoi[j][k])
            averaged_model_values_yearly_NHC_Voronoi[k, j] = np.nanmean(model_values_NHC)
            observations_NHC = np.array(all_observations_yearly_NHC_Voronoi[j][k])
            averaged_observations_yearly_NHC_Voronoi[k, j] = np.nanmean(observations_NHC)
        
    np.save("meridional_wind_"+climate_model+"_averaged_model_values_yearly_1979_2024_NHC_Voronoi", averaged_model_values_yearly_NHC_Voronoi)
    np.save("meridional_wind_"+climate_model+"_averaged_observations_yearly_1979_2024_NHC_Voronoi", averaged_observations_yearly_NHC_Voronoi)

print("End of reading, computation and plotting data: "+ctime())

t2 = time.time()
t = t2 - t1
print("It lasted "+str(t)+" seconds or "+str(int(t/3600))+" h, "+str(int((t-3600*int(t/3600))/60))+" min and "+str(t-3600*int(t/3600)-60*int((t-3600*int(t/3600))/60))+" s.")