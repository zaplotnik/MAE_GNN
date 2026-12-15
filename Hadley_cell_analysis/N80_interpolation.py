import numpy as np
from scipy.interpolate import RegularGridInterpolator

data_source = "reanalysis"
#data_source = "climate model"

if data_source == "reanalysis":
    reanalysis = "ERA5"        # "ERA5", "JRA3Q", "JRA55", "MERRA2", "NOAA_20CRv3"
    data_type = "background"     # "background", "analysis", "analysis_increments"

    data = np.load(f"meridional_wind_{reanalysis}_{data_type}_1979_2024_monthly_means.npy")
    data = np.concatenate((data, data[:,:,:,0:1]), axis=-1)

    data_grid_lats = np.load(f"{reanalysis}_latitudes.npy")
    data_grid_lons = np.load(f"{reanalysis}_longitudes.npy")
    data_grid_lons = np.concatenate((data_grid_lons, data_grid_lons[0:1]+360.))
    data_grid_lats_mod = data_grid_lats[::-1]

    data_mod = data[:, :, ::-1, :]

    grid_lats_N80 = np.load("additional_files/grid_lats.npy")
    grid_lons_N80 = np.load("additional_files/grid_lons.npy")

    #mean_vwind = np.load("mean_vwind.npy")
    #std_vwind = np.load("std_vwind.npy")
    mean_vwind = np.load(f"additional_files/mean_vwind_3d_{reanalysis}.npy")
    std_vwind = np.load(f"additional_files/std_vwind_3d_{reanalysis}.npy")

    print(mean_vwind.shape, std_vwind.shape)
    print(data.shape)

    data_values = np.zeros((data.shape[0]*data.shape[1], len(grid_lats_N80)), dtype=np.float32)
    
    i = 0
    for t in range(data.shape[0]):
        print(t)
        for p in range(data.shape[1]):
            interp = RegularGridInterpolator((data_grid_lats_mod, data_grid_lons), data_mod[t, p, :, :])
            points = np.array([grid_lats_N80, grid_lons_N80]).T
            data_values[i, :] = interp(points)
            i += 1
            
            if data_type == "analysis":
                data_values[t*data.shape[1]+p, :] = (data_values[t*data.shape[1]+p, :] - mean_vwind[p, :]) / std_vwind[p, :]

    np.save(f"{reanalysis}_{data_type}_values_N80.npy", data_values)

    # MERRA2 has large values for data below orography, these data should be masked out in loss function computation
    if reanalysis == "MERRA2":
        filter_orog = (data_values < 50)
        np.save(f"masks_{reanalysis}_orog.npy", filter_orog)

if data_source == "climate model":
    climate_model = "CESM2"
    
    data = np.load(f"meridional_wind_{climate_model}_1979_2024_monthly_means.npy")
    data = np.concatenate((data, data[:,:,:,0:1]), axis=-1)
    
    data_grid_lats = np.load(f"{climate_model}_latitudes.npy")
    data_grid_lons = np.load(f"{climate_model}_longitudes.npy")
    data_grid_lons = np.concatenate((data_grid_lons, data_grid_lons[0:1]+360.))
    data_grid_lats_mod = data_grid_lats[::-1]
    
    data_mod = data[:, :, ::-1, :]
    
    grid_lats_N80 = np.load("additional_files/grid_lats.npy")
    grid_lons_N80 = np.load("additional_files/grid_lons.npy")
    
    #mean_vwind = np.load("mean_vwind.npy")
    #std_vwind = np.load("std_vwind.npy")
    mean_vwind = np.load(f"additional_files/mean_vwind_3d_{climate_model}.npy")
    std_vwind = np.load(f"additional_files/std_vwind_3d_{climate_model}.npy")
    
    print(mean_vwind.shape, std_vwind.shape)
    print(data.shape)
    
    data_values = np.zeros((data.shape[0]*data.shape[1], len(grid_lats_N80)), dtype=np.float32)
      
    i = 0
    for t in range(data.shape[0]):
        print(t)
        for p in range(data.shape[1]):
            interp = RegularGridInterpolator((data_grid_lats_mod, data_grid_lons), data_mod[t, p, :, :])
            points = np.array([grid_lats_N80, grid_lons_N80]).T
            data_values[i, :] = interp(points)
            i += 1
            
            data_values[t*data.shape[1]+p, :] = (data_values[t*data.shape[1]+p, :] - mean_vwind[p, :]) / std_vwind[p, :]
    
    np.save(f"{climate_model}_values_N80.npy", data_values)

    filter_orog = (data_values < 50)
    np.save(f"masks_{climate_model}_orog.npy", filter_orog)