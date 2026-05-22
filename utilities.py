def clean_state_dict(state_dict, prefixes=None):
    """
    Remove unwanted prefixes (like 'module.' or '_orig_mod.') from keys
    in a PyTorch state_dict so it matches the current model definition.

    Args:
        state_dict (dict): The original state_dict from checkpoint
        prefixes (list[str], optional): List of prefixes to strip. 
                                        Defaults to common wrappers.

    Returns:
        dict: A new state_dict with cleaned keys.
    """
    if prefixes is None:
        prefixes = ["_orig_mod."]  #["module.", "_orig_mod.", "_fsdp_wrapped_module."]

    new_state_dict = {}
    for k, v in state_dict.items():
        new_key = k
        for p in prefixes:
            if new_key.startswith(p):
                new_key = new_key[len(p):]
        new_state_dict[new_key] = v

    return new_state_dict


from scipy.interpolate import griddata
import numpy as np

def interpolate_with_periodic_longitude_1d(grid_lats, grid_lons, values, target_lats_1d, target_lons_1d, method='cubic'):
    """
    Interpolates from a reduced Gaussian grid to a regular lat-lon grid,
    handling periodic longitude boundaries (wraparound at 0°/360°).

    Parameters:
    - grid_lats: 1D array of source latitudes (flattened)
    - grid_lons: 1D array of source longitudes (flattened, in [0, 360])
    - values: 1D array of values (same shape as grid_lats/grid_lons)
    - target_lats_1d: 1D array of target latitudes (e.g., np.arange(-90, 91, 1.0))
    - target_lons_1d: 1D array of target longitudes (e.g., np.arange(0, 360, 1.0))
    - method: interpolation method: 'linear', 'nearest', or 'cubic'

    Returns:
    - 2D numpy array of interpolated values [lat, lon]
    """

    # Wrap around longitude: duplicate data at lon -360 and +360
    lons_wrapped = np.concatenate([
        grid_lons - 360,
        grid_lons,
        grid_lons + 360
    ])
    lats_wrapped = np.concatenate([grid_lats] * 3)
    values_wrapped = np.concatenate([values] * 3)

    # Create 2D meshgrid of target points
    lon_grid, lat_grid = np.meshgrid(target_lons_1d, target_lats_1d)

    # Interpolate
    interpolated = griddata(
        np.column_stack((lats_wrapped, lons_wrapped)),
        values_wrapped,
        (lat_grid, lon_grid),
        method=method
    )

    return interpolated