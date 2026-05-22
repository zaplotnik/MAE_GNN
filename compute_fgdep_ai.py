import numpy as np
from pathlib import Path
BASE_PATH = Path("/shared/mari/zaplotnikz/masked_ae")
INPUTS = BASE_PATH / "inputs"
OUTPUTS = BASE_PATH / "outputs"


REANALYSIS = "ERA5" # Options: "ERA5", "JRA55", "MERRA2", "NOAA_20CRv3" 
EXP_ID = "v14"

output_dir = OUTPUTS / f"{REANALYSIS}_{EXP_ID}"

print("Reading first guess")
reanalysis_fg_vwind_reconstructed = np.load(output_dir / f"ERA5_fg_vwind_reconstructed_basedon_{REANALYSIS}_mapping.npy")
print("Reading analysis")
reanalysis_an_vwind_reconstructed = np.load(output_dir / f"ERA5_vwind_reconstructed_basedon_{REANALYSIS}_mapping.npy")
print("Computing analysis increment")
reanalysis_ai_vwind_reconstructed = reanalysis_an_vwind_reconstructed - reanalysis_fg_vwind_reconstructed # analysis increments
np.save(output_dir / f"ERA5_ai_vwind_reconstructed_basedon_{REANALYSIS}_mapping.npy", reanalysis_ai_vwind_reconstructed)
del(reanalysis_ai_vwind_reconstructed,reanalysis_an_vwind_reconstructed)

print("Reading radiosondes")
radiosonde_reconstruction = np.load(output_dir / f"radiosonde_vwind_reconstructed_basedon_{REANALYSIS}_mapping.npy")
print("Computing first guess departure")
reanalysis_fgdep_vwind_reconstructed = radiosonde_reconstruction - reanalysis_fg_vwind_reconstructed # first guess departures (O-B)
np.save(output_dir / f"ERA5_fgdep_vwind_reconstructed_basedon_{REANALYSIS}_mapping.npy", reanalysis_fgdep_vwind_reconstructed)
del(reanalysis_fgdep_vwind_reconstructed)