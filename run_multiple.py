import os

# This script runs multiple experiments in sequence, varying the EXP_ID and REANALYSIS parameters.

REANALYSIS = "MERRA2"

for i in range(50, 151):  # v50–v100
    EXP_ID = f"v{i:02d}"
    # cmd = f"python mae_vscaled_script.py --EXP_ID {EXP_ID} --REANALYSIS {REANALYSIS} --start_year 1980 --end_year 2024  --do_training --device 1"
    cmd = f"python mae_vscaled_script.py --EXP_ID {EXP_ID} --REANALYSIS {REANALYSIS} --start_year 1979 --end_year 2024 --do_reconstruction --device 0"
    print(f"Running: {cmd}")
    os.system(cmd)


# bootstrapping tests for ERA5
REANALYSIS = "ERA5"

for i in range(51, 201):  # v50–v100
    EXP_ID = f"v{i:02d}"
    cmd = f"python mae_vscaled_script.py --EXP_ID {EXP_ID} --REANALYSIS {REANALYSIS} --start_year 1979 --end_year 2024 --do_bootstrapping --frac 0.1 --ref_level 4 --device 1"
    print(f"Running: {cmd}")
    os.system(cmd)