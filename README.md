# Masked autoencoder – graph neural network (MAE-GNN)

Code for the MAE-GNN reconstructions of meridional wind from radiosonde observations, used in

> Pikovnik, M. and Zaplotnik, Ž. (2026): *Radiosonde-constrained reconstructions reveal a weakening Northern Hadley circulation.* [arXiv:2503.05331](https://arxiv.org/abs/2503.05331)

Contacts:
- MAE-GNN training and reconstructions: Žiga Zaplotnik, ziga.zaplotnik@ecmwf.int
- data preparation and Hadley-cell analysis: Matic Pikovnik, matic.pikovnik@fmf.uni-lj.si

---

## Overview

A masked graph autoencoder learns to reconstruct the full field of monthly-mean meridional wind from values that are observed only at radiosonde stations.

- **Grid.** The ERA5 N80 reduced Gaussian grid has 35,718 nodes. There are 13 pressure levels (1000, 925, 850, 700, 500, 400, 300, 250, 200, 150, 100, 70 and 50 hPa), and the period is 1979–2024, with monthly means at 00 and 12 UTC (1,104 time stamps).
- **Model.** `models7.ProgressiveGraphAutoencoder` is a graph-attention (GAT) encoder–decoder on a fixed multiscale graph built by `subgraphs.build_multiscale_graph`. It has about 6,200 parameters. Each sample is one (time stamp, level) field. The input is (value, latitude, longitude) per node, with unobserved nodes masked.
- **Training.** The model is trained on one reanalysis (ERA5, JRA-3Q, JRA-55, MERRA-2, NOAA-20CRv3, or the CESM2 climate model). The masks are the real IGRA2 radiosonde coverage of each time stamp and level, and the loss is the MSE at the masked nodes.
- **Reconstruction.** The trained network is applied to (i) IGRA2 radiosonde observations and (ii) each reanalysis sampled at the same station locations. This gives reconstructions that are directly comparable with each other. An ensemble of independently trained members (`EXP_ID`s) is used to estimate uncertainty.
- **Analysis.** The Hadley-cell scripts compute the mass stream function, the trends and the figures from these reconstructions.

## Contents of the repository

| Path | Purpose |
|---|---|
| `mae_vscaled_script.py` | **Main script**: training, reconstruction and bootstrapping (station-removal) experiments. |
| `models7.py`, `subgraphs.py`, `datasets.py`, `utilities.py` | Model definition, multiscale graph construction, lazy (memory-mapped) dataset, helpers. |
| `run_multiple.py` | Runs `mae_vscaled_script.py` for a range of `EXP_ID`s (ensembles). |
| `weights/` | Pretrained weights, `{REANALYSIS}_best_model_{EXP_ID}.pt` (about 50 kB each). |
| `graph/` | Graph edge indices, `{EXP_ID}_edge_index.pt` (see [Pretrained models](#pretrained-models-and-paper-ensembles)). |
| `inputs_vscaled_3d2/` | Model input directory. Only the per-level statistics `mean_vwind_3d_*.npy` and `std_vwind_3d_*.npy` are distributed; the rest is rebuilt from raw data (see Step 3). |
| `data/` | ERA5 N80 download from the Copernicus Climate Data Store (`cds_request.py`) and conversion to arrays (`read_data.py`). |
| `read_radiosonde_data_era5.py`, `read_radiosonde_data_merra2.py`, `rescale.py` | Build the ERA5 and radiosonde model inputs and the MERRA-2 observation mask (Step 3). |
| `interpolate_and_rescale.py`, `read_radiosonde_and_rescale.py` | Build the model inputs for JRA-3Q, JRA-55, MERRA-2, NOAA-20CRv3 and CESM2 (Step 3). |
| `Hadley_cell_analysis/` | Reanalysis and IGRA2 preprocessing, and the Hadley-cell analysis and figures. Step-by-step instructions are in `HC_weakening_instructions_for_results_recreation.txt`. |
| `env/` | Conda environments (see [Installation](#installation)). |
| `old/`, `test/`, `mae_vscaled.py`, `multiscale_graphs.py`, `interpolate_data.py`, `read_radiosonde_data_general.py` | Earlier versions and development tests. **Not needed to reproduce the paper.** |
| `mae_vscaled_psi_script.py` | Experimental follow-up (mass-balance loss). **Not used in the paper.** Its helper modules are not included. |

## Requirements

- **Operating system.** Linux x86-64.
- **GPU.** A CUDA GPU is required: `mae_vscaled_script.py` queries CUDA memory at start-up (lines 272–273) and fails on machines without a GPU. All runs were done on an NVIDIA RTX A5000 (24 GB). `--device` selects GPU 0 or 1.
- **Memory.** 32 GB RAM is recommended.
- **Disk.**
  - Each model-input array is about 2 GB (14,352 × 35,718 float32). Training one reanalysis needs about 3 GB of inputs, and a full reconstruction needs about 17 GB.
  - **One reconstruction member writes about 54 GB** (14 arrays of 4.1 GB, float64).
  - The raw reanalysis downloads (Step 1) are much larger: hourly or 6-hourly 3-D fields for 1979–2024.
- **Runtime on an RTX A5000.**
  - Training: about 10 min per epoch, at least 50 epochs (early stopping), so about 9 h per member.
  - Reconstruction: about 30–40 min per member.

## Installation

```bash
git clone https://github.com/zaplotnik/MAE_GNN.git
cd MAE_GNN
conda env create -f env/environment_mae_gnn.yml      # PyTorch 2.5.1, PyTorch Geometric 2.6.1, ...
conda activate mae_gnn
mkdir -p inputs outputs checkpoints                   # not tracked by git
```

`env/environment_mae_gnn.yml` contains everything needed for training, reconstruction, preprocessing and the Hadley-cell analysis. It pins the package versions used for the paper.

If you create the environment on a machine without a GPU (for example a login node), prefix the command with `CONDA_OVERRIDE_CUDA=12.6`.

`env/environment.yml` (identical to `env/environment_data.yaml`) is the exact export of the small environment used only for the CDS download in `data/`.

## Paths to set before running

The scripts were run in place on the authors' machine, so several paths are hard-coded. Edit them to point to your clone:

| File | Line | Set to |
|---|---|---|
| `mae_vscaled_script.py` | 82 | `BASE_PATH = Path("/path/to/MAE_GNN")` |
| `rescale.py` | 14 | `BASE_PATH = Path("/path/to/MAE_GNN")` |
| `read_radiosonde_data_era5.py` | 71 | `pd.read_fwf('inputs/observations_departures_increments_ERA5_meridional_wind_monthly_1979_2024.txt')`, i.e. drop the leading `./masked_ae/`. Run the script from the repository root. |
| `read_radiosonde_data_merra2.py` | 77 | `pd.read_fwf(f'inputs/{filename}')` |
| `Hadley_cell_analysis/reconstructions_plotting_N80_2024_*.py` | settings block near the top (see the .txt instructions) | `source`, `inputs` and `outputs` (placeholders `/PATH/TO/...`), the reanalysis and the version range |

All other scripts use paths relative to the directory they are run from (stated for each step below).

## Workflow

The workflow has six steps:

1. Raw data download.
2. Reanalyses at the station locations, and monthly means on the native grids.
3. Model inputs on the N80 grid.
4. Training.
5. Reconstruction and bootstrapping.
6. Hadley-cell analysis and figures.

No preprocessed data are distributed with the repository, so Steps 1–3 have to be run before Steps 4–5. Steps 1, 2 and 6 are described in detail in `Hadley_cell_analysis/HC_weakening_instructions_for_results_recreation.txt` ("HC instructions" below).

### Step 1: raw data

- **Reanalyses, CESM2 and IGRA2 radiosondes.** Meridional wind from ERA5 (analysis and background), JRA-3Q, JRA-55, MERRA-2 and NOAA-20CRv3, the CESM2 monthly means (`va_Amon_CESM2_historical_…` and `va_Amon_CESM2_ssp245_…`), and the IGRA2 monthly means `vwnd_00z-mly.txt` and `vwnd_12z-mly.txt`. The required file names and resolutions are listed under STEP 0 of the HC instructions. Put the files in `Hadley_cell_analysis/`.
- **ERA5 on the N80 grid**, used for the grid definition and the ERA5 training data. Run the following from `data/` with a CDS account:
  ```bash
  cd data && python cds_request.py
  ```
  This requests monthly means by hour of day (00 and 12 UTC), 13 pressure levels, 1979–2024, on the N80 grid. Rename the downloaded GRIB file to `data/data.grib`.
- **ERA5 land–sea mask on the N80 grid**, used only by the analysis scripts in Step 6. Download `land_sea_mask` from the CDS dataset `reanalysis-era5-single-levels` with `grid: N80` in netCDF format, and save it as `Hadley_cell_analysis/era5_N80_land_sea_mask.nc`. Alternatively, set `land_sea_mask = False` in the analysis scripts.

### Step 2: reanalyses at the radiosonde locations, and monthly means

Follow STEPS 1–3 of the HC instructions, run in `Hadley_cell_analysis/`. They produce:
- `observations_departures_increments_ERA5_meridional_wind_monthly_1979_2024.txt`: IGRA2 observation, ERA5 background and ERA5 analysis at each station.
- `analysis_observations_{RE}_meridional_wind_monthly_{period}.txt` for RE = JRA3Q, JRA55, MERRA2 and NOAA_20CRv3: each reanalysis at the stations.
- `climate_model_observations_CESM2_meridional_wind_monthly_1979_2024.txt`: CESM2 at the stations.
- `meridional_wind_{RE}_analysis_1979_2024_monthly_means.npy`, `{RE}_latitudes.npy` and `{RE}_longitudes.npy`: monthly means on the native regular grid, 13 levels. For CESM2 the file is `meridional_wind_CESM2_1979_2024_monthly_means.npy` (no `_analysis`).

Notes on the CESM2 parts of these steps:
- `preparing_grib_N80_data.py` (STEP 3) processes CESM2 first, so it needs the two CESM2 files from STEP 0 even if you do not use CESM2.
- `interpolation_CESM2_observation_locations_2024.py` (STEP 2) writes the text file above by line 330 ("End of reading and writing data"). The rest of the script is a diagnostic that Steps 3–6 do not use. It stops with an error unless line 336 (input file name ending in `_1979_2022.txt`) and lines 357–358 (absolute paths to `latitude_increments.npy` and `longitude_increments.npy` from STEP 1) are adjusted.

Copy the ERA5 text file to `inputs/`. Copy the other text files and the `.npy` files to `inputs_vscaled_3d2/`.

### Step 3: model inputs (`inputs_vscaled_3d2/`)

All arrays have 14,352 rows (1,104 time stamps × 13 levels, row = 13·t + level, levels ordered from 1000 to 50 hPa) and 35,718 columns (N80 nodes). Values are standardised per level and node with the statistics `mean_vwind_3d_{RE}.npy` and `std_vwind_3d_{RE}.npy`. In the masks, `True` means *no observation*.

**3a. ERA5 grid, ERA5 fields and global statistics.** Run from `data/`:
```bash
cd data && python read_data.py
```
This writes `values.npy`, `grid_lats.npy`, `grid_lons.npy`, `grid_levels.npy`, `mean_vwind.npy`, `std_vwind.npy` and `dates_era5.npy` to `data/`. Then:
```bash
mv data/values.npy inputs/ERA5_values_N80.npy
mv data/{grid_lats,grid_lons,grid_levels,mean_vwind,std_vwind,dates_era5}.npy inputs/
cp inputs/{grid_lats,grid_lons,grid_levels,mean_vwind,std_vwind}.npy inputs_vscaled_3d2/
```

**3b. Radiosondes, ERA5 at the stations, and observation masks.** Run from the repository root, after fixing line 71:
```bash
python read_radiosonde_data_era5.py
```
This writes `masks.npy`, `radiosonde_values.npy`, `ERA5_an_values.npy`, `ERA5_fg_values.npy` and `dates_radiosonde.npy` to `inputs/`. These values are globally standardised.

**3c. Per-level standardisation of the ERA5 inputs.** In `rescale.py`, set line 14 (`BASE_PATH`) and:
```python
reanalyses = ["ERA5"]                                                     # line 28
data_to_rescale = ["ERA5_an_values.npy", "ERA5_fg_values.npy",
                   "ERA5_values_N80.npy", "radiosonde_values.npy"]       # line 46
```
Then run:
```bash
python rescale.py
cp inputs/masks.npy inputs_vscaled_3d2/
```
This writes `mean_vwind_3d_ERA5.npy`, `std_vwind_3d_ERA5.npy` and the four rescaled arrays to `inputs_vscaled_3d2/`.

**3d. Other reanalyses: JRA3Q, JRA55, MERRA2, NOAA_20CRv3 (and CESM2).** Repeat the following for each RE.
1. `interpolate_and_rescale.py` loads `meridional_wind_{RE}_1979_2024_monthly_means.npy` (without `_analysis`), so for the reanalyses first create a link with that name (CESM2 already has it):
   ```bash
   cd inputs_vscaled_3d2
   ln -s meridional_wind_${RE}_analysis_1979_2024_monthly_means.npy meridional_wind_${RE}_1979_2024_monthly_means.npy
   cd ..
   ```
2. In `interpolate_and_rescale.py`, set `reanalysis = "<RE>"` on line 57, then run `python interpolate_and_rescale.py`. This interpolates to N80 and writes `{RE}_values_N80.npy`, `mean_vwind_3d_{RE}.npy` and `std_vwind_3d_{RE}.npy`. For MERRA2 and CESM2 it also writes `masks_{RE}_orog.npy`, which masks nodes below the orography.
3. In `read_radiosonde_and_rescale.py`, set `reanalysis = "<RE>"` on line 30, `filename = "analysis_observations_<RE>_meridional_wind_monthly_<period>.txt"` on line 31 (for CESM2, `climate_model_observations_CESM2_meridional_wind_monthly_1979_2024.txt`), and **`compute_mask = False`** on line 33. Then run `python read_radiosonde_and_rescale.py`, which writes `{RE}_an_values.npy`. `compute_mask = False` keeps the `masks.npy` from 3b; with `True`, `masks.npy` is regenerated from this reanalysis's station file.

Special cases:
- **MERRA2.** Training on MERRA-2 also uses its own observation mask `masks_MERRA2.npy` (MERRA-2 starts in 1980). Create it with `read_radiosonde_data_merra2.py` (fix line 77, then run from the repository root) and copy `inputs/masks_MERRA2.npy` to `inputs_vscaled_3d2/`.
- **CESM2.** In `inputs_vscaled_3d2/`, run `ln -s masks.npy masks_CESM2.npy`.

`interpolate_and_rescale.py` and `read_radiosonde_and_rescale.py` are a refactoring of the two-stage pipeline used for the paper (`interpolate_data.py` and `read_radiosonde_data_general.py`, followed by `rescale.py`). The rescaling arithmetic is the same.

### Step 4: training

```bash
python mae_vscaled_script.py --EXP_ID <EXP_ID> --REANALYSIS <RE> --do_training --start_year 1979 --end_year 2024 --device 0
```
- `<RE>` is one of `ERA5`, `JRA3Q`, `JRA55`, `MERRA2`, `NOAA_20CRv3` or `CESM2`. The model is trained on `{RE}_values_N80.npy` with `masks.npy` (`masks_{RE}.npy` and `masks_{RE}_orog.npy` for MERRA2 and CESM2).
- The data are split in time into 80 % training, 13 % validation and 7 % test.
- Optimiser: AdamW (lr 1e-4) with ReduceLROnPlateau, mixed precision and `torch.compile`. Training runs for 50–200 epochs, with early stopping after 10 epochs without improvement.
- The best weights are written to `weights/{RE}_best_model_{EXP_ID}.pt`, a checkpoint for every epoch to `checkpoints/`, and the graph to `graph/{EXP_ID}_edge_index.pt`.
- **Use a new `EXP_ID`** (for example `r001`): training overwrites the distributed weights and graph of an existing `EXP_ID`.
- Ensembles are trained with `run_multiple.py` (edit `REANALYSIS`, the range and the command in the script).

### Step 5: reconstruction and bootstrapping

**Reconstruction** with trained (or [pretrained](#pretrained-models-and-paper-ensembles)) weights:
```bash
python mae_vscaled_script.py --EXP_ID <EXP_ID> --REANALYSIS <RE> --do_reconstruction --device 0
```
- Each input listed in `RECONSTRUCT_DATA` (line 67: `ERA5`, `ERA5_fg`, `JRA55`, `JRA3Q`, `MERRA2`, `NOAA_20CRv3`, `radiosonde`) is reconstructed. All of these input arrays, and `{RE}_values_N80.npy`, must therefore exist. To reconstruct fewer inputs, shorten that list.
- Inputs are converted to the statistics of the training reanalysis. While this runs, a temporary file `temp_<input>_from_<RE>.npy` is written to `inputs_vscaled_3d2/`.
- The outputs go to `outputs/{RE}_{EXP_ID}/`. Each file is an array of 1104 × 13 × 35718 values in m/s:
  - `<input>_vwind_reconstructed_basedon_{RE}_mapping.npy`
  - `<input>_andep_...`: radiosonde minus reanalysis
  - `ERA5_fgdep_...`: radiosonde minus ERA5 background
  - `ERA5_ai_...`: ERA5 analysis increments

**Bootstrapping** (sensitivity to station density) removes a fraction of the stations before reconstructing ERA5 and the radiosondes:
```bash
python mae_vscaled_script.py --EXP_ID <EXP_ID> --REANALYSIS ERA5 --do_bootstrapping --frac 0.4 --ref_level 4 [--seed 42] [--indopac_amp 10] --device 0
```
- `--frac`: fraction of the stations ever observed that are removed.
- `--ref_level`: level index whose station set and time-averaged spherical-Voronoi areas define the removal probabilities. Index 4 is 500 hPa.
- `--indopac_amp`: increases the removal probability in the Indo-Pacific.
- `--seed`: fixes the random draw. The paper used the default (`None`), i.e. an independent draw for every member.
- Output: `outputs/ERA5_{EXP_ID}_bootstrapped_frac{frac}_seed{seed}_reflevel{ref_level}[_indopac{amp}]/`, which also contains maps of the removed stations.

### Step 6: Hadley-cell analysis and figures

Follow STEP 4 and STEPS 6–11 (including 7a, 9a and 11a) of the HC instructions, run in `Hadley_cell_analysis/`. STEP 5 of the HC instructions corresponds to Steps 4–5 of this README.
- **Input files.** The analysis scripts read the N80 files produced in STEP 4 from the working directory. For CESM2, run `N80_interpolation.py` with line 5 uncommented (`data_source = "climate model"`). The analysis scripts also read `ERA5_values_N80.npy`; copy or link it from `inputs_vscaled_3d2/`.
- **Outputs path.** Set `source + outputs` so that it points to the `outputs/` directory of Step 5.
- **Order of the steps.**
  1. Run `reconstructions_plotting_N80_2024_versions.py` once per member (STEP 6). It classifies each reconstruction and writes `{RE}_trained_v{N}/`.
  2. `reconstructions_plotting_N80_2024_averaged.py` (STEP 7) then averages the good members over `version_start`–`version_end`. `…_averaged_mod.py` (STEP 7a) repeats this with stricter criteria for the closure of the Hadley circulation.
  3. STEPS 8–9a do the same for the bootstrapping outputs, and STEPS 10–11a for the Indo-Pacific bootstrapping (`--indopac_amp 10`). These scripts expect `seedNone`, `reflevel4` and, for STEPS 10–11a, `_indopac10` in the directory names.

## Pretrained models and paper ensembles

The paper uses the following ensembles. The versions are the numbers passed to the Hadley scripts; `EXP_ID = v<N>`.

| Training data (`--REANALYSIS`) | Members (`EXP_ID`) | Notes |
|---|---|---|
| ERA5 | v50–v399 | Main ensemble |
| JRA3Q | v50–v150 | |
| JRA55 | v50–v150 | |
| MERRA2 | v50–v150 | |
| NOAA_20CRv3 | v15, v19, v24, v31 | Weights not distributed |
| CESM2 | v50–v199 | Climate-model data |
| ERA5, bootstrapping | v50–v200 | `--ref_level 4`, `--frac` 0.1, 0.2, 0.4, 0.7, and 0.4 with `--indopac_amp 10` |

- **Weights.** `weights/{RE}_best_model_v<N>.pt` holds the weights of every member above except NOAA_20CRv3; those members must be retrained (Step 4). To use the distributed weights, skip Step 4 and run Step 5 directly; Steps 1–3 are still needed for the inputs.
- **Graphs.** Construction is deterministic, so all `graph/v*_edge_index.pt` files contain the same graph; they differ only in name. If the file for an `EXP_ID` is missing, copy any existing one:
  ```bash
  for N in $(seq 200 399); do [ -e graph/v${N}_edge_index.pt ] || cp graph/v150_edge_index.pt graph/v${N}_edge_index.pt; done
  ```
- **Check.** With the distributed `weights/ERA5_best_model_v150.pt` and `graph/v150_edge_index.pt`, the reconstruction of the first two time stamps of `radiosonde_values.npy` matches the paper output `outputs/ERA5_v150/radiosonde_vwind_reconstructed_basedon_ERA5_mapping.npy` to within 2·10⁻⁵ m/s.

## Known limitations

- **Hard-coded paths and settings.** Several paths are hard-coded (see [Paths to set](#paths-to-set-before-running)). Preprocessing settings are module-level variables at the top of each script, not command-line options.
- **GPU only.** `mae_vscaled_script.py` needs a CUDA GPU: the CPU fall-back mentioned in `--help` fails at line 273. `--do_testing` has no effect (it is reset on line 48).
- **Bootstrapping.** The bootstrap experiments in the paper were run with `--seed None`, so the removed station sets are not bit-reproducible. Use `--seed` for reproducible draws.
