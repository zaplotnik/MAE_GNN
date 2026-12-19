# Masked autoencoder – graph neural network (MAE-GNN)

Code for the MAE-GNN reconstructions of meridional wind from radiosonde observations, used in

> Pikovnik, M. and Zaplotnik, Ž. (2026): *Radiosonde-constrained reconstructions reveal a weakening Northern Hadley circulation.* [arXiv:2503.05331](https://arxiv.org/abs/2503.05331)

The manuscript is in review in Nature Communications.

Contacts:
- MAE-GNN training and reconstructions: Žiga Zaplotnik, ziga.zaplotnik@ecmwf.int
- data preparation and Hadley-cell analysis: Matic Pikovnik, matic.pikovnik@fmf.uni-lj.si

---

## Overview

A masked graph autoencoder (`models7.ProgressiveGraphAutoencoder`, a graph-attention encoder–decoder with about 6,200 parameters) reconstructs monthly-mean meridional wind from values observed only at IGRA2 radiosonde stations. It works on the ERA5 N80 reduced Gaussian grid (35,718 nodes) at 13 levels from 1000 to 50 hPa, 00 and 12 UTC, 1979–2024. The model is trained on a reanalysis (ERA5, JRA-3Q, JRA-55, MERRA-2, NOAA-20CRv3) or on CESM2, masked with the real station coverage. It is then applied to the radiosondes and to each reanalysis sampled at the stations. Ensembles of independently trained members (`EXP_ID`s) give the uncertainty, and the Hadley-cell scripts compute the mass stream function, the trends and the figures.

## Repository contents

| Path | Purpose |
|---|---|
| `mae_vscaled_script.py` | Main script: training, reconstruction and bootstrapping. `run_multiple.py` runs it for a range of `EXP_ID`s. |
| `models7.py`, `subgraphs.py`, `datasets.py`, `utilities.py` | Model, multiscale graph, dataset and helpers. |
| `weights/`, `graph/` | Pretrained weights and graphs (see [Pretrained models](#pretrained-models-and-paper-ensembles)). |
| `data/`, `read_radiosonde_data_era5.py`, `read_radiosonde_data_merra2.py`, `rescale.py`, `interpolate_and_rescale.py`, `read_radiosonde_and_rescale.py` | Preparation of the model inputs (Step 3). |
| `inputs_vscaled_3d2/` | Model inputs. Only the per-level statistics are distributed. |
| `Hadley_cell_analysis/` | Reanalysis and IGRA2 preprocessing, and the Hadley-cell analysis and figures. Instructions: `HC_weakening_instructions_for_results_recreation.txt` ("HC instructions" below). |
| `env/` | Conda environments. |
| `test/`, `mae_vscaled.py`, `multiscale_graphs.py`, `interpolate_data.py`, `read_radiosonde_data_general.py` | Earlier versions and tests, not needed to reproduce the paper. |
| `mae_vscaled_psi_script.py` | Experimental, not used in the paper; its helper modules are not included. |

## Requirements and installation

- **Hardware.** Linux with a CUDA GPU; `mae_vscaled_script.py` fails without one (lines 272–273). The paper used an NVIDIA RTX A5000 (24 GB) and 32 GB RAM.
- **Disk.** Each input array is about 2 GB. One reconstruction member writes about 54 GB to `outputs/`.
- **Runtime** on the A5000, per member: about 9 h of training (at least 50 epochs of about 10 min) and 30–40 min of reconstruction.

```bash
git clone https://github.com/zaplotnik/MAE_GNN.git && cd MAE_GNN
conda env create -f env/environment_mae_gnn.yml   # on a machine without a GPU, prefix with CONDA_OVERRIDE_CUDA=12.6
conda activate mae_gnn
mkdir -p inputs outputs checkpoints
```

The environment covers the whole workflow, with the package versions used for the paper.

## Paths to set

Several paths are hard-coded. Edit them before running:

| File | Line | Change |
|---|---|---|
| `mae_vscaled_script.py` | 82 | `BASE_PATH` to your clone |
| `rescale.py` | 14 | `BASE_PATH` to your clone |
| `read_radiosonde_data_era5.py` | 71 | drop the leading `./masked_ae/` from the input path |
| `read_radiosonde_data_merra2.py` | 77 | `pd.read_fwf(f'inputs/{filename}')` |
| `Hadley_cell_analysis/reconstructions_plotting_N80_2024_*.py` | settings block at the top | `source`, `inputs`, `outputs` (`/PATH/TO/...`), the reanalysis and the version range |

All other paths are relative. Run the `data/` scripts from `data/`, the HC scripts from `Hadley_cell_analysis/` and everything else from the repository root. Other settings are variables at the top of each script.

## Workflow

No preprocessed data are distributed, so Steps 1–3 must be run first.

### 1. Raw data

- **Reanalyses, CESM2 and IGRA2.** Download the files listed under STEP 0 of the HC instructions into `Hadley_cell_analysis/`.
- **ERA5 on the N80 grid.** Run `cd data && python cds_request.py` (needs a CDS account) and rename the download to `data/data.grib`.
- **ERA5 land–sea mask on N80** (Step 6 only). Download `land_sea_mask` from `reanalysis-era5-single-levels` with `grid: N80` in netCDF and save it as `Hadley_cell_analysis/era5_N80_land_sea_mask.nc`. Alternatively, set `land_sea_mask = False` in the analysis scripts.

### 2. Reanalyses at the stations, and monthly means

Run STEPS 1–3 of the HC instructions. `preparing_grib_N80_data.py` (STEP 3) needs the CESM2 files even if CESM2 is not used. Then:
- copy `observations_departures_increments_ERA5_meridional_wind_monthly_1979_2024.txt` to `inputs/`;
- copy the other station files (`analysis_observations_{RE}_…txt`, `climate_model_observations_CESM2_…txt`) and the monthly means (`meridional_wind_{RE}[_analysis]_1979_2024_monthly_means.npy`, `{RE}_latitudes.npy`, `{RE}_longitudes.npy`) to `inputs_vscaled_3d2/`.

### 3. Model inputs

Each array has 14,352 rows (row = 13·time + level) and 35,718 columns (nodes), standardised per level and node with `mean_vwind_3d_{RE}.npy` and `std_vwind_3d_{RE}.npy`. In the masks, `True` means no observation.

**ERA5 and radiosondes.** In `rescale.py`, first set `reanalyses = ["ERA5"]` (line 28) and `data_to_rescale = ["ERA5_an_values.npy", "ERA5_fg_values.npy", "ERA5_values_N80.npy", "radiosonde_values.npy"]` (line 46). Then:
```bash
(cd data && python read_data.py)
mv data/values.npy inputs/ERA5_values_N80.npy
mv data/{grid_lats,grid_lons,grid_levels,mean_vwind,std_vwind,dates_era5}.npy inputs/
cp inputs/{grid_lats,grid_lons,grid_levels,mean_vwind,std_vwind}.npy inputs_vscaled_3d2/
python read_radiosonde_data_era5.py   # masks, radiosondes and ERA5 at the stations, to inputs/
python rescale.py                     # per-level standardisation, to inputs_vscaled_3d2/
cp inputs/masks.npy inputs_vscaled_3d2/
```

**Other reanalyses and CESM2.** For each RE in JRA3Q, JRA55, MERRA2, NOAA_20CRv3 and CESM2:
1. For the reanalyses only, link the monthly means under the name the next script expects:
   `ln -s meridional_wind_${RE}_analysis_1979_2024_monthly_means.npy inputs_vscaled_3d2/meridional_wind_${RE}_1979_2024_monthly_means.npy`
2. Run `interpolate_and_rescale.py` with `reanalysis = "<RE>"` (line 57). It writes `{RE}_values_N80.npy`, the statistics and, for MERRA2 and CESM2, the orography mask `masks_{RE}_orog.npy`.
3. Run `read_radiosonde_and_rescale.py` with `reanalysis` (line 30), `filename` set to the station file from Step 2 (line 31) and `compute_mask = False` (line 33, which keeps `masks.npy`). It writes `{RE}_an_values.npy`.
4. For MERRA2, run `read_radiosonde_data_merra2.py` and copy `inputs/masks_MERRA2.npy` to `inputs_vscaled_3d2/`. For CESM2, run `ln -s masks.npy inputs_vscaled_3d2/masks_CESM2.npy`.

These two scripts merge the pipeline used for the paper (`interpolate_data.py` and `read_radiosonde_data_general.py`, followed by `rescale.py`), with the same arithmetic.

### 4. Training

```bash
python mae_vscaled_script.py --EXP_ID <EXP_ID> --REANALYSIS <RE> --do_training --device 0
```
- **Method.** The data are split in time into 80 % training, 13 % validation and 7 % test. The optimiser is AdamW, with early stopping after 10 epochs without improvement.
- **Outputs.** `weights/{RE}_best_model_{EXP_ID}.pt`, `graph/{EXP_ID}_edge_index.pt` and checkpoints for every epoch.
- **Use a new `EXP_ID`**: training overwrites existing weights.
- `run_multiple.py` trains ensembles. `--do_testing` has no effect.

### 5. Reconstruction and bootstrapping

```bash
python mae_vscaled_script.py --EXP_ID <EXP_ID> --REANALYSIS <RE> --do_reconstruction --device 0
python mae_vscaled_script.py --EXP_ID <EXP_ID> --REANALYSIS ERA5 --do_bootstrapping --frac 0.4 --ref_level 4 [--indopac_amp 10] [--seed 42] --device 0
```
- **Reconstruction** processes every input listed in `RECONSTRUCT_DATA` (line 67), so all of those arrays must exist; shorten the list to reconstruct fewer. The outputs go to `outputs/{RE}_{EXP_ID}/` as arrays of 1104 × 13 × 35718 values in m/s: the reconstructions `<input>_vwind_reconstructed_basedon_{RE}_mapping.npy` and the departure fields (`_andep_`, `ERA5_fgdep_`, `ERA5_ai_`).
- **Bootstrapping** removes a fraction `--frac` of the stations and then reconstructs ERA5 and the radiosondes.
  - Removal probabilities are set by the spherical-Voronoi areas of the stations at level `--ref_level` (4 = 500 hPa). `--indopac_amp` raises them in the Indo-Pacific.
  - Output goes to `outputs/ERA5_{EXP_ID}_bootstrapped_frac{frac}_seed{seed}_reflevel{ref_level}[_indopac{amp}]/`.
  - The paper used no `--seed` (a new draw for every member), so its station sets are not bit-reproducible.

### 6. Hadley-cell analysis

Run STEP 4 and STEPS 6–11a of the HC instructions in `Hadley_cell_analysis/`; their STEP 5 is Steps 4–5 above.
- **Inputs.** Point `outputs` to the `outputs/` directory of Step 5, and link `ERA5_values_N80.npy` from `inputs_vscaled_3d2/`. For CESM2, run `N80_interpolation.py` with line 5 uncommented.
- **Steps.**
  - STEP 6 classifies each member, and STEP 7 averages the good members. STEP 7a does the same with stricter criteria for the closure of the Hadley circulation.
  - STEPS 8–9a repeat this for the bootstrapping outputs, and STEPS 10–11a for the Indo-Pacific bootstrapping. These scripts expect `seedNone`, `reflevel4` and `_indopac10` in the directory names.

## Pretrained models and paper ensembles

| `--REANALYSIS` | Members (`EXP_ID`) | Notes |
|---|---|---|
| ERA5 | v50–v399 | |
| JRA3Q, JRA55, MERRA2 | v50–v150 | |
| CESM2 | v50–v199 | |
| NOAA_20CRv3 | v15, v19, v24, v31 | Weights not distributed |
| ERA5, bootstrapping | v50–v200 | `--ref_level 4`; `--frac` 0.1, 0.2, 0.4 and 0.7; 0.4 with `--indopac_amp 10` |

To use the weights in `weights/`, skip Step 4. The graph construction is deterministic, so all `graph/v*_edge_index.pt` files are identical. For members without a graph file (v200–v399), run:
```bash
for N in $(seq 200 399); do [ -e graph/v${N}_edge_index.pt ] || cp graph/v150_edge_index.pt graph/v${N}_edge_index.pt; done
```
