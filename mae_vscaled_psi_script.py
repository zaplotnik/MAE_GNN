#%%
"""
MAE training / reconstruction with a bottom stream-function (column mass balance) loss.

Based on mae_vscaled_script.py (left unchanged). Differences:
  * one mini-batch = the 13 levels of one time stamp (psi_loss.ColumnBatchSampler); the model is
    still the level-wise 2-D model with shared weights (models8 == models7 per level);
  * train/val/test split on whole time stamps;
  * loss = MSE(masked nodes) + lam * L_psi, with L_psi the cos-weighted squared error of the
    column-mean zonal-mean wind D = psi(1000 hPa) / (2 pi a cos(phi) sum(W) / g), see psi_loss.py;
  * optional fine-tuning from an existing run (--init_from): its graph and best weights are read,
    never written;
  * refuses to start if any output of EXP_ID already exists (nothing is overwritten);
  * temporary rescaled inputs are written to the run's output directory, not to inputs/.

Weights and graph are stored with the usual names, so mae_vscaled_script.py (e.g. bootstrapping)
and the Hadley scripts can use the new EXP_ID directly.

Example:
  python mae_vscaled_psi_script.py --EXP_ID psi150_lam0p1 --REANALYSIS ERA5 --init_from v150 \
      --lam 0.1 --do_training --do_reconstruction --device 0
"""
import argparse
import sys

parser = argparse.ArgumentParser(description="MAE with bottom stream-function loss.")
parser.add_argument("--EXP_ID", type=str, required=True, help="New experiment identifier (must not exist yet)")
parser.add_argument("--REANALYSIS", type=str, required=True, help="Name of reanalysis dataset")
parser.add_argument("--do_training", action="store_true")
parser.add_argument("--do_reconstruction", action="store_true")
parser.add_argument("--device", type=int, choices=[0, 1], default=0)
parser.add_argument("--start_year", type=int, default=1979)
parser.add_argument("--end_year", type=int, default=2024)
parser.add_argument("--init_from", type=str, default=None,
                    help="EXP_ID to fine-tune from (reads its graph and best weights); default: new graph, random init")
parser.add_argument("--lam", type=float, default=0.1, help="Weight of the psi loss (0 = MSE only, control run)")
parser.add_argument("--psi_sigma", type=float, default=0.13, help="Scale [m/s] of the column-mean [v] error in L_psi")
parser.add_argument("--psi_target", choices=["truth", "zero"], default="truth",
                    help="truth: match the reanalysis' own bottom psi; zero: force bottom psi to 0")
parser.add_argument("--lr", type=float, default=1e-4)
parser.add_argument("--epochs", type=int, default=20, help="Maximum number of epochs")
parser.add_argument("--min_epochs", type=int, default=5)
parser.add_argument("--patience", type=int, default=5, help="Early-stopping patience (epochs)")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--no_compile", action="store_true")
parser.add_argument("--max_batches", type=int, default=None, help="Limit batches per loader (smoke tests)")
parser.add_argument("--out_root", type=str, default=None,
                    help="Root for weights/checkpoints/graph/outputs (default: project directory)")
parser.add_argument("--reconstruct_data", nargs="+",
                    default=["ERA5", "ERA5_fg", "JRA55", "JRA3Q", "MERRA2", "NOAA_20CRv3", "radiosonde"])
args = parser.parse_args()

EXP_ID = args.EXP_ID
REANALYSIS = args.REANALYSIS
do_training = args.do_training
do_reconstruction = args.do_reconstruction

from pathlib import Path
BASE_PATH = Path("/shared/mari/zaplotnikz/masked_ae")
INPUTS = BASE_PATH / "inputs_vscaled_3d2"
OUT_ROOT = Path(args.out_root) if args.out_root else BASE_PATH
OUTPUTS = OUT_ROOT / "outputs"
CHECKPOINTS = OUT_ROOT / "checkpoints"
WEIGHTS = OUT_ROOT / "weights"
GRAPH = OUT_ROOT / "graph"

best_path = WEIGHTS / f"{REANALYSIS}_best_model_{EXP_ID}.pt"
graph_path = GRAPH / f"{EXP_ID}_edge_index.pt"
output_dir = OUTPUTS / f"{REANALYSIS}_{EXP_ID}"

# --- never overwrite anything -------------------------------------------------
if args.init_from == EXP_ID:
    sys.exit("EXP_ID must differ from --init_from.")
if do_training:
    clashes = [p for p in (best_path, graph_path, output_dir) if p.exists()]
    clashes += sorted(CHECKPOINTS.glob(f"{REANALYSIS}_{EXP_ID}_epoch_state_*.pt"))
    if clashes:
        sys.exit("Refusing to overwrite existing files of this EXP_ID:\n  " + "\n  ".join(map(str, clashes)))
elif do_reconstruction:
    if not best_path.exists():
        sys.exit(f"No trained weights for {EXP_ID}: {best_path}")
    if output_dir.exists() and any(output_dir.iterdir()):
        sys.exit(f"Refusing to overwrite existing reconstructions in {output_dir}")
for d in (CHECKPOINTS, WEIGHTS, GRAPH, OUTPUTS):
    d.mkdir(parents=True, exist_ok=True)

print(f"Running experiment {EXP_ID} on {REANALYSIS}  (training={do_training}, reconstruction={do_reconstruction})")
print(f"psi loss: lam={args.lam}, sigma={args.psi_sigma} m/s, target={args.psi_target}; init_from={args.init_from}")

K_FINE = 12
K_COARSE = 12
RES_RATIO = 4
N_SUBGRAPHS = 5
MONTHS_PER_YEAR = 12
SAMPLES_PER_MONTH = 2
LEVELS = 13

use_amp = True
use_gradient_clipping = True
use_compile = not args.no_compile
min_delta = 0.0001

import os
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader as GeoDataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.amp import autocast, GradScaler
torch.set_float32_matmul_precision('high')

from utilities import clean_state_dict
from datasets import ReallyLazyGraphDataset
import models8
from psi_loss import PsiColumn, ColumnBatchSampler, block_diag_edge_index, time_split

torch.manual_seed(args.seed)
device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
print(device)

# -----------------------------
# Graph
# -----------------------------
grid_levels = np.load(INPUTS / "grid_levels.npy")
grid_lats = np.load(INPUTS / "grid_lats.npy")
grid_lons = np.load(INPUTS / "grid_lons.npy")
N_NODES = len(grid_lats)

if do_training:
    if args.init_from:
        # build_multiscale_graph is random: reuse the graph the init model was trained on
        edge_index = torch.load(BASE_PATH / "graph" / f"{args.init_from}_edge_index.pt", weights_only=False)
        print(f"Graph taken from {args.init_from}")
    else:
        from subgraphs import build_multiscale_graph
        edge_index = build_multiscale_graph(grid_lats, grid_lons, k_fine=K_FINE, k_coarse=K_COARSE,
                                            res_ratio=RES_RATIO, n_subgraphs=N_SUBGRAPHS)
    torch.save(edge_index, graph_path)
else:
    edge_index = torch.load(graph_path, weights_only=False)
edge_index = edge_index.to(device)
edge_index_column = block_diag_edge_index(edge_index, N_NODES, LEVELS)

# -----------------------------
# Data
# -----------------------------
lat_tensor = torch.tensor(grid_lats / 90., dtype=torch.float32)
lon_tensor = torch.tensor(grid_lons / 180. - 1, dtype=torch.float32)
mean_vwind = np.load(INPUTS / f"mean_vwind_3d_{REANALYSIS}.npy")
std_vwind = np.load(INPUTS / f"std_vwind_3d_{REANALYSIS}.npy")

values_path = INPUTS / f"{REANALYSIS}_values_N80.npy"
HAS_OROG = REANALYSIS in ("MERRA2", "CESM2")
if HAS_OROG:
    masks_path = INPUTS / f"masks_{REANALYSIS}.npy"
    masks_orog_path = INPUTS / f"masks_{REANALYSIS}_orog.npy"
else:
    masks_path = INPUTS / "masks.npy"
    masks_orog_path = None

nt0 = np.load(values_path, mmap_mode='r').shape[0]
full_idx = range(nt0)
samples_per_year = MONTHS_PER_YEAR * SAMPLES_PER_MONTH
train_t, val_t, test_t = time_split((args.start_year - 1979) * samples_per_year,
                                    (args.end_year - 1979 + 1) * samples_per_year)
print(f"Time stamps: train {train_t.start}-{train_t.stop - 1}, val {val_t.start}-{val_t.stop - 1}, "
      f"test {test_t.start}-{test_t.stop - 1}")


def make_dataset(path):
    return ReallyLazyGraphDataset(full_idx, path, lat_tensor, lon_tensor, masks_path, masks_orog_path)


def column_loader(dataset, times, shuffle):
    sampler = ColumnBatchSampler(times, LEVELS, shuffle=shuffle, seed=args.seed, max_batches=args.max_batches)
    return GeoDataLoader(dataset, batch_sampler=sampler, num_workers=4, pin_memory=True, persistent_workers=True)


# -----------------------------
# Model (same hyper-parameters as mae_vscaled_script.py)
# -----------------------------
HIDDEN_DIMS = [16, 16, 16, 16]
LATENT_DIM = 16
HEADS = 4
GAT_DROPOUT = 0.05
FEATURE_DROPOUT = 0.1
LATENT_DROPOUT = 0
LATENT_NOISE_STD = 0

model = models8.ProgressiveGraphAutoencoder(
    in_dim=3, encoder_hidden_dims=HIDDEN_DIMS, decoder_hidden_dims=HIDDEN_DIMS[::-1], latent_dim=LATENT_DIM,
    out_dim=1, graph=edge_index, heads=HEADS, gat_dropout=GAT_DROPOUT, feature_dropout=FEATURE_DROPOUT,
    latent_dropout=LATENT_DROPOUT, latent_noise_std=LATENT_NOISE_STD,
    preserve_details=True, use_residuals=True).to(device)

psi = PsiColumn(grid_lats, grid_levels, mean_vwind, std_vwind, device)


def column_losses(net, batch):
    """MSE on masked nodes, L_psi on the whole column, and the cos-weighted D error [m^2/s^2]."""
    assert batch.num_graphs == LEVELS, "a batch must be one full column"
    orog = batch.mask_orog if HAS_OROG else None
    with autocast(device_type='cuda', enabled=use_amp and net.training):
        pred = net(batch.x, batch.mask, orog, edge_index=edge_index_column, num_graphs=LEVELS)
        sel = (batch.mask & batch.mask_orog) if HAS_OROG else batch.mask
        mse = F.mse_loss(pred[sel], batch.y[sel])
    valid = orog.view(LEVELS, N_NODES) if HAS_OROG else None
    lpsi, D_pred, D_tgt = psi.loss(pred.float().view(LEVELS, N_NODES), batch.y.view(LEVELS, N_NODES),
                                   valid, args.psi_target, args.psi_sigma)
    d_err2 = (psi.cos_w * (D_pred - D_tgt) ** 2).mean()
    return mse.float() + args.lam * lpsi, mse.float(), lpsi, d_err2


def evaluate(net, loader):
    net.eval()
    tot = np.zeros(4)
    n = 0
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            tot += np.array([v.item() for v in column_losses(net, batch)])
            n += 1
    loss, mse, lpsi, d_err2 = tot / max(n, 1)
    return dict(loss=loss, mse=mse, lpsi=lpsi, d_rms=np.sqrt(d_err2))


def fmt(m):
    return f"loss {m['loss']:.4f} | mse {m['mse']:.4f} | L_psi {m['lpsi']:.3f} | D_err {m['d_rms']:.3f} m/s"


if do_training:
    if args.init_from:
        init_path = BASE_PATH / "weights" / f"{REANALYSIS}_best_model_{args.init_from}.pt"
        model.load_state_dict(clean_state_dict(torch.load(init_path, map_location=device, weights_only=False)))
        print(f"Initialised from {init_path}")

    train_dataset = make_dataset(values_path)
    train_loader = column_loader(train_dataset, train_t, shuffle=True)
    val_loader = column_loader(train_dataset, val_t, shuffle=False)
    test_loader = column_loader(train_dataset, test_t, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, cooldown=1, min_lr=1e-6)
    scaler = GradScaler(enabled=use_amp)
    net = torch.compile(model, mode='default') if use_compile else model   # state_dict taken from `model`

    print(f"Epoch -1 (initial) | val {fmt(evaluate(net, val_loader))}")

    best_val = float("inf")
    epochs_no_improve = 0
    for epoch in range(args.epochs):
        start_time = time.time()
        net.train()
        tr = np.zeros(4)
        for i, batch in enumerate(train_loader):
            batch = batch.to(device)
            loss, mse, lpsi, d_err2 = column_losses(net, batch)
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            if use_gradient_clipping:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            tr += np.array([loss.item(), mse.item(), lpsi.item(), d_err2.item()])
            if i % 100 == 0:
                print(f"  step {i:4d}/{len(train_loader)} | loss {loss.item():.4f} | mse {mse.item():.4f} "
                      f"| L_psi {lpsi.item():.3f}", flush=True)
        tr /= max(len(train_loader), 1)
        train_m = dict(loss=tr[0], mse=tr[1], lpsi=tr[2], d_rms=np.sqrt(tr[3]))

        val_m = evaluate(net, val_loader)
        if val_m['loss'] < best_val - min_delta:
            best_val = val_m['loss']
            epochs_no_improve = 0
            torch.save(model.state_dict(), best_path)
            print(f"  Validation loss improved, best model saved ({best_val:.4f})")
        else:
            epochs_no_improve += 1
            print(f"  Validation loss did not improve: {epochs_no_improve}/{args.patience}")

        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'scaler_state_dict': scaler.state_dict(),
            'val_loss': val_m['loss'],
            'best_val_loss': best_val,
            'args': vars(args),
        }, CHECKPOINTS / f"{REANALYSIS}_{EXP_ID}_epoch_state_{epoch}.pt")

        scheduler.step(val_m['loss'])
        print(f"Epoch {epoch:02d} | train {fmt(train_m)}\n         | val   {fmt(val_m)} "
              f"| LR {scheduler.get_last_lr()[0]:.2e} | {time.time() - start_time:.0f}s", flush=True)

        if epochs_no_improve >= args.patience and epoch + 1 >= args.min_epochs:
            print(f"Early stopping after {epoch + 1} epochs.")
            break

    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=False))
    print(f"Test (best model) | {fmt(evaluate(model, test_loader))}")


#%%
if do_reconstruction:
    # ---------------------------------
    # Reconstruction of reanalyses and radiosondes, level by level as in mae_vscaled_script.py
    # ---------------------------------
    scalers = {
        "ERA5_an_values.npy": "ERA5", "ERA5_fg_values.npy": "ERA5", "ERA5_values_N80.npy": "ERA5",
        "ERA6_an_values.npy": "ERA5", "JRA3Q_an_values.npy": "JRA3Q", "JRA3Q_values_N80.npy": "JRA3Q",
        "MERRA2_an_values.npy": "MERRA2", "MERRA2_values_N80.npy": "MERRA2",
        "JRA55_an_values.npy": "JRA55", "JRA55_values_N80.npy": "JRA55",
        "NOAA_20CRv3_an_values.npy": "NOAA_20CRv3", "NOAA_20CRv3_values_N80.npy": "NOAA_20CRv3",
        "radiosonde_values.npy": "ERA5", "CESM2_an_values.npy": "CESM2", "CESM2_values_N80.npy": "CESM2",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    model.load_state_dict(clean_state_dict(torch.load(best_path, map_location=device, weights_only=False)))
    model.eval()

    RECONSTRUCT_DATA = args.reconstruct_data
    tloss_array = np.zeros(len(RECONSTRUCT_DATA))

    for (j, input) in enumerate(RECONSTRUCT_DATA):
        print(f"Reconstructing {input}")
        if input == "radiosonde":
            filename = "radiosonde_values.npy"
        elif input == "ERA5_fg":
            filename = "ERA5_fg_values.npy"
        else:
            filename = f"{input}_an_values.npy"
        data_path = INPUTS / filename
        temp_data_path = None

        if scalers[filename] != REANALYSIS:
            print(f"Rescaling {input} data from {scalers[filename]} statistics to {REANALYSIS} statistics.")
            temp_data = np.load(data_path)
            orig_mean = np.load(INPUTS / f"mean_vwind_3d_{scalers[filename]}.npy")
            orig_std = np.load(INPUTS / f"std_vwind_3d_{scalers[filename]}.npy")
            rescaled = np.zeros_like(temp_data)
            for i in range(LEVELS):
                descaled = temp_data[i::LEVELS, :] * orig_std[i, :] + orig_mean[i, :]
                rescaled[i::LEVELS, :] = (descaled - mean_vwind[i, :]) / std_vwind[i, :]
            del temp_data
            # temporary file in this run's output directory (never in inputs/)
            temp_data_path = output_dir / f"temp_{input}_from_{REANALYSIS}.npy"
            np.save(temp_data_path, rescaled)
            del rescaled
            data_path = temp_data_path

        dataset = make_dataset(data_path)
        n_dataset = len(dataset)
        if args.max_batches is not None:                       # smoke tests: first columns only
            n_dataset = min(n_dataset, args.max_batches * LEVELS)
        reconstructed_data = np.zeros((n_dataset, N_NODES))
        tloss = 0.0
        with torch.no_grad():
            for i in range(n_dataset):
                if i % 1000 == 0:
                    print(i, " / ", n_dataset)
                sample = dataset[i].to(device)
                if HAS_OROG:
                    pred = model(sample.x, sample.mask, sample.mask_orog)
                    loss = F.mse_loss(pred[sample.mask_orog], sample.y[sample.mask_orog])
                else:
                    pred = model(sample.x, sample.mask)
                    loss = F.mse_loss(pred, sample.y)
                reconstructed_data[i] = pred.cpu().numpy() * std_vwind[i % LEVELS, :] + mean_vwind[i % LEVELS, :]
                tloss += loss.item()
        tloss_array[j] = tloss / n_dataset

        reconstructed_data = reconstructed_data.reshape(n_dataset // LEVELS, LEVELS, N_NODES)
        np.save(output_dir / f"{input}_vwind_reconstructed_basedon_{REANALYSIS}_mapping.npy", reconstructed_data)
        del reconstructed_data

        if temp_data_path is not None and temp_data_path.exists():
            os.remove(temp_data_path)
            print(f"Temporary file {temp_data_path.name} removed.")

    for (j, input) in enumerate(RECONSTRUCT_DATA):
        print(f"{input} reconstruction RMSE from {REANALYSIS} reanalysis mapping: {np.sqrt(tloss_array[j]):.4f}")

    # derived fields, as in mae_vscaled_script.py
    print("saving postprocessed fields")
    if "radiosonde" in RECONSTRUCT_DATA:
        radiosonde_reconstruction = np.load(output_dir / f"radiosonde_vwind_reconstructed_basedon_{REANALYSIS}_mapping.npy")
        for input in RECONSTRUCT_DATA:
            if input == "radiosonde" or input == "ERA5_fg":
                continue
            an = np.load(output_dir / f"{input}_vwind_reconstructed_basedon_{REANALYSIS}_mapping.npy")
            print("Saving analysis departures for ", input, " based on ", REANALYSIS)
            np.save(output_dir / f"{input}_andep_vwind_reconstructed_basedon_{REANALYSIS}_mapping.npy",
                    radiosonde_reconstruction - an)
            del an

            if input == "ERA5" and "ERA5_fg" in RECONSTRUCT_DATA:
                fg = np.load(output_dir / f"ERA5_fg_vwind_reconstructed_basedon_{REANALYSIS}_mapping.npy")
                an = np.load(output_dir / f"ERA5_vwind_reconstructed_basedon_{REANALYSIS}_mapping.npy")
                print("Saving analysis increments for ", input, " based on ", REANALYSIS)
                np.save(output_dir / f"{input}_ai_vwind_reconstructed_basedon_{REANALYSIS}_mapping.npy", an - fg)
                del an
                print("Saving first guess departures for ", input, " based on ", REANALYSIS)
                np.save(output_dir / f"{input}_fgdep_vwind_reconstructed_basedon_{REANALYSIS}_mapping.npy",
                        radiosonde_reconstruction - fg)
                del fg
