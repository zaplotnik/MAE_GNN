#%%%
import argparse

parser = argparse.ArgumentParser(description="Run experiment with configurable parameters.")

parser.add_argument("--EXP_ID", type=str, required=True, help="Experiment identifier")
parser.add_argument("--REANALYSIS", type=str, required=True, help="Name of reanalysis dataset")
parser.add_argument("--do_training", action="store_true", help="Whether to run training")
parser.add_argument("--do_reconstruction", 
action="store_true", help="Whether to run reconstruction")
parser.add_argument("--do_bootstrapping", action="store_true", help="Whether to run bootstrapping")
parser.add_argument("--do_testing", action="store_true", help="Whether to run testing")
parser.add_argument("--device", type=int, choices=[0,1], default=0,
                    help="CUDA device index (0 or 1). If CUDA unavailable, falls back to CPU.")
parser.add_argument("--start_year", type=int, default=1979, help="Start year for data")
parser.add_argument("--end_year", type=int, default=2024, help="End year for data")
parser.add_argument("--frac", type=float, default=0.0, help="Fraction of observed stations to remove (bootstrapping only)")
parser.add_argument("--seed", type=int, default=None, help="Random seed for station removal (bootstrapping only)")
parser.add_argument("--ref_level", type=int, default=None, help="Level index (0-based) used to define observed stations and Voronoi weights (bootstrapping only)")
parser.add_argument("--indopac_amp", type=float, default=0.0, help="Amplitude of Gaussian boost of removal weights in the Indo-Pacific; 0 = no boost (bootstrapping only)")

args = parser.parse_args()

EXP_ID = args.EXP_ID
REANALYSIS = args.REANALYSIS
do_training = args.do_training
do_reconstruction = args.do_reconstruction
do_bootstrapping = args.do_bootstrapping
cuda_device = args.device
start_year = args.start_year
end_year = args.end_year
frac = args.frac
seed = args.seed
ref_level = args.ref_level
indopac_amp = args.indopac_amp

print(f"Running experiment {EXP_ID}")
print(f"Using reanalysis: {REANALYSIS}")
print(f"Do training: {do_training}")
print(f"Do reconstruction: {do_reconstruction}")
if do_bootstrapping:
    print(f"...with bootstrapping: {do_bootstrapping}, frac={frac}, seed={seed}, indopac_amp={indopac_amp}")
# your core logic here...

#%%
# do_training = False
# do_reconstruction = True
do_testing = False

if do_training:
    print("TRAINING")
elif do_reconstruction:
    print("RECONSTRUCTION")
elif do_testing:
    print("TESTING")
elif do_bootstrapping:
    print("BOOTSTRAPPING")

# base reanalysis for training or for providing weights for reconstruction
# REANALYSIS = "ERA5" # Options: "ERA5", "JRA55", "MERRA2", "NOAA_20CRv3"  
# EXP_ID = "v33"


# the radiosondes or reanalysis equivalent of observations as inputs to reconstruction
# RECONSTRUCT_DATA = ["radiosonde"]
# RECONSTRUCT_DATA = ["ERA5", "radiosonde"]
RECONSTRUCT_DATA = ["ERA5", "ERA5_fg", "JRA55", "JRA3Q", "MERRA2", "NOAA_20CRv3", "radiosonde"]
# RECONSTRUCT_DATA = ["ERA5", "ERA5_fg", "JRA55", "JRA3Q", "MERRA2", "NOAA_20CRv3", "radiosonde"]
# ["ERA5", "ERA5_fg", "JRA55", "JRA3Q", "MERRA2", "NOAA_20CRv3", "radiosonde"]

K_FINE = 12
K_COARSE = 12 
RES_RATIO = 4
N_SUBGRAPHS = 5 

BATCH_SIZE = 1
MIN_NUM_EPOCHS = 50
MAX_NUM_EPOCHS = 200

LOG = False
from pathlib import Path
BASE_PATH = Path("/shared/mari/zaplotnikz/masked_ae")
INPUTS = BASE_PATH / "inputs_vscaled_3d2"

OUTPUTS = BASE_PATH / "outputs"
CHECKPOINTS = BASE_PATH / "checkpoints"
WEIGHTS = BASE_PATH / "weights"
GRAPH = BASE_PATH / "graph"

# Ensure output directory exists
output_dir = OUTPUTS / f"{REANALYSIS}_{EXP_ID}"
output_dir.mkdir(parents=True, exist_ok=True)

# --- Early Stopping Parameters ---
patience = 10              # How many epochs to wait after last improvement
min_delta = 0.0001         # Minimum change to be considered an improvement
monitor_metric = 'val_loss' # We will monitor validation loss
mode = 'min'               # We want to minimize validation loss

# --- Initialize Early Stopping Tracking Variables ---
best_val_loss = float('inf') # Initialize with a very high value since we're minimizing loss
epochs_no_improve = 0
early_stop_triggered = False

use_amp = True # mixed precision training
use_gradient_clipping = True
use_compile = True

# choose cuda device
import torch
#torch._inductor.config.realize_opcount_threshold = 100
torch.cuda.empty_cache()

import pandas as pd
import numpy as np
from scipy.spatial import cKDTree
import matplotlib.pyplot as plt
import subgraphs
import time
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GATConv, LayerNorm
from sklearn.neighbors import BallTree
from torch.utils.data import Dataset
from torch_geometric.loader import DataLoader as GeoDataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch_geometric.utils import to_scipy_sparse_matrix, from_scipy_sparse_matrix
import scipy.sparse as sp
from torch.utils.checkpoint import checkpoint
from torch.amp import autocast, GradScaler
import importlib
torch.set_float32_matmul_precision('high')
from utilities import clean_state_dict

# -----------------------------
# CREATE or LOAD GRAPH EDGE INDEX
# -----------------------------
from subgraphs import build_multiscale_graph

# input reduced gaussian grid, needed for graph construction
grid_lats = np.load(INPUTS / "grid_lats.npy")
grid_lons = np.load(INPUTS / "grid_lons.npy")

if do_training:
    print("Graph properties")
    print("Short-edge connection: ", K_FINE)
    print("Long-edge connection: ", K_COARSE)
    print("Resolution ratio: ", RES_RATIO)
    print("Number of subgraphs: ", N_SUBGRAPHS)
    edge_index = build_multiscale_graph(grid_lats, grid_lons, \
                                        k_fine=K_FINE, k_coarse=K_COARSE, res_ratio=RES_RATIO, n_subgraphs=N_SUBGRAPHS)
    print("Graph construction finished.")
    if LOG: print("Edge index:",edge_index.shape)
    
    torch.save(edge_index, GRAPH / f"{EXP_ID}_edge_index.pt")
else:
    # Load edge_index from file
    edge_index = torch.load(GRAPH / f"{EXP_ID}_edge_index.pt")



# -----------------------------
# Prepare Input Features (Value, Lat, Lon, edges)
# -----------------------------

# Program
#%%
# load ERA5 data

grid_levels = np.load(INPUTS / "grid_levels.npy")
grid_lats = np.load(INPUTS / "grid_lats.npy")
grid_lons = np.load(INPUTS / "grid_lons.npy")

lat_tensor = torch.tensor(grid_lats/90., dtype=torch.float32)  # shape [N]
lon_tensor = torch.tensor(grid_lons/180.-1, dtype=torch.float32)  # shape [N]

mean_vwind = np.load(INPUTS / f"mean_vwind_3d_{REANALYSIS}.npy")
std_vwind = np.load(INPUTS / f"std_vwind_3d_{REANALYSIS}.npy")

# data for training and validation
# all files capture 1979-2024, but the real values are only:
# ERA5:  1979-2024
# JRA55: 1979-2023
# JRA3Q: 1979-2025
# NOAA:  1979-2015
# MERRA: 1980-2024
values_path = INPUTS / f"{REANALYSIS}_values_N80.npy" 

if REANALYSIS == "MERRA2":
    masks_path = INPUTS / "masks_MERRA2.npy"
    masks_orog_path = INPUTS / "masks_MERRA2_orog.npy"
elif REANALYSIS == "CESM2":
    masks_path = INPUTS / "masks_CESM2.npy"
    masks_orog_path = INPUTS / "masks_CESM2_orog.npy"
else:
    masks_path = INPUTS / "masks.npy"

nt0 = np.load(values_path, mmap_mode='r').shape[0]

# start_year = 1979
# end_year = 2023

MONTHS_PER_YEAR = 12
SAMPLES_PER_MONTH = 2  
LEVELS = 13            
samples_per_year = MONTHS_PER_YEAR * SAMPLES_PER_MONTH * LEVELS

start_idx = (start_year - 1979) * samples_per_year
end_idx = (end_year - 1979 + 1) * samples_per_year

nt = end_idx - start_idx

# Dataset splits
n_train = int(0.8 * nt)
n_val = int(0.13 * nt)
n_test = nt - n_train - n_val

train_idx = range(start_idx, start_idx + n_train)
val_idx = range(start_idx + n_train, start_idx + n_train + n_val)
test_idx = range(start_idx + n_train + n_val, end_idx)
full_idx = range(nt0)

from datasets import ReallyLazyGraphDataset

if REANALYSIS == "MERRA2" or REANALYSIS == "CESM2":
    # Load masks for MERRA2
    train_dataset = ReallyLazyGraphDataset(train_idx, values_path, lat_tensor, lon_tensor, masks_path, masks_orog_path)
    val_dataset = ReallyLazyGraphDataset(val_idx, values_path, lat_tensor, lon_tensor, masks_path, masks_orog_path)
    test_dataset = ReallyLazyGraphDataset(test_idx, values_path, lat_tensor, lon_tensor, masks_path, masks_orog_path)
    all_dataset = ReallyLazyGraphDataset(full_idx, values_path, lat_tensor, lon_tensor, masks_path, masks_orog_path)
else:
    train_dataset = ReallyLazyGraphDataset(train_idx, values_path, lat_tensor, lon_tensor, masks_path)
    val_dataset = ReallyLazyGraphDataset(val_idx, values_path, lat_tensor, lon_tensor, masks_path)
    test_dataset = ReallyLazyGraphDataset(test_idx, values_path, lat_tensor, lon_tensor, masks_path)
    all_dataset = ReallyLazyGraphDataset(full_idx, values_path, lat_tensor, lon_tensor, masks_path)

train_loader = GeoDataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                            num_workers=4, pin_memory=True, persistent_workers=True)
val_loader = GeoDataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=4, pin_memory=True, persistent_workers=True)
test_loader = GeoDataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=4, pin_memory=True, persistent_workers=True)
all_loader = GeoDataLoader(all_dataset, batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=4, pin_memory=True, persistent_workers=True)

scalers = {
    "ERA5_an_values.npy": "ERA5",
    "ERA5_fg_values.npy": "ERA5",
    "ERA5_values_N80.npy": "ERA5",
    "ERA6_an_values.npy": "ERA5",  # assuming ERA6 uses ERA5 stats
    "JRA3Q_an_values.npy": "JRA3Q",
    "JRA3Q_values_N80.npy": "JRA3Q",
    "MERRA2_an_values.npy": "MERRA2",
    "MERRA2_values_N80.npy": "MERRA2",
    "JRA55_an_values.npy": "JRA55",
    "JRA55_values_N80.npy": "JRA55",
    "NOAA_20CRv3_an_values.npy": "NOAA_20CRv3",
    "NOAA_20CRv3_values_N80.npy": "NOAA_20CRv3",
    "radiosonde_values.npy": "ERA5",
    "CESM2_an_values.npy": "CESM2",
    "CESM2_values_N80.npy": "CESM2",
}



#%%

free_mem = [torch.cuda.mem_get_info(i)[0] for i in range(torch.cuda.device_count())]
best_gpu = free_mem.index(max(free_mem))
device = torch.device(f"cuda:{cuda_device}" if torch.cuda.is_available() else "cpu")

print(device)

edge_index = edge_index.to(device)


HIDDEN_DIMS = [16, 16, 16, 16] # encoder order
LATENT_DIM = 16
HEADS = 4
GAT_DROPOUT = 0.05 #0.1
FEATURE_DROPOUT = 0.1 #0.2
LATENT_DROPOUT = 0 #0.1
LATENT_NOISE_STD = 0 #0.05

# model = UpgradedGraphAutoencoder_symmetric(in_dim=3, hidden_dim=64, num_layers=4, heads=1,log=False)
import models7
importlib.reload(models7)
model = models7.ProgressiveGraphAutoencoder(in_dim=3, encoder_hidden_dims=HIDDEN_DIMS, decoder_hidden_dims=HIDDEN_DIMS[::-1], latent_dim=LATENT_DIM, out_dim=1,\
                                        graph = edge_index, heads=HEADS, gat_dropout=GAT_DROPOUT, feature_dropout=FEATURE_DROPOUT, latent_dropout=LATENT_DROPOUT, latent_noise_std=LATENT_NOISE_STD, \
                                            preserve_details=True, use_residuals=True).to(device)

print(f"Training on {REANALYSIS} reanalysis data from {start_year} to {end_year}")
print("Hidden dimensions:", HIDDEN_DIMS)
print("Latent dimension:", LATENT_DIM)



if do_training:
    # -----------------------------
    # Training Loop
    # -----------------------------
    # Initialize optimiser
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    # Initializse scheduler
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=5,
        cooldown=2,
        min_lr=1e-6,
    )
    # Initialize GradScaler for AMP
    if use_amp: 
        scaler = GradScaler()

    print(f"Start training, version {EXP_ID}.")
    best_val_loss = float("inf")
    resume_from = None#CHECKPOINTS / "JRA55_v26_epoch_state_30.pt" # Path to resume from, if needed
    start_epoch = 0
    end_epoch = MAX_NUM_EPOCHS

    if resume_from:
        epoch_state = torch.load(resume_from, map_location=device)

        # Load the cleaned state_dict into your model
        model.load_state_dict(clean_state_dict(epoch_state['model_state_dict']))
        optimizer.load_state_dict(epoch_state['optimizer_state_dict'])
        scheduler.load_state_dict(epoch_state['scheduler_state_dict'])
        scaler.load_state_dict(epoch_state['scaler_state_dict'])
        start_epoch = epoch_state['epoch'] + 1
        print(f"Resumed from epoch {start_epoch}")

    if use_compile:
        model = torch.compile(model, mode='default')

    for epoch in range(start_epoch, end_epoch):
        # Clear cache before each epoch
        # torch.cuda.empty_cache()
        # torch.cuda.synchronize()
        
        if LOG:
            initial_allocated_gb = torch.cuda.memory_allocated() / (1024**3)
            initial_reserved_gb = torch.cuda.memory_reserved() / (1024**3) 
            print(f"GPU memory BEFORE training loop: Allocated={initial_allocated_gb:.2f} GB, Reserved={initial_reserved_gb:.2f} GB")


        start_time = time.time()
        model.train()
        train_loss = 0.0
        for i,batch in enumerate(train_loader):
            if LOG: print(f"Batch {i} - raw x shape: {batch.x.shape}")
            # Memory state before moving batch to device
            if LOG:
                current_allocated_gb = torch.cuda.memory_allocated() / (1024**3)
                current_reserved_gb = torch.cuda.memory_reserved() / (1024**3)
                print(f"  Before batch.to(device): Allocated={current_allocated_gb:.2f} GB, Reserved={current_reserved_gb:.2f} GB")


            batch = batch.to(device)
            # Memory state before moving batch to device
            if LOG:
                current_allocated_gb = torch.cuda.memory_allocated() / (1024**3)
                current_reserved_gb = torch.cuda.memory_reserved() / (1024**3)
                print(f"  Before batch.to(device): Allocated={current_allocated_gb:.2f} GB, Reserved={current_reserved_gb:.2f} GB")

                print(f"Batch {i} - x on device shape: {batch.x.shape}, Memory: {batch.x.element_size() * batch.x.numel() / (1024**2):.2f} MB")
                print(f"Batch {i} - mask on device shape: {batch.mask.shape}, Memory: {batch.mask.element_size() * batch.mask.numel() / (1024**2):.2f} MB")
            
            with autocast(device_type='cuda'):
                                
                # Apply the mask: only calculate loss for masked nodes (i.e. masked parts of input and output)
                if REANALYSIS == "MERRA2" or REANALYSIS == "CESM2":
                    # For MERRA2, we have a mask_orog mask
                    pred = model(batch.x, batch.mask, batch.mask_orog)
                    loss = F.mse_loss(pred[batch.mask & batch.mask_orog], batch.y[batch.mask & batch.mask_orog])
                else:
                    pred = model(batch.x, batch.mask)
                    loss = F.mse_loss(pred[batch.mask], batch.y[batch.mask])

            # Memory state after forward pass
            if LOG:
                current_allocated_gb = torch.cuda.memory_allocated() / (1024**3)
                current_reserved_gb = torch.cuda.memory_reserved() / (1024**3)
                print(f"  After forward pass: Allocated={current_allocated_gb:.2f} GB, Reserved={current_reserved_gb:.2f} GB")

            optimizer.zero_grad()
            if use_amp: 
                scaler.scale(loss).backward()
                if use_gradient_clipping: # Gradient clipping before step
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            

            # Memory state after backward pass and optimizer step
            if LOG:
                current_allocated_gb = torch.cuda.memory_allocated() / (1024**3)
                current_reserved_gb = torch.cuda.memory_reserved() / (1024**3)
                print(f"  After backward+step: Allocated={current_allocated_gb:.2f} GB, Reserved={current_reserved_gb:.2f} GB")


            train_loss += loss.item()

            # clean up
            del batch, pred, loss
            if i % 10 == 0:
                torch.cuda.empty_cache()

            # Memory state after empty_cache
            if LOG:
                current_allocated_gb = torch.cuda.memory_allocated() / (1024**3)
                current_reserved_gb = torch.cuda.memory_reserved() / (1024**3)
                print(f"  After empty_cache: Allocated={current_allocated_gb:.2f} GB, Reserved={current_reserved_gb:.2f} GB")

            # Add a break after a few batches to capture the pattern before OOM
            # if i >= 5: # Monitor first 6 batches (0 to 5)
            #     break

        train_loss /= len(train_loader)

        # Validation loss
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                
                if REANALYSIS == "MERRA2" or REANALYSIS == "CESM2":
                    # For MERRA2, we have a mask_orog mask
                    pred = model(batch.x,  batch.mask, batch.mask_orog)
                    loss = F.mse_loss(pred[batch.mask & batch.mask_orog], batch.y[batch.mask & batch.mask_orog])
                else:
                    pred = model(batch.x,  batch.mask)
                    loss = F.mse_loss(pred[batch.mask], batch.y[batch.mask])
                val_loss += loss.item()
        val_loss /= len(val_loader)

        # --- Early Stopping Logic ---
        if mode == 'min':
            if val_loss < best_val_loss - min_delta:
                best_val_loss = val_loss
                epochs_no_improve = 0
                # Save the "best" model found so far
                torch.save(model.state_dict(), WEIGHTS / f"{REANALYSIS}_best_model_{EXP_ID}.pt")
                print(f"  Validation loss improved! Saving best model. Best Loss: {best_val_loss:.4f}")
            else:
                epochs_no_improve += 1
                print(f"  Validation loss did not improve. Epochs without improvement: {epochs_no_improve}/{patience}")
        elif mode == 'max':
            pass 
            # For metrics like ACC where higher is better
            # if avg_val_accuracy > best_val_metric + min_delta: ...

        if epochs_no_improve >= patience and epoch >= MIN_NUM_EPOCHS:
            print(f"Early stopping triggered after {epoch+1} epochs. No improvement for {patience} consecutive epochs.")
            early_stop_triggered = True
            break # Exit the training loop

        # Save epoch state
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'scaler_state_dict': scaler.state_dict(),
            'val_loss': val_loss,
            'best_val_loss': best_val_loss,
            #'torch_rng_state': torch.random.get_rng_state(),
            #'torch_cuda_rng_state': torch.cuda.get_rng_state_all(),
        }, CHECKPOINTS / f"{REANALYSIS}_{EXP_ID}_epoch_state_{epoch}.pt")

        epoch_duration = time.time() - start_time

        # Step scheduler
        scheduler.step(val_loss)
        current_lr = scheduler.get_last_lr()[0]

        print(f"Epoch {epoch:02d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} "
        f"| LR: {current_lr:.2e} | Time: {epoch_duration:.2f}s")

    # --- After Training Loop ---
    if early_stop_triggered:
        print("Training concluded due to early stopping.")
    else:
        print("Training concluded after reaching maximum epochs.")
    

    # -----------------------------
    # Final Evaluation on Test Set
    # -----------------------------
    model.eval()
    test_loss = 0.0
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            
            if REANALYSIS == "MERRA2" or REANALYSIS == "CESM2":
                # For MERRA2, we have a mask_orog mask
                pred = model(batch.x, batch.mask, batch.mask_orog)
                loss = F.mse_loss(pred[batch.mask_orog], batch.y[batch.mask_orog])
            else:
                pred = model(batch.x, batch.mask)
                loss = F.mse_loss(pred, batch.y)
            
            test_loss += loss.item()
    test_loss /= len(test_loader)

    print(f"\nTest Loss: {test_loss:.4f}")


#%%
if do_reconstruction:
    # ---------------------------------
    # Reconstruction of reanalyses and raidosonde
    # ---------------------------------

    best_epoch_state = torch.load(WEIGHTS / f"{REANALYSIS}_best_model_{EXP_ID}.pt", map_location=device)  # use the latest or best
    model.load_state_dict(clean_state_dict(best_epoch_state))
    model.eval()

    tloss_array = np.zeros((len(RECONSTRUCT_DATA)))

    for (j,input) in enumerate(RECONSTRUCT_DATA):
        print(f"Reconstructing {input}")
        # real values from 1979-2022
        # reanalysis and radiosonde equivalents
        if input == "radiosonde":
            # filename = f"radiosonde_values_{REANALYSIS}.npy"
            filename = f"radiosonde_values.npy"
        elif input == "ERA5_fg":
            filename = "ERA5_fg_values.npy"
        else: 
            filename = f"{input}_an_values.npy"
        
        data_path = INPUTS / filename

        # Check if the input data needs rescaling based on reanalysis statistics
        if scalers[filename] != REANALYSIS:
            print(f"Rescaling {input} data from {scalers[filename]} statistics to {REANALYSIS} statistics." )
            # Load data with original scaling
            temp_data = np.load(data_path)
            
            # Get original scaler info
            orig_scaler = scalers[filename]
            
            orig_mean = np.load(INPUTS / f"mean_vwind_3d_{orig_scaler}.npy")
            orig_std = np.load(INPUTS / f"std_vwind_3d_{orig_scaler}.npy")
            descaled = np.zeros_like(temp_data)
            rescaled = np.zeros_like(temp_data)
            for i in range(LEVELS):
                descaled[i::LEVELS,:] = temp_data[i::LEVELS,:] * orig_std[i,:] + orig_mean[i,:]
                rescaled[i::LEVELS,:] = (descaled[i::LEVELS,:] - mean_vwind[i,:]) / std_vwind[i,:]
                

            # Save temporary rescaled file
            temp_filename = f"temp_{input}_from_{REANALYSIS}.npy"
            np.save(INPUTS / temp_filename, rescaled)
            print(f"Temporary rescaled data saved to {temp_filename}")
            temp_data_path = INPUTS / temp_filename
            data_path = INPUTS / temp_filename

        
        if REANALYSIS == "MERRA2" or REANALYSIS == "CESM2":
            dataset = ReallyLazyGraphDataset(full_idx, data_path, lat_tensor, lon_tensor, masks_path, masks_orog_path)
        else:
            dataset = ReallyLazyGraphDataset(full_idx, data_path, lat_tensor, lon_tensor, masks_path)

        # initialise reconstructed data
        reconstructed_data = np.zeros((nt, len(grid_lats)))
    
        n_dataset = len(dataset)
        tloss = 0.0
        with torch.no_grad():
            for (i,sample) in enumerate(dataset):
                if i % 1000 == 0:
                    print(i," / ", n_dataset)
                sample = sample.to(device)
                # prediction
                if REANALYSIS == "MERRA2" or REANALYSIS == "CESM2":
                    pred = model(sample.x, sample.mask, sample.mask_orog)
                    loss = F.mse_loss(pred[sample.mask_orog], sample.y[sample.mask_orog])
                else:   
                    pred = model(sample.x, sample.mask)
                    loss = F.mse_loss(pred, sample.y)
                
                vwind_reconstructed = pred.cpu().numpy() * std_vwind[i%LEVELS,:] + mean_vwind[i%LEVELS,:]
                reconstructed_data[i] = vwind_reconstructed
                # evaluation
                
                tloss += loss.item()
        tloss = tloss / n_dataset
        tloss_array[j] = tloss

        # postprocess the data
        reconstructed_data = reconstructed_data.reshape(\
            n_dataset//len(grid_levels), len(grid_levels), len(grid_lats))
        np.save(output_dir / f"{input}_vwind_reconstructed_basedon_{REANALYSIS}_mapping.npy", reconstructed_data)

        if scalers[filename] != REANALYSIS and os.path.exists(temp_data_path):
            os.remove(temp_data_path)
            print(f"Temporary file {temp_filename} removed.")

    # print reconstruction losses
    for (j,input) in enumerate(RECONSTRUCT_DATA):
        val = np.sqrt(tloss_array[j])
        print(f"{input} reconstruction RMSE from {REANALYSIS} reanalysis mapping: {val:.4f}")
    
    # save postprocessed fields
    print("saving postprocessed fields")
    if "radiosonde" in RECONSTRUCT_DATA:
        radiosonde_reconstruction = np.load(output_dir / f"radiosonde_vwind_reconstructed_basedon_{REANALYSIS}_mapping.npy")
        for input in RECONSTRUCT_DATA:
            if input == "radiosonde" or input == "ERA5_fg":
                continue
            reanalysis_an_vwind_reconstructed = np.load(output_dir / f"{input}_vwind_reconstructed_basedon_{REANALYSIS}_mapping.npy")
            reanalysis_andep_vwind_reconstructed = radiosonde_reconstruction - reanalysis_an_vwind_reconstructed
            print("Saving analysis departures for ", input, " based on ", REANALYSIS)
            np.save(output_dir / f"{input}_andep_vwind_reconstructed_basedon_{REANALYSIS}_mapping.npy", reanalysis_andep_vwind_reconstructed)
            del(reanalysis_andep_vwind_reconstructed)
            del(reanalysis_an_vwind_reconstructed)

            if  input =="ERA5" and "ERA5_fg" in RECONSTRUCT_DATA:
                reanalysis_fg_vwind_reconstructed = np.load(output_dir / f"ERA5_fg_vwind_reconstructed_basedon_{REANALYSIS}_mapping.npy")
                reanalysis_an_vwind_reconstructed = np.load(output_dir / f"ERA5_vwind_reconstructed_basedon_{REANALYSIS}_mapping.npy")

                reanalysis_ai_vwind_reconstructed = reanalysis_an_vwind_reconstructed - reanalysis_fg_vwind_reconstructed # analysis increments
                print("Saving analysis increments for ", input, " based on ", REANALYSIS)
                np.save(output_dir / f"{input}_ai_vwind_reconstructed_basedon_{REANALYSIS}_mapping.npy", reanalysis_ai_vwind_reconstructed)
                del(reanalysis_ai_vwind_reconstructed,reanalysis_an_vwind_reconstructed)
                
                reanalysis_fgdep_vwind_reconstructed = radiosonde_reconstruction - reanalysis_fg_vwind_reconstructed # first guess departures (O-B) 
                print("Saving first guess departures for ", input, " based on ", REANALYSIS)
                np.save(output_dir / f"{input}_fgdep_vwind_reconstructed_basedon_{REANALYSIS}_mapping.npy", reanalysis_fgdep_vwind_reconstructed)
                del(reanalysis_fgdep_vwind_reconstructed)
    
if do_bootstrapping:
    # ---------------------------------
    # Do bootstrapped reconstruction of reanalyses and raidosonde, only ERA5 and radiosonde here
    # ---------------------------------
    output_dir = OUTPUTS / f"{REANALYSIS}_{EXP_ID}_bootstrapped_frac{frac:.2f}_seed{seed}_reflevel{ref_level}"
    if indopac_amp > 0.0:
        output_dir = output_dir.with_name(output_dir.name + f"_indopac{indopac_amp:g}")
    output_dir.mkdir(parents=True, exist_ok=True)

    RECONSTRUCT_DATA = ["ERA5", "radiosonde"]

    best_epoch_state = torch.load(WEIGHTS / f"{REANALYSIS}_best_model_{EXP_ID}.pt", map_location=device)  # use the latest or best
    model.load_state_dict(clean_state_dict(best_epoch_state))
    model.eval()

    # --- Area-weighted station removal ---
    # Mask convention in masks.npy: True=unobserved (masked), False=observed.
    # For each time stamp at ref_level we find the observed stations (~700),
    # compute their spherical Voronoi cell areas, and accumulate.  The final
    # removal probability per station is its time-averaged cell area, which
    # accounts for both latitude-area shrinkage and non-uniform station density.

    if frac > 0.0:
        if ref_level is None:
            raise ValueError("--ref_level must be specified when --frac > 0")
        if ref_level < 0 or ref_level >= LEVELS:
            raise ValueError(f"--ref_level must be in [0, {LEVELS-1}], got {ref_level}")
        from scipy.spatial import SphericalVoronoi

        mask_memmap_full = np.load(masks_path, mmap_mode='r')                    # [nt0, N]
        level_rows = mask_memmap_full[ref_level::LEVELS, :].astype(bool)         # [n_times, N], True=unobserved
        n_times_ref, N_grid = level_rows.shape
        print(f"Bootstrap: ref_level={ref_level} ({int(grid_levels[ref_level])} hPa), "
              f"{n_times_ref} time stamps, {N_grid} grid points")

        weight_sum   = np.zeros(N_grid, dtype=np.float64)
        weight_count = np.zeros(N_grid, dtype=np.int32)

        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
        _snap_crs  = ccrs.PlateCarree()
        _snap_proj = ccrs.Orthographic(central_longitude=0, central_latitude=15)

        voronoi_plot_dir = output_dir / "voronoi_snapshots"
        voronoi_plot_dir.mkdir(parents=True, exist_ok=True)

        for t in range(n_times_ref):
            obs_idx = np.where(~level_rows[t])[0]        # observed: mask=False → ~False=True
            if len(obs_idx) < 4:
                continue

            lats_rad = np.radians(grid_lats[obs_idx])
            lons_rad = np.radians(grid_lons[obs_idx])
            pts = np.column_stack([
                np.cos(lats_rad) * np.cos(lons_rad),
                np.cos(lats_rad) * np.sin(lons_rad),
                np.sin(lats_rad),
            ])
            try:
                sv_t = SphericalVoronoi(pts, radius=1.0, center=np.zeros(3))
                sv_t.sort_vertices_of_regions()
                cell_areas = sv_t.calculate_areas()
            except Exception as e:
                print(f"  t={t}: SphericalVoronoi failed ({e}), skipping")
                continue

            weight_sum[obs_idx]   += cell_areas
            weight_count[obs_idx] += 1

            # Snapshot plot every 1000 time stamps
            if t % 1000 == 500:
                verts_lat = np.degrees(np.arcsin(np.clip(sv_t.vertices[:, 2], -1, 1)))
                verts_lon = np.degrees(np.arctan2(sv_t.vertices[:, 1], sv_t.vertices[:, 0]))
                area_norm = cell_areas / cell_areas.max()

                fig_s = plt.figure(figsize=(16, 8))
                ax_s = fig_s.add_subplot(1, 1, 1, projection=_snap_proj)
                ax_s.add_feature(cfeature.COASTLINE, linewidth=0.5, color='gray')
                ax_s.set_global()

                # Decode t → year / month / synoptic hour
                _snap_year  = 1979 + t // (MONTHS_PER_YEAR * SAMPLES_PER_MONTH)
                _snap_month = (t % (MONTHS_PER_YEAR * SAMPLES_PER_MONTH)) // SAMPLES_PER_MONTH + 1
                _snap_utc   = '00 UTC' if t % SAMPLES_PER_MONTH == 0 else '12 UTC'
                _snap_label = f"{_snap_year}-{_snap_month:02d}  {_snap_utc}"

                for i_r, region in enumerate(sv_t.regions):
                    if len(region) < 3:
                        continue
                    vlon = verts_lon[region]
                    vlat = verts_lat[region]
                    # Wrap vertices so none jump more than 180° from the cell mean,
                    # allowing dateline-crossing cells to be filled correctly.
                    vlon_w = vlon.copy()
                    mean_lon = np.mean(vlon_w)
                    vlon_w[vlon_w - mean_lon >  180] -= 360
                    vlon_w[vlon_w - mean_lon < -180] += 360
                    # Cells that enclose a geographic pole have vertices spread
                    # across all longitudes; even after wrapping the range stays
                    # near 360° and the polygon covers the whole map.  Skip them.
                    if vlon_w.max() - vlon_w.min() > 270:
                        continue
                    vlon_c = np.append(vlon_w, vlon_w[0])
                    vlat_c = np.append(vlat,   vlat[0])
                    color  = plt.cm.YlOrRd(area_norm[i_r])
                    ax_s.fill(vlon_c, vlat_c, color=color, alpha=0.6,
                              transform=_snap_crs, zorder=1)
                    ax_s.plot(vlon_c, vlat_c, 'k-', lw=0.2, alpha=0.4,
                              transform=_snap_crs, zorder=2)

                ax_s.scatter(grid_lons[obs_idx], grid_lats[obs_idx],
                             s=6, c='k', zorder=5, transform=_snap_crs)

                ax_s.set_title(
                    f"Voronoi  {_snap_label}  |  ref_level={ref_level} ({int(grid_levels[ref_level])} hPa)"
                    f"  |  {len(obs_idx)} stations"
                )
                snap_path = voronoi_plot_dir / (
                    f"voronoi_{_snap_year}_{_snap_month:02d}_{_snap_utc.replace(' ', '')}"
                    f"_lev{ref_level}.png"
                )
                fig_s.savefig(snap_path, dpi=120, bbox_inches='tight')
                plt.close(fig_s)
                print(f"  {_snap_label}: {len(obs_idx)} stations, snapshot → {snap_path.name}")

        # Time-averaged weights: only ever-observed stations are candidates
        ever_observed  = weight_count > 0
        station_indices = np.where(ever_observed)[0]
        area_weights   = weight_sum[ever_observed] / weight_count[ever_observed]
        area_weights  /= area_weights.sum()

        # Indo-Pacific boost: multiply weights by 1 + A*G, with G an anisotropic
        # Gaussian in (lat, lon) centred on the Maritime Continent.
        INDOPAC_LAT0, INDOPAC_LON0 = 0.0, 110.0      # centre [deg]
        INDOPAC_SIG_LAT, INDOPAC_SIG_LON = 20.0, 60.0  # e-folding widths [deg]

        def indopac_gaussian(lat, lon):
            dlon = (lon - INDOPAC_LON0 + 180.0) % 360.0 - 180.0   # wrap to [-180, 180)
            return np.exp(-0.5 * ((lat - INDOPAC_LAT0) / INDOPAC_SIG_LAT) ** 2
                          - 0.5 * (dlon / INDOPAC_SIG_LON) ** 2)

        area_only_weights = area_weights.copy()
        if indopac_amp > 0.0:
            g_st = indopac_gaussian(grid_lats[station_indices], grid_lons[station_indices])
            area_weights  = area_weights * (1.0 + indopac_amp * g_st)
            area_weights /= area_weights.sum()

        n_remove = int(frac * len(station_indices))
        rng = np.random.default_rng(seed)
        removed_local   = rng.choice(len(station_indices), size=n_remove, replace=False, p=area_weights)
        removed_indices = torch.tensor(station_indices[removed_local], dtype=torch.long, device=device)
        print(f"Bootstrap: {len(station_indices)} unique observed stations across all times, "
              f"removing {n_remove} (frac={frac}, seed={seed})")

        # --- Summary plot: kept vs removed, marker size ∝ time-averaged Voronoi area ---
        kept_mask_bool = np.ones(len(station_indices), dtype=bool)
        kept_mask_bool[removed_local] = False

        fig_sum = plt.figure(figsize=(18, 9))
        ax_sum = fig_sum.add_subplot(1, 1, 1, projection=ccrs.Robinson())
        ax_sum.add_feature(cfeature.COASTLINE, linewidth=0.5, color='gray')
        ax_sum.set_global()

        klon = grid_lons[station_indices[kept_mask_bool]]
        klat = grid_lats[station_indices[kept_mask_bool]]
        rlon = grid_lons[station_indices[removed_local]]
        rlat = grid_lats[station_indices[removed_local]]
        scatter_kw = dict(s=20, zorder=5, linewidths=0.3, edgecolors='k', transform=_snap_crs)
        ax_sum.scatter(klon, klat, color='#4575b4',
                       label=f'Kept ({kept_mask_bool.sum()})', **scatter_kw)
        ax_sum.scatter(rlon, rlat, color='#d73027',
                       label=f'Removed ({n_remove})', **scatter_kw)
        ax_sum.legend(loc='lower left', fontsize=10, title='Status')
        ax_sum.set_title(
            f"Removal of observed points  |  ref_level={ref_level} "
            f"({int(grid_levels[ref_level])} hPa)  |  frac={frac}\n"
            f"{n_remove} removed / {len(station_indices)} total  "
        )
        plot_path = output_dir / f"bootstrap_stations_frac{frac:.2f}_seed{seed}_lev{ref_level}.png"
        fig_sum.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close(fig_sum)
        print(f"Summary plot saved → {plot_path}")

        # --- Comparison at one time slot: full / area-weighted / Indo-Pacific-weighted removal ---
        if indopac_amp > 0.0:
            # Same seed for both draws so they differ only through the weights
            removed_area_local = np.random.default_rng(seed).choice(
                len(station_indices), size=n_remove, replace=False, p=area_only_weights)

            SNAP_YEAR, SNAP_MONTH, SNAP_HOUR_IDX = 2000, 1, 0   # 0 = 00 UTC, 1 = 12 UTC
            t_snap = ((SNAP_YEAR - 1979) * MONTHS_PER_YEAR + SNAP_MONTH - 1) * SAMPLES_PER_MONTH + SNAP_HOUR_IDX
            obs_snap = np.where(~level_rows[t_snap])[0]
            snap_label = f"{SNAP_YEAR}-{SNAP_MONTH:02d}  {'00 UTC' if SNAP_HOUR_IDX == 0 else '12 UTC'}"

            fig_cmp = plt.figure(figsize=(16, 24))
            kept_kw    = dict(s=20, zorder=5, linewidths=0.3, edgecolors='k', color='#4575b4', transform=_snap_crs)
            removed_kw = dict(s=20, zorder=4, linewidths=0.3, edgecolors='k', color='#d73027', alpha=0.15,
                              transform=_snap_crs)

            panels = [
                ("All observations", None),
                ("Area-weighted removal", removed_area_local),
                (f"Area-weighted removal with Indo-Pacific boost (A={indopac_amp:g})", removed_local),
            ]
            for i_p, (name, rem_local) in enumerate(panels):
                ax_c = fig_cmp.add_subplot(3, 1, i_p + 1, projection=ccrs.Robinson())
                ax_c.add_feature(cfeature.COASTLINE, linewidth=0.5, color='gray')
                ax_c.set_global()

                if rem_local is None:
                    ax_c.scatter(grid_lons[obs_snap], grid_lats[obs_snap],
                                 label=f'Observed ({len(obs_snap)})', **kept_kw)
                    ax_c.set_title(f"(a) {name}  |  {snap_label}  |  ref_level={ref_level} "
                                   f"({int(grid_levels[ref_level])} hPa)")
                else:
                    rem_snap = np.isin(obs_snap, station_indices[rem_local])
                    ax_c.scatter(grid_lons[obs_snap[~rem_snap]], grid_lats[obs_snap[~rem_snap]],
                                 label=f'Kept ({(~rem_snap).sum()})', **kept_kw)
                    ax_c.scatter(grid_lons[obs_snap[rem_snap]], grid_lats[obs_snap[rem_snap]],
                                 label=f'Removed ({rem_snap.sum()})', **removed_kw)
                    ax_c.set_title(f"({'abc'[i_p]}) {name}  |  frac={frac}\n"
                                   f"{rem_snap.sum()} removed / {len(obs_snap)} observed at {snap_label}")
                    if rem_local is removed_local:
                        glon, glat = np.meshgrid(np.linspace(-180, 180, 361), np.linspace(-90, 90, 181))
                        ax_c.contour(glon, glat, indopac_gaussian(glat, glon), levels=[np.exp(-0.5)],
                                     colors='k', linestyles='--', linewidths=0.8, transform=_snap_crs)
                ax_c.legend(loc='lower left', fontsize=10, title='Status')

            cmp_path = output_dir / (f"bootstrap_indopac_comparison_frac{frac:.2f}_seed{seed}"
                                     f"_amp{indopac_amp:g}_lev{ref_level}.png")
            fig_cmp.savefig(cmp_path, dpi=150, bbox_inches='tight')
            plt.close(fig_cmp)
            print(f"Indo-Pacific comparison plot saved → {cmp_path}")

    else:
        removed_indices = None


#%%
    tloss_array = np.zeros((len(RECONSTRUCT_DATA)))

    for (j,input) in enumerate(RECONSTRUCT_DATA):
        print(f"Reconstructing {input}")
        # real values from 1979-2022
        # reanalysis and radiosonde equivalents
        if input == "radiosonde":
            # filename = f"radiosonde_values_{REANALYSIS}.npy"
            filename = f"radiosonde_values.npy"
        elif input == "ERA5_fg":
            filename = "ERA5_fg_values.npy"
        else: 
            filename = f"{input}_an_values.npy"
        
        data_path = INPUTS / filename

        # Check if the input data needs rescaling based on reanalysis statistics
        if scalers[filename] != REANALYSIS:
            print(f"Rescaling {input} data from {scalers[filename]} statistics to {REANALYSIS} statistics." )
            # Load data with original scaling
            temp_data = np.load(data_path)
            
            # Get original scaler info
            orig_scaler = scalers[filename]
            
            orig_mean = np.load(INPUTS / f"mean_vwind_3d_{orig_scaler}.npy")
            orig_std = np.load(INPUTS / f"std_vwind_3d_{orig_scaler}.npy")
            descaled = np.zeros_like(temp_data)
            rescaled = np.zeros_like(temp_data)
            for i in range(LEVELS):
                descaled[i::LEVELS,:] = temp_data[i::LEVELS,:] * orig_std[i,:] + orig_mean[i,:]
                rescaled[i::LEVELS,:] = (descaled[i::LEVELS,:] - mean_vwind[i,:]) / std_vwind[i,:]
                

            # Save temporary rescaled file
            temp_filename = f"temp_{input}_from_{REANALYSIS}.npy"
            np.save(INPUTS / temp_filename, rescaled)
            print(f"Temporary rescaled data saved to {temp_filename}")
            temp_data_path = INPUTS / temp_filename
            data_path = INPUTS / temp_filename

        
        if REANALYSIS == "MERRA2" or REANALYSIS == "CESM2":
            dataset = ReallyLazyGraphDataset(full_idx, data_path, lat_tensor, lon_tensor, masks_path, masks_orog_path)
        else:
            dataset = ReallyLazyGraphDataset(full_idx, data_path, lat_tensor, lon_tensor, masks_path)

        # initialise reconstructed data
        reconstructed_data = np.zeros((nt, len(grid_lats)))
    
        n_dataset = len(dataset)
        tloss = 0.0
        with torch.no_grad():
            for (i,sample) in enumerate(dataset):
                if i % 1000 == 0:
                    print(i," / ", n_dataset)
                sample = sample.to(device)
                if removed_indices is not None:
                    sample.mask = sample.mask.clone()
                    sample.mask[removed_indices] = True   # True=unobserved: removes station from input
                # prediction
                if REANALYSIS == "MERRA2" or REANALYSIS == "CESM2":
                    pred = model(sample.x, sample.mask, sample.mask_orog)
                    loss = F.mse_loss(pred[sample.mask_orog], sample.y[sample.mask_orog])
                else:   
                    pred = model(sample.x, sample.mask)
                    loss = F.mse_loss(pred, sample.y)
                
                vwind_reconstructed = pred.cpu().numpy() * std_vwind[i%LEVELS,:] + mean_vwind[i%LEVELS,:]
                reconstructed_data[i] = vwind_reconstructed
                # evaluation
                
                tloss += loss.item()
        tloss = tloss / n_dataset
        tloss_array[j] = tloss

        # postprocess the data
        reconstructed_data = reconstructed_data.reshape(\
            n_dataset//len(grid_levels), len(grid_levels), len(grid_lats))
        np.save(output_dir / f"{input}_vwind_reconstructed_basedon_{REANALYSIS}_mapping.npy", reconstructed_data)

        if scalers[filename] != REANALYSIS and os.path.exists(temp_data_path):
            os.remove(temp_data_path)
            print(f"Temporary file {temp_filename} removed.")

    # print reconstruction losses
    for (j,input) in enumerate(RECONSTRUCT_DATA):
        val = np.sqrt(tloss_array[j])
        print(f"{input} reconstruction RMSE from {REANALYSIS} reanalysis mapping: {val:.4f}")
    
    # save postprocessed fields
    print("saving postprocessed fields")
    if "radiosonde" in RECONSTRUCT_DATA:
        radiosonde_reconstruction = np.load(output_dir / f"radiosonde_vwind_reconstructed_basedon_{REANALYSIS}_mapping.npy")
        for input in RECONSTRUCT_DATA:
            if input == "radiosonde" or input == "ERA5_fg":
                continue
            reanalysis_an_vwind_reconstructed = np.load(output_dir / f"{input}_vwind_reconstructed_basedon_{REANALYSIS}_mapping.npy")
            reanalysis_andep_vwind_reconstructed = radiosonde_reconstruction - reanalysis_an_vwind_reconstructed
            print("Saving analysis departures for ", input, " based on ", REANALYSIS)
            np.save(output_dir / f"{input}_andep_vwind_reconstructed_basedon_{REANALYSIS}_mapping.npy", reanalysis_andep_vwind_reconstructed)
            del(reanalysis_andep_vwind_reconstructed)
            del(reanalysis_an_vwind_reconstructed)

            if  input =="ERA5" and "ERA5_fg" in RECONSTRUCT_DATA:
                reanalysis_fg_vwind_reconstructed = np.load(output_dir / f"ERA5_fg_vwind_reconstructed_basedon_{REANALYSIS}_mapping.npy")
                reanalysis_an_vwind_reconstructed = np.load(output_dir / f"ERA5_vwind_reconstructed_basedon_{REANALYSIS}_mapping.npy")

                reanalysis_ai_vwind_reconstructed = reanalysis_an_vwind_reconstructed - reanalysis_fg_vwind_reconstructed # analysis increments
                print("Saving analysis increments for ", input, " based on ", REANALYSIS)
                np.save(output_dir / f"{input}_ai_vwind_reconstructed_basedon_{REANALYSIS}_mapping.npy", reanalysis_ai_vwind_reconstructed)
                del(reanalysis_ai_vwind_reconstructed,reanalysis_an_vwind_reconstructed)
                
                reanalysis_fgdep_vwind_reconstructed = radiosonde_reconstruction - reanalysis_fg_vwind_reconstructed # first guess departures (O-B) 
                print("Saving first guess departures for ", input, " based on ", REANALYSIS)
                np.save(output_dir / f"{input}_fgdep_vwind_reconstructed_basedon_{REANALYSIS}_mapping.npy", reanalysis_fgdep_vwind_reconstructed)
                del(reanalysis_fgdep_vwind_reconstructed)

if do_testing:

    reconstruct = "ERA5" # Options: "radiosonde", "ERA5_fg", "ERA5", "JRA55", "JRA3Q", "MERRA2", "NOAA_20CRv3"
    print(f"Testing on {reconstruct} data")

    # Create figures directory
    figures_dir = Path("figs") / f"{reconstruct}_reconstructfrom_{REANALYSIS}_{EXP_ID}"
    figures_dir.mkdir(parents=True, exist_ok=True)
    print(f"Figures will be saved to: {figures_dir}")

    best_epoch_state = torch.load(WEIGHTS / f"{REANALYSIS}_best_model_{EXP_ID}.pt", map_location=device)  # use the latest or best
    model.load_state_dict(clean_state_dict(best_epoch_state))
    model.eval()

    

    if reconstruct == "radiosonde":
            data_path = INPUTS / f"radiosonde_values_{REANALYSIS}.npy" 
    elif reconstruct == "ERA5_fg":
        data_path = INPUTS / "ERA5_fg_values.npy"
    else: 
        data_path = INPUTS / f"{reconstruct}_an_values.npy"
    
    if REANALYSIS == "MERRA2" or REANALYSIS == "CESM2":
        dataset = ReallyLazyGraphDataset(full_idx, data_path, lat_tensor, lon_tensor, masks_path, masks_orog_path)
    else:
        dataset = ReallyLazyGraphDataset(full_idx, data_path, lat_tensor, lon_tensor, masks_path)


    # pick indices from test set
    # reconstruct for January 1980
    year = 2024
    month = 1
    start_idx = (year - 1979) * samples_per_year + (month - 1) * SAMPLES_PER_MONTH * LEVELS
    end_idx =   (year - 1979) * samples_per_year + month * SAMPLES_PER_MONTH * LEVELS
    print("start idx:", start_idx) 
    print("end idx:", end_idx)

    for test_num in range(start_idx,end_idx):
        
        level = int(grid_levels[test_num%LEVELS])
        time0012 = ((test_num%(LEVELS*SAMPLES_PER_MONTH))//LEVELS)*12
        print("Test sample: ", test_num)
        print("year: ", year, " month: ", month, " time: ", time0012)
        print("level: ", level)
        # ERA5
        # Choose an example from your dataset (e.g. test set)
        sample = dataset[test_num] 
        sample = sample.to(device)
        
        with torch.no_grad():
            # prediction
            if REANALYSIS == "MERRA2" or REANALYSIS == "CESM2":
                pred = model(sample.x, sample.mask, sample.mask_orog)
                loss = F.mse_loss(pred[sample.mask_orog], sample.y[sample.mask_orog])
            else:   
                pred = model(sample.x, sample.mask)
                loss = F.mse_loss(pred, sample.y)
                vwind_reconstructed = pred.cpu().numpy() * std_vwind[test_num%LEVELS,:] + mean_vwind[test_num%LEVELS,:]
                vwind_original = ((all_dataset[test_num]).x[:, 0] * std_vwind[test_num%LEVELS,:] + mean_vwind[test_num%LEVELS,:]).cpu().numpy()
                
            print("Reconstruction RMSE: ",(vwind_reconstructed-vwind_original).std())


        unique_indices = (sample.mask.cpu().numpy() == False)
        obs_lons = grid_lons[unique_indices]
        obs_lats = grid_lats[unique_indices]

        from utilities import interpolate_with_periodic_longitude_1d
        import matplotlib.pyplot as plt
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature

        target_lats = np.arange(-90, 91, 1.0)  # Regular latitude grid
        target_lons = np.arange(0, 360.1, 1.0)
        original_int = interpolate_with_periodic_longitude_1d(grid_lats,grid_lons,vwind_original,target_lats,target_lons)
        reconstructed_int = interpolate_with_periodic_longitude_1d(grid_lats,grid_lons,vwind_reconstructed,target_lats,target_lons)
        # reconstructed_int_rad = interpolate_with_periodic_longitude_1d(grid_lats,grid_lons,vwind_reconstructed_rad[0],target_lats,target_lons)


        fig = plt.figure(1, figsize=(12, 6))
        ax = fig.add_subplot(1, 1, 1, projection=ccrs.Robinson(central_longitude=0))
        p1 = ax.contourf(target_lons, target_lats, original_int, levels=np.arange(-12., 12.01, 2.), cmap='BrBG', extend='both', transform=ccrs.PlateCarree())
        cbar=fig.colorbar(p1, label='m/s', ax=ax, orientation='vertical', pad=0.05,shrink=0.8)
        cbar.ax.tick_params(labelsize=16)
        cbar.ax.set_ylabel('m/s', fontsize=16)
        ax.scatter(obs_lons, obs_lats, c='k', marker='o', s=7, label='Observations', transform=ccrs.PlateCarree())
        
        ax.add_feature(cfeature.LAND, edgecolor='black')
        ax.add_feature(cfeature.COASTLINE)
        ax.set_global() # This sets the extent to cover the whole globe
        # ax.set_extent([-180, 180, -90, 90], crs=ccrs.PlateCarree())
        ax.set_xlabel('Longitude')
        ax.set_ylabel('Latitude')
        ax.set_title(f'{level} hPa Meridional Wind - {REANALYSIS} original')
        fig.tight_layout()
        fig.savefig(figures_dir / f"{year}_{month}_{time0012:02d}_{level}_original.png", dpi=300)
        fig.clf()
        plt.close(fig)
        np.save(f"/shared/mari/zaplotnikz/masked_ae/figs_{REANALYSIS}/original_{test_num}.npy", original_int)

        fig = plt.figure(2, figsize=(12, 6))
        ax = fig.add_subplot(1, 1, 1, projection=ccrs.Robinson())
        # p1 = ax.tricontourf(grid_lons, grid_lats, vwind_reconstructed[0], levels=np.arange(-12., 12.01, 2.), cmap='BrBG',extend='both', transform=ccrs.PlateCarree())
        p1 = ax.contourf(target_lons, target_lats, reconstructed_int, levels=np.arange(-12., 12.01, 2.), cmap='BrBG',extend='both', transform=ccrs.PlateCarree())
        cbar=fig.colorbar(p1, label='m/s', ax=ax, orientation='vertical', pad=0.05,shrink=0.8)
        cbar.ax.tick_params(labelsize=16)
        cbar.ax.set_ylabel('m/s', fontsize=16)
        ax.scatter(obs_lons, obs_lats,c='k', marker='o', s=7, label='Observations', transform=ccrs.PlateCarree())
        # ax.scatter(obs_lons[0], obs_lats[0], c='r', marker='o', s=7, label='Observations', transform=ccrs.PlateCarree())
        ax.add_feature(cfeature.LAND, edgecolor='black')
        ax.add_feature(cfeature.COASTLINE)
        ax.set_global() # This sets the extent to cover the whole globe
        ax.set_xlabel('Longitude')
        ax.set_ylabel('Latitude')
        ax.set_title(f'{level} hPa Meridional Wind - reconstructed from {REANALYSIS} points')
        fig.tight_layout()
        fig.savefig(figures_dir / f"{year}_{month}_{time0012:02d}_{level}_reconstructed2.png", dpi=300)
        fig.clf()
        plt.close(fig)
