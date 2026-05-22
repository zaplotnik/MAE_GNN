#%%
do_training = False
do_radiosonde_reconstruction = True
EXP_ID = "v10"
REANALYSIS = "ERA5"

use_amp = True # mixed precision training
use_gradient_clipping = True
use_compile = True


K_FINE = 12
K_COARSE = 12 
RES_RATIO = 4
N_SUBGRAPHS = 5 

BATCH_SIZE = 16
NUM_EPOCHS = 200
LOG = False

from pathlib import Path
BASE_PATH = Path("/shared/mari/zaplotnikz/masked_ae")
DATA = BASE_PATH / "inputs"
CHECKPOINTS = BASE_PATH / "checkpoints"
WEIGHTS = BASE_PATH / "weights"
GRAPH = BASE_PATH / "graph"

import torch
torch.cuda.empty_cache()
import pandas as pd
import numpy as np
from scipy.spatial import cKDTree
import matplotlib.pyplot as plt
import time
import os
import numpy as np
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
from torch.amp import autocast, GradScaler
torch.set_float32_matmul_precision('high')

# --- Early Stopping Parameters ---
patience = 10              # How many epochs to wait after last improvement
min_delta = 0.0001         # Minimum change to be considered an improvement
monitor_metric = 'val_loss' # We will monitor validation loss
mode = 'min'               # We want to minimize validation loss

# --- Initialize Early Stopping Tracking Variables ---
best_val_loss = float('inf') # Initialize with a very high value since we're minimizing loss
epochs_no_improve = 0
early_stop_triggered = False

# -----------------------------
# CREATE or LOAD GRAPH EDGE INDEX
# -----------------------------
from subgraphs import build_multiscale_graph

# input reduced gaussian grid, needed for graph construction
grid_lats = np.load(DATA / "grid_lats.npy")
grid_lons = np.load(DATA / "grid_lons.npy")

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
from datasets import ReallyLazyGraphDataset

# grid data
grid_levels = np.load(DATA / "grid_levels.npy")
mean_vwind = np.load(DATA / "mean_vwind.npy")
std_vwind = np.load(DATA / "std_vwind.npy")
grid_lats = np.load(DATA / "grid_lats.npy")
grid_lons = np.load(DATA / "grid_lons.npy")
lat_tensor = torch.tensor(grid_lats/90., dtype=torch.float32)  # shape [N]
lon_tensor = torch.tensor(grid_lons/180.-1, dtype=torch.float32)  # shape [N]

# training data
values_path = DATA / "ERA5_values_N80.npy"
masks_path =  DATA / "masks.npy"

# reconstruction data
radiosonde_path = DATA / "radiosonde_values.npy"
era5_an_path =   DATA / "ERA5_an_values.npy"
era5_fg_path =   DATA / "ERA5_fg_values.npy"
jra55_an_path =  DATA / "JRA55_an_values.npy"
merra2_an_path = DATA / "MERRA2_an_values.npy"
noaa_crv3_an_path = DATA /"NOAA_20CRv3_an_values.npy"

num_months = np.load(values_path, mmap_mode='r').shape[0]

# Dataset splits
n_train = int(0.8 * num_months)
n_val = int(0.13 * num_months)
n_test = num_months - n_train - n_val

train_idx = range(0, n_train)
val_idx = range(n_train, n_train + n_val)
test_idx = range(n_train + n_val, num_months)
full_idx = range(num_months)

train_dataset = ReallyLazyGraphDataset(train_idx, values_path, lat_tensor, lon_tensor, masks_path)
val_dataset = ReallyLazyGraphDataset(val_idx, values_path, lat_tensor, lon_tensor, masks_path)
test_dataset = ReallyLazyGraphDataset(test_idx, values_path, lat_tensor, lon_tensor, masks_path)
all_dataset = ReallyLazyGraphDataset(full_idx, values_path, lat_tensor, lon_tensor, masks_path)

era5_an_dataset = ReallyLazyGraphDataset(full_idx, era5_an_path, lat_tensor, lon_tensor, masks_path)
era5_fg_dataset = ReallyLazyGraphDataset(full_idx, era5_fg_path, lat_tensor, lon_tensor, masks_path)
merra2_an_dataset = ReallyLazyGraphDataset(full_idx, merra2_an_path, lat_tensor, lon_tensor, masks_path)
jra55_an_dataset = ReallyLazyGraphDataset(full_idx, jra55_an_path, lat_tensor, lon_tensor, masks_path)
noaa_crv3_an_dataset = ReallyLazyGraphDataset(full_idx, noaa_crv3_an_path, lat_tensor, lon_tensor, masks_path)
radiosonde_dataset = ReallyLazyGraphDataset(full_idx, radiosonde_path, lat_tensor, lon_tensor, masks_path)

train_loader = GeoDataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                             num_workers=4, pin_memory=True, persistent_workers=True)
val_loader = GeoDataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                           num_workers=4, pin_memory=True, persistent_workers=True)
test_loader = GeoDataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=4, pin_memory=True, persistent_workers=True)
all_loader = GeoDataLoader(all_dataset, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=4, pin_memory=True, persistent_workers=True)
radiosonde_loader = GeoDataLoader(radiosonde_dataset, batch_size=BATCH_SIZE, shuffle=False,
                                  num_workers=4, pin_memory=True, persistent_workers=True)
era5_an_loader = GeoDataLoader(era5_an_dataset, batch_size=BATCH_SIZE, shuffle=False,
                               num_workers=4, pin_memory=True, persistent_workers=True)
era5_fg_loader = GeoDataLoader(era5_fg_dataset, batch_size=BATCH_SIZE, shuffle=False,
                               num_workers=4, pin_memory=True, persistent_workers=True)
merra2_an_loader = GeoDataLoader(merra2_an_dataset, batch_size=BATCH_SIZE, shuffle=False,
                                  num_workers=4, pin_memory=True, persistent_workers=True)
jra55_an_loader = GeoDataLoader(jra55_an_dataset, batch_size=BATCH_SIZE, shuffle=False,
                                 num_workers=4, pin_memory=True, persistent_workers=True)
noaa_crv3_an_loader = GeoDataLoader(noaa_crv3_an_dataset, batch_size=BATCH_SIZE, shuffle=False,
                                     num_workers=4, pin_memory=True, persistent_workers=True)

free_mem = [torch.cuda.mem_get_info(i)[0] for i in range(torch.cuda.device_count())]
best_gpu = free_mem.index(max(free_mem))
device = torch.device(f"cuda:{best_gpu}" if torch.cuda.is_available() else "cpu")
print(device)

HIDDEN_DIMS = [32, 32, 32] # encoder order
LATENT_DIM = 32
HEADS = 4
GAT_DROPOUT = 0.1
FEATURE_DROPOUT = 0.2
LATENT_DROPOUT = 0.1
LATENT_NOISE_STD = 0.05


# model = UpgradedGraphAutoencoder_symmetric(in_dim=3, hidden_dim=64, num_layers=4, heads=1)

import models7
importlib.reload(models7)
model = models7.ProgressiveMaskedGraphAutoencoder(in_dim=3, encoder_hidden_dims=HIDDEN_DIMS, decoder_hidden_dims=HIDDEN_DIMS[::-1], latent_dim=LATENT_DIM, out_dim=1,\
                                        graph = edge_index, heads=HEADS, gat_dropout=GAT_DROPOUT, feature_dropout=FEATURE_DROPOUT, latent_dropout=LATENT_DROPOUT, latent_noise_std=LATENT_NOISE_STD, \
                                            preserve_details=True, use_residuals=True).to(device)

model = model.to(device)
edge_index = edge_index.to(device)



if do_training:
    # -----------------------------
    # Training Loop
    # -----------------------------
    # Initialize optimiser
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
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

    print("Start training.")
    best_val_loss = float("inf")
    resume_from = None # CHECKPOINTS / f"{EXP_ID}_epoch_state_24.pt
    start_epoch = 0
    end_epoch = NUM_EPOCHS

    if resume_from:
        epoch_state = torch.load(resume_from)
        model.load_state_dict(epoch_state['model_state_dict'])
        optimizer.load_state_dict(epoch_state['optimizer_state_dict'])
        scheduler.load_state_dict(epoch_state['scheduler_state_dict'])
        scaler.load_state_dict(epoch_state['scaler_state_dict'])
        start_epoch = epoch_state['epoch'] + 1
        print(f"Resumed from epoch {start_epoch}")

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
                print(f"Batch {i} - edge_index on device shape: {batch.edge_index.shape}, Memory: {batch.edge_index.element_size() * batch.edge_index.numel() / (1024**2):.2f} MB")
                print(f"Batch {i} - mask on device shape: {batch.mask.shape}, Memory: {batch.mask.element_size() * batch.mask.numel() / (1024**2):.2f} MB")
            #print(batch.x)
            with autocast(device_type='cuda'):
                pred = model(batch.x, batch.edge_index, batch.mask)
                # Apply the mask: only calculate loss for masked nodes (i.e. masked parts of input and output)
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
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    if torch.isinf(grad_norm) or torch.isnan(grad_norm):
                        print(f"Gradient exploded — skipping step {i:d}")
                        optimizer.zero_grad()
                        scaler.update()
                        continue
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
            # del batch, pred, loss
            # if i % 10 == 0:
            #     torch.cuda.empty_cache()

            # Memory state after empty_cache
            if LOG:
                current_allocated_gb = torch.cuda.memory_allocated() / (1024**3)
                current_reserved_gb = torch.cuda.memory_reserved() / (1024**3)
                print(f"  After empty_cache: Allocated={current_allocated_gb:.2f} GB, Reserved={current_reserved_gb:.2f} GB")

        train_loss /= len(train_loader)

        # Validation loss
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                pred = model(batch.x, batch.edge_index, batch.mask)
                loss = F.mse_loss(pred[batch.mask], batch.y[batch.mask])
                val_loss += loss.item()
        val_loss /= len(val_loader)

        # --- Early Stopping Logic ---
        if mode == 'min':
            if val_loss < best_val_loss - min_delta:
                best_val_loss = val_loss
                epochs_no_improve = 0
                # Save the "best" model found so far
                torch.save(model.state_dict(), WEIGHTS / f"{EXP_ID}_best_model.pt")
                print(f"  Validation loss improved! Saving best model. Best Loss: {best_val_loss:.4f}")
            else:
                epochs_no_improve += 1
                print(f"  Validation loss did not improve. Epochs without improvement: {epochs_no_improve}/{patience}")
        elif mode == 'max':
            pass 
            # For metrics like ACC where higher is better
            # if avg_val_accuracy > best_val_metric + min_delta: ...

        if epochs_no_improve >= patience:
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
        }, f"{EXP_PREFIX}_epoch_state_{epoch}.pt")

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
            pred = model(batch.x, batch.edge_index, batch.mask)
            loss = F.mse_loss(pred, batch.y)
            test_loss += loss.item()
    test_loss /= len(test_loader)

    print(f"\nTest Loss: {test_loss:.4f}")

else:
    best_epoch_state = torch.load(WEIGHTS / f"ERA5_best_model_2.pt", map_location=device)  # use the latest or best

    model.load_state_dict(best_epoch_state)
    model.eval()

    # pick indices from test set
    for test_num in range(0, 0):
        print("Test sample: ", test_num)

        # ERA5
        # Choose an example from your dataset (e.g. test set)
        sample = all_dataset[n_train + n_val + test_num]
        sample = sample.to(device)
        
        with torch.no_grad():
            output = model(sample.x, sample.edge_index, sample.mask)

        vwind_reconstructed = output.cpu().numpy() * std_vwind + mean_vwind
        vwind_original = sample.x[:, 0].cpu().numpy() * std_vwind + mean_vwind

        unique_indices = (sample.mask.cpu().numpy() == False)

        obs_lons = grid_lons[unique_indices]
        obs_lats = grid_lats[unique_indices]

        # radiosonde
        sample_rad = radiosonde_dataset[n_train + n_val + test_num]
        sample_rad = sample_rad.to(device)

        with torch.no_grad():
            output_rad = model(sample_rad.x, sample_rad.edge_index, sample_rad.mask)

        vwind_reconstructed_rad = output_rad.cpu().numpy() * std_vwind + mean_vwind
        vwind_original_rad = sample_rad.x[:, 0].cpu().numpy() * std_vwind + mean_vwind
        
        
        unique_indices_rad = (sample_rad.mask.cpu().numpy() == False)

        obs_lons_rad = grid_lons[unique_indices_rad]
        obs_lats_rad = grid_lats[unique_indices_rad]
        
        #print((vwind_original_rad>0.).sum(), (vwind_original_rad<0.).sum(),(vwind_original_rad==0).sum(),len(unique_indices),len(unique_indices_rad))
        #print(unique_indices)
        #print(unique_indices_rad)


        plt.figure(1, figsize=(12, 6))
        plt.tricontourf(grid_lons, grid_lats, vwind_original[0], levels=np.arange(-12., 12.01, 2.), cmap='coolwarm')
        plt.colorbar(label='m/s)')
        plt.scatter(obs_lons, obs_lats,c='k', marker='o', s=5, label='Observations')
        plt.xlabel('Longitude')
        plt.ylabel('Latitude')
        plt.title('Meridional Wind - original')
        plt.savefig("/shared/mari/zaplotnikz/masked_ae/figs/{0}_era5_orig_{1:02d}.png".format(FIG_PREFIX,test_num), dpi=300)
        plt.close()


        plt.figure(2, figsize=(12, 6))
        plt.tricontourf(grid_lons, grid_lats, vwind_reconstructed[0], levels=np.arange(-12., 12.01, 2.), cmap='coolwarm')
        plt.colorbar(label='m/s)')
        plt.scatter(obs_lons, obs_lats,c='k', marker='o', s=5, label='Observations')
        plt.xlabel('Longitude')
        plt.ylabel('Latitude')
        plt.title('Meridional Wind - reconstructed from ERA5 points')
        plt.savefig("/shared/mari/zaplotnikz/masked_ae/figs/{0}_era5_recon_{1:02d}.png".format(FIG_PREFIX,test_num), dpi=300)
        plt.close()


        plt.figure(3, figsize=(12, 6))
        sc = plt.scatter(
        obs_lons,
        obs_lats,
        c=vwind_original[0, unique_indices],
        cmap='coolwarm',
        vmin=-12, vmax=12,
        s=30,  # size of the points
        edgecolors='k',  # optional: black edge for visibility
        linewidths=0.2     # optional: thin edge
    )
        plt.colorbar(label='m/s)')
        plt.xlabel('Longitude')
        plt.ylabel('Latitude')
        plt.title('Meridional Wind - ERA5 input points')
        plt.savefig("/shared/mari/zaplotnikz/masked_ae/figs/{0}_era5_origpts_{1:02d}.png".format(FIG_PREFIX,test_num), dpi=300)
        plt.close()   
       

        # Radiosonde
        # plt.figure(4, figsize=(12, 6))
        # plt.tricontourf(grid_lons, grid_lats, vwind_original_rad[0], levels=np.arange(-12., 12.01, 2.), cmap='coolwarm')
        # plt.colorbar(label='m/s)')
        # plt.scatter(obs_lons, obs_lats,c='k', marker='o', s=5, label='Observations')
        # plt.xlabel('Longitude')
        # plt.ylabel('Latitude')
        # plt.title('Meridional Wind - original')
        # plt.savefig("/shared/mari/zaplotnikz/masked_ae/figs/{0}_rad_orig_{1:02d}.png".format(FIG_PREFIX,test_num), dpi=300)
        # plt.close()

        
        plt.figure(5, figsize=(12, 6))
        plt.tricontourf(grid_lons, grid_lats, vwind_reconstructed_rad[0], levels=np.arange(-12., 12.01, 2.), cmap='coolwarm')
        plt.colorbar(label='m/s)')
        plt.scatter(obs_lons, obs_lats,c='k', marker='o', s=5, label='Observations')
        plt.xlabel('Longitude')
        plt.ylabel('Latitude')
        plt.title('Meridional Wind - reconstructed from radiosonde points')
        plt.savefig("/shared/mari/zaplotnikz/masked_ae/figs/{0}_rad_recon_{1:02d}.png".format(FIG_PREFIX,test_num), dpi=300)
        plt.close()


        plt.figure(6, figsize=(12, 6))
        sc = plt.scatter(
        obs_lons,
        obs_lats,
        c=vwind_original_rad[0, unique_indices_rad],
        cmap='coolwarm',
        vmin=-12, vmax=12,
        s=30,  # size of the points
        edgecolors='k',  # optional: black edge for visibility
        linewidths=0.2     # optional: thin edge
    )
        plt.colorbar(label='m/s)')
        plt.xlabel('Longitude')
        plt.ylabel('Latitude')
        plt.title('Meridional Wind - Radiosonde input points')
        plt.savefig("/shared/mari/zaplotnikz/masked_ae/figs/{0}_rad_origpts_{1:02d}.png".format(FIG_PREFIX,test_num), dpi=300)
        plt.close()  

        # plt.figure(3, figsize=(12, 6))
        # plt.tricontourf(grid_lons, grid_lats, vwind_reconstructed[0], levels=np.arange(-12., 12.01, 2.), cmap='coolwarm')
        # plt.colorbar(label='m/s)')
        # plt.scatter(obs_lons, obs_lats,c='k', marker='o', s=5, label='Observations')
        # plt.xlabel('Longitude')
        # plt.ylabel('Latitude')
        # plt.title('Meridional Wind - reconstructed')
        # plt.savefig("/shared/mari/zaplotnikz/masked_ae/vwind_reconstructed_mae6_rad.png", dpi=300)

        


    #     plt.figure(5, figsize=(12, 6))
    #    # plt.tricontourf(grid_lons[unique_indices], grid_lats[unique_indices], vwind_reconstructed[0,unique_indices], levels=np.arange(-12., 12.01, 2.), cmap='coolwarm')
    #     sc = plt.scatter(
    #     obs_lons,
    #     obs_lats,
    #     c=vwind_original[0, unique_indices],
    #     cmap='coolwarm',
    #     vmin=-12, vmax=12,
    #     s=30,  # size of the points
    #     edgecolors='k',  # optional: black edge for visibility
    #     linewidths=0.2     # optional: thin edge
    # )
    #     plt.colorbar(label='m/s)')
    #     plt.xlabel('Longitude')
    #     plt.ylabel('Latitude')
    #     plt.title('Meridional Wind - radiosonde input points')
    #     plt.savefig("/shared/mari/zaplotnikz/masked_ae/vwind_original_points_radiosonde.png", dpi=300)

#%%
if do_radiosonde_reconstruction:

    # ---------------------------------
    # Reconstruction of reanalyses and raidosonde
    # ---------------------------------

    # Data for reconstruction   
    reanalysis_an_vwind_reconstructed = np.zeros((len(reanalysis_an_dataset), len(grid_lats)))
    radiosonde_vwind_reconstructed = np.zeros((len(radiosonde_dataset), len(grid_lats)))

    if REANALYSIS == "ERA5":
        # Reconstruct ERA5 first guess
        reanalysis_fg_path = INPUTS / f"{REANALYSIS}_fg_values.npy"
        reanalysis_fg_dataset = ReallyLazyGraphDataset(full_idx, reanalysis_fg_path, lat_tensor, lon_tensor, edge_index, masks_path)
        reanalysis_fg_vwind_reconstructed = np.zeros((len(reanalysis_fg_dataset), len(grid_lats)))

        # Reconstruct JRA55
        JRA55_an_path = INPUTS / "JRA55_an_values.npy"
        JRA55_an_dataset = ReallyLazyGraphDataset(full_idx, JRA55_an_path, lat_tensor, lon_tensor, edge_index, masks_path)
        JRA55_an_vwind_reconstructed = np.zeros((len(JRA55_an_dataset), len(grid_lats)))

        # Reconstruct MERRA2
        MERRA2_an_path = INPUTS / "MERRA2_an_values.npy"
        MERRA2_an_dataset = ReallyLazyGraphDataset(full_idx, MERRA2_an_path, lat_tensor, lon_tensor, edge_index, masks_path)
        MERRA2_an_vwind_reconstructed = np.zeros((len(MERRA2_an_dataset), len(grid_lats)))

        # Reconstruct NOAA-20CRv3
        NOAA_20CRv3_an_path = INPUTS / "NOAA_20CRv3_an_values.npy"
        NOAA_20CRv3_an_dataset = ReallyLazyGraphDataset(full_idx, NOAA_20CRv3_an_path, lat_tensor, lon_tensor, edge_index, masks_path)
        NOAA_20CRv3_an_vwind_reconstructed = np.zeros((len(NOAA_20CRv3_an_dataset), len(grid_lats)))

   
    epoch_state = torch.load(INPUTS / f"{REANALYSIS}_best_model_{TRY}.pt", map_location=device)  # use the latest or best
    model.load_state_dict(epoch_state)
    model.eval()

    # ---------------------------------
    # Analysis Reconstrution
    # ---------------------------------
    n_all = len(reanalysis_an_dataset)
    an_loss = 0.0
    with torch.no_grad():
        for (i,sample) in enumerate(reanalysis_an_dataset):
            print(i," / ", n_all)
            sample = sample.to(device)
            # prediction
            if REANALYSIS == "MERRA2":
                pred = model(sample.x, sample.edge_index, sample.mask, sample.mask_orog)
                loss = F.mse_loss(pred[sample.mask_orog], sample.y[sample.mask_orog])
            else:   
                pred = model(sample.x, sample.edge_index, sample.mask)
                loss = F.mse_loss(pred, sample.y)
            vwind_reconstructed = pred.cpu().numpy() * std_vwind + mean_vwind
            reanalysis_an_vwind_reconstructed[i] = vwind_reconstructed
            # evaluation
            
            an_loss += loss.item()
    an_loss /= len(reanalysis_an_dataset)

    # # ---------------------------------
    # # First Guess Reconstruction
    # # ---------------------------------

    if REANALYSIS == "ERA5":
        n_all = len(reanalysis_fg_dataset)
        fg_loss = 0.0
        with torch.no_grad():
            for (i,sample) in enumerate(reanalysis_fg_dataset):
                print(i," / ", n_all)
                sample = sample.to(device)
                # prediction
                pred = model(sample.x, sample.edge_index, sample.mask)
                vwind_reconstructed = pred.cpu().numpy() * std_vwind + mean_vwind
                reanalysis_fg_vwind_reconstructed[i] = vwind_reconstructed
                # evaluation
                loss = F.mse_loss(pred, sample.y)
                fg_loss += loss.item()
        fg_loss /= len(reanalysis_fg_dataset)

        # JRA55
        n_all = len(JRA55_an_dataset)
        jra55_an_loss = 0.0
        with torch.no_grad():
            for (i,sample) in enumerate(JRA55_an_dataset):
                print(i," / ", n_all)
                sample = sample.to(device)
                # prediction
                pred = model(sample.x, sample.edge_index, sample.mask)
                vwind_reconstructed = pred.cpu().numpy() * std_vwind + mean_vwind
                JRA55_an_vwind_reconstructed[i] = vwind_reconstructed
                # evaluation
                loss = F.mse_loss(pred, sample.y)
                jra55_an_loss += loss.item()
        jra55_an_loss /= len(JRA55_an_dataset)

        # MERRA2
        n_all = len(MERRA2_an_dataset)
        merra2_an_loss = 0.0
        with torch.no_grad():
            for (i,sample) in enumerate(MERRA2_an_dataset):
                print(i," / ", n_all)
                sample = sample.to(device)
                # prediction
                pred = model(sample.x, sample.edge_index, sample.mask)
                vwind_reconstructed = pred.cpu().numpy() * std_vwind + mean_vwind
                MERRA2_an_vwind_reconstructed[i] = vwind_reconstructed
                # evaluation
                loss = F.mse_loss(pred, sample.y)
                merra2_an_loss += loss.item()
        merra2_an_loss /= len(MERRA2_an_dataset)

        # NOAA 20CRv3
        n_all = len(NOAA_20CRv3_an_dataset)
        noaa_20crv3_an_loss = 0.0
        with torch.no_grad():
            for (i,sample) in enumerate(NOAA_20CRv3_an_dataset):
                print(i," / ", n_all)
                sample = sample.to(device)
                # prediction
                pred = model(sample.x, sample.edge_index, sample.mask)
                vwind_reconstructed = pred.cpu().numpy() * std_vwind + mean_vwind
                NOAA_20CRv3_an_vwind_reconstructed[i] = vwind_reconstructed
                # evaluation
                loss = F.mse_loss(pred, sample.y)
                noaa_20crv3_an_loss += loss.item()
        noaa_20crv3_an_loss /= len(NOAA_20CRv3_an_dataset)

    # -------------------------------
    # Radiosonde Reconstruction
    # -------------------------------
    n_rad = len(radiosonde_dataset)
    radiosonde_loss = 0.0
    with torch.no_grad():
        for (i,sample) in enumerate(radiosonde_dataset):
            print(i," / ", n_rad)
            sample = sample.to(device)
            # prediction
            if REANALYSIS == "MERRA2":
                pred = model(sample.x, sample.edge_index, sample.mask, sample.mask_orog)
                loss = F.mse_loss(pred[sample.mask_orog], sample.y[sample.mask_orog])
            else:   
                pred = model(sample.x, sample.edge_index, sample.mask)
                loss = F.mse_loss(pred, sample.y)
                
            vwind_reconstructed = pred.cpu().numpy() * std_vwind + mean_vwind
            radiosonde_vwind_reconstructed[i] = vwind_reconstructed
            # evaluation
            
            radiosonde_loss += loss.item()
    radiosonde_loss /= len(radiosonde_dataset)
    
    print(f"\n{REANALYSIS} AN Loss: {an_loss:.4f}")
    if REANALYSIS == "ERA5": 
        print(f"\n{REANALYSIS} FG Loss: {fg_loss:.4f}")
        print(f"\nJRA55 AN Loss: {jra55_an_loss:.4f}")
        print(f"\nMERRA2 AN Loss: {merra2_an_loss:.4f}")
        print(f"\nNOAA-20CRv3 AN Loss: {noaa_20crv3_an_loss:.4f}")
    print(f"\nRadiosonde Loss: {radiosonde_loss:.4f}")
    
    # reshape the reconstructed data to match the original shape
    reanalysis_an_vwind_reconstructed = reanalysis_an_vwind_reconstructed.reshape(len(reanalysis_an_dataset)//len(grid_levels), len(grid_levels), len(grid_lats))
    radiosonde_vwind_reconstructed = radiosonde_vwind_reconstructed.reshape(len(radiosonde_dataset)//len(grid_levels), len(grid_levels), len(grid_lats))
    reanalysis_andep_vwind_reconstructed = radiosonde_vwind_reconstructed - reanalysis_an_vwind_reconstructed # analysis departures (O-A)

    if REANALYSIS == "ERA5":
        reanalysis_fg_vwind_reconstructed = reanalysis_fg_vwind_reconstructed.reshape(len(reanalysis_fg_dataset)//len(grid_levels), len(grid_levels), len(grid_lats))
        reanalysis_ai_vwind_reconstructed = reanalysis_an_vwind_reconstructed - reanalysis_fg_vwind_reconstructed # analysis increments
        reanalysis_fgdep_vwind_reconstructed = radiosonde_vwind_reconstructed - reanalysis_fg_vwind_reconstructed # first guess departures (O-B)

        JRA55_an_vwind_reconstructed = JRA55_an_vwind_reconstructed.reshape(len(JRA55_an_dataset)//len(grid_levels), len(grid_levels), len(grid_lats))
        MERRA2_an_vwind_reconstructed = MERRA2_an_vwind_reconstructed.reshape(len(MERRA2_an_dataset)//len(grid_levels), len(grid_levels), len(grid_lats))
        NOAA_20CRv3_an_vwind_reconstructed = NOAA_20CRv3_an_vwind_reconstructed.reshape(len(NOAA_20CRv3_an_dataset)//len(grid_levels), len(grid_levels), len(grid_lats))
    

    #%%

    np.save(output_dir / f"{REANALYSIS}_an_vwind_reconstructed.npy", reanalysis_an_vwind_reconstructed)
    np.save(output_dir / f"radiosonde_from_{REANALYSIS}_vwind_reconstructed.npy", radiosonde_vwind_reconstructed)
    np.save(output_dir / f"{REANALYSIS}_andep_vwind_reconstructed.npy", reanalysis_andep_vwind_reconstructed)

    if REANALYSIS == "ERA5":
        np.save(output_dir / f"{REANALYSIS}_fg_vwind_reconstructed.npy", reanalysis_fg_vwind_reconstructed)   
        np.save(output_dir / f"{REANALYSIS}_ai_vwind_reconstructed.npy", reanalysis_ai_vwind_reconstructed)
        np.save(output_dir / f"{REANALYSIS}_fgdep_vwind_reconstructed.npy", reanalysis_fgdep_vwind_reconstructed)

        np.save(output_dir / f"JRA55_from_{REANALYSIS}_vwind_reconstructed.npy", JRA55_an_vwind_reconstructed)
        np.save(output_dir / f"MERRA2_from_{REANALYSIS}_vwind_reconstructed.npy", MERRA2_an_vwind_reconstructed)
        np.save(output_dir / f"NOAA_20CRv3_from_{REANALYSIS}_vwind_reconstructed.npy", NOAA_20CRv3_an_vwind_reconstructed)
    
