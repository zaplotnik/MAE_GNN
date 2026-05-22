#%%
do_training = False
do_radiosonde_reconstruction = False
do_testing = False

use_amp = True # mixed precision training
use_gradient_clipping = True

BATCH_SIZE = 1
K_FINE = 6
K_COARSE = 5 
RES_RATIO = 8
N_SUBGRAPHS = 4 
NUM_EPOCHS = 150
LOG = False
from pathlib import Path
BASE_PATH = Path("/shared/mari/zaplotnikz/masked_ae")
INPUTS = BASE_PATH / "inputs"
OUTPUTS = BASE_PATH / "outputs"
REANALYSIS = "ERA5" # Options: "ERA5", "JRA55", "MERRA2", "NOAA_20CRv3"  
EXP_PREFIX = "ERA5"
TRY = "8"
FIG_PREFIX = f"v{TRY}"

# Ensure output directory exists
output_dir = OUTPUTS / f"{REANALYSIS}_{TRY}"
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


# choose cuda device
import torch
#torch._inductor.config.realize_opcount_threshold = 100
torch.cuda.empty_cache()

import pandas as pd
import numpy as np
from scipy.spatial import cKDTree
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import subgraphs
import time
import os
from models import *
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


# Modified version of your code to support a Masked Autoencoder (MAE)
# Focus: mask majority of nodes (~34k/35k) per sample and only compute reconstruction loss on them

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

# -----------------------------
# Graph Construction
# -----------------------------
def latlon_to_radians(lat, lon):
    return np.radians(lat), np.radians(lon)

def build_edge_index(lat, lon, k=6):
    lat_rad, lon_rad = latlon_to_radians(lat, lon)
    coords_rad = np.vstack([lat_rad, lon_rad]).T
    tree = BallTree(coords_rad, metric='haversine')
    _, neighbors = tree.query(coords_rad, k=k + 1)
    edge_index = []
    for i in range(len(lat)):
        for j in neighbors[i][1:]:
            edge_index.append([i, j])
            edge_index.append([j, i])
    return torch.tensor(edge_index, dtype=torch.long).t().contiguous()


def build_multiscale_graph(lat, lon, k_fine=6, k_coarse=3, res_ratio=8, n_subgraphs=4):
    """
    Build a multiscale graph using BallTree for efficient nearest neighbor search.
    Parameters:
        lat: array of latitudes (shape N)
        lon: array of longitudes (shape N)
        k_fine: number of nearest neighbors for fine-scale graph
        k_coarse: number of nearest neighbors for coarse-scale graphs
        res_ratio: ratio in number of nodes between consecutive scales
        n_subgraphs: number of subgraphs to create
    Returns:
        edge_index_list: list of edge_index tensors, one per scale
    """
    lat = np.asarray(lat)
    lon = np.asarray(lon)

    N = len(lat)
    coords_rad = np.vstack(latlon_to_radians(lat, lon)).T
    tree = BallTree(coords_rad, metric='haversine')

    edge_index_list = []

    # Step 1: Fine-scale edges
    fine_edges = set()
    _, neighbors_fine = tree.query(coords_rad, k=k_fine + 1)
    for i in range(N):
        for j in neighbors_fine[i][1:]:
            fine_edges.add((i, j))
            fine_edges.add((j, i))
    edge_index_list.append(torch.tensor(list(fine_edges), dtype=torch.long).T)
    
    node_mapping_list = []

    # Step 2: Multi-scale coarse graphs
    # Start from full resolution
    current_indices = np.arange(len(lat))  # index into original grid
    lat_res = lat
    lon_res = lon

    for i in range(n_subgraphs):
        coarse_edges = set()

        # Subsample lat/lon with indices wrt current resolution
        sub_indices = subgraphs.subsample_via_delaunay_proxy(lat_res, lon_res, num_target_nodes=int(len(lat_res) / res_ratio))

        # Map coarse nodes back to original input space
        coarse_global_indices = current_indices[sub_indices]
        node_mapping_list.append(coarse_global_indices)

        # Coarse coords
        lat_sub, lon_sub = lat_res[sub_indices], lon_res[sub_indices]
        coords_rad = np.vstack(latlon_to_radians(lat_sub, lon_sub)).T

        # Build coarse graph via BallTree (in radians on sphere)
        tree = BallTree(coords_rad, metric='haversine')
        _, neighbors = tree.query(coords_rad, k=k_coarse + 1)

        for i, neighbor_idxs in enumerate(neighbors):
            src = coarse_global_indices[i]
            for j_idx in neighbor_idxs[1:]:
                tgt = coarse_global_indices[j_idx]
                coarse_edges.add((src, tgt))
                coarse_edges.add((tgt, src))

        edge_index = torch.tensor(list(coarse_edges), dtype=torch.long).T
        edge_index_list.append(edge_index)

        # Update for next coarser resolution
        lat_res = lat_sub
        lon_res = lon_sub
        current_indices = coarse_global_indices  # keep global alignment
        
    
    # Step 3: Convert to tensor
    edge_index = torch.cat(edge_index_list, dim=1)

    return edge_index 



# -----------------------------
# Training Constructors
# -----------------------------


class WarmupScheduler(torch.optim.lr_scheduler._LRScheduler):
    def __init__(self, optimizer, warmup_steps, base_scheduler, last_epoch=-1):
        self.warmup_steps = warmup_steps
        self.base_scheduler = base_scheduler
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch < self.warmup_steps:
            scale = (self.last_epoch + 1) / self.warmup_steps
            return [base_lr * scale for base_lr in self.base_lrs]
        return self.base_scheduler.get_last_lr()

    def step(self, metrics=None):
        if self.last_epoch < self.warmup_steps:
            super().step()
        else:
            self.base_scheduler.step(metrics)


# -----------------------------
# Prepare Input Features (Value, Lat, Lon, edges)
# -----------------------------

class LazyGraphDataset(Dataset):
    def __init__(self, indices, value_tensor, lat_tensor, lon_tensor, edge_index, mask_tensor):
        super().__init__()
        self.indices = indices
        self.value_tensor = value_tensor
        self.lat_tensor = lat_tensor
        self.lon_tensor = lon_tensor
        self.edge_index = edge_index
        self.mask_tensor = mask_tensor  # Mask tensor to indicate which nodes are observed

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        t = self.indices[idx]
        val = self.value_tensor[t]
        mask = self.mask_tensor[t].bool()

        x = torch.stack([val, self.lat_tensor, self.lon_tensor], dim=1)  
        return Data(x=x, edge_index=self.edge_index, y=val, mask=mask) # return the mask together with the data (because it may be different for each sample)


class ReallyLazyGraphDataset(Dataset):
    """Releases CPU memory intensity."""
    def __init__(self, indices, value_path, lat_tensor, lon_tensor, edge_index, mask_path, mask_orog_path=None):
        self.indices = indices
        self.value_memmap = np.load(value_path, mmap_mode='r')
        self.mask_memmap = np.load(mask_path, mmap_mode='r')
        self.mask_orog_memmap = np.load(mask_orog_path, mmap_mode='r') if mask_orog_path else None

        self.lat_tensor = lat_tensor
        self.lon_tensor = lon_tensor
        self.edge_index = edge_index

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        t = self.indices[idx]
        val = torch.tensor(self.value_memmap[t], dtype=torch.float32)
        mask = torch.tensor(self.mask_memmap[t], dtype=torch.bool)
        mask_orog = torch.tensor(self.mask_orog_memmap[t], dtype=torch.bool) if self.mask_orog_memmap is not None else None

        x = torch.stack([val, self.lat_tensor, self.lon_tensor], dim=1)
        if mask_orog is not None:
            return Data(x=x, edge_index=self.edge_index, y=val, mask=mask, mask_orog=mask_orog)
        else:
            return Data(x=x, edge_index=self.edge_index, y=val, mask=mask)


# Program
#%%
# load ERA5 data

grid_levels = np.load(INPUTS / "grid_levels.npy")
mean_vwind = np.load(INPUTS / "mean_vwind.npy")
std_vwind = np.load(INPUTS / "std_vwind.npy")
grid_lats = np.load(INPUTS / "grid_lats.npy")
grid_lons = np.load(INPUTS / "grid_lons.npy")


lat_tensor = torch.tensor(grid_lats/90., dtype=torch.float32)  # shape [N]
lon_tensor = torch.tensor(grid_lons/180.-1, dtype=torch.float32)  # shape [N]

if do_training:
    # edge_index = build_edge_index(grid_lats, grid_lons, k=6)
    #edge_index_simple = build_multiscale_graph_simple(grid_lats, grid_lons, k_fine=6, k_coarse=3, resolutions=(8, 16, 32))
    edge_index = build_multiscale_graph(grid_lats, grid_lons, \
                                        k_fine=K_FINE, k_coarse=K_COARSE, res_ratio=RES_RATIO, n_subgraphs=N_SUBGRAPHS)
    if LOG: print("Edge index:",edge_index.shape)

    print("Graph construction done.")
    torch.save(edge_index, INPUTS / "edge_index.pt")
else:
    # Load edge_index from file
    edge_index = torch.load(INPUTS / "edge_index.pt")

# data for training and validation
# all files capture 1979-2024, but the real values are only:
# ERA5:  1979-2024
# JRA55: 1979-2022
# NOAA:  1979-2015
# MERRA: 1980-2022
values_path = INPUTS / f"{REANALYSIS}_values_N80.npy" 

# real values from 1979-2022
# reanalysis and radiosonde equivalents
reanalysis_an_path = INPUTS / f"{REANALYSIS}_an_values.npy"
radiosonde_path = INPUTS / "radiosonde_values.npy" 

if REANALYSIS == "MERRA2":
    masks_path = INPUTS / "masks_MERRA2.npy"
    masks_orog_path = INPUTS / "masks_MERRA2_orog.npy"
else:
    masks_path = INPUTS / "masks.npy"

nt0 = np.load(values_path, mmap_mode='r').shape[0]

start_year = 1979
end_year = 2022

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

if REANALYSIS == "MERRA2":
    # Load masks for MERRA2
    train_dataset = ReallyLazyGraphDataset(train_idx, values_path, lat_tensor, lon_tensor, edge_index, masks_path, masks_orog_path)
    val_dataset = ReallyLazyGraphDataset(val_idx, values_path, lat_tensor, lon_tensor, edge_index, masks_path, masks_orog_path)
    test_dataset = ReallyLazyGraphDataset(test_idx, values_path, lat_tensor, lon_tensor, edge_index, masks_path, masks_orog_path)
    all_dataset = ReallyLazyGraphDataset(full_idx, values_path, lat_tensor, lon_tensor, edge_index, masks_path, masks_orog_path)
    radiosonde_dataset = ReallyLazyGraphDataset(full_idx, radiosonde_path, lat_tensor, lon_tensor, edge_index, masks_path, masks_orog_path)
    reanalysis_an_dataset = ReallyLazyGraphDataset(full_idx, reanalysis_an_path, lat_tensor, lon_tensor, edge_index, masks_path, masks_orog_path)
else:
    train_dataset = ReallyLazyGraphDataset(train_idx, values_path, lat_tensor, lon_tensor, edge_index, masks_path)
    val_dataset = ReallyLazyGraphDataset(val_idx, values_path, lat_tensor, lon_tensor, edge_index, masks_path)
    test_dataset = ReallyLazyGraphDataset(test_idx, values_path, lat_tensor, lon_tensor, edge_index, masks_path)
    all_dataset = ReallyLazyGraphDataset(full_idx, values_path, lat_tensor, lon_tensor, edge_index, masks_path)
    radiosonde_dataset = ReallyLazyGraphDataset(full_idx, radiosonde_path, lat_tensor, lon_tensor, edge_index, masks_path)
    reanalysis_an_dataset = ReallyLazyGraphDataset(full_idx, reanalysis_an_path, lat_tensor, lon_tensor, edge_index, masks_path)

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
reanalysis_an_loader = GeoDataLoader(reanalysis_an_dataset, batch_size=BATCH_SIZE, shuffle=False,
                           num_workers=4, pin_memory=True, persistent_workers=True)

# if do_testing:
#     max_val = float('-inf')
#     max_val2= float('-inf')
#     max_val_orog = float('-inf')
#     max_val_orog2 = float('-inf')
#     for batch in all_loader:
#         # batch.x has shape [N, 3] where first column is the value feature
#         batch_max = torch.max(batch.x[:, 0])  # First column contains the values
#         batch_max2 = torch.max(batch.y)  # Second column contains the latitudes
#         batch_max_orog = torch.max(batch.x[batch.mask_orog, 0])
#         batch_max_orog2 = torch.max(batch.y[batch.mask_orog])
#         max_val = max(max_val, batch_max.item())
#         max_val2 = max(max_val2, batch_max2.item())
#         max_val_orog = max(max_val_orog, batch_max_orog.item())
#         max_val_orog2 = max(max_val_orog2, batch_max_orog2.item())

#     print(f"Maximum feature value: {max_val}")
#     print(f"Maximum feature value (orog): {max_val_orog}")
#     print(f"Maximum target value: {max_val2}")
#     print(f"Maximum target value (orog): {max_val_orog2}")



#%%

free_mem = [torch.cuda.mem_get_info(i)[0] for i in range(torch.cuda.device_count())]
best_gpu = free_mem.index(max(free_mem))
device = torch.device(f"cuda:{best_gpu}" if torch.cuda.is_available() else "cpu")
#device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

#model = GraphAutoencoder(in_dim=3, hidden_dim=64, num_layers=4)
model = UpgradedGraphAutoencoder_symmetric(in_dim=3, hidden_dim=64, num_layers=4, heads=1,log=False)
#model = torch.nn.DataParallel(model)
model = model.to(device)
#model = torch.compile(model) # optimize model's graph
edge_index = edge_index.to(device)

if do_training:
    # -----------------------------
    # Training Loop
    # -----------------------------
    # Initialize optimiser
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    # Initializse scheduler
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=4,
        cooldown=2,
        min_lr=1e-6,
    )
    # Initialize GradScaler for AMP
    if use_amp: 
        scaler = GradScaler()

    print("Start training.")
    best_val_loss = float("inf")
    resume_from = None #"checkpoints/JRA55_epoch_state_62.pt" # Path to resume from, if needed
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
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        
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
                                
                # Apply the mask: only calculate loss for masked nodes (i.e. masked parts of input and output)
                if REANALYSIS == "MERRA2":
                    # For MERRA2, we have a mask_orog mask
                    pred = model(batch.x, batch.edge_index, batch.mask, batch.mask_orog)
                    loss = F.mse_loss(pred[batch.mask & batch.mask_orog], batch.y[batch.mask & batch.mask_orog])
                else:
                    pred = model(batch.x, batch.edge_index, batch.mask)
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
                
                if REANALYSIS == "MERRA2":
                    # For MERRA2, we have a mask_orog mask
                    pred = model(batch.x, batch.edge_index, batch.mask, batch.mask_orog)
                    loss = F.mse_loss(pred[batch.mask & batch.mask_orog], batch.y[batch.mask & batch.mask_orog])
                else:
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
                torch.save(model.state_dict(), INPUTS / f"{REANALYSIS}_best_model_{TRY}.pt")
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
            
            if REANALYSIS == "MERRA2":
                # For MERRA2, we have a mask_orog mask
                pred = model(batch.x, batch.edge_index, batch.mask, batch.mask_orog)
                loss = F.mse_loss(pred[batch.mask_orog], batch.y[batch.mask_orog])
            else:
                pred = model(batch.x, batch.edge_index, batch.mask)
                loss = F.mse_loss(pred, batch.y)
            
            test_loss += loss.item()
    test_loss /= len(test_loader)

    print(f"\nTest Loss: {test_loss:.4f}")

else:
    best_epoch_state = torch.load(INPUTS / f"{REANALYSIS}_best_model_{TRY}.pt", map_location=device)  # use the latest or best

    model.load_state_dict(best_epoch_state)
    model.eval()

    # pick indices from test set
    # reconstruct for January 1980
    # for test_num in range(12*13*2,12*13*2+13,1):
    for test_num in [320]:
        print("Test sample: ", test_num)

        # ERA5
        # Choose an example from your dataset (e.g. test set)
        sample = reanalysis_an_dataset[test_num]
        sample = sample.to(device)
        # sample.mask[:] = True
        #sample.mask[9074] = True       # 8677-->444, 9074-->463 
        
        with torch.no_grad():
            output = model(sample.x, sample.edge_index, sample.mask)

        vwind_reconstructed = output.cpu().numpy() * std_vwind + mean_vwind
        vwind_original = (all_dataset[test_num]).x[:, 0] * std_vwind + mean_vwind

        unique_indices = (sample.mask.cpu().numpy() == False)

        obs_lons = grid_lons[unique_indices]
        obs_lats = grid_lats[unique_indices]

        # radiosonde
        sample_rad = radiosonde_dataset[test_num]
        sample_rad = sample_rad.to(device)

        with torch.no_grad():
            output_rad = model(sample_rad.x, sample_rad.edge_index, sample_rad.mask)

        vwind_reconstructed_rad = output_rad.cpu().numpy() * std_vwind + mean_vwind
        vwind_original_rad = sample_rad.x[:, 0].cpu().numpy() * std_vwind + mean_vwind
        
        
        unique_indices_rad = (sample_rad.mask.cpu().numpy() == False)

        obs_lons_rad = grid_lons[unique_indices_rad]
        obs_lats_rad = grid_lats[unique_indices_rad]
        
        add = "full"


        from scipy.interpolate import griddata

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
        

        target_lats = np.arange(-90, 91, 1.0)  # Regular latitude grid
        target_lons = np.arange(0, 360.1, 1.0)
        original_int = interpolate_with_periodic_longitude_1d(grid_lats,grid_lons,vwind_original[0],target_lats,target_lons)
        reconstructed_int = interpolate_with_periodic_longitude_1d(grid_lats,grid_lons,vwind_reconstructed[0],target_lats,target_lons)
        reconstructed_int_rad = interpolate_with_periodic_longitude_1d(grid_lats,grid_lons,vwind_reconstructed_rad[0],target_lats,target_lons)

        fig = plt.figure(1, figsize=(12, 6))
        ax = fig.add_subplot(1, 1, 1, projection=ccrs.Robinson(central_longitude=0))
        # p1 = ax.tricontourf(grid_lons, grid_lats, vwind_original[0], levels=np.arange(-12., 12.01, 2.), cmap='BrBG', extend='both', transform=ccrs.PlateCarree())
        p1 = ax.contourf(target_lons, target_lats, original_int, levels=np.arange(-12., 12.01, 2.), cmap='BrBG', extend='both', transform=ccrs.PlateCarree())
        cbar=fig.colorbar(p1, label='m/s', ax=ax, orientation='vertical', pad=0.05,shrink=0.6)
        cbar.ax.tick_params(labelsize=16)
        cbar.ax.set_ylabel('m/s', fontsize=16)
        ax.scatter(obs_lons, obs_lats, c='k', marker='o', s=7, label='Observations', transform=ccrs.PlateCarree())
        
        ax.add_feature(cfeature.LAND, edgecolor='black')
        ax.add_feature(cfeature.COASTLINE)
        ax.set_global() # This sets the extent to cover the whole globe
        # ax.set_extent([-180, 180, -90, 90], crs=ccrs.PlateCarree())
        ax.set_xlabel('Longitude')
        ax.set_ylabel('Latitude')
        ax.set_title(f'{int(grid_levels[test_num%len(grid_levels)])} hPa Meridional Wind - {REANALYSIS} original')
        fig.tight_layout()
        fig.savefig("/shared/mari/zaplotnikz/masked_ae/figs_{1}/{0}_{1}_orig_{2:02d}{3}.png".format(FIG_PREFIX, REANALYSIS, test_num, add), dpi=300)
        fig.clf()
        plt.close(fig)
        np.save(f"/shared/mari/zaplotnikz/masked_ae/figs_{REANALYSIS}/original_{test_num}_{add}.npy", original_int)

    
        fig = plt.figure(2, figsize=(12, 6))
        ax = fig.add_subplot(1, 1, 1, projection=ccrs.Robinson())
        # p1 = ax.tricontourf(grid_lons, grid_lats, vwind_reconstructed[0], levels=np.arange(-12., 12.01, 2.), cmap='BrBG',extend='both', transform=ccrs.PlateCarree())
        p1 = ax.contourf(target_lons, target_lats, reconstructed_int, levels=np.arange(-12., 12.01, 2.), cmap='BrBG',extend='both', transform=ccrs.PlateCarree())
        cbar=fig.colorbar(p1, label='m/s', ax=ax, orientation='vertical', pad=0.05,shrink=0.6)
        cbar.ax.tick_params(labelsize=16)
        cbar.ax.set_ylabel('m/s', fontsize=16)
        ax.scatter(obs_lons, obs_lats,c='k', marker='o', s=7, label='Observations', transform=ccrs.PlateCarree())
        # ax.scatter(obs_lons[0], obs_lats[0], c='r', marker='o', s=7, label='Observations', transform=ccrs.PlateCarree())
        ax.add_feature(cfeature.LAND, edgecolor='black')
        ax.add_feature(cfeature.COASTLINE)
        ax.set_global() # This sets the extent to cover the whole globe
        ax.set_xlabel('Longitude')
        ax.set_ylabel('Latitude')
        ax.set_title(f'{int(grid_levels[test_num%len(grid_levels)])} hPa Meridional Wind - reconstructed from {REANALYSIS} points')
        fig.tight_layout()
        fig.savefig("/shared/mari/zaplotnikz/masked_ae/figs_{1}/{0}_{1}_recon_{2:02d}{3}.png".format(FIG_PREFIX,REANALYSIS,test_num,add), dpi=300)
        fig.clf()
        plt.close(fig)
        np.save(f"/shared/mari/zaplotnikz/masked_ae/figs_{REANALYSIS}/recon_{test_num}_{add}.npy", reconstructed_int)


        fig = plt.figure(3, figsize=(12, 6))
        ax = fig.add_subplot(1, 1, 1, projection=ccrs.Robinson())
        p1 = ax.contourf(target_lons, target_lats, reconstructed_int*np.nan, levels=np.arange(-12., 12.01, 2.), cmap='BrBG',extend='both', transform=ccrs.PlateCarree(),alpha=1)
        cbar=fig.colorbar(p1, label='m/s', ax=ax, orientation='vertical', pad=0.05,shrink=0.6)
        cbar.ax.tick_params(labelsize=16)
        cbar.ax.set_ylabel('m/s', fontsize=16)
        sc = plt.scatter(
        obs_lons,
        obs_lats,
        c=vwind_original[0, unique_indices],
        transform=ccrs.PlateCarree(),
        cmap='BrBG', 
        vmin=-12, vmax=12,
        s=30,  # size of the points
        edgecolors='k',  # optional: black edge for visibility
        linewidths=0.2     # optional: thin edge
    )
        ax.add_feature(cfeature.LAND, edgecolor='black',facecolor='#F8F8F8')
        ax.add_feature(cfeature.COASTLINE)
        ax.set_global() # This sets the extent to cover the whole globe
        #fig.colorbar(sc, label='m/s', ax=ax, orientation='vertical', pad=0.05)
        ax.set_xlabel('Longitude')
        ax.set_ylabel('Latitude')
        ax.set_title(f'{int(grid_levels[test_num%len(grid_levels)])} hPa Meridional Wind - {REANALYSIS} input points')
        fig.tight_layout()
        fig.savefig("/shared/mari/zaplotnikz/masked_ae/figs_{1}/{0}_{1}_origpts_{2:02d}{3}.png".format(FIG_PREFIX,REANALYSIS,test_num,add), dpi=300)
        fig.clf()
        plt.close(fig)  

        
        fig = plt.figure(5, figsize=(12, 6))
        ax = fig.add_subplot(1, 1, 1, projection=ccrs.Robinson())
        p1 = ax.contourf(target_lons, target_lats, reconstructed_int_rad, levels=np.arange(-12., 12.01, 2.), cmap='BrBG', extend='both', transform=ccrs.PlateCarree())
        # p1 = ax.tricontourf(grid_lons, grid_lats, vwind_reconstructed_rad[0], levels=np.arange(-12., 12.01, 2.), cmap='BrBG', extend='both', transform=ccrs.PlateCarree())
        ax.add_feature(cfeature.LAND, edgecolor='black',facecolor='#F8F8F8')
        ax.add_feature(cfeature.COASTLINE)
        ax.set_global() # This sets the extent to cover the whole globe
        fig.colorbar(p1, label='m/s', ax=ax, orientation='vertical', pad=0.05)
        ax.scatter(obs_lons, obs_lats,c='k', marker='o', s=7, label='Observations', transform=ccrs.PlateCarree())
        ax.set_xlabel('Longitude')
        ax.set_ylabel('Latitude')
        ax.set_title(f'{int(grid_levels[test_num%len(grid_levels)])} hPa Meridional Wind - reconstructed from radiosonde points')
        fig.tight_layout()
        fig.savefig("/shared/mari/zaplotnikz/masked_ae/figs_{1}/{0}_rad_from_{1}_recon_{2:02d}{3}.png".format(FIG_PREFIX,REANALYSIS,test_num,add), dpi=300)
        fig.clf()
        plt.close(fig)


        fig = plt.figure(6, figsize=(12, 6))
        ax = fig.add_subplot(1, 1, 1, projection=ccrs.Robinson())
        sc = ax.scatter(
        obs_lons,
        obs_lats,
        c=vwind_original_rad[0, unique_indices_rad],
        transform=ccrs.PlateCarree(),
        cmap='BrBG',
        vmin=-12, vmax=12,
        s=30,  # size of the points
        edgecolors='k',  # optional: black edge for visibility
        linewidths=0.2     # optional: thin edge
    )
        ax.add_feature(cfeature.LAND, edgecolor='black',facecolor='#F8F8F8')
        ax.add_feature(cfeature.COASTLINE)
        ax.set_global() # This sets the extent to cover the whole globe
        fig.colorbar(sc,label='m/s', ax=ax, orientation='vertical', pad=0.05)
        ax.set_xlabel('Longitude')
        ax.set_ylabel('Latitude')
        ax.set_title(f'{int(grid_levels[test_num%len(grid_levels)])} hPa Meridional Wind - Radiosonde input points')
        fig.tight_layout()
        fig.savefig("/shared/mari/zaplotnikz/masked_ae/figs_{1}/{0}_rad_from_{1}_origpts_{2:02d}{3}.png".format(FIG_PREFIX,REANALYSIS,test_num,add), dpi=300)
        plt.close()


        # Radiosonde
        # plt.figure(4, figsize=(12, 6))
        # plt.tricontourf(grid_lons, grid_lats, vwind_original_rad[0], levels=np.arange(-12., 12.01, 2.), cmap='coolwarm')
        # plt.colorbar(label='m/s)')
        # plt.scatter(obs_lons, obs_lats,c='k', marker='o', s=5, label='Observations')
        # plt.xlabel('Longitude')
        # plt.ylabel('Latitude')
        # plt.title('Meridional Wind - original')
        # plt.savefig("/shared/mari/zaplotnikz/masked_ae/figs_{1}/{0}_rad_from_{1}_orig_{2:02d}.png".format(FIG_PREFIX,REANALYSIS,test_num), dpi=300)
        # plt.close()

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
    


    # vwind_reconstructed = output.cpu().numpy() * std_vwind + mean_vwind
    # vwind_original = sample.x[:, test_num].cpu().numpy() * std_vwind + mean_vwind

    # obs_lons = grid_lons[sample.mask.cpu().numpy() == False]
    # obs_lats = grid_lats[sample.mask.cpu().numpy() == False]


    # plt.figure(1, figsize=(12, 6))
    # plt.tricontourf(grid_lons, grid_lats, vwind_original[0], levels=np.arange(-12., 12.01, 2.), cmap='coolwarm')
    # plt.colorbar(label='m/s)')
    # plt.scatter(obs_lons, obs_lats,c='k', marker='o', s=5, label='Observations')
    # plt.xlabel('Longitude')
    # plt.ylabel('Latitude')
    # plt.title('Meridional Wind - original')
    # plt.savefig("/shared/mari/zaplotnikz/masked_ae/vwind_original_mae4.png", dpi=300)

    
    # plt.figure(2, figsize=(12, 6))
    # plt.tricontourf(grid_lons, grid_lats, vwind_reconstructed[0], levels=np.arange(-12., 12.01, 2.), cmap='coolwarm')
    # plt.colorbar(label='m/s)')
    # plt.scatter(obs_lons, obs_lats,c='k', marker='o', s=5, label='Observations')
    # plt.xlabel('Longitude')
    # plt.ylabel('Latitude')
    # plt.title('Meridional Wind - reconstructed')
    # plt.savefig("/shared/mari/zaplotnikz/masked_ae/vwind_reconstructed_mae6.png", dpi=300)


#%%

denial1 = np.load(f"/shared/mari/zaplotnikz/masked_ae/figs_{REANALYSIS}/recon_320_denial1.npy")
denial2 = np.load(f"/shared/mari/zaplotnikz/masked_ae/figs_{REANALYSIS}/recon_320_denial2.npy")
full = np.load(f"/shared/mari/zaplotnikz/masked_ae/figs_{REANALYSIS}/recon_320_full.npy")
noobs = np.load(f"/shared/mari/zaplotnikz/masked_ae/figs_{REANALYSIS}/recon_320_noobs.npy")
singobs1 = np.load(f"/shared/mari/zaplotnikz/masked_ae/figs_{REANALYSIS}/recon_320_singobs1.npy")

fig = plt.figure(7, figsize=(12, 6))
ax = fig.add_subplot(1, 1, 1, projection=ccrs.Robinson())
p1 = ax.contourf(target_lons, target_lats, full-denial2, levels=np.arange(-0.35, 0.351, 0.1), cmap='BrBG',extend='both', transform=ccrs.PlateCarree())
# p1 = ax.contourf(target_lons, target_lats, full-denial2, levels=np.arange(-3.25, 3.251, 0.5), cmap='BrBG',extend='both', transform=ccrs.PlateCarree())
cbar=fig.colorbar(p1, label='[m/s]', ax=ax, orientation='vertical', pad=0.05,shrink=0.7)
cbar.ax.tick_params(labelsize=16)
cbar.set_ticks(np.arange(-3,3.01, 1)/10.)
# cbar.set_ticks(np.arange(-3,3.01, 1))
cbar.ax.set_ylabel('[m/s]', fontsize=16)

ax.scatter(obs_lons, obs_lats,c='k', marker='o', s=7, label='Observations', transform=ccrs.PlateCarree())
# ax.scatter(obs_lons[442], obs_lats[442], c='r', marker='o', s=20, label='Observations', transform=ccrs.PlateCarree())
ax.scatter(obs_lons[462], obs_lats[462], c='r', marker='o', s=20, label='Observations', transform=ccrs.PlateCarree())
ax.add_feature(cfeature.LAND, edgecolor='black')
ax.add_feature(cfeature.COASTLINE)
ax.set_global() # This sets the extent to cover the whole globe
ax.set_xlabel('Longitude')
ax.set_ylabel('Latitude')
# ax.set_title(f'{int(grid_levels[test_num%len(grid_levels)])} hPa Meridional Wind Increment')
fig.tight_layout()
fig.savefig("/shared/mari/zaplotnikz/masked_ae/singobs_east_asia.png", dpi=300)
# fig.savefig("/shared/mari/zaplotnikz/masked_ae/figs_{1}/{0}_{1}_recon_{2:02d}{3}_diff1.png".format(FIG_PREFIX,REANALYSIS,test_num,add), dpi=300)
# fig.clf()
# plt.close(fig)

# %%

# %%
