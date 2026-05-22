do_training = True
do_radiosonde_reconstruction = False

use_amp = True # mixed precision training
use_gradient_clipping = True

BATCH_SIZE = 16
K_FINE = 6
K_COARSE = 5 
RES_RATIO = 8
N_SUBGRAPHS = 4 
NUM_EPOCHS = 500
LOG = False
from pathlib import Path
BASE_PATH = Path("/shared/mari/zaplotnikz/masked_ae")
EXP_PREFIX = "test"
FIG_PREFIX = "v6"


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
import subgraphs
import time
import os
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
from torch_geometric.nn import DataParallel as PyGDataParallel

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
# Autoencoder Construction
# -----------------------------

class GraphAutoencoder(nn.Module):
    def __init__(self, in_dim, hidden_dim, num_layers=3, dropout=0.2):
        super().__init__()
        self.mask_token = nn.Parameter(torch.randn(in_dim))  # Learnable [in_dim] vector
        self.dropout = dropout

        self.gat_layers = nn.ModuleList()
        self.gat_layers.append(GATConv(in_dim, hidden_dim))
        for _ in range(num_layers - 1):
            self.gat_layers.append(GATConv(hidden_dim, hidden_dim))
        
        self.decoder_gat = GATConv(hidden_dim, hidden_dim)
        self.decoder_output = nn.Linear(hidden_dim, 1)

    def forward(self, x, edge_index, mask):
        x = x.clone()
        x[mask] = self.mask_token  

        for gat in self.gat_layers:
            x = F.elu(gat(x, edge_index))
            x = F.dropout(x, p=self.dropout, training=self.training)

        x = F.elu(self.decoder_gat(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        
        return self.decoder_output(x).squeeze(-1)



class UpgradedGraphAutoencoder(nn.Module):
    def __init__(self, in_dim, hidden_dim, num_layers=3, dropout=0.2, heads=4, log=False):
        super().__init__()
        # self.mask_token should still be in_dim (3) because the input projection expects it
        # even though we only use mask_token[0] for masking
        self.mask_token = nn.Parameter(torch.randn(in_dim)*0.1)  # Learnable mask token
        self.dropout_rate = dropout
        self.heads = heads
        self.num_layers = num_layers
        self.in_dim = in_dim
        self.log = log

        #an initial linear projection if input_dim is very different from hidden_dim * heads
        self.input_projection = nn.Linear(in_dim, hidden_dim * heads)
        # For input_projection:
        if self.log: print(f"DEBUG: input_projection will map to {hidden_dim * heads} features.")


        # GAT Encoder layers
        self.gat_layers = nn.ModuleList()
        self.norms = nn.ModuleList()

        # First GAT layer: input -> hidden (with heads)
        self.gat_layers.append(GATConv(hidden_dim * heads, hidden_dim, heads=heads, concat=True,dropout=dropout))
        if self.log: print(f"DEBUG: GATConv_0 input: {hidden_dim * heads}, hidden_dim: {hidden_dim}, heads: {heads}, concat: {True}. Expected output dim: {hidden_dim * heads}")
        self.norms.append(LayerNorm(hidden_dim * heads))
        


        # Hidden GAT layers
        for _ in range(num_layers - 1):
            self.gat_layers.append(GATConv(hidden_dim * heads, hidden_dim, heads=heads, concat=True,dropout=dropout))
            self.norms.append(LayerNorm(hidden_dim * heads))

        # Final GAT layer before decoding (hidden_dim * heads -> hidden_dim)
        self.final_gat = GATConv(hidden_dim * heads, hidden_dim, heads=1, concat=True, dropout=dropout)
        if self.log: print(f"DEBUG: Final GATConv input: {hidden_dim * heads}, hidden_dim: {hidden_dim}, heads: {1}, concat: {True}. Expected output dim: {hidden_dim}") # Note: if heads=1 and concat=True, output is just hidden_dim
        self.final_norm = LayerNorm(hidden_dim)

        # Decoder (MLP after final GAT)
        # Input to decoder is `hidden_dim` (from final_gat)
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LeakyReLU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(hidden_dim//2, 1) # output dimension is 1 (scalar)
        )

    def forward(self, data):
        x, edge_index, mask = data.x, data.edge_index, data.mask
        if self.log:
            print(f"Input x: {x.shape}, Memory: {x.element_size() * x.numel() / (1024**2):.2f} MB")
            print(f"Input edge_index: {edge_index.shape}, Memory: {edge_index.element_size() * edge_index.numel() / (1024**2):.2f} MB")
        # store the original 'value' feature for loss calculation
        x_original_value = x[:, 0].clone()
    
        # create the input tensor by cloning it
        x_masked = x.clone()

        # Apply mask token only to the 'value' feature (index 0)
        x_masked[mask, 0] = self.mask_token[0] # Masking the entire feature vector for masked nodes

        # Apply initial projection
        x_encoded = self.input_projection(x_masked)
        if self.log: print(f"After input_projection: {x_encoded.shape}, Memory: {x_encoded.element_size() * x_encoded.numel() / (1024**2):.2f} MB")
        
        for i, (gat, norm) in enumerate(zip(self.gat_layers, self.norms)):
            def create_layer_forward(gat_layer, norm_layer):
                def layer_forward(x_in):
                    x_out = gat_layer(x_in, edge_index)
                    x_out = norm_layer(x_out)
                    return F.leaky_relu(x_out)
                return layer_forward
            
            layer_fn = create_layer_forward(gat, norm)
            x_encoded = checkpoint(layer_fn, x_encoded, use_reentrant=False)
        
            if self.log: print(f"After GAT layer: {x_encoded.shape}, Memory: {x_encoded.element_size() * x_encoded.numel() / (1024**2):.2f} MB")
            
        # Final GAT + normalization
        def final_forward(x_in):
            x_out = self.final_gat(x_in, edge_index)
            x_out = self.final_norm(x_out)
            return F.leaky_relu(x_out)
        
        x_encoded = checkpoint(final_forward, x_encoded, use_reentrant=False)
        
        if self.log: print(f"After final GAT layer: {x_encoded.shape}, Memory: {x_encoded.element_size() * x_encoded.numel() / (1024**2):.2f} MB")

        # Decode to reconstruct the single 'value' feature
        reconstructed_value = self.decoder(x_encoded).squeeze(-1) # Squeeze(-1) is correct here as output is 1

        # The loss calculation will be on `reconstructed_value` vs `x_original_value`
        # and only for the `mask` (or relevant subset of nodes).
        return reconstructed_value
    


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
    def __init__(self, indices, value_path, lat_tensor, lon_tensor, edge_index, mask_path):
        self.indices = indices
        self.value_memmap = np.load(value_path, mmap_mode='r')
        self.mask_memmap = np.load(mask_path, mmap_mode='r')

        self.lat_tensor = lat_tensor
        self.lon_tensor = lon_tensor
        self.edge_index = edge_index

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        t = self.indices[idx]
        val = torch.tensor(self.value_memmap[t], dtype=torch.float32)
        mask = torch.tensor(self.mask_memmap[t], dtype=torch.bool)

        x = torch.stack([val, self.lat_tensor, self.lon_tensor], dim=1)
        return Data(x=x, edge_index=self.edge_index, y=val, mask=mask)


# Program

# load ERA5 data

grid_levels = np.load("grid_levels.npy")
mean_vwind = np.load("mean_vwind.npy")
std_vwind = np.load("std_vwind.npy")
grid_lats = np.load(BASE_PATH / "grid_lats.npy")
grid_lons = np.load(BASE_PATH / "grid_lons.npy")
lat_tensor = torch.tensor(grid_lats/90., dtype=torch.float32)  # shape [N]
lon_tensor = torch.tensor(grid_lons/180.-1, dtype=torch.float32)  # shape [N]

if do_training:
    # edge_index = build_edge_index(grid_lats, grid_lons, k=6)
    #edge_index_simple = build_multiscale_graph_simple(grid_lats, grid_lons, k_fine=6, k_coarse=3, resolutions=(8, 16, 32))
    edge_index = build_multiscale_graph(grid_lats, grid_lons, \
                                        k_fine=K_FINE, k_coarse=K_COARSE, res_ratio=RES_RATIO, n_subgraphs=N_SUBGRAPHS)
    if LOG: print("Edge index:",edge_index.shape)

    print("Graph construction done.")
    torch.save(edge_index,BASE_PATH / "edge_index.pt")
else:
    # Load edge_index from file
    edge_index = torch.load(BASE_PATH / "edge_index.pt")


radiosonde_path = BASE_PATH / "radiosonde_values.npy"
values_path = BASE_PATH / "values.npy"
masks_path = BASE_PATH / "masks.npy"
num_months = np.load(values_path, mmap_mode='r').shape[0]

# Dataset splits
n_train = int(0.8 * num_months)
n_val = int(0.13 * num_months)
n_test = num_months - n_train - n_val

train_idx = range(0, n_train)
val_idx = range(n_train, n_train + n_val)
test_idx = range(n_train + n_val, num_months)
full_idx = range(num_months)

train_dataset = ReallyLazyGraphDataset(train_idx, values_path, lat_tensor, lon_tensor, edge_index, masks_path)
val_dataset = ReallyLazyGraphDataset(val_idx, values_path, lat_tensor, lon_tensor, edge_index, masks_path)
test_dataset = ReallyLazyGraphDataset(test_idx, values_path, lat_tensor, lon_tensor, edge_index, masks_path)
all_dataset = ReallyLazyGraphDataset(full_idx, values_path, lat_tensor, lon_tensor, edge_index, masks_path)
radiosonde_dataset = ReallyLazyGraphDataset(full_idx, radiosonde_path, lat_tensor, lon_tensor, edge_index, masks_path)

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


free_mem = [torch.cuda.mem_get_info(i)[0] for i in range(torch.cuda.device_count())]
best_gpu = free_mem.index(max(free_mem))
#device = torch.device(f"cuda:{best_gpu}" if torch.cuda.is_available() else "cpu")
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(device)
#model = GraphAutoencoder(in_dim=3, hidden_dim=64, num_layers=4)
model = UpgradedGraphAutoencoder(in_dim=3, hidden_dim=64, num_layers=4, heads=1)
model = PyGDataParallel(model, device_ids=[0, 1])  # Use DataParallel for multi-GPU training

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
        patience=6,
        cooldown=2,
        min_lr=1e-6,
    )
    # Initialize GradScaler for AMP
    if use_amp: 
        scaler = GradScaler()

    print("Start training.")
    best_val_loss = float("inf")
    resume_from = None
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
                pred = model(batch)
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
                pred = model(batch.x)
                loss = F.mse_loss(pred[batch.mask], batch.y[batch.mask])
                val_loss += loss.item()
        val_loss /= len(val_loader)

        # --- Early Stopping Logic ---
        if mode == 'min':
            if val_loss < best_val_loss - min_delta:
                best_val_loss = val_loss
                epochs_no_improve = 0
                # Save the "best" model found so far
                torch.save(model.state_dict(), f"{EXP_PREFIX}_best_model.pt")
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
            pred = model(batch)
            loss = F.mse_loss(pred, batch.y)
            test_loss += loss.item()
    test_loss /= len(test_loader)

    print(f"\nTest Loss: {test_loss:.4f}")

else:
    best_epoch_state = torch.load(f"final_best_model.pt", map_location=device)  # use the latest or best

    model.load_state_dict(best_epoch_state)
    model.eval()

    # pick indices from test set
    for test_num in range(0, 13):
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

if do_radiosonde_reconstruction:

    era5_vwind_reconstructed = np.zeros((len(all_dataset), len(grid_lats)))
    radiosonde_vwind_reconstructed = np.zeros((len(radiosonde_dataset), len(grid_lats)))

    epoch_state = torch.load("mae_epoch_state_100.pt", map_location=device)  # use the latest or best
    model.load_state_dict(epoch_state["model_state_dict"])
    model.eval()

    # -----------------------------
    # ERA5 Reconstruction
    # -----------------------------
    n_all = len(all_dataset)
    all_loss = 0.0
    with torch.no_grad():
        for (i,sample) in enumerate(all_dataset):
            print(i," / ", n_all)
            sample = sample.to(device)
            # prediction
            pred = model(sample)
            vwind_reconstructed = pred.cpu().numpy() * std_vwind + mean_vwind
            era5_vwind_reconstructed[i] = vwind_reconstructed

            # evaluation
            loss = F.mse_loss(pred, sample.y)
            all_loss += loss.item()
    all_loss /= len(all_dataset)

    # -----------------------------
    # Radiosonde Reconstruction
    # -----------------------------
    n_rad = len(radiosonde_dataset)
    radiosonde_loss = 0.0
    with torch.no_grad():
        for (i,sample) in enumerate(radiosonde_dataset):
            print(i," / ", n_rad)
            sample = sample.to(device)
            # prediction
            pred = model(sample)
            vwind_reconstructed = pred.cpu().numpy() * std_vwind + mean_vwind
            radiosonde_vwind_reconstructed[i] = vwind_reconstructed

            # evaluation
            loss = F.mse_loss(pred, sample.y)
            radiosonde_loss += loss.item()
    radiosonde_loss /= len(radiosonde_dataset)
    
    print(f"\nERA5 Loss: {all_loss:.4f}")
    print(f"\nRadiosonde Loss: {radiosonde_loss:.4f}")
    
    # reshape the reconstructed data to match the original shape
    era5_vwind_reconstructed = era5_vwind_reconstructed.reshape(len(all_dataset)//len(grid_levels), len(grid_levels), len(grid_lats))
    radiosonde_vwind_reconstructed = radiosonde_vwind_reconstructed.reshape(len(radiosonde_dataset)//len(grid_levels), len(grid_levels), len(grid_lats))

    np.save("era5_vwind_reconstructed.npy", era5_vwind_reconstructed)
    np.save("radiosonde_vwind_reconstructed.npy", radiosonde_vwind_reconstructed)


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