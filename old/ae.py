#%%
do_training = True
do_diagnostics = False
do_visualisation = False
EXP_ID = "v28"


# --- Training Parameters ---
use_distributed = False # distributed training
use_compile = True
use_amp = True # mixed precision training
use_gradient_clipping = True


LOG = False
from pathlib import Path
BASE_PATH = Path("/perm/pazz/NN4dvar/autoencoder")
DATA = BASE_PATH / "data"
CHECKPOINTS = BASE_PATH / "checkpoints"
WEIGHTS = BASE_PATH / "weights"
GRAPH = BASE_PATH / "graph"
FIGS = BASE_PATH / "figs" / EXP_ID #(EXP_ID+"_4")

if EXP_ID in [f"v{i}" for i in range(14,30)]: 
    # == "v14" or EXP_ID == "v15" or EXP_ID == "v16" or EXP_ID == "v17" or EXP_ID == "v18" or EXP_ID == "v19" or EXP_ID == "v20" or EXP_ID == "v21" or EXP_ID == "v22" or EXP_ID == "v23" or EXP_ID == "v24":
    K_FINE = 12
    K_COARSE = 12 
    RES_RATIO = 4
    N_SUBGRAPHS = 5 
else:
    K_FINE = 6
    K_COARSE = 5 
    RES_RATIO = 8
    N_SUBGRAPHS = 4 

BATCH_SIZE = 1
NUM_EPOCHS = 200



# --- Early Stopping Parameters ---
patience = 10              # How many epochs to wait after last improvement
min_delta = 0.0001         # Minimum change to be considered an improvement
monitor_metric = 'val_loss' # We will monitor validation loss
mode = 'min'               # We want to minimize validation loss

# --- Initialize Early Stopping Tracking Variables ---
best_val_loss = float('inf') # Initialize with a very high value since we're minimizing loss
epochs_no_improve = 0
early_stop_triggered = False


#%%
import numpy as np
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch_geometric.loader import DataLoader as GeoDataLoader
from torch.utils.checkpoint import checkpoint
from torch.amp import autocast, GradScaler
from scheduler import WarmupScheduler
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from collections import OrderedDict
from utilities import *

import importlib

import diagnostics
importlib.reload(diagnostics)

import custom_loss
importlib.reload(custom_loss)

torch.set_float32_matmul_precision('high')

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
    
    torch.save(edge_index, GRAPH / f"{EXP_ID}_edge_index_ae.pt")
else:
    # Load edge_index from file
    edge_index = torch.load(GRAPH / f"{EXP_ID}_edge_index_ae.pt")



# -----------------------------
# Define variables
# -----------------------------

# Atmospheric variables
levels = [5,10,20,30,50,70,100,150,200,300,400,500,600,700,800,850,925,1000] # pressure levels in hPa
variables = ["u", "v", "z", "t", "q","o3"] # zonal wind, meridional wind, geopotential, temperature, specific humidity
combinations = [f"{var}{level}" for var in variables for level in levels]

# Surface variables
surface_variables = ["t2m", "msl", "sd", "siconc2","sst2","stl1"]

# Static variables
static_variables = ["lats", "lons", "lnsurfgeo", "lsm"] # normalized logarithm of surface geopotential

# Combine all variables
time_varying_variables = combinations + surface_variables
reconstructed_variables = combinations + surface_variables
IN_DIM = len(time_varying_variables+static_variables)
OUT_DIM = len(reconstructed_variables)


# -----------------------------
# Prepare More Input Features 
# -----------------------------

import datasets
importlib.reload(datasets)


scalers_mean = np.load(DATA / "scalers_mean.npz")
scalers_std  = np.load(DATA / "scalers_std.npz")

nt = np.load(DATA / f"{time_varying_variables[0]}.npy", mmap_mode='r').shape[0]
nnode = grid_lats.shape[0]

# start_year = 1980
# end_year = 2022

start_idx = 0
end_idx = nt

# Dataset splits
n_train = int(0.8 * nt)
n_val = int(0.13 * nt)
n_test = nt - n_train - n_val

train_idx = range(start_idx, start_idx + n_train)
val_idx = range(start_idx + n_train, start_idx + n_train + n_val)
test_idx = range(start_idx + n_train + n_val, end_idx) #test_idx = range(0, nt)
full_idx = range(start_idx,end_idx)


train_dataset = datasets.ReallyLazyGraphDataset_v2(
    train_idx, DATA, \
    time_varying_variables,static_variables, \
    reconstructed_variables)
nnn=len(train_dataset)
val_dataset   = datasets.ReallyLazyGraphDataset_v2(
    val_idx, DATA, \
    time_varying_variables, static_variables, \
    reconstructed_variables)
test_dataset  = datasets.ReallyLazyGraphDataset_v2(
    test_idx, DATA, \
    time_varying_variables, static_variables, \
    reconstructed_variables)
all_dataset  = datasets.ReallyLazyGraphDataset_v2(
    full_idx, DATA, \
    time_varying_variables, static_variables, \
    reconstructed_variables)

train_loader = GeoDataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                             num_workers=4, pin_memory=True, persistent_workers=True)
val_loader = GeoDataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                           num_workers=4, pin_memory=True, persistent_workers=True)
test_loader = GeoDataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=4, pin_memory=True, persistent_workers=True)
all_loader = GeoDataLoader(all_dataset, batch_size=BATCH_SIZE, shuffle=False,
                           num_workers=4, pin_memory=True, persistent_workers=True)


#%%
free_mem = [torch.cuda.mem_get_info(i)[0] for i in range(torch.cuda.device_count())]
if free_mem != [] and torch.cuda.is_available():
    best_gpu = free_mem.index(max(free_mem))
    device = torch.device(f"cuda:{best_gpu}")
    print(f"Free memory on GPUs: {free_mem}")
else:
    device = torch.device("cpu")
    print(f"Using device: {device}")

edge_index = edge_index.to(device)

# -----------------------------
# Model Initialization
# -----------------------------


if EXP_ID == "v11":
    HIDDEN_DIMS = [128,128,128,128,64,64,64,64,32,32,32] # encoder order
    LATENT_DIM = 32
    HEADS = 4
    GAT_DROPOUT = 0.3
    FEATURE_DROPOUT = 0.4

if EXP_ID == "v12":
    HIDDEN_DIMS = [512, 384, 256] # encoder order
    LATENT_DIM = 192
    HEADS = 8
    GAT_DROPOUT = 0.1
    FEATURE_DROPOUT = 0.2

if EXP_ID == "v13" or EXP_ID == "v14":
    HIDDEN_DIMS = [512, 384, 256, 192] # encoder order
    LATENT_DIM = 128
    HEADS = 8
    GAT_DROPOUT = 0.05
    FEATURE_DROPOUT = 0.1

    import models2
    importlib.reload(models2)
    model = models2.ProgressiveGraphAutoencoder(in_dim=IN_DIM, encoder_hidden_dims=HIDDEN_DIMS, decoder_hidden_dims=HIDDEN_DIMS[::-1], latent_dim=LATENT_DIM, out_dim=OUT_DIM,\
                                        graph = edge_index, heads=HEADS, gat_dropout=GAT_DROPOUT, feature_dropout=FEATURE_DROPOUT).to(device)


if EXP_ID == "v15":
    HIDDEN_DIMS = [512, 384, 256, 192] # encoder order
    LATENT_DIM = 128
    HEADS = 8
    GAT_DROPOUT = 0.05
    FEATURE_DROPOUT = 0.1

    import models3
    importlib.reload(models3)
    model = models3.ProgressiveGraphAutoencoder(in_dim=IN_DIM, encoder_hidden_dims=HIDDEN_DIMS, decoder_hidden_dims=HIDDEN_DIMS[::-1], latent_dim=LATENT_DIM, out_dim=OUT_DIM,\
                                        graph = edge_index, heads=HEADS, gat_dropout=GAT_DROPOUT, feature_dropout=FEATURE_DROPOUT, preserve_details_L1 = True, preserve_details_L2 = False, preserve_details_L3 = False).to(device)

if EXP_ID == "v16":
    HIDDEN_DIMS = [512, 384, 256, 192] # encoder order
    LATENT_DIM = 128
    HEADS = 8
    GAT_DROPOUT = 0.05
    FEATURE_DROPOUT = 0.1

    import models3
    importlib.reload(models3)
    model = models3.ProgressiveGraphAutoencoder(in_dim=IN_DIM, encoder_hidden_dims=HIDDEN_DIMS, decoder_hidden_dims=HIDDEN_DIMS[::-1], latent_dim=LATENT_DIM, out_dim=OUT_DIM,\
                                        graph = edge_index, heads=HEADS, gat_dropout=GAT_DROPOUT, feature_dropout=FEATURE_DROPOUT, preserve_details_L1 = True, preserve_details_L2 = True, preserve_details_L3 = False).to(device)


if EXP_ID == "v17":
    HIDDEN_DIMS = [128, 128, 128] # encoder order
    LATENT_DIM = 128
    HEADS = 8
    GAT_DROPOUT = 0.05
    FEATURE_DROPOUT = 0.1

    import models3
    importlib.reload(models3)
    model = models3.ProgressiveGraphAutoencoder(in_dim=IN_DIM, encoder_hidden_dims=HIDDEN_DIMS, decoder_hidden_dims=HIDDEN_DIMS[::-1], latent_dim=LATENT_DIM, out_dim=OUT_DIM,\
                                        graph = edge_index, heads=HEADS, gat_dropout=GAT_DROPOUT, feature_dropout=FEATURE_DROPOUT, preserve_details_L1 = True, preserve_details_L2 = True, preserve_details_L3 = False).to(device)


if EXP_ID == "v18":
    HIDDEN_DIMS = [128, 128, 128] # encoder order
    LATENT_DIM = 128
    HEADS = 8
    GAT_DROPOUT = 0.05
    FEATURE_DROPOUT = 0.1

    import models3
    importlib.reload(models3)
    model = models3.ProgressiveGraphAutoencoder(in_dim=IN_DIM, encoder_hidden_dims=HIDDEN_DIMS, decoder_hidden_dims=HIDDEN_DIMS[::-1], latent_dim=LATENT_DIM, out_dim=OUT_DIM,\
                                        graph = edge_index, heads=HEADS, gat_dropout=GAT_DROPOUT, feature_dropout=FEATURE_DROPOUT, preserve_details_L1 = True, preserve_details_L2 = True, preserve_details_L3 = True).to(device)


if EXP_ID == "v19":
    HIDDEN_DIMS = [128, 128, 128] # encoder order
    LATENT_DIM = 128
    HEADS = 8
    GAT_DROPOUT = 0.1
    FEATURE_DROPOUT = 0.2
    LATENT_DROPOUT = 0.1
    LATENT_NOISE_STD = 0.05

    import models4
    importlib.reload(models4)
    model = models4.ProgressiveGraphAutoencoder(in_dim=IN_DIM, encoder_hidden_dims=HIDDEN_DIMS, decoder_hidden_dims=HIDDEN_DIMS[::-1], latent_dim=LATENT_DIM, out_dim=OUT_DIM,\
                                        graph = edge_index, heads=HEADS, gat_dropout=GAT_DROPOUT, feature_dropout=FEATURE_DROPOUT, latent_dropout=LATENT_DROPOUT, latent_noise_std=LATENT_NOISE_STD, preserve_details=True).to(device)


if EXP_ID == "v20" or EXP_ID == "v21":
    HIDDEN_DIMS = [128, 128, 128] # encoder order
    LATENT_DIM = 128
    HEADS = 8
    GAT_DROPOUT = 0.1
    FEATURE_DROPOUT = 0.2
    LATENT_DROPOUT = 0.1
    LATENT_NOISE_STD = 0.05

    import models4
    importlib.reload(models4)
    model = models4.ProgressiveGraphAutoencoder(in_dim=IN_DIM, encoder_hidden_dims=HIDDEN_DIMS, decoder_hidden_dims=HIDDEN_DIMS[::-1], latent_dim=LATENT_DIM, out_dim=OUT_DIM,\
                                        graph = edge_index, heads=HEADS, gat_dropout=GAT_DROPOUT, feature_dropout=FEATURE_DROPOUT, latent_dropout=LATENT_DROPOUT, latent_noise_std=LATENT_NOISE_STD, preserve_details=True).to(device)


if EXP_ID == "v22":
    HIDDEN_DIMS = [128, 128, 128] # encoder order
    LATENT_DIM = 128
    HEADS = 8
    GAT_DROPOUT = 0.1
    FEATURE_DROPOUT = 0.2
    LATENT_DROPOUT = 0.1
    LATENT_NOISE_STD = 0.05

    import models5
    importlib.reload(models5)
    model = models5.ProgressiveGraphAutoencoder(in_dim=IN_DIM, encoder_hidden_dims=HIDDEN_DIMS, decoder_hidden_dims=HIDDEN_DIMS[::-1], latent_dim=LATENT_DIM, out_dim=OUT_DIM,\
                                        graph = edge_index, heads=HEADS, gat_dropout=GAT_DROPOUT, feature_dropout=FEATURE_DROPOUT, latent_dropout=LATENT_DROPOUT, latent_noise_std=LATENT_NOISE_STD, \
                                            anti_smoothing=True, preserve_details=True).to(device)


if EXP_ID == "v23":
    HIDDEN_DIMS = [128, 128, 128] # encoder order
    LATENT_DIM = 128
    HEADS = 8
    GAT_DROPOUT = 0.1
    FEATURE_DROPOUT = 0.2
    LATENT_DROPOUT = 0.1
    LATENT_NOISE_STD = 0.05

    import models6
    importlib.reload(models6)
    model = models6.ProgressiveGraphAutoencoder(in_dim=IN_DIM, encoder_hidden_dims=HIDDEN_DIMS, decoder_hidden_dims=HIDDEN_DIMS[::-1], latent_dim=LATENT_DIM, out_dim=OUT_DIM,\
                                        graph = edge_index, heads=HEADS, gat_dropout=GAT_DROPOUT, feature_dropout=FEATURE_DROPOUT, latent_dropout=LATENT_DROPOUT, latent_noise_std=LATENT_NOISE_STD, preserve_details=True).to(device)


if EXP_ID == "v24":
    HIDDEN_DIMS = [128, 128, 128] # encoder order
    LATENT_DIM = 128
    HEADS = 8
    GAT_DROPOUT = 0.1
    FEATURE_DROPOUT = 0.2
    LATENT_DROPOUT = 0.1
    LATENT_NOISE_STD = 0.05

    import models7
    importlib.reload(models7)
    model = models7.ProgressiveGraphAutoencoder(in_dim=IN_DIM, encoder_hidden_dims=HIDDEN_DIMS, decoder_hidden_dims=HIDDEN_DIMS[::-1], latent_dim=LATENT_DIM, out_dim=OUT_DIM,\
                                        graph = edge_index, heads=HEADS, gat_dropout=GAT_DROPOUT, feature_dropout=FEATURE_DROPOUT, latent_dropout=LATENT_DROPOUT, latent_noise_std=LATENT_NOISE_STD, \
                                            preserve_details=True, use_residuals=True).to(device)


if EXP_ID == "v25":
    HIDDEN_DIMS = [128, 128, 128] # encoder order
    LATENT_DIM = 128
    HEADS = 8
    GAT_DROPOUT = 0.1
    FEATURE_DROPOUT = 0.2
    LATENT_DROPOUT = 0.1
    LATENT_NOISE_STD = 0.05

    import models7
    importlib.reload(models7)
    model = models7.ProgressiveGraphAutoencoder(in_dim=IN_DIM, encoder_hidden_dims=HIDDEN_DIMS, decoder_hidden_dims=HIDDEN_DIMS[::-1], latent_dim=LATENT_DIM, out_dim=OUT_DIM,\
                                        graph = edge_index, heads=HEADS, gat_dropout=GAT_DROPOUT, feature_dropout=FEATURE_DROPOUT, latent_dropout=LATENT_DROPOUT, latent_noise_std=LATENT_NOISE_STD, \
                                            preserve_details=True, use_residuals=True).to(device)


if EXP_ID == "v26":
    HIDDEN_DIMS = [128, 96, 64] # encoder order
    LATENT_DIM = 48
    HEADS = 8
    GAT_DROPOUT = 0.1
    FEATURE_DROPOUT = 0.2
    LATENT_DROPOUT = 0.1
    LATENT_NOISE_STD = 0.05

    import models7
    importlib.reload(models7)
    model = models7.ProgressiveGraphAutoencoder(in_dim=IN_DIM, encoder_hidden_dims=HIDDEN_DIMS, decoder_hidden_dims=HIDDEN_DIMS[::-1], latent_dim=LATENT_DIM, out_dim=OUT_DIM,\
                                        graph = edge_index, heads=HEADS, gat_dropout=GAT_DROPOUT, feature_dropout=FEATURE_DROPOUT, latent_dropout=LATENT_DROPOUT, latent_noise_std=LATENT_NOISE_STD, \
                                            preserve_details=True, use_residuals=True).to(device)


if EXP_ID == "v27":
    HIDDEN_DIMS = [128, 96, 64, 48] # encoder order
    LATENT_DIM = 32
    HEADS = 8
    GAT_DROPOUT = 0.1
    FEATURE_DROPOUT = 0.2
    LATENT_DROPOUT = 0.1
    LATENT_NOISE_STD = 0.05

    import models7
    importlib.reload(models7)
    model = models7.ProgressiveGraphAutoencoder(in_dim=IN_DIM, encoder_hidden_dims=HIDDEN_DIMS, decoder_hidden_dims=HIDDEN_DIMS[::-1], latent_dim=LATENT_DIM, out_dim=OUT_DIM,\
                                        graph = edge_index, heads=HEADS, gat_dropout=GAT_DROPOUT, feature_dropout=FEATURE_DROPOUT, latent_dropout=LATENT_DROPOUT, latent_noise_std=LATENT_NOISE_STD, \
                                            preserve_details=True, use_residuals=True).to(device)


if EXP_ID == "v28":
    HIDDEN_DIMS = [128, 96, 64] # encoder order
    LATENT_DIM = 48
    HEADS = 8
    GAT_DROPOUT = 0.1
    FEATURE_DROPOUT = 0.2
    LATENT_DROPOUT = 0.1
    LATENT_NOISE_STD = 0.05

    import models8
    importlib.reload(models8)
    model = models8.ProgressiveGraphAutoencoder(in_dim=IN_DIM, encoder_hidden_dims=HIDDEN_DIMS, decoder_hidden_dims=HIDDEN_DIMS[::-1], latent_dim=LATENT_DIM, out_dim=OUT_DIM,\
                                        graph = edge_index, heads=HEADS, gat_dropout=GAT_DROPOUT, feature_dropout=FEATURE_DROPOUT, latent_dropout=LATENT_DROPOUT, latent_noise_std=LATENT_NOISE_STD, \
                                            preserve_details=True, use_residuals=True).to(device)


print("Static variables:", static_variables)
print("Time-varying variables:", time_varying_variables)
print("Reconstructed variables:", reconstructed_variables)
print("Input dimension:", IN_DIM)
print("Output dimension:", OUT_DIM)
print("Hidden dimensions:", HIDDEN_DIMS)
print("Latent dimension:", LATENT_DIM)

if do_training:
    # -----------------------------
    # Training Loop
    # -----------------------------
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)

    scheduler = ReduceLROnPlateau(
        optimizer,
        mode='min',          # we want validation loss to decrease
        factor=0.5,          # multiply LR by 0.5 when triggered
        patience=5,          # wait 5 epochs with no improvement
        cooldown=2,
        min_lr=1e-6,         # don’t go below this LR
    )

    # Initialize GradScaler for AMP
    if use_amp: 
        scaler = GradScaler()

    print("Start training.")
    best_val_loss = float("inf")
    resume_from = None #CHECKPOINTS / f"{EXP_ID}_epoch_state_24.pt" #None#"checkpoint_epoch_19.pt"
    start_epoch = 0
    end_epoch=NUM_EPOCHS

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

    for epoch in range(start_epoch,end_epoch):
        torch.cuda.synchronize()

        if LOG:
            initial_allocated_gb = torch.cuda.memory_allocated() / (1024**3)
            initial_reserved_gb = torch.cuda.memory_reserved() / (1024**3) 
            print(f"GPU memory BEFORE training loop: Allocated={initial_allocated_gb:.2f} GB, Reserved={initial_reserved_gb:.2f} GB")

        start_time = time.time()
        model.train()
        train_loss = 0.0
        # grad_norms = np.zeros(len(train_loader.dataset))

        for i,batch in enumerate(train_loader):
            # if i >= 1000:
            #     break
            # if i%10 == 0:
            #     print(i*BATCH_SIZE,nnn,time.time()-start_time)
            # Memory state before moving batch to device
            if LOG:
                print(f"Batch {i} - raw x shape: {batch.x.shape}")
                current_allocated_gb = torch.cuda.memory_allocated() / (1024**3)
                current_reserved_gb = torch.cuda.memory_reserved() / (1024**3)
                print(f"  Before batch.to(device): Allocated={current_allocated_gb:.2f} GB, Reserved={current_reserved_gb:.2f} GB")

            batch = batch.to(device)
            # Memory state after moving batch to device
            if LOG:
                current_allocated_gb = torch.cuda.memory_allocated() / (1024**3)
                current_reserved_gb = torch.cuda.memory_reserved() / (1024**3)
                print(f"  Before batch.to(device): Allocated={current_allocated_gb:.2f} GB, Reserved={current_reserved_gb:.2f} GB")
                print(f"Batch {i} - x on device shape: {batch.x.shape}, Memory: {batch.x.element_size() * batch.x.numel() / (1024**2):.2f} MB")
                #print(f"Batch {i} - edge_index on device shape: {batch.edge_index.shape}, Memory: {batch.edge_index.element_size() * batch.edge_index.numel() / (1024**2):.2f} MB")
            
            with autocast(device_type='cuda'):
                pred,latent = model(batch.x, return_latent=True)
    
                loss = F.mse_loss(pred, batch.y)
                latent_variance = torch.var(latent, dim=0).mean()
                latent_mean_abs = torch.abs(latent).mean()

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
                if use_gradient_clipping:
                    total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    if torch.isinf(total_norm) or torch.isnan(total_norm):
                        print(f"Gradient exploded — skipping step {i:d}")
                        optimizer.zero_grad()
                        scaler.update()
                        continue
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
                pred = model(batch.x)
                loss = F.mse_loss(pred, batch.y)
                val_loss += loss.item()

        val_loss /= len(val_loader)

        # Diagnostic every 10 epochs
        if do_diagnostics and epoch % 10 == 0:
            attention_entropy = diagnostics.analyze_attention_patterns(model, train_dataset, edge_index)
            feature_stats = diagnostics.analyze_feature_patterns(model, train_dataset, edge_index)
            
            print(f"Epoch {epoch}:")
            print(f"  Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            print(f"  Attention Entropy: {attention_entropy}")
            print(f"  Dead Neurons: {[stats['dead_neurons'] for stats in feature_stats.values()]}")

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
        }, CHECKPOINTS / f"{EXP_ID}_epoch_state_{epoch}.pt")

        epoch_duration = time.time() - start_time

        # Step scheduler
        scheduler.step(val_loss)
        current_lr = scheduler.get_last_lr()[0]

        print(f"Epoch {epoch:02d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Latent variance: {latent_variance:.4f} | Latent mean abs: {latent_mean_abs:.4f} "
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
            pred = model(batch.x)
            loss = F.mse_loss(pred, batch.y)
            test_loss += loss.item()

    test_loss /= len(test_loader)
    print(f"\nTest Loss: {test_loss:.4f}")


if do_visualisation:
    best_model = torch.load(WEIGHTS / f"{EXP_ID}_best_model.pt", map_location=device)  # use the latest or best
    # best_model = torch.load(CHECKPOINTS / f"{EXP_ID}_epoch_state_1.pt", map_location=device)

    if use_compile or use_distributed:
        # Load the cleaned state_dict into your model
        model.load_state_dict(clean_state_dict(best_model))
    else:
        model.load_state_dict(best_model)

    model.eval()

    # Choose an example from your dataset (e.g. test set)
    for test_num in range(1):
        sample = test_dataset[test_num]
        sample = sample.to(device)

        with torch.no_grad():
            output, latent = model(sample.x, return_latent=True)

        original_standardised = sample.x.cpu().numpy() 
        reconstructed_standardised  = output.cpu().numpy() 
        original = {}
        reconstructed = {}
        for i, var in enumerate(time_varying_variables):
            print(var)
            print(scalers_std[var], scalers_mean[var])
            original[var] = original_standardised[:,i] * scalers_std[var] + scalers_mean[var]
        for i, var in enumerate(reconstructed_variables):
            reconstructed[var] = reconstructed_standardised[:,i] * scalers_std[var] + scalers_mean[var]

        from visualisation import *
        import os

        os.makedirs(FIGS, exist_ok=True)        
        plot_all_variables(grid_lons, grid_lats, original, reconstructed, FIGS, test_num)

    