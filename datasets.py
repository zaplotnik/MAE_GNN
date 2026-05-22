import numpy as np
import torch
import os # Import os for path joining
from torch.utils.data import Dataset
from torch_geometric.data import Data

class ReallyLazyGraphDataset(Dataset):
    """Releases CPU memory intensity."""
    def __init__(self, indices, value_path, lat_tensor, lon_tensor, mask_path, mask_orog_path=None):
        self.indices = indices
        self.mask_path = mask_path
        self.mask_orog_path = mask_orog_path
        self.value_memmap = np.load(value_path, mmap_mode='r')
        self.mask_memmap = np.load(mask_path, mmap_mode='r')
        if mask_orog_path is not None:
            self.mask_orog_memmap = np.load(mask_orog_path, mmap_mode='r')

        self.lat_tensor = lat_tensor
        self.lon_tensor = lon_tensor

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        t = self.indices[idx]
        val = torch.tensor(self.value_memmap[t], dtype=torch.float32)
        mask = torch.tensor(self.mask_memmap[t], dtype=torch.bool)
        if self.mask_orog_path is not None:
            mask_orog = torch.tensor(self.mask_orog_memmap[t], dtype=torch.bool)

        x = torch.stack([val, self.lat_tensor, self.lon_tensor], dim=1)
        if self.mask_orog_path is not None:
            return Data(x=x, y=val, mask=mask, mask_orog=mask_orog)
        else:
            return Data(x=x, y=val, mask=mask)
