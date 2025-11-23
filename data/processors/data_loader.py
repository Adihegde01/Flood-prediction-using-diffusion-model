import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List
import os

class FloodDataset(Dataset):
    def __init__(self, data_dir: str, mode: str = 'train', split_ratio: float = 0.8):
        self.data_dir = data_dir
        self.mode = mode
        self.samples = self._load_samples(split_ratio)
        
    def _load_samples(self, split_ratio: float) -> List[Dict]:
        samples = []
        
        if not os.path.exists(f'{self.data_dir}/flood_events.npy'):
            raise FileNotFoundError(f"No data found in {self.data_dir}. Run synthetic data generation first.")
        
        flood_events = np.load(f'{self.data_dir}/flood_events.npy', allow_pickle=True)
        
        # Split data
        split_idx = int(len(flood_events) * split_ratio)
        if self.mode == 'train':
            events = flood_events[:split_idx]
        else:
            events = flood_events[split_idx:]
        
        for event in events:
            sample = {
                'rainfall': np.load(f"{self.data_dir}/rainfall_{event['id']}.npy"),
                'dem': np.load(f"{self.data_dir}/dem.npy"),
                'lulc': np.load(f"{self.data_dir}/lulc_categorical.npy"),
                'flood_mask': np.load(f"{self.data_dir}/flood_mask_{event['id']}.npy"),
                'event_id': event['id']
            }
            samples.append(sample)
            
        return samples
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        rainfall = torch.FloatTensor(sample['rainfall'])
        dem = torch.FloatTensor(sample['dem'])
        lulc = torch.LongTensor(sample['lulc'])
        flood_mask = torch.FloatTensor(sample['flood_mask'])
        
        # Normalize
        dem = (dem - dem.mean()) / (dem.std() + 1e-8)
        rainfall = rainfall / 100.0
        
        return {
            'rainfall': rainfall,
            'dem': dem.unsqueeze(0),
            'lulc': lulc,
            'flood_mask': flood_mask.unsqueeze(0),
            'event_id': sample['event_id']
        }

def get_data_loaders(data_dir: str, batch_size: int = 16, split_ratio: float = 0.8):
    """Create train and validation data loaders"""
    train_dataset = FloodDataset(data_dir, 'train', split_ratio)
    val_dataset = FloodDataset(data_dir, 'val', split_ratio)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader