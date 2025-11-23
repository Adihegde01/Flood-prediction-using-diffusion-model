import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.tensorboard import SummaryWriter
import os

class TrainingMonitor:
    def __init__(self, log_dir='runs/flood_diffusion'):
        os.makedirs(log_dir, exist_ok=True)
        self.writer = SummaryWriter(log_dir)
        self.train_losses = []
        self.val_losses = []
        
    def log_training_step(self, step, loss, learning_rate):
        self.writer.add_scalar('Loss/train', loss, step)
        self.writer.add_scalar('LR', learning_rate, step)
        self.train_losses.append(loss)
        
    def log_validation(self, step, val_loss, metrics):
        self.writer.add_scalar('Loss/val', val_loss, step)
        self.val_losses.append(val_loss)
        
        for name, value in metrics.items():
            self.writer.add_scalar(f'Metrics/{name}', value, step)
            
    def log_samples(self, step, conditions, real_masks, generated_masks):
        """Log sample predictions to tensorboard"""
        with torch.no_grad():
            real = real_masks[0, 0].cpu().numpy()
            generated = generated_masks[0, 0].cpu().numpy()
            rainfall = conditions['rainfall'][0, 0].cpu().numpy()
            
            fig, axes = plt.subplots(1, 4, figsize=(16, 4))
            
            # Rainfall
            im0 = axes[0].imshow(rainfall, cmap='Blues')
            axes[0].set_title('Rainfall Input')
            plt.colorbar(im0, ax=axes[0])
            
            # Real flood mask
            im1 = axes[1].imshow(real, cmap='Reds', vmin=0, vmax=1)
            axes[1].set_title('Real Flood Mask')
            plt.colorbar(im1, ax=axes[1])
            
            # Generated flood mask
            im2 = axes[2].imshow(generated, cmap='Reds', vmin=0, vmax=1)
            axes[2].set_title('Generated Flood Mask')
            plt.colorbar(im2, ax=axes[2])
            
            # Difference
            diff = np.abs(real - generated)
            im3 = axes[3].imshow(diff, cmap='viridis', vmin=0, vmax=1)
            axes[3].set_title('Absolute Difference')
            plt.colorbar(im3, ax=axes[3])
            
            plt.tight_layout()
            self.writer.add_figure('Samples/predictions', fig, step)
            plt.close()
            
    def close(self):
        self.writer.close()