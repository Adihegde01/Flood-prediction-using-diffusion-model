import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiScaleLoss(nn.Module):
    def __init__(self, scales=[1, 2, 4]):
        super().__init__()
        self.scales = scales
        
    def forward(self, pred, target):
        loss = 0
        for scale in self.scales:
            if scale > 1:
                pred_scaled = F.avg_pool2d(pred, scale)
                target_scaled = F.avg_pool2d(target, scale)
            else:
                pred_scaled, target_scaled = pred, target
                
            # Binary cross entropy
            bce_loss = F.binary_cross_entropy(pred_scaled, target_scaled)
            
            # Dice loss for better segmentation
            intersection = (pred_scaled * target_scaled).sum()
            dice_loss = 1 - (2. * intersection + 1e-8) / (pred_scaled.sum() + target_scaled.sum() + 1e-8)
            
            loss += bce_loss + dice_loss
            
        return loss / len(self.scales)

class DiffusionLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.mse_loss = nn.MSELoss()
        
    def forward(self, pred_noise, true_noise):
        return self.mse_loss(pred_noise, true_noise)