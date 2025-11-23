import torch
import torch.nn as nn
import torch.nn.functional as F

class ConditionEncoder(nn.Module):
    def __init__(self, hidden_dim: int = 256):
        super().__init__()
        
        # Rainfall encoder (temporal + spatial)
        self.rain_conv = nn.Sequential(
            nn.Conv2d(24, 32, 3, padding=1),  # 24 timesteps
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU()
        )
        
        # DEM encoder
        self.dem_conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU()
        )
        
        # LULC encoder (categorical to embedding)
        self.lulc_embedding = nn.Embedding(7, 32)  # 6 classes + padding
        self.lulc_conv = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU()
        )
        
        # Feature fusion
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(64*3, hidden_dim, 1),
            nn.ReLU()
        )
        
    def forward(self, rainfall: torch.Tensor, dem: torch.Tensor, lulc: torch.Tensor) -> torch.Tensor:
        # rainfall: (B, 24, H, W)
        # dem: (B, 1, H, W)
        # lulc: (B, H, W) categorical
        
        # Encode rainfall
        rain_feat = self.rain_conv(rainfall)  # (B, 64, H, W)
        
        # Encode DEM
        dem_feat = self.dem_conv(dem)  # (B, 64, H, W)
        
        # Encode LULC
        lulc_emb = self.lulc_embedding(lulc)  # (B, H, W, 32)
        lulc_emb = lulc_emb.permute(0, 3, 1, 2)  # (B, 32, H, W)
        lulc_feat = self.lulc_conv(lulc_emb)  # (B, 64, H, W)
        
        # Concatenate and fuse
        combined = torch.cat([rain_feat, dem_feat, lulc_feat], dim=1)  # (B, 192, H, W)
        encoded = self.fusion_conv(combined)  # (B, 256, H, W)
        
        return encoded