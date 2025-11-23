import torch
import torch.nn as nn
import torch.nn.functional as F

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.conv(x)

class UNet(nn.Module):
    def __init__(self, in_channels=1, condition_dim=256, hidden_dims=[64, 128, 256]):
        super().__init__()
        
        # Timestep embedding
        self.time_embed = nn.Sequential(
            nn.Linear(1, 128),
            nn.ReLU(),
            nn.Linear(128, condition_dim)
        )
        
        # Encoder
        self.enc1 = DoubleConv(in_channels, hidden_dims[0])
        self.enc2 = DoubleConv(hidden_dims[0], hidden_dims[1])
        self.enc3 = DoubleConv(hidden_dims[1], hidden_dims[2])
        
        self.pool = nn.MaxPool2d(2)
        
        # Bottleneck with conditioning and time
        self.bottleneck = DoubleConv(hidden_dims[2] + condition_dim, hidden_dims[2])
        
        # Decoder
        self.up2 = nn.ConvTranspose2d(hidden_dims[2], hidden_dims[1], 2, stride=2)
        self.dec2 = DoubleConv(hidden_dims[1] * 2, hidden_dims[1])
        
        self.up1 = nn.ConvTranspose2d(hidden_dims[1], hidden_dims[0], 2, stride=2)
        self.dec1 = DoubleConv(hidden_dims[0] * 2, hidden_dims[0])
        
        self.final = nn.Conv2d(hidden_dims[0], 1, 1)
        
    def forward(self, x, t, condition):
        # x: noisy flood map (B, 1, H, W)
        # t: timestep (B,)
        # condition: encoded features (B, 256, H, W)
        
        # Add timestep embedding to condition
        t_embed = self.time_embed(t.unsqueeze(1).float())  # (B, condition_dim)
        t_embed = t_embed.unsqueeze(-1).unsqueeze(-1)  # (B, condition_dim, 1, 1)
        t_embed = t_embed.expand(-1, -1, condition.shape[2], condition.shape[3])
        condition_with_time = condition + t_embed
        
        # Encoder
        e1 = self.enc1(x)  # (B, 64, H, W)
        e2 = self.enc2(self.pool(e1))  # (B, 128, H/2, W/2)
        e3 = self.enc3(self.pool(e2))  # (B, 256, H/4, W/4)
        
        # Bottleneck with conditioning
        condition_down = F.interpolate(condition_with_time, size=e3.shape[-2:])
        bottleneck_input = torch.cat([e3, condition_down], dim=1)
        b = self.bottleneck(bottleneck_input)
        
        # Decoder with skip connections
        d2 = self.up2(b)  # (B, 128, H/2, W/2)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)
        
        d1 = self.up1(d2)  # (B, 64, H, W)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)
        
        return self.final(d1)  # Remove sigmoid for diffusion training