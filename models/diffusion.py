import torch
import torch.nn as nn
import numpy as np
from typing import Dict

class DiffusionModel(nn.Module):
    def __init__(self, model, timesteps=1000, beta_schedule='linear'):
        super().__init__()
        self.model = model
        self.timesteps = timesteps
        
        if beta_schedule == 'linear':
            self.betas = torch.linspace(1e-4, 0.02, timesteps)
        elif beta_schedule == 'cosine':
            s = 0.008
            steps = timesteps + 1
            x = torch.linspace(0, timesteps, steps)
            alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
            alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
            betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
            self.betas = torch.clip(betas, 0.0001, 0.9999)
        else:
            raise ValueError(f"Unknown beta schedule: {beta_schedule}")
            
        self.alphas = 1. - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1. - self.alphas_cumprod)
        
    def forward_diffusion(self, x0: torch.Tensor, t: torch.Tensor) -> tuple:
        """Add noise to the input at timestep t"""
        noise = torch.randn_like(x0)
        sqrt_alpha_cumprod_t = self.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
        sqrt_one_minus_alpha_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
        
        noisy_x = sqrt_alpha_cumprod_t * x0 + sqrt_one_minus_alpha_cumprod_t * noise
        return noisy_x, noise
    
    @torch.no_grad()
    def sample(self, conditions: Dict, num_samples: int = 1) -> torch.Tensor:
        """Sample from the diffusion model"""
        self.model.eval()
        
        # Start from random noise
        x = torch.randn(num_samples, 1, *conditions['dem'].shape[-2:])
        x = x.to(conditions['dem'].device)
        
        # Reverse diffusion process
        for t in reversed(range(self.timesteps)):
            t_batch = torch.full((num_samples,), t, device=x.device, dtype=torch.long)
            
            # Predict noise
            pred_noise = self.model(x, t_batch, conditions)
            
            # Compute coefficients for reverse step
            alpha_t = self.alphas[t]
            alpha_cumprod_t = self.alphas_cumprod[t]
            beta_t = self.betas[t]
            
            if t > 0:
                noise = torch.randn_like(x)
            else:
                noise = 0
                
            # Reverse diffusion step
            x = (1 / torch.sqrt(alpha_t)) * (
                x - ((1 - alpha_t) / torch.sqrt(1 - alpha_cumprod_t)) * pred_noise
            ) + torch.sqrt(beta_t) * noise
            
        return torch.clamp(x, 0, 1)
    
    def forward(self, conditions: Dict, num_samples: int = 1) -> torch.Tensor:
        """Forward pass for inference"""
        return self.sample(conditions, num_samples)