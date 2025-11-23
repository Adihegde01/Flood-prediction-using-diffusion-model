import unittest
import torch
import numpy as np
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.condition_encoder import ConditionEncoder
from models.unet import UNet
from models.diffusion import DiffusionModel

class TestModelArchitectures(unittest.TestCase):
    
    def setUp(self):
        self.batch_size = 2
        self.grid_size = (64, 64)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    def test_condition_encoder(self):
        """Test condition encoder forward pass"""
        encoder = ConditionEncoder().to(self.device)
        
        # Create dummy inputs
        rainfall = torch.randn(self.batch_size, 24, *self.grid_size).to(self.device)
        dem = torch.randn(self.batch_size, 1, *self.grid_size).to(self.device)
        lulc = torch.randint(1, 7, (self.batch_size, *self.grid_size)).to(self.device)
        
        # Forward pass
        encoded = encoder(rainfall, dem, lulc)
        
        self.assertEqual(encoded.shape, (self.batch_size, 256, *self.grid_size))
        self.assertFalse(torch.isnan(encoded).any())
        self.assertFalse(torch.isinf(encoded).any())
    
    def test_unet_architecture(self):
        """Test U-Net forward pass"""
        unet = UNet().to(self.device)
        
        # Create dummy inputs
        x = torch.randn(self.batch_size, 1, *self.grid_size).to(self.device)
        condition = torch.randn(self.batch_size, 256, *self.grid_size).to(self.device)
        
        # Forward pass
        output = unet(x, condition)
        
        self.assertEqual(output.shape, (self.batch_size, 1, *self.grid_size))
        self.assertTrue(torch.all(output >= 0))
        self.assertTrue(torch.all(output <= 1))  # Sigmoid output
        self.assertFalse(torch.isnan(output).any())
    
    def test_diffusion_forward(self):
        """Test diffusion forward process"""
        unet = UNet().to(self.device)
        diffusion = DiffusionModel(unet, timesteps=100).to(self.device)
        
        # Create dummy input
        x0 = torch.rand(self.batch_size, 1, *self.grid_size).to(self.device)
        t = torch.randint(0, 100, (self.batch_size,)).to(self.device)
        
        # Forward diffusion
        noisy_x, noise = diffusion.forward_diffusion(x0, t)
        
        self.assertEqual(noisy_x.shape, x0.shape)
        self.assertEqual(noise.shape, x0.shape)
        self.assertFalse(torch.isnan(noisy_x).any())
    
    def test_diffusion_sampling(self):
        """Test diffusion sampling process"""
        unet = UNet().to(self.device)
        diffusion = DiffusionModel(unet, timesteps=10).to(self.device)  # Few steps for speed
        
        # Create dummy conditions
        conditions = {
            'rainfall': torch.randn(self.batch_size, 24, *self.grid_size).to(self.device),
            'dem': torch.randn(self.batch_size, 1, *self.grid_size).to(self.device),
            'lulc': torch.randint(1, 7, (self.batch_size, *self.grid_size)).to(self.device)
        }
        
        # Sample from model
        with torch.no_grad():
            samples = diffusion.sample(conditions, num_samples=self.batch_size)
        
        self.assertEqual(samples.shape, (self.batch_size, 1, *self.grid_size))
        self.assertTrue(torch.all(samples >= 0))
        self.assertTrue(torch.all(samples <= 1))
    
    def test_model_parameters(self):
        """Test that models have trainable parameters"""
        encoder = ConditionEncoder()
        unet = UNet()
        
        encoder_params = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
        unet_params = sum(p.numel() for p in unet.parameters() if p.requires_grad)
        
        self.assertGreater(encoder_params, 0)
        self.assertGreater(unet_params, 0)
        self.assertGreater(unet_params, encoder_params)  # UNet should be larger
    
    def test_gradient_flow(self):
        """Test that gradients flow through the model"""
        encoder = ConditionEncoder().to(self.device)
        unet = UNet().to(self.device)
        diffusion = DiffusionModel(unet, timesteps=100).to(self.device)
        
        # Create dummy data
        rainfall = torch.randn(self.batch_size, 24, *self.grid_size).to(self.device)
        dem = torch.randn(self.batch_size, 1, *self.grid_size).to(self.device)
        lulc = torch.randint(1, 7, (self.batch_size, *self.grid_size)).to(self.device)
        flood_mask = torch.rand(self.batch_size, 1, *self.grid_size).to(self.device)
        
        conditions = {
            'rainfall': rainfall,
            'dem': dem,
            'lulc': lulc
        }
        
        # Forward pass with gradient computation
        t = torch.randint(0, 100, (self.batch_size,)).to(self.device)
        noisy_maps, noise = diffusion.forward_diffusion(flood_mask, t)
        pred_noise = unet(noisy_maps, t, encoder(rainfall, dem, lulc))
        
        # Compute loss and backward pass
        loss = torch.nn.functional.mse_loss(pred_noise, noise)
        loss.backward()
        
        # Check gradients
        for name, param in unet.named_parameters():
            if param.requires_grad:
                self.assertIsNotNone(param.grad, f"Gradient is None for {name}")
                self.assertFalse(torch.all(param.grad == 0), f"Zero gradient for {name}")

if __name__ == '__main__':
    unittest.main()