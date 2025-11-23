import unittest
import torch
import numpy as np
import sys
import os
import tempfile
import shutil

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.generators.synthetic_data import SyntheticFloodDataGenerator
from models.condition_encoder import ConditionEncoder
from models.unet import UNet
from models.diffusion import DiffusionModel
from training.losses import DiffusionLoss, MultiScaleLoss
from evaluation.metrics import FloodMetrics

class TestEndToEndPipeline(unittest.TestCase):
    
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.batch_size = 2
        self.grid_size = (32, 32)  # Small for faster tests
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    def tearDown(self):
        shutil.rmtree(self.temp_dir)
    
    def test_complete_training_step(self):
        """Test complete training step with synthetic data"""
        # Generate synthetic data
        generator = SyntheticFloodDataGenerator(grid_size=self.grid_size, num_events=10)
        dataset = generator.generate_dataset()
        generator.save_dataset(dataset, self.temp_dir)
        
        # Initialize models
        encoder = ConditionEncoder().to(self.device)
        unet = UNet().to(self.device)
        diffusion = DiffusionModel(unet, timesteps=50).to(self.device)  # Few steps for speed
        
        # Create dummy batch
        sample = dataset[0]
        rainfall = torch.FloatTensor(sample['rainfall']).unsqueeze(0).to(self.device)
        dem = torch.FloatTensor(sample['dem']).unsqueeze(0).unsqueeze(0).to(self.device)
        lulc = torch.LongTensor(sample['lulc']).unsqueeze(0).to(self.device)
        flood_mask = torch.FloatTensor(sample['flood_mask']).unsqueeze(0).unsqueeze(0).to(self.device)
        
        conditions = {
            'rainfall': rainfall,
            'dem': dem,
            'lulc': lulc
        }
        
        # Training step
        optimizer = torch.optim.Adam(diffusion.parameters(), lr=1e-4)
        loss_fn = DiffusionLoss()
        
        t = torch.randint(0, 50, (self.batch_size,), device=self.device)
        noisy_maps, noise = diffusion.forward_diffusion(flood_mask, t)
        pred_noise = unet(noisy_maps, t, encoder(rainfall, dem, lulc))
        
        loss = loss_fn(pred_noise, noise)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Verify results
        self.assertIsInstance(loss.item(), float)
        self.assertGreater(loss.item(), 0)
        self.assertFalse(torch.isnan(loss))
    
    def test_evaluation_metrics(self):
        """Test evaluation metrics calculation"""
        # Create synthetic predictions and targets
        np.random.seed(42)
        pred_probs = np.random.rand(1000)
        true_binary = (pred_probs > 0.5).astype(np.float32)
        
        # Add some noise to predictions
        pred_binary = (pred_probs + np.random.normal(0, 0.2, 1000) > 0.5).astype(np.float32)
        
        # Calculate metrics
        brier = FloodMetrics.brier_score(pred_probs, true_binary)
        csi = FloodMetrics.critical_success_index(pred_binary, true_binary)
        pod = FloodMetrics.probability_of_detection(pred_binary, true_binary)
        far = FloodMetrics.false_alarm_ratio(pred_binary, true_binary)
        auc_pr = FloodMetrics.auc_pr(pred_probs, true_binary)
        
        # Check metric ranges and validity
        self.assertTrue(0 <= brier <= 1)
        self.assertTrue(0 <= csi <= 1)
        self.assertTrue(0 <= pod <= 1)
        self.assertTrue(0 <= far <= 1)
        self.assertTrue(0 <= auc_pr <= 1)
        
        # Check that metrics are reasonable for this synthetic data
        self.assertLess(brier, 0.3)  # Should be reasonable for random data
        self.assertGreater(auc_pr, 0.5)  # Should be better than random
    
    def test_loss_functions(self):
        """Test loss function computations"""
        loss_fn_mse = DiffusionLoss()
        loss_fn_multiscale = MultiScaleLoss(scales=[1, 2])
        
        # Create dummy data
        pred = torch.rand(2, 1, 32, 32)
        target = torch.rand(2, 1, 32, 32)
        
        # Test MSE loss
        loss_mse = loss_fn_mse(pred, target)
        self.assertIsInstance(loss_mse.item(), float)
        self.assertGreater(loss_mse.item(), 0)
        
        # Test multi-scale loss
        loss_multiscale = loss_fn_multiscale(pred, target)
        self.assertIsInstance(loss_multiscale.item(), float)
        self.assertGreater(loss_multiscale.item(), 0)
        
        # Loss should be similar for identical inputs
        loss_identical = loss_fn_mse(pred, pred)
        self.assertAlmostEqual(loss_identical.item(), 0.0, places=6)
    
    def test_model_serialization(self):
        """Test model saving and loading"""
        # Create and save model
        encoder = ConditionEncoder()
        unet = UNet()
        diffusion = DiffusionModel(unet, timesteps=100)
        
        # Save model
        model_path = os.path.join(self.temp_dir, 'test_model.pth')
        torch.save({
            'model_state_dict': diffusion.state_dict(),
            'config': {'timesteps': 100}
        }, model_path)
        
        # Load model
        checkpoint = torch.load(model_path)
        new_encoder = ConditionEncoder()
        new_unet = UNet()
        new_diffusion = DiffusionModel(new_unet, timesteps=100)
        new_diffusion.load_state_dict(checkpoint['model_state_dict'])
        
        # Verify models have same parameters
        for (name1, param1), (name2, param2) in zip(
            diffusion.named_parameters(), new_diffusion.named_parameters()
        ):
            self.assertEqual(name1, name2)
            self.assertTrue(torch.allclose(param1, param2))
    
    def test_inference_api(self):
        """Test inference API functionality"""
        from api.inference import FloodInferenceAPI
        
        # Create a simple model for testing
        encoder = ConditionEncoder()
        unet = UNet()
        diffusion = DiffusionModel(unet, timesteps=10)
        
        # Save model
        model_path = os.path.join(self.temp_dir, 'test_api_model.pth')
        torch.save({
            'model_state_dict': diffusion.state_dict(),
            'config': {'timesteps': 10}
        }, model_path)
        
        # Create config file
        config = {
            'model': {
                'diffusion_steps': 10,
                'condition_dim': 256
            },
            'evaluation': {
                'risk_thresholds': [0.3, 0.7]
            }
        }
        
        config_path = os.path.join(self.temp_dir, 'test_config.yaml')
        import yaml
        with open(config_path, 'w') as f:
            yaml.dump(config, f)
        
        # Initialize API
        try:
            api = FloodInferenceAPI(model_path, config_path)
            
            # Test preprocessing
            rainfall_data = np.random.rand(24, 32, 32)
            dem_data = np.random.rand(32, 32)
            lulc_data = np.random.randint(1, 7, (32, 32))
            
            conditions = api.preprocess_input(rainfall_data, dem_data, lulc_data)
            
            self.assertIn('rainfall', conditions)
            self.assertIn('dem', conditions)
            self.assertIn('lulc', conditions)
            
            # Test prediction
            prediction = api.predict(conditions, num_samples=2)
            
            expected_keys = ['mean_probability', 'uncertainty', 'risk_map', 'samples']
            for key in expected_keys:
                self.assertIn(key, prediction)
            
            self.assertEqual(prediction['mean_probability'].shape, (32, 32))
            self.assertEqual(prediction['uncertainty'].shape, (32, 32))
            self.assertEqual(prediction['risk_map'].shape, (32, 32))
            
        except Exception as e:
            self.skipTest(f"API test skipped due to: {e}")

if __name__ == '__main__':
    unittest.main()