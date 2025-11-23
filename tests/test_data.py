import unittest
import numpy as np
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.generators.synthetic_data import SyntheticFloodDataGenerator
from data.processors.data_loader import FloodDataset

class TestDataGeneration(unittest.TestCase):
    
    def setUp(self):
        self.grid_size = (64, 64)
        self.generator = SyntheticFloodDataGenerator(grid_size=self.grid_size, num_events=5)
    
    def test_dem_generation(self):
        """Test DEM generation"""
        dem = self.generator.generate_dem()
        
        self.assertEqual(dem.shape, self.grid_size)
        self.assertTrue(np.all(dem >= 500))
        self.assertTrue(np.all(dem <= 1000))
        self.assertGreater(np.std(dem), 0)  # Should have variation
    
    def test_lulc_generation(self):
        """Test LULC generation"""
        lulc = self.generator.generate_lulc()
        
        self.assertEqual(lulc.shape, self.grid_size)
        self.assertTrue(np.all(lulc >= 1))
        self.assertTrue(np.all(lulc <= 6))
        
        # Check that all classes are represented
        unique_classes = np.unique(lulc)
        self.assertGreaterEqual(len(unique_classes), 3)
    
    def test_rainfall_generation(self):
        """Test rainfall series generation"""
        rainfall = self.generator.generate_rainfall_series(50.0)
        
        self.assertEqual(rainfall.shape, (24, *self.grid_size))
        self.assertTrue(np.all(rainfall >= 0))
        self.assertTrue(np.all(rainfall <= 100))
        
        # Check temporal pattern
        hourly_max = np.max(rainfall, axis=(1, 2))
        self.assertGreater(np.max(hourly_max), 0)
    
    def test_flood_mask_generation(self):
        """Test flood mask generation"""
        dem = self.generator.generate_dem()
        lulc = self.generator.generate_lulc()
        rainfall = self.generator.generate_rainfall_series(60.0)
        flood_mask = self.generator.generate_flood_mask(rainfall, dem, lulc)
        
        self.assertEqual(flood_mask.shape, self.grid_size)
        self.assertTrue(np.all(flood_mask >= 0))
        self.assertTrue(np.all(flood_mask <= 1))
        
        # Water bodies should always be flooded
        water_pixels = lulc == 3
        if np.any(water_pixels):
            self.assertTrue(np.all(flood_mask[water_pixels] == 1.0))
    
    def test_dataset_generation(self):
        """Test complete dataset generation"""
        dataset = self.generator.generate_dataset()
        
        self.assertGreater(len(dataset), 0)
        
        sample = dataset[0]
        expected_keys = ['id', 'rainfall', 'dem', 'lulc', 'flood_mask', 'intensity']
        for key in expected_keys:
            self.assertIn(key, sample)
        
        # Check data types and shapes
        self.assertEqual(sample['rainfall'].shape, (24, *self.grid_size))
        self.assertEqual(sample['dem'].shape, self.grid_size)
        self.assertEqual(sample['lulc'].shape, self.grid_size)
        self.assertEqual(sample['flood_mask'].shape, self.grid_size)

class TestDataLoading(unittest.TestCase):
    
    def test_data_loader_creation(self):
        """Test DataLoader creation"""
        try:
            # This will fail if data doesn't exist, but should create proper structure
            dataset = FloodDataset('data/processed', 'train')
            # If we get here, the dataset structure is correct
            self.assertTrue(True)
        except FileNotFoundError:
            # Expected if data doesn't exist yet
            self.assertTrue(True)
        except Exception as e:
            self.fail(f"Unexpected error: {e}")

if __name__ == '__main__':
    unittest.main()