import numpy as np
import pandas as pd
from typing import Dict, List
import torch

class SyntheticFloodDataGenerator:
    def __init__(self, grid_size=(256, 256), num_events=50):
        self.grid_size = grid_size
        self.num_events = num_events
        
    def generate_dem(self) -> np.ndarray:
        """Generate synthetic elevation data for Bangalore"""
        # Create realistic elevation patterns
        dem = np.zeros(self.grid_size)
        
        # Add gradual slope (Bangalore slopes gently)
        x = np.linspace(0, 1, self.grid_size[1])
        y = np.linspace(0, 1, self.grid_size[0])
        X, Y = np.meshgrid(x, y)
        
        # Main slope direction
        dem = 900 - 200 * X - 100 * Y  # ~900m elevation decreasing to ~600m
        
        # Add some random terrain variations
        terrain_noise = np.random.normal(0, 10, self.grid_size)
        dem += terrain_noise
        
        # Add valleys (flood-prone areas)
        valleys = (np.sin(5 * X) * np.sin(5 * Y)) > 0.7
        dem[valleys] -= 20 + np.random.normal(0, 5, np.sum(valleys))
        
        return np.clip(dem, 500, 1000)  # Bangalore elevation range
    
    def generate_lulc(self) -> np.ndarray:
        """Generate synthetic land use/land cover data"""
        lulc = np.zeros(self.grid_size, dtype=np.int8)
        
        # Urban areas (40%)
        urban_mask = np.random.random(self.grid_size) < 0.4
        lulc[urban_mask] = 1  # urban_builtup
        
        # Vegetation (30%)
        veg_mask = (~urban_mask) & (np.random.random(self.grid_size) < 0.5)
        lulc[veg_mask] = 2  # vegetation
        
        # Water bodies (5%)
        water_mask = (~urban_mask) & (~veg_mask) & (np.random.random(self.grid_size) < 0.1)
        lulc[water_mask] = 3  # water_bodies
        
        # Remaining areas
        remaining_mask = lulc == 0
        lulc[remaining_mask] = np.random.choice([4, 5, 6], np.sum(remaining_mask), p=[0.6, 0.3, 0.1])
        # 4: agriculture, 5: wastelands, 6: wetlands
        
        return lulc
    
    def generate_rainfall_series(self, event_intensity: float) -> np.ndarray:
        """Generate realistic rainfall time series"""
        timesteps = 24  # 24 hours of rainfall data
        rainfall = np.zeros((timesteps, *self.grid_size))
        
        # Create spatial rainfall pattern
        for t in range(timesteps):
            # Base rainfall intensity
            base_intensity = event_intensity * np.exp(-(t - 12)**2 / 18)  # Gaussian peak
            
            # Spatial variation
            spatial_pattern = np.random.gamma(2, 0.5, self.grid_size)
            spatial_pattern = spatial_pattern / spatial_pattern.max()
            
            rainfall[t] = base_intensity * spatial_pattern * np.random.lognormal(0, 0.3)
            
        return np.clip(rainfall, 0, 100)  # mm/hr
    
    def generate_flood_mask(self, rainfall: np.ndarray, dem: np.ndarray, lulc: np.ndarray) -> np.ndarray:
        """Generate realistic flood mask based on physical principles"""
        # Calculate total rainfall
        total_rainfall = np.sum(rainfall, axis=0)
        
        # Elevation factor (lower areas flood more)
        elevation_factor = 1 / (1 + np.exp((dem - dem.mean()) / 50))
        
        # Land use runoff coefficients
        runoff_coeff = {
            1: 0.85,  # urban_builtup - high runoff
            2: 0.20,  # vegetation - low runoff
            3: 1.00,  # water_bodies - always flooded
            4: 0.40,  # agriculture - medium runoff
            5: 0.60,  # wastelands - medium-high runoff
            6: 0.90   # wetlands - very high runoff
        }
        
        runoff_map = np.vectorize(runoff_coeff.get)(lulc)
        
        # Calculate flood potential
        flood_potential = total_rainfall * elevation_factor * runoff_map
        
        # Add some spatial correlation
        from scipy.ndimage import gaussian_filter
        flood_potential = gaussian_filter(flood_potential, sigma=2)
        
        # Convert to binary mask with some randomness
        threshold = np.percentile(flood_potential, 85)  # Top 15% areas flood
        flood_mask = (flood_potential > threshold).astype(np.float32)
        
        # Ensure water bodies are always flooded
        flood_mask[lulc == 3] = 1.0
        
        return flood_mask
    
    def generate_dataset(self) -> List[Dict]:
        """Generate complete synthetic dataset"""
        print("Generating synthetic flood dataset...")
        
        # Generate static features
        dem = self.generate_dem()
        lulc = self.generate_lulc()
        
        dataset = []
        for i in range(self.num_events):
            # Vary rainfall intensity
            intensity = np.random.uniform(10, 80)  # Light to heavy rainfall
            
            rainfall = self.generate_rainfall_series(intensity)
            flood_mask = self.generate_flood_mask(rainfall, dem, lulc)
            
            # Only include events with significant flooding
            if np.mean(flood_mask) > 0.05:  # At least 5% area flooded
                dataset.append({
                    'id': f'event_{i:03d}',
                    'rainfall': rainfall.astype(np.float32),
                    'dem': dem.astype(np.float32),
                    'lulc': lulc.astype(np.int8),
                    'flood_mask': flood_mask.astype(np.float32),
                    'intensity': intensity
                })
                
            if (i + 1) % 10 == 0:
                print(f"Generated {i + 1}/{self.num_events} events")
        
        print(f"Dataset generated with {len(dataset)} flood events")
        return dataset
    
    def save_dataset(self, dataset: List[Dict], save_dir: str):
        """Save generated dataset to files"""
        import os
        os.makedirs(save_dir, exist_ok=True)
        
        # Save static features
        np.save(f'{save_dir}/dem.npy', dataset[0]['dem'])
        np.save(f'{save_dir}/lulc_categorical.npy', dataset[0]['lulc'])
        
        # Save events
        events_info = []
        for event in dataset:
            np.save(f"{save_dir}/rainfall_{event['id']}.npy", event['rainfall'])
            np.save(f"{save_dir}/flood_mask_{event['id']}.npy", event['flood_mask'])
            
            events_info.append({
                'id': event['id'],
                'intensity': event['intensity'],
                'flooded_area': np.mean(event['flood_mask'])
            })
        
        np.save(f'{save_dir}/flood_events.npy', events_info)
        print(f"Dataset saved to {save_dir}")

# Generate synthetic data
if __name__ == "__main__":
    generator = SyntheticFloodDataGenerator()
    dataset = generator.generate_dataset()
    generator.save_dataset(dataset, 'data/processed')