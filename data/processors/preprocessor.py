import numpy as np
from typing import Tuple

class GeospatialProcessor:
    def __init__(self, bbox: list, resolution: int = 100):
        self.bbox = bbox
        self.resolution = resolution
        
    def normalize_dem(self, dem: np.ndarray) -> np.ndarray:
        """Normalize DEM data"""
        return (dem - np.mean(dem)) / (np.std(dem) + 1e-8)
    
    def normalize_rainfall(self, rainfall: np.ndarray) -> np.ndarray:
        """Normalize rainfall data"""
        return rainfall / 100.0  # Assuming max 100mm/hr
    
    def create_lulc_onehot(self, lulc: np.ndarray, num_classes: int = 6) -> np.ndarray:
        """Convert categorical LULC to one-hot encoding"""
        return np.eye(num_classes)[lulc - 1]  # Convert to 0-indexed