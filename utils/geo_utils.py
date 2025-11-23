import numpy as np
from typing import Tuple, List
import rasterio
from rasterio.transform import from_bounds

class GeospatialUtils:
    """Utilities for geospatial data processing"""
    
    @staticmethod
    def bbox_to_transform(bbox: List[float], width: int, height: int):
        """Convert bounding box to affine transform"""
        return from_bounds(bbox[0], bbox[1], bbox[2], bbox[3], width, height)
    
    @staticmethod
    def create_coordinate_grid(bbox: List[float], resolution: float) -> Tuple[np.ndarray, np.ndarray]:
        """Create coordinate grid for given bounding box and resolution"""
        lon_min, lat_min, lon_max, lat_max = bbox
        
        # Calculate grid dimensions
        width = int((lon_max - lon_min) * 111000 / resolution)  # Approx meters per degree
        height = int((lat_max - lat_min) * 111000 / resolution)
        
        # Create coordinate arrays
        lons = np.linspace(lon_min, lon_max, width)
        lats = np.linspace(lat_min, lat_max, height)
        
        return np.meshgrid(lons, lats)
    
    @staticmethod
    def save_geotiff(data: np.ndarray, transform, crs: str, output_path: str):
        """Save data as GeoTIFF file"""
        with rasterio.open(
            output_path,
            'w',
            driver='GTiff',
            height=data.shape[0],
            width=data.shape[1],
            count=1,
            dtype=data.dtype,
            crs=crs,
            transform=transform,
        ) as dst:
            dst.write(data, 1)
    
    @staticmethod
    def calculate_pixel_area(latitude: float, resolution: float) -> float:
        """Calculate pixel area in square meters considering latitude"""
        # Earth's radius in meters
        R = 6371000
        
        # Convert resolution from meters to radians
        dlat = resolution / R
        dlon = resolution / (R * np.cos(np.radians(latitude)))
        
        # Area in square meters
        area = (R * dlat) * (R * dlon * np.cos(np.radians(latitude)))
        return area

class CoordinateConverter:
    """Coordinate conversion utilities"""
    
    def __init__(self, source_crs: str = 'EPSG:4326', target_crs: str = 'EPSG:3857'):
        self.source_crs = source_crs
        self.target_crs = target_crs
    
    def transform_coordinates(self, lons: np.ndarray, lats: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Transform coordinates between CRS"""
        try:
            import pyproj
            transformer = pyproj.Transformer.from_crs(
                self.source_crs, self.target_crs, always_xy=True
            )
            x, y = transformer.transform(lons, lats)
            return x, y
        except ImportError:
            print("pyproj not installed, returning original coordinates")
            return lons, lats