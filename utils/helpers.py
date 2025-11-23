import torch
import numpy as np
import yaml
import json
import os
from typing import Dict, Any, List
import matplotlib.pyplot as plt

def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

def save_config(config: Dict[str, Any], config_path: str):
    """Save configuration to YAML file"""
    os.makedirs(os.path.dirname(config_path), exist_ok=True)
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)

def setup_device() -> torch.device:
    """Setup PyTorch device (GPU if available, else CPU)"""
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"Using GPU: {torch.cuda.get_device_name()}")
    else:
        device = torch.device('cpu')
        print("Using CPU")
    return device

def set_seed(seed: int = 42):
    """Set random seed for reproducibility"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def count_parameters(model: torch.nn.Module) -> int:
    """Count trainable parameters in model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def save_checkpoint(model: torch.nn.Module, optimizer: torch.optim.Optimizer, 
                   epoch: int, loss: float, filepath: str, config: Dict = None):
    """Save model checkpoint"""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        'config': config
    }
    
    torch.save(checkpoint, filepath)
    print(f"Checkpoint saved: {filepath}")

def load_checkpoint(filepath: str, model: torch.nn.Module, optimizer: torch.optim.Optimizer = None):
    """Load model checkpoint"""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Checkpoint not found: {filepath}")
    
    checkpoint = torch.load(filepath, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    print(f"Checkpoint loaded: {filepath} (epoch {checkpoint['epoch']}, loss {checkpoint['loss']:.4f})")
    return checkpoint

def create_risk_categories(probability_map: np.ndarray, uncertainty_map: np.ndarray, 
                          thresholds: List[float] = [0.3, 0.7]) -> np.ndarray:
    """Convert probability and uncertainty to risk categories"""
    high_risk = (probability_map > thresholds[1]) & (uncertainty_map < 0.2)
    medium_risk = (probability_map > thresholds[1]) & (uncertainty_map >= 0.2)
    watch_areas = (probability_map > thresholds[0]) & (probability_map <= thresholds[1])
    low_risk = probability_map <= thresholds[0]
    
    risk_map = np.zeros_like(probability_map)
    risk_map[low_risk] = 0
    risk_map[watch_areas] = 1
    risk_map[medium_risk] = 2
    risk_map[high_risk] = 3
    
    return risk_map

def save_forecast_output(prediction: Dict, output_path: str):
    """Save forecast outputs to file"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    np.savez(output_path,
             probability=prediction['mean_probability'],
             uncertainty=prediction['uncertainty'],
             risk_categories=prediction['risk_map'])
    
    print(f"Forecast saved to {output_path}")

def plot_training_history(train_losses: List[float], val_losses: List[float], save_path: str):
    """Plot training history"""
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Training Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training History')
    plt.legend()
    plt.grid(True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def calculate_flood_statistics(flood_mask: np.ndarray, resolution: float = 100.0) -> Dict[str, float]:
    """Calculate flood statistics from binary mask"""
    total_pixels = flood_mask.size
    flooded_pixels = np.sum(flood_mask > 0.5)
    
    pixel_area_km2 = (resolution / 1000) ** 2  # Convert meters to km
    total_area_km2 = total_pixels * pixel_area_km2
    flooded_area_km2 = flooded_pixels * pixel_area_km2
    flood_percentage = (flooded_pixels / total_pixels) * 100
    
    return {
        'total_area_km2': total_area_km2,
        'flooded_area_km2': flooded_area_km2,
        'flood_percentage': flood_percentage,
        'flooded_pixels': int(flooded_pixels),
        'total_pixels': int(total_pixels)
    }

class ResultLogger:
    """Logger for experiment results"""
    
    def __init__(self, log_file: str):
        self.log_file = log_file
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
    
    def log_metrics(self, metrics: Dict[str, float], epoch: int = None):
        """Log metrics to file"""
        log_entry = {
            'timestamp': np.datetime64('now').astype(str),
            'epoch': epoch,
            'metrics': metrics
        }
        
        # Append to log file
        with open(self.log_file, 'a') as f:
            f.write(json.dumps(log_entry) + '\n')
    
    def get_best_metric(self, metric_name: str, maximize: bool = True) -> Dict:
        """Get the best value for a specific metric"""
        best_value = -float('inf') if maximize else float('inf')
        best_entry = None
        
        if not os.path.exists(self.log_file):
            return None
        
        with open(self.log_file, 'r') as f:
            for line in f:
                entry = json.loads(line.strip())
                if metric_name in entry['metrics']:
                    value = entry['metrics'][metric_name]
                    if (maximize and value > best_value) or (not maximize and value < best_value):
                        best_value = value
                        best_entry = entry
        
        return best_entry