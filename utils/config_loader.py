import yaml
import os
from typing import Dict, Any

def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file"""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    return ensure_config_types(config)

def ensure_config_types(config: Dict[str, Any]) -> Dict[str, Any]:
    """Ensure all config values have proper types"""
    
    # Define expected types for each config section
    type_mapping = {
        'model': {
            'diffusion_steps': int,
            'condition_dim': int,
            'learning_rate': float,
            'beta_schedule': str
        },
        'training': {
            'batch_size': int,
            'epochs': int,
            'validation_split': float,
            'save_interval': int,
            'early_stopping_patience': int
        },
        'evaluation': {
            'num_samples': int
        }
    }
    
    for section, type_defs in type_mapping.items():
        if section in config:
            for key, expected_type in type_defs.items():
                if key in config[section]:
                    try:
                        if expected_type == float and isinstance(config[section][key], str):
                            # Handle scientific notation and regular floats
                            config[section][key] = float(config[section][key])
                        elif expected_type == int and isinstance(config[section][key], str):
                            config[section][key] = int(config[section][key])
                        else:
                            config[section][key] = expected_type(config[section][key])
                    except (ValueError, TypeError) as e:
                        print(f"Warning: Could not convert {section}.{key}='{config[section][key]}' to {expected_type.__name__}: {e}")
    
    return config

def get_default_config() -> Dict[str, Any]:
    """Get default configuration"""
    return {
        'paths': {
            'data_dir': 'data/processed',
            'checkpoint_dir': 'checkpoints',
            'output_dir': 'outputs',
            'log_dir': 'runs/flood_diffusion'
        },
        'model': {
            'diffusion_steps': 1000,
            'hidden_dims': [64, 128, 256],
            'condition_dim': 256,
            'learning_rate': 0.0001,
            'beta_schedule': 'cosine'
        },
        'training': {
            'batch_size': 16,
            'epochs': 1000,
            'validation_split': 0.2,
            'save_interval': 50,
            'early_stopping_patience': 20
        },
        'evaluation': {
            'num_samples': 20,
            'risk_thresholds': [0.3, 0.7],
            'metrics': ['brier_score', 'auc_roc', 'csi', 'pod', 'far']
        }
    }