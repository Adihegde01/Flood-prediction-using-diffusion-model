import torch
import numpy as np
import yaml
from typing import Dict, Any, List
import json
from datetime import datetime

class FloodInferenceAPI:
    def __init__(self, model_path: str, config_path: str):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
            
        self.model = self._load_model(model_path)
        self.model.eval()
        
    def _load_model(self, model_path: str):
        from models.condition_encoder import ConditionEncoder
        from models.unet import UNet
        from models.diffusion import DiffusionModel
        
        condition_encoder = ConditionEncoder()
        unet = UNet(in_channels=1, condition_dim=self.config['model']['condition_dim'])
        model = DiffusionModel(unet, timesteps=self.config['model']['diffusion_steps'])
        
        checkpoint = torch.load(model_path, map_location=self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(self.device)
        
        print(f"Model loaded from {model_path}")
        return model
    
    def preprocess_input(self, rainfall_data: np.ndarray, 
                        dem_data: np.ndarray, 
                        lulc_data: np.ndarray) -> Dict[str, torch.Tensor]:
        """Preprocess input data for inference"""
        rainfall = torch.FloatTensor(rainfall_data) / 100.0
        dem = (torch.FloatTensor(dem_data) - torch.mean(torch.FloatTensor(dem_data))) / torch.std(torch.FloatTensor(dem_data))
        lulc = torch.LongTensor(lulc_data)
        
        rainfall = rainfall.unsqueeze(0).to(self.device)
        dem = dem.unsqueeze(0).unsqueeze(0).to(self.device)
        lulc = lulc.unsqueeze(0).to(self.device)
        
        return {
            'rainfall': rainfall,
            'dem': dem,
            'lulc': lulc
        }
    
    def predict(self, conditions: Dict, num_samples: int = 20) -> Dict[str, np.ndarray]:
        """Generate flood prediction with uncertainty"""
        with torch.no_grad():
            samples = []
            for _ in range(num_samples):
                pred = self.model.sample(conditions, num_samples=1)
                samples.append(pred.cpu().numpy())
            
            samples = np.array(samples)
            
            mean_prob = np.mean(samples, axis=0)[0, 0]
            uncertainty = np.std(samples, axis=0)[0, 0]
            
            risk_map = self._create_risk_map(mean_prob, uncertainty)
            
            return {
                'mean_probability': mean_prob,
                'uncertainty': uncertainty,
                'risk_map': risk_map,
                'samples': samples[:, 0, 0]
            }
    
    def _create_risk_map(self, probability: np.ndarray, uncertainty: np.ndarray) -> np.ndarray:
        """Convert to risk categories"""
        thresholds = self.config['evaluation']['risk_thresholds']
        
        high_risk = (probability > thresholds[1]) & (uncertainty < 0.2)
        medium_risk = (probability > thresholds[1]) & (uncertainty >= 0.2)
        watch_areas = (probability > thresholds[0]) & (probability <= thresholds[1])
        low_risk = probability <= thresholds[0]
        
        risk_map = np.zeros_like(probability)
        risk_map[low_risk] = 0
        risk_map[watch_areas] = 1
        risk_map[medium_risk] = 2
        risk_map[high_risk] = 3
        
        return risk_map
    
    def generate_forecast_report(self, prediction: Dict) -> Dict[str, Any]:
        """Generate comprehensive forecast report"""
        risk_map = prediction['risk_map']
        
        total_area_km2 = risk_map.size * 0.01  # 100m resolution
        
        report = {
            'summary': {
                'high_risk_area_km2': float(np.sum(risk_map == 3) * 0.01),
                'medium_risk_area_km2': float(np.sum(risk_map == 2) * 0.01),
                'watch_area_km2': float(np.sum(risk_map == 1) * 0.01),
                'low_risk_area_km2': float(np.sum(risk_map == 0) * 0.01),
                'total_area_km2': float(total_area_km2),
                'high_risk_percentage': float(np.sum(risk_map == 3) / risk_map.size * 100),
                'mean_flood_probability': float(np.mean(prediction['mean_probability'])),
                'mean_uncertainty': float(np.mean(prediction['uncertainty']))
            },
            'alerts': self._generate_alerts(prediction),
            'timestamp': datetime.now().isoformat(),
            'metadata': {
                'model': 'FloodDiffusion-v1.0',
                'resolution': '100m',
                'forecast_horizon': '6 hours'
            }
        }
        
        return report
    
    def _generate_alerts(self, prediction: Dict) -> List[Dict]:
        """Generate specific area alerts"""
        alerts = []
        risk_map = prediction['risk_map']
        
        high_risk_pixels = np.sum(risk_map == 3)
        medium_risk_pixels = np.sum(risk_map == 2)
        
        if high_risk_pixels > 100:  # More than 1 km² of high risk
            alerts.append({
                'level': 'high',
                'message': 'Significant flood risk detected in urban areas',
                'affected_area_km2': float(high_risk_pixels * 0.01),
                'recommended_actions': [
                    'Activate emergency response teams',
                    'Issue evacuation warnings for high-risk zones',
                    'Monitor water levels continuously'
                ]
            })
        
        if medium_risk_pixels > 500:  # More than 5 km² of medium risk
            alerts.append({
                'level': 'medium',
                'message': 'Moderate flood risk across multiple areas',
                'affected_area_km2': float(medium_risk_pixels * 0.01),
                'recommended_actions': [
                    'Prepare emergency shelters',
                    'Alert residents in flood-prone areas',
                    'Monitor rainfall patterns'
                ]
            })
            
        return alerts

# Example usage
if __name__ == "__main__":
    # Initialize API
    api = FloodInferenceAPI('checkpoints/best_model.pth', 'configs/config.yaml')
    
    # Load sample data
    sample_rainfall = np.random.rand(24, 256, 256) * 50
    sample_dem = np.load('data/processed/dem.npy')
    sample_lulc = np.load('data/processed/lulc_categorical.npy')
    
    # Preprocess
    conditions = api.preprocess_input(sample_rainfall, sample_dem, sample_lulc)
    
    # Predict
    prediction = api.predict(conditions)
    
    # Generate report
    report = api.generate_forecast_report(prediction)
    
    print("Flood Forecast Report:")
    print(json.dumps(report, indent=2))