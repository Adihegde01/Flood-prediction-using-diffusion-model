#!/usr/bin/env python3
"""
Flood Prediction Service Deployment Script
"""

import argparse
import yaml
import numpy as np
import time
import json
from datetime import datetime
import logging
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api.inference import FloodInferenceAPI
from evaluation.visualization import ResultVisualizer

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('flood_service.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger('FloodService')

class FloodPredictionService:
    def __init__(self, model_path: str, config_path: str):
        self.logger = logging.getLogger('FloodService.Prediction')
        self.logger.info("Initializing Flood Prediction Service...")
        
        # Initialize API
        self.api = FloodInferenceAPI(model_path, config_path)
        
        # Initialize visualizer
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        self.visualizer = ResultVisualizer(config['paths']['output_dir'])
        
        self.logger.info("Flood Prediction Service initialized successfully")
    
    def process_prediction_request(self, rainfall_data: np.ndarray, 
                                 dem_data: np.ndarray, 
                                 lulc_data: np.ndarray,
                                 request_id: str = None) -> dict:
        """Process a single prediction request"""
        if request_id is None:
            request_id = f"req_{int(time.time())}"
            
        self.logger.info(f"Processing prediction request: {request_id}")
        
        try:
            # Start timing
            start_time = time.time()
            
            # Preprocess inputs
            conditions = self.api.preprocess_input(rainfall_data, dem_data, lulc_data)
            
            # Generate prediction
            prediction = self.api.predict(conditions)
            
            # Generate report
            report = self.api.generate_forecast_report(prediction)
            report['request_id'] = request_id
            report['processing_time_seconds'] = time.time() - start_time
            
            # Create visualizations
            self.visualizer.plot_forecast_comparison(
                conditions, prediction, 
                np.zeros_like(prediction['mean_probability']),  # Mock ground truth
                request_id
            )
            self.visualizer.plot_risk_categories(prediction['risk_map'], request_id)
            
            self.logger.info(f"Prediction completed for {request_id} in {report['processing_time_seconds']:.2f}s")
            
            return {
                'status': 'success',
                'request_id': request_id,
                'report': report,
                'prediction': {
                    'mean_probability': prediction['mean_probability'].tolist(),
                    'uncertainty': prediction['uncertainty'].tolist(),
                    'risk_map': prediction['risk_map'].tolist()
                }
            }
            
        except Exception as e:
            self.logger.error(f"Error processing request {request_id}: {str(e)}")
            return {
                'status': 'error',
                'request_id': request_id,
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            }
    
    def generate_sample_data(self, intensity: float = 50.0) -> dict:
        """Generate sample data for testing"""
        grid_size = (256, 256)
        
        # Generate sample rainfall with realistic patterns
        rainfall = np.random.rand(24, *grid_size) * intensity
        # Add temporal pattern (peak in middle hours)
        for t in range(24):
            rainfall[t] *= np.exp(-(t - 12)**2 / 32)
        
        # Load or generate sample DEM and LULC
        try:
            dem = np.load('data/processed/dem.npy')
            lulc = np.load('data/processed/lulc_categorical.npy')
        except FileNotFoundError:
            self.logger.warning("Sample data files not found, generating synthetic data")
            dem = np.random.normal(800, 100, grid_size)  # Mean elevation ~800m
            lulc = np.random.choice([1, 2, 4, 5], grid_size, p=[0.4, 0.3, 0.2, 0.1])  # Urban, veg, agri, wasteland
        
        return {
            'rainfall': rainfall,
            'dem': dem,
            'lulc': lulc
        }

def start_prediction_service(model_path: str, config_path: str, port: int = 8000):
    """Start the flood prediction service"""
    service = FloodPredictionService(model_path, config_path)
    logger.info(f"🚀 Flood Prediction Service started on port {port}")
    logger.info("📊 Service ready to process prediction requests")
    
    # Service loop
    request_count = 0
    while True:
        try:
            # Simulate receiving requests every 30 seconds
            time.sleep(30)
            request_count += 1
            
            # Generate sample data for demonstration
            sample_data = service.generate_sample_data(
                intensity=np.random.uniform(20, 80)  # Varying rainfall intensity
            )
            
            # Process prediction
            result = service.process_prediction_request(
                sample_data['rainfall'],
                sample_data['dem'],
                sample_data['lulc'],
                f"demo_{request_count:04d}"
            )
            
            if result['status'] == 'success':
                report = result['report']
                summary = report['summary']
                
                logger.info(f"📈 Request {result['request_id']} - "
                          f"High Risk: {summary['high_risk_area_km2']:.1f} km², "
                          f"Mean Prob: {summary['mean_flood_probability']:.3f}, "
                          f"Uncertainty: {summary['mean_uncertainty']:.3f}")
                
                if report['alerts']:
                    for alert in report['alerts']:
                        logger.warning(f"⚠️  {alert['level'].upper()} ALERT: {alert['message']}")
            else:
                logger.error(f"❌ Request failed: {result['error']}")
                    
        except KeyboardInterrupt:
            logger.info("🛑 Service stopped by user")
            break
        except Exception as e:
            logger.error(f"❌ Unexpected error in service loop: {str(e)}")
            continue

def main():
    parser = argparse.ArgumentParser(description='Flood Prediction Service')
    parser.add_argument('--model', type=str, required=True, 
                       help='Path to trained model checkpoint')
    parser.add_argument('--config', type=str, default='configs/config.yaml',
                       help='Path to config file')
    parser.add_argument('--port', type=int, default=8000,
                       help='Service port number')
    parser.add_argument('--demo', action='store_true',
                       help='Run in demo mode with synthetic data')
    
    args = parser.parse_args()
    
    # Validate paths
    if not os.path.exists(args.model):
        logger.error(f"Model file not found: {args.model}")
        sys.exit(1)
        
    if not os.path.exists(args.config):
        logger.error(f"Config file not found: {args.config}")
        sys.exit(1)
    
    if args.demo:
        logger.info("🎮 Starting in DEMO mode with synthetic data")
    
    try:
        start_prediction_service(args.model, args.config, args.port)
    except Exception as e:
        logger.error(f"Failed to start service: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()