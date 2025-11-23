
#!/usr/bin/env python3
"""
Fixed evaluation script for flood diffusion model
"""

import torch
import numpy as np
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models import ConditionEncoder, UNet, DiffusionModel
from data import get_data_loaders
from utils import setup_device, load_config

def quick_evaluate(model_path, config_path):
    """Quick evaluation without complex metrics"""
    print("🚀 Loading trained model for evaluation...")
    
    device = setup_device()
    config = load_config(config_path)
    
    # Load model
    condition_encoder = ConditionEncoder(hidden_dim=config['model']['condition_dim'])
    unet = UNet(
        in_channels=1,
        condition_dim=config['model']['condition_dim'],
        hidden_dims=config['model']['hidden_dims']
    )
    
    class CombinedModel(torch.nn.Module):
        def __init__(self, encoder, unet):
            super().__init__()
            self.encoder = encoder
            self.unet = unet

        def forward(self, x, t, conditions):
            encoded_conditions = self.encoder(
                conditions['rainfall'],
                conditions['dem'],
                conditions['lulc']
            )
            return self.unet(x, t, encoded_conditions)

    combined_model = CombinedModel(condition_encoder, unet)
    diffusion_model = DiffusionModel(
        combined_model,
        timesteps=config['model']['diffusion_steps']
    )
    
    checkpoint = torch.load(model_path, map_location=device)
    diffusion_model.load_state_dict(checkpoint['model_state_dict'])
    diffusion_model.eval()
    
    print(f"✅ Model loaded from {model_path}")
    print(f"🏆 Best validation loss: {checkpoint['val_loss']:.4f}")
    print(f"📅 Trained until epoch: {checkpoint['epoch']}")
    
    # Quick qualitative evaluation
    print("\n🎯 Running quick qualitative evaluation...")
    
    # Get a sample from validation set
    _, val_loader = get_data_loaders(config['paths']['data_dir'], batch_size=1)
    sample_batch = next(iter(val_loader))
    
    with torch.no_grad():
        conditions = {
            'rainfall': sample_batch['rainfall'].to(device),
            'dem': sample_batch['dem'].to(device),
            'lulc': sample_batch['lulc'].to(device)
        }
        
        # Generate prediction
        print("Generating flood prediction...")
        prediction = diffusion_model.sample(conditions, num_samples=1)
        
        real_mask = sample_batch['flood_mask'].numpy()
        pred_mask = prediction.cpu().numpy()
        
        # Basic metrics
        mse = np.mean((real_mask - pred_mask) ** 2)
        flood_area_real = np.mean(real_mask > 0.5)
        flood_area_pred = np.mean(pred_mask > 0.5)
        
        print(f"\n📊 Quick Evaluation Results:")
        print(f"   MSE: {mse:.4f}")
        print(f"   Real Flood Area: {flood_area_real:.3f}")
        print(f"   Predicted Flood Area: {flood_area_pred:.3f}")
        print(f"   Area Difference: {abs(flood_area_real - flood_area_pred):.3f}")
        
        # Check if model learned anything
        if mse < 0.1:
            print("✅ Model seems to have learned meaningful patterns!")
        else:
            print("⚠️  Model predictions differ significantly from ground truth")
    
    return diffusion_model

def comprehensive_evaluate(model_path, config_path, num_samples=10):
    """Comprehensive evaluation with multiple metrics"""
    print("🔍 Comprehensive Model Evaluation...")
    
    device = setup_device()
    config = load_config(config_path)
    
    # Load model
    condition_encoder = ConditionEncoder(hidden_dim=config['model']['condition_dim'])
    unet = UNet(
        in_channels=1,
        condition_dim=config['model']['condition_dim'],
        hidden_dims=config['model']['hidden_dims']
    )
    
    class CombinedModel(torch.nn.Module):
        def __init__(self, encoder, unet):
            super().__init__()
            self.encoder = encoder
            self.unet = unet

        def forward(self, x, t, conditions):
            encoded_conditions = self.encoder(
                conditions['rainfall'],
                conditions['dem'],
                conditions['lulc']
            )
            return self.unet(x, t, encoded_conditions)

    combined_model = CombinedModel(condition_encoder, unet)
    diffusion_model = DiffusionModel(
        combined_model,
        timesteps=config['model']['diffusion_steps']
    )
    
    checkpoint = torch.load(model_path, map_location=device)
    diffusion_model.load_state_dict(checkpoint['model_state_dict'])
    diffusion_model.eval()
    
    print(f"✅ Model loaded from {model_path}")
    print(f"🏆 Best validation loss: {checkpoint['val_loss']:.4f}")
    print(f"📅 Trained until epoch: {checkpoint['epoch']}")
    
    # Get validation loader
    _, val_loader = get_data_loaders(config['paths']['data_dir'], batch_size=1)
    
    metrics = {
        'mse': [],
        'flood_area_real': [],
        'flood_area_pred': [],
        'iou': [],
        'precision': [],
        'recall': []
    }
    
    print(f"\n📊 Evaluating on {num_samples} samples...")
    
    with torch.no_grad():
        for i, sample_batch in enumerate(val_loader):
            if i >= num_samples:
                break
                
            conditions = {
                'rainfall': sample_batch['rainfall'].to(device),
                'dem': sample_batch['dem'].to(device),
                'lulc': sample_batch['lulc'].to(device)
            }
            
            # Generate prediction
            prediction = diffusion_model.sample(conditions, num_samples=1)
            
            real_mask = sample_batch['flood_mask'].numpy().flatten()
            pred_mask = prediction.cpu().numpy().flatten()
            
            # Calculate metrics for this sample
            mse = np.mean((real_mask - pred_mask) ** 2)
            flood_area_real = np.mean(real_mask > 0.5)
            flood_area_pred = np.mean(pred_mask > 0.5)
            
            # IoU (Intersection over Union)
            real_binary = real_mask > 0.5
            pred_binary = pred_mask > 0.5
            
            intersection = np.logical_and(real_binary, pred_binary).sum()
            union = np.logical_or(real_binary, pred_binary).sum()
            iou = intersection / union if union > 0 else 0
            
            # Precision and Recall
            true_positives = intersection
            false_positives = np.logical_and(pred_binary, ~real_binary).sum()
            false_negatives = np.logical_and(real_binary, ~pred_binary).sum()
            
            precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
            recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
            
            metrics['mse'].append(mse)
            metrics['flood_area_real'].append(flood_area_real)
            metrics['flood_area_pred'].append(flood_area_pred)
            metrics['iou'].append(iou)
            metrics['precision'].append(precision)
            metrics['recall'].append(recall)
            
            print(f"Sample {i+1}:")
            print(f"  MSE: {mse:.4f}, IoU: {iou:.3f}")
            print(f"  Precision: {precision:.3f}, Recall: {recall:.3f}")
            print(f"  Real Area: {flood_area_real:.3f}, Pred Area: {flood_area_pred:.3f}")
            print()
    
    # Print aggregate results
    print("📈 ===== AGGREGATE RESULTS =====")
    print(f"Average MSE: {np.mean(metrics['mse']):.4f} ± {np.std(metrics['mse']):.4f}")
    print(f"Average IoU: {np.mean(metrics['iou']):.4f} ± {np.std(metrics['iou']):.4f}")
    print(f"Average Precision: {np.mean(metrics['precision']):.3f} ± {np.std(metrics['precision']):.3f}")
    print(f"Average Recall: {np.mean(metrics['recall']):.3f} ± {np.std(metrics['recall']):.3f}")
    print(f"Real Flood Area: {np.mean(metrics['flood_area_real']):.3f} ± {np.std(metrics['flood_area_real']):.3f}")
    print(f"Pred Flood Area: {np.mean(metrics['flood_area_pred']):.3f} ± {np.std(metrics['flood_area_pred']):.3f}")
    
    # Performance assessment
    avg_iou = np.mean(metrics['iou'])
    print(f"\n🎯 PERFORMANCE ASSESSMENT:")
    if avg_iou > 0.7:
        print("🎉 EXCELLENT - Model is very accurate!")
    elif avg_iou > 0.5:
        print("✅ GOOD - Model is learning well")
    elif avg_iou > 0.3:
        print("⚠️  MODERATE - Consider fine-tuning")
    else:
        print("🔴 POOR - Model needs significant improvement")
    
    # Check for bias
    area_bias = np.mean(metrics['flood_area_pred']) - np.mean(metrics['flood_area_real'])
    if abs(area_bias) > 0.1:
        print(f"⚠️  Significant bias detected: Model tends to {'over' if area_bias > 0 else 'under'}-predict flood areas")
    else:
        print("✅ Good balance in flood area prediction")
    
    return metrics

if __name__ == "__main__":
    model_path = "checkpoints_fast/best_model.pth"
    config_path = "configs/fast_config.yaml"
    
    if not os.path.exists(model_path):
        print(f"❌ Model not found at {model_path}")
        print("Please check the path or train the model first")
        print("Available checkpoints:")
        for root, dirs, files in os.walk("checkpoints_fast"):
            for file in files:
                if file.endswith(".pth"):
                    print(f"  - {os.path.join(root, file)}")
    else:
        # Run quick evaluation
        print("=== QUICK EVALUATION ===")
        quick_evaluate(model_path, config_path)
        
        print("\n" + "="*50 + "\n")
        
        # Run comprehensive evaluation
        print("=== COMPREHENSIVE EVALUATION ===")
        comprehensive_evaluate(model_path, config_path, num_samples=10)