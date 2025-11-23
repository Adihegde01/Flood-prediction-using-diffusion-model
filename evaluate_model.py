#!/usr/bin/env python3
"""
Fixed evaluation script - matches the actual model architecture in your checkpoint
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models import ConditionEncoder, UNet, DiffusionModel
from data import get_data_loaders
from utils import setup_device, load_config

def quick_evaluate(model_path, config_path):
    """Quick evaluation with CORRECT model architecture"""
    print("🚀 Quick Model Evaluation...")
    
    device = setup_device()
    config = load_config(config_path)
    
    # Load model with CORRECT architecture that matches your checkpoint
    # Based on the error, your checkpoint uses [32, 64, 128] architecture
    condition_encoder = ConditionEncoder(hidden_dim=128)  # Match checkpoint
    unet = UNet(
        in_channels=1,
        condition_dim=128,  # Match checkpoint
        hidden_dims=[32, 64, 128]  # Match checkpoint - THIS IS THE CORRECT ARCHITECTURE!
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
        timesteps=100
    )
    
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    diffusion_model.load_state_dict(checkpoint['model_state_dict'])
    diffusion_model.eval()
    
    print(f"✅ Model loaded from {model_path}")
    print(f"🏆 Best validation loss: {checkpoint.get('val_loss', 'N/A'):.4f}")
    print(f"📅 Trained until epoch: {checkpoint.get('epoch', 'N/A')}")
    print(f"🏗️  Model architecture: [32, 64, 128]")
    
    # Quick qualitative evaluation
    print("\n🎯 Running quick qualitative evaluation...")
    
    try:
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
        
    except Exception as e:
        print(f"❌ Error during evaluation: {e}")
        return None

def comprehensive_evaluate(model_path, config_path, num_samples=10):
    """Comprehensive evaluation with CORRECT model architecture"""
    print("🔍 Comprehensive Model Evaluation...")
    
    device = setup_device()
    config = load_config(config_path)
    
    # Load model with CORRECT architecture
    condition_encoder = ConditionEncoder(hidden_dim=128)  # Match checkpoint
    unet = UNet(
        in_channels=1,
        condition_dim=128,  # Match checkpoint
        hidden_dims=[32, 64, 128]  # Match checkpoint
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
        timesteps=100
    )
    
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    diffusion_model.load_state_dict(checkpoint['model_state_dict'])
    diffusion_model.eval()
    
    print(f"✅ Model loaded from {model_path}")
    print(f"🏆 Best validation loss: {checkpoint.get('val_loss', 'N/A'):.4f}")
    print(f"📅 Trained until epoch: {checkpoint.get('epoch', 'N/A')}")
    print(f"🏗️  Model architecture: [32, 64, 128]")
    
    # Get validation loader
    _, val_loader = get_data_loaders(config['paths']['data_dir'], batch_size=1)
    
    metrics = {
        'mse': [],
        'flood_area_real': [],
        'flood_area_pred': [],
        'iou': [],
        'precision': [],
        'recall': [],
        'f1': []
    }
    
    print(f"\n📊 Evaluating on {num_samples} samples...")
    
    with torch.no_grad():
        for i, sample_batch in enumerate(val_loader):
            if i >= num_samples:
                break
                
            try:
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
                
                # Precision, Recall, F1
                true_positives = intersection
                false_positives = np.logical_and(pred_binary, ~real_binary).sum()
                false_negatives = np.logical_and(real_binary, ~pred_binary).sum()
                
                precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
                recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
                f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
                
                metrics['mse'].append(mse)
                metrics['flood_area_real'].append(flood_area_real)
                metrics['flood_area_pred'].append(flood_area_pred)
                metrics['iou'].append(iou)
                metrics['precision'].append(precision)
                metrics['recall'].append(recall)
                metrics['f1'].append(f1)
                
                print(f"Sample {i+1}: MSE={mse:.4f}, IoU={iou:.3f}, F1={f1:.3f}, Real={flood_area_real:.3f}, Pred={flood_area_pred:.3f}")
                
            except Exception as e:
                print(f"❌ Error processing sample {i+1}: {e}")
                continue
    
    if not metrics['mse']:
        print("❌ No samples were successfully processed")
        return None, None
    
    # Print aggregate results
    print(f"\n{'='*60}")
    print("📈 AGGREGATE EVALUATION RESULTS")
    print(f"{'='*60}")
    
    print(f"Core Metrics:")
    print(f"   Average MSE:      {np.mean(metrics['mse']):.4f} ± {np.std(metrics['mse']):.4f}")
    print(f"   Average IoU:      {np.mean(metrics['iou']):.4f} ± {np.std(metrics['iou']):.4f}")
    print(f"   Average F1:       {np.mean(metrics['f1']):.3f} ± {np.std(metrics['f1']):.3f}")
    print(f"   Average Precision: {np.mean(metrics['precision']):.3f} ± {np.std(metrics['precision']):.3f}")
    print(f"   Average Recall:    {np.mean(metrics['recall']):.3f} ± {np.std(metrics['recall']):.3f}")
    
    print(f"\nFlood Area Analysis:")
    print(f"   Real Flood Area:  {np.mean(metrics['flood_area_real']):.3f} ± {np.std(metrics['flood_area_real']):.3f}")
    print(f"   Pred Flood Area:  {np.mean(metrics['flood_area_pred']):.3f} ± {np.std(metrics['flood_area_pred']):.3f}")
    print(f"   Area Bias:        {np.mean(metrics['flood_area_pred']) - np.mean(metrics['flood_area_real']):.3f}")
    
    # Performance assessment
    avg_iou = np.mean(metrics['iou'])
    avg_f1 = np.mean(metrics['f1'])
    
    print(f"\n🎯 PERFORMANCE ASSESSMENT:")
    if avg_iou > 0.7 and avg_f1 > 0.7:
        print("🎉 EXCELLENT - Model is very accurate and ready for deployment!")
    elif avg_iou > 0.5 and avg_f1 > 0.5:
        print("✅ GOOD - Solid flood prediction performance")
    elif avg_iou > 0.3 and avg_f1 > 0.3:
        print("⚠️  MODERATE - Model is learning but may need fine-tuning")
    else:
        print("🔴 POOR - Significant improvements needed")
    
    # Check for bias
    area_bias = np.mean(metrics['flood_area_pred']) - np.mean(metrics['flood_area_real'])
    if abs(area_bias) > 0.15:
        print(f"⚠️  HIGH BIAS - Model tends to {'over' if area_bias > 0 else 'under'}-predict flood areas")
    elif abs(area_bias) > 0.08:
        print(f"📊 MODERATE BIAS - Model slightly {'over' if area_bias > 0 else 'under'}-predicts")
    else:
        print("✅ GOOD - Minimal bias in flood area prediction")
    
    return diffusion_model, metrics

def save_results(metrics, model_path, config_path):
    """Save evaluation results to file"""
    try:
        with open("evaluation_results.txt", "w") as f:
            f.write("Flood Diffusion Model - Evaluation Results\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"Model: {model_path}\n")
            f.write(f"Config: {config_path}\n")
            f.write(f"Architecture: [32, 64, 128]\n\n")
            
            f.write("Aggregate Metrics:\n")
            f.write(f"MSE: {np.mean(metrics['mse']):.4f} ± {np.std(metrics['mse']):.4f}\n")
            f.write(f"IoU: {np.mean(metrics['iou']):.4f} ± {np.std(metrics['iou']):.4f}\n")
            f.write(f"F1 Score: {np.mean(metrics['f1']):.3f} ± {np.std(metrics['f1']):.3f}\n")
            f.write(f"Precision: {np.mean(metrics['precision']):.3f} ± {np.std(metrics['precision']):.3f}\n")
            f.write(f"Recall: {np.mean(metrics['recall']):.3f} ± {np.std(metrics['recall']):.3f}\n\n")
            
            f.write("Flood Area Analysis:\n")
            f.write(f"Real Flood Area: {np.mean(metrics['flood_area_real']):.3f}\n")
            f.write(f"Predicted Flood Area: {np.mean(metrics['flood_area_pred']):.3f}\n")
            f.write(f"Area Bias: {np.mean(metrics['flood_area_pred']) - np.mean(metrics['flood_area_real']):.3f}\n")
        
        print("✅ Detailed results saved to: evaluation_results.txt")
        
    except Exception as e:
        print(f"⚠️  Could not save results: {e}")

if __name__ == "__main__":
    model_path = "checkpoints_fast/best_model.pth"
    config_path = "configs/fast_config.yaml"
    
    if not os.path.exists(model_path):
        print(f"❌ Model not found at {model_path}")
        print("Available checkpoints:")
        for root, dirs, files in os.walk("."):
            for file in files:
                if file.endswith(".pth"):
                    print(f"  - {os.path.join(root, file)}")
    else:
        # Run quick evaluation
        print("=== QUICK EVALUATION ===")
        model = quick_evaluate(model_path, config_path)
        
        if model is not None:
            print("\n" + "="*60)
            print("\n=== COMPREHENSIVE EVALUATION ===")
            model, metrics = comprehensive_evaluate(model_path, config_path, num_samples=10)
            
            if metrics is not None:
                save_results(metrics, model_path, config_path)