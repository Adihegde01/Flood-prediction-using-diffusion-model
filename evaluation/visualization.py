import matplotlib.pyplot as plt
import numpy as np
import os
from typing import Dict

class ResultVisualizer:
    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    def plot_forecast_comparison(self, conditions: Dict, prediction: Dict, 
                               true_mask: np.ndarray, event_id: str):
        """Create comprehensive forecast visualization"""
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # Input data
        rainfall = conditions['rainfall'][0, 0].cpu().numpy() if hasattr(conditions['rainfall'], 'cpu') else conditions['rainfall'][0, 0]
        dem = conditions['dem'][0, 0].cpu().numpy() if hasattr(conditions['dem'], 'cpu') else conditions['dem'][0, 0]
        lulc = conditions['lulc'][0].cpu().numpy() if hasattr(conditions['lulc'], 'cpu') else conditions['lulc'][0]
        
        # Prediction data
        mean_prob = prediction['mean_probability']
        uncertainty = prediction['uncertainty']
        risk_map = prediction['risk_map']
        
        # Row 1: Inputs
        im0 = axes[0, 0].imshow(rainfall, cmap='Blues')
        axes[0, 0].set_title('Rainfall Intensity')
        plt.colorbar(im0, ax=axes[0, 0])
        
        im1 = axes[0, 1].imshow(dem, cmap='terrain')
        axes[0, 1].set_title('Elevation')
        plt.colorbar(im1, ax=axes[0, 1])
        
        im2 = axes[0, 2].imshow(lulc, cmap='Set3')
        axes[0, 2].set_title('Land Use')
        plt.colorbar(im2, ax=axes[0, 2])
        
        # Row 2: Predictions and Ground Truth
        im3 = axes[1, 0].imshow(mean_prob, cmap='RdBu_r', vmin=0, vmax=1)
        axes[1, 0].set_title('Flood Probability')
        plt.colorbar(im3, ax=axes[1, 0])
        
        im4 = axes[1, 1].imshow(uncertainty, cmap='viridis', vmin=0, vmax=1)
        axes[1, 1].set_title('Uncertainty')
        plt.colorbar(im4, ax=axes[1, 1])
        
        im5 = axes[1, 2].imshow(true_mask[0, 0] if true_mask.ndim == 4 else true_mask, 
                               cmap='Reds', vmin=0, vmax=1)
        axes[1, 2].set_title('Actual Flood')
        plt.colorbar(im5, ax=axes[1, 2])
        
        plt.suptitle(f'Flood Forecast - {event_id}', fontsize=16)
        plt.tight_layout()
        
        # Save figure
        plt.savefig(f'{self.output_dir}/forecast_{event_id}.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    def plot_risk_categories(self, risk_map: np.ndarray, event_id: str):
        """Plot risk categories with legend"""
        fig, ax = plt.subplots(figsize=(10, 8))
        
        risk_cmap = plt.colormaps['RdYlGn_r']
        im = ax.imshow(risk_map, cmap=risk_cmap, vmin=0, vmax=3)
        
        risk_labels = ['Low Risk', 'Watch', 'Medium Risk', 'High Risk']
        cbar = plt.colorbar(im, ax=ax, ticks=[0.375, 1.125, 1.875, 2.625])
        cbar.ax.set_yticklabels(risk_labels)
        
        ax.set_title(f'Flood Risk Categories - {event_id}')
        plt.tight_layout()
        
        plt.savefig(f'{self.output_dir}/risk_categories_{event_id}.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    def plot_metrics_comparison(self, metrics_dict: Dict, model_names: list):
        """Plot comparative metrics across different models"""
        metrics_to_plot = ['brier_score_mean', 'auc_roc_mean', 'csi_mean', 'pod_mean']
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.flatten()
        
        for idx, metric in enumerate(metrics_to_plot):
            values = [metrics_dict[name][metric] for name in model_names]
            
            # Invert Brier score for better visualization (lower is better)
            if metric == 'brier_score_mean':
                values = [1 - v for v in values]
                metric_label = '1 - Brier Score'
            else:
                metric_label = metric.replace('_mean', '').upper()
            
            bars = axes[idx].bar(model_names, values)
            axes[idx].set_title(f'{metric_label} Comparison')
            axes[idx].set_ylabel(metric_label)
            
            # Add value labels on bars
            for bar, value in zip(bars, values):
                axes[idx].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                             f'{value:.3f}', ha='center', va='bottom')
        
        plt.suptitle('Model Performance Comparison', fontsize=16)
        plt.tight_layout()
        
        plt.savefig(f'{self.output_dir}/metrics_comparison.png', dpi=150, bbox_inches='tight')
        plt.close()

# Create a simple version for basic visualization
class SimpleVisualizer:
    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    def plot_prediction_comparison(self, real_mask: np.ndarray, pred_mask: np.ndarray, epoch: int):
        """Simple comparison plot for training monitoring"""
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        
        # Real mask
        im1 = axes[0].imshow(real_mask[0, 0] if real_mask.ndim == 4 else real_mask, cmap='Reds')
        axes[0].set_title('Real Flood')
        plt.colorbar(im1, ax=axes[0])
        
        # Predicted mask
        im2 = axes[1].imshow(pred_mask[0, 0] if pred_mask.ndim == 4 else pred_mask, cmap='Reds')
        axes[1].set_title('Predicted Flood')
        plt.colorbar(im2, ax=axes[1])
        
        # Difference
        diff = np.abs(real_mask - pred_mask)
        im3 = axes[2].imshow(diff[0, 0] if diff.ndim == 4 else diff, cmap='viridis')
        axes[2].set_title('Difference')
        plt.colorbar(im3, ax=axes[2])
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/comparison_epoch_{epoch}.png', dpi=150, bbox_inches='tight')
        plt.close()