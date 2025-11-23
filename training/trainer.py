import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import os
import yaml
import time

class FloodFocusedLoss(nn.Module):
    """Enhanced loss function to address flood under-prediction"""
    def __init__(self, flood_weight=4.0, focus_threshold=0.3):
        super().__init__()
        self.flood_weight = flood_weight
        self.focus_threshold = focus_threshold
        self.mse_loss = nn.MSELoss()
        
    def forward(self, pred_noise, true_noise, flood_mask=None):
        base_loss = self.mse_loss(pred_noise, true_noise)
        
        # If we have flood mask, add extra emphasis on flood areas
        if flood_mask is not None:
            # Create weight map where flood areas have much higher weight
            weight_map = torch.ones_like(flood_mask)
            
            # Use lower threshold to catch potential flood areas
            flood_areas = flood_mask > self.focus_threshold
            weight_map[flood_areas] = self.flood_weight
            
            # Calculate weighted loss
            weighted_loss = (pred_noise - true_noise) ** 2 * weight_map
            weighted_loss = weighted_loss.mean()
            
            # Combine losses - give more weight to flood areas
            combined_loss = 0.3 * base_loss + 0.7 * weighted_loss
            return combined_loss
        
        return base_loss

class TrainingMonitor:
    """Simplified training monitor"""
    def __init__(self, log_dir):
        os.makedirs(log_dir, exist_ok=True)
        self.log_dir = log_dir
        
    def log_samples(self, epoch, conditions, real_mask, generated_mask):
        """Log sample predictions"""
        try:
            # Convert to numpy for analysis
            real_np = real_mask.cpu().numpy()
            pred_np = generated_mask.cpu().numpy()
            
            # Calculate metrics
            mse = np.mean((real_np - pred_np) ** 2)
            real_area = np.mean(real_np > 0.5)
            pred_area = np.mean(pred_np > 0.5)
            
            print(f"📊 Sample Analysis - MSE: {mse:.4f}, Real: {real_area:.3f}, Pred: {pred_area:.3f}")
            
        except Exception as e:
            print(f"⚠️  Sample logging error: {e}")
    
    def close(self):
        pass

class FloodDiffusionTrainer:
    def __init__(self, model, train_loader, val_loader, optimizer, device, config):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.device = device
        self.config = config
        
        # ==================== FLOOD-SPECIFIC OPTIMIZATIONS ====================
        # Use enhanced flood-focused loss
        self.loss_fn = FloodFocusedLoss(flood_weight=4.0, focus_threshold=0.2)
        self.current_epoch = 0
        
        self.monitor = TrainingMonitor(config['paths']['log_dir'])
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        
        os.makedirs(config['paths']['checkpoint_dir'], exist_ok=True)
        
        # ==================== PERFORMANCE OPTIMIZATIONS ====================
        print("Enabling performance optimizations...")
        
        # Enable faster matrix operations
        torch.set_float32_matmul_precision('medium')
        
        # CPU-specific optimizations
        if device.type == 'cpu':
            # Limit CPU threads to prevent over-subscription
            max_threads = min(4, os.cpu_count())
            torch.set_num_threads(max_threads)
            os.environ['OMP_NUM_THREADS'] = str(max_threads)
            os.environ['MKL_NUM_THREADS'] = str(max_threads)
            print(f"CPU optimization: Using {max_threads} threads")
        
        # Gradient accumulation for effective larger batches with less memory
        self.gradient_accumulation_steps = max(1, 16 // config['training']['batch_size'])
        print(f"Gradient accumulation: {self.gradient_accumulation_steps} steps")
        
        # Training statistics
        self.epoch_times = []
        self.best_epoch = 0
        
        # Flood prediction monitoring
        self.flood_area_real_history = []
        self.flood_area_pred_history = []
        
    def _analyze_flood_distribution(self):
        """Analyze training data to understand flood area distribution"""
        print("🔍 Analyzing flood distribution in training data...")
        
        flood_areas = []
        for batch in self.train_loader:
            flood_masks = batch['flood_mask'].numpy()
            areas = np.mean(flood_masks > 0.5, axis=(1,2,3))
            flood_areas.extend(areas)
        
        mean_flood = np.mean(flood_areas)
        std_flood = np.std(flood_areas)
        
        print(f"📊 Training data flood statistics:")
        print(f"   Mean flood area: {mean_flood:.3f}")
        print(f"   Std flood area: {std_flood:.3f}")
        print(f"   Samples with >10% flood: {np.mean(np.array(flood_areas) > 0.1):.1%}")
        print(f"   Samples with >20% flood: {np.mean(np.array(flood_areas) > 0.2):.1%}")
        
        if mean_flood < 0.1:
            print("⚠️  WARNING: Low flood area in training data - model may under-predict")
            # Adjust loss function for severe class imbalance
            self.loss_fn = FloodFocusedLoss(flood_weight=6.0, focus_threshold=0.1)
        else:
            print("✅ Good flood coverage in training data")
    
    def train_epoch(self, epoch):
        self.current_epoch = epoch
        self.model.train()
        total_loss = 0
        steps = 0
        
        start_time = time.time()
        
        # Analyze data on first epoch
        if epoch == 0:
            self._analyze_flood_distribution()
        
        # Use minimal progress bar to reduce overhead
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch}', leave=False, mininterval=1.0)
        
        # Zero gradients at the start of epoch
        self.optimizer.zero_grad()
        
        for i, batch in enumerate(pbar):
            # Use non_blocking for faster data transfer
            rainfall = batch['rainfall'].to(self.device, non_blocking=True)
            dem = batch['dem'].to(self.device, non_blocking=True)
            lulc = batch['lulc'].to(self.device, non_blocking=True)
            flood_mask = batch['flood_mask'].to(self.device, non_blocking=True)
            
            conditions = {
                'rainfall': rainfall,
                'dem': dem,
                'lulc': lulc
            }
            
            # Sample timesteps - use same for whole batch for efficiency
            t = torch.randint(0, self.model.timesteps, (flood_mask.size(0),), device=self.device)
            
            # Forward pass with flood mask for loss calculation
            noisy_maps, noise = self.model.forward_diffusion(flood_mask, t)
            pred_noise = self.model.model(noisy_maps, t, conditions)
            
            # Use flood-focused loss that includes flood_mask
            loss = self.loss_fn(pred_noise, noise, flood_mask)
            # Scale loss for gradient accumulation
            loss = loss / self.gradient_accumulation_steps
        
            loss.backward()
            
            # Only step optimizer and clear gradients after accumulation steps
            if (i + 1) % self.gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                self.optimizer.zero_grad()
            
            # Track loss (unscale for logging)
            total_loss += loss.item() * self.gradient_accumulation_steps
            steps += 1
            
            # Update progress bar less frequently to reduce overhead
            if i % 10 == 0:
                current_loss = loss.item() * self.gradient_accumulation_steps
                pbar.set_postfix({'loss': f'{current_loss:.4f}'})
        
        # Handle any remaining gradients
        if len(self.train_loader) % self.gradient_accumulation_steps != 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            self.optimizer.zero_grad()
        
        epoch_time = time.time() - start_time
        self.epoch_times.append(epoch_time)
        
        # Calculate average epoch time and estimate remaining time
        avg_epoch_time = np.mean(self.epoch_times[-5:]) if len(self.epoch_times) >= 5 else epoch_time
        remaining_epochs = self.config['training']['epochs'] - epoch - 1
        remaining_time = avg_epoch_time * remaining_epochs / 3600  # in hours
        
        print(f"Epoch {epoch} completed in {epoch_time:.1f}s - Avg: {avg_epoch_time:.1f}s - Est. remaining: {remaining_time:.1f}h")
        
        return total_loss / max(steps, 1)
    
    def _check_flood_prediction_quality(self, real_mask, pred_mask, epoch):
        """PROPER flood area calculation - FIXED VERSION"""
        with torch.no_grad():
            # Convert to binary FIRST, then calculate mean
            real_binary = (real_mask > 0.5).float()
            pred_binary = (pred_mask > 0.5).float()
            
            real_flood_area = torch.mean(real_binary).item()
            pred_flood_area = torch.mean(pred_binary).item()
            
            # Also check with lower threshold to catch potential flood areas
            real_low_thresh = torch.mean((real_mask > 0.2).float()).item()
            pred_low_thresh = torch.mean((pred_mask > 0.2).float()).item()
            
            self.flood_area_real_history.append(real_flood_area)
            self.flood_area_pred_history.append(pred_flood_area)
            
            area_diff = abs(real_flood_area - pred_flood_area)
            under_prediction_ratio = pred_flood_area / real_flood_area if real_flood_area > 0 else 1.0
            
            print(f"🌊 Flood Areas - Real: {real_flood_area:.3f}, Pred: {pred_flood_area:.3f}")
            print(f"   Low threshold - Real: {real_low_thresh:.3f}, Pred: {pred_low_thresh:.3f}")
            print(f"   Under-prediction ratio: {under_prediction_ratio:.1%}")
            
            # Dynamic loss adjustment based on under-prediction
            if under_prediction_ratio < 0.5 and epoch > 10:
                print("🚨 Severe under-prediction detected! Increasing flood weight...")
                self.loss_fn.flood_weight = min(8.0, self.loss_fn.flood_weight + 0.5)
                self.loss_fn.focus_threshold = max(0.1, self.loss_fn.focus_threshold - 0.05)
            
            # Warn if under-predicting significantly
            if pred_flood_area < real_flood_area * 0.5 and real_flood_area > 0.05:
                print(f"🚨 UNDER-PREDICTION: Model predicts only {under_prediction_ratio:.1%} of real flood area!")
    
    def validate(self, epoch):
        self.model.eval()
        total_val_loss = 0
        
        start_time = time.time()
        
        # Disable gradient computation for validation
        with torch.no_grad():
            for i, batch in enumerate(self.val_loader):
                # Use non_blocking for faster data transfer
                rainfall = batch['rainfall'].to(self.device, non_blocking=True)
                dem = batch['dem'].to(self.device, non_blocking=True)
                lulc = batch['lulc'].to(self.device, non_blocking=True)
                flood_mask = batch['flood_mask'].to(self.device, non_blocking=True)
                
                conditions = {
                    'rainfall': rainfall,
                    'dem': dem,
                    'lulc': lulc
                }
                
                # Sample fewer timesteps for validation to save time
                t = torch.randint(0, min(100, self.model.timesteps), (flood_mask.size(0),), device=self.device)
                
                # Forward pass
                noisy_maps, noise = self.model.forward_diffusion(flood_mask, t)
                pred_noise = self.model.model(noisy_maps, t, conditions)
                
                # Use flood-focused loss for validation too
                loss = self.loss_fn(pred_noise, noise, flood_mask)
                total_val_loss += loss.item()
            
            # Print progress for long validation
            if i % 5 == 0 and len(self.val_loader) > 10:
                print(f"Validation progress: {i+1}/{len(self.val_loader)}")
        
        avg_val_loss = total_val_loss / len(self.val_loader)
        val_time = time.time() - start_time
        
        print(f"Validation completed in {val_time:.1f}s - Loss: {avg_val_loss:.4f}")
        
        # Log sample predictions (but less frequently to save time)
        if epoch % 10 == 0 or epoch < 5:  # First 5 epochs and every 10 after
            self._log_sample_predictions(epoch)
        
        return avg_val_loss
    
    def _log_sample_predictions(self, epoch):
        """Log sample predictions for visualization"""
        self.model.eval()
        with torch.no_grad():
            try:
                # Get just one sample for faster logging
                sample_batch = next(iter(self.val_loader))
                rainfall = sample_batch['rainfall'][:1].to(self.device, non_blocking=True)
                dem = sample_batch['dem'][:1].to(self.device, non_blocking=True)
                lulc = sample_batch['lulc'][:1].to(self.device, non_blocking=True)
                real_mask = sample_batch['flood_mask'][:1].to(self.device, non_blocking=True)
                
                conditions = {
                    'rainfall': rainfall,
                    'dem': dem,
                    'lulc': lulc
                }
                
                # Use fewer steps for faster generation during training
                generated_mask = self.model.sample(conditions, num_samples=1)
                
                # Check flood prediction quality
                self._check_flood_prediction_quality(real_mask, generated_mask, epoch)
                
                self.monitor.log_samples(
                    epoch,
                    conditions,
                    real_mask,
                    generated_mask
                )
            except Exception as e:
                print(f"⚠️  Error in sample logging: {e}")
    
    def save_checkpoint(self, epoch, val_loss, is_best=False):
        """Save checkpoint with optimization state"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'val_loss': val_loss,
            'config': self.config,
            'loss_fn_state': {
                'flood_weight': self.loss_fn.flood_weight,
                'focus_threshold': self.loss_fn.focus_threshold
            },
            'performance_stats': {
                'epoch_times': self.epoch_times,
                'best_epoch': self.best_epoch,
                'flood_area_real': self.flood_area_real_history,
                'flood_area_pred': self.flood_area_pred_history
            }
        }
        
        if is_best:
            best_path = f"{self.config['paths']['checkpoint_dir']}/best_model.pth"
            torch.save(checkpoint, best_path)
            self.best_epoch = epoch
            print(f"🏆 New best model saved: {best_path} (val_loss: {val_loss:.4f})")
        
        # Save regular checkpoint (but less frequently to save I/O time)
        if epoch % self.config['training']['save_interval'] == 0:
            checkpoint_path = f"{self.config['paths']['checkpoint_dir']}/checkpoint_epoch_{epoch}.pth"
            torch.save(checkpoint, checkpoint_path)
            print(f"💾 Checkpoint saved: {checkpoint_path}")
    
    def train(self, epochs):
        """Main training loop with flood-specific optimizations"""
        print("🚀 Starting FLOOD-OPTIMIZED training...")
        print(f"📊 Training on: {self.device}")
        print(f"📈 Training samples: {len(self.train_loader.dataset)}")
        print(f"🎯 Validation samples: {len(self.val_loader.dataset)}")
        print(f"🎯 Using ENHANCED FLOOD-FOCUSED loss")
        print(f"🎯 Initial flood weight: {self.loss_fn.flood_weight}")
        print(f"🎯 Focus threshold: {self.loss_fn.focus_threshold}")
        
        total_start_time = time.time()
        
        for epoch in range(epochs):
            epoch_start_time = time.time()
            
            # Training phase
            train_loss = self.train_epoch(epoch)
            
            # Validation phase (less frequent validation to save time)
            if epoch % 2 == 0 or epoch < 10:  # Validate every 2 epochs after first 10
                val_loss = self.validate(epoch)
            else:
                val_loss = self.best_val_loss  # Use previous best for comparison
            
            epoch_time = time.time() - epoch_start_time
            
            print(f"📋 Epoch {epoch:3d} | Train: {train_loss:.4f} | Val: {val_loss:.4f} | Time: {epoch_time:.1f}s")
            
            # Check for improvement
            if val_loss < self.best_val_loss:
                improvement = self.best_val_loss - val_loss
                self.best_val_loss = val_loss
                self.patience_counter = 0
                self.save_checkpoint(epoch, val_loss, is_best=True)
                print(f"🎯 Improvement: {improvement:.4f}")
            else:
                self.patience_counter += 1
                print(f"⏳ No improvement for {self.patience_counter} epochs")
            
            # Save regular checkpoint
            if epoch % self.config['training']['save_interval'] == 0:
                self.save_checkpoint(epoch, val_loss)
            
            # Early stopping with progress information
            if self.patience_counter >= self.config['training']['early_stopping_patience']:
                print(f"🛑 Early stopping triggered at epoch {epoch}")
                print(f"🏆 Best model was at epoch {self.best_epoch} with val_loss: {self.best_val_loss:.4f}")
                
                # Final flood area analysis
                if len(self.flood_area_real_history) > 0:
                    avg_real = np.mean(self.flood_area_real_history[-10:])
                    avg_pred = np.mean(self.flood_area_pred_history[-10:])
                    improvement_ratio = avg_pred / avg_real if avg_real > 0 else 1.0
                    print(f"🌊 Final flood areas - Real: {avg_real:.3f}, Pred: {avg_pred:.3f}")
                    print(f"📈 Flood prediction ratio: {improvement_ratio:.1%}")
                
                break
        
        total_time = time.time() - total_start_time
        hours = int(total_time // 3600)
        minutes = int((total_time % 3600) // 60)
        
        print(f"✅ Training completed in {hours}h {minutes}m!")
        print(f"📊 Average epoch time: {np.mean(self.epoch_times):.1f}s")
        print(f"🏆 Best validation loss: {self.best_val_loss:.4f} at epoch {self.best_epoch}")
        
        self.monitor.close()
        
        return self.best_val_loss