# Make sure you're using GPU
python train_enhanced.py --config configs/gpu_175epochs.yaml --gpu 0

# Or if using multiple GPUs
python train_enhanced.py --config configs/gpu_175epochs.yaml --gpu 0,1 --distributed


