import numpy as np
from synthetic_data import SyntheticFloodDataGenerator

# Generate smaller dataset
generator = SyntheticFloodDataGenerator(grid_size=(128, 128), num_events=30)
dataset = generator.generate_dataset()
generator.save_dataset(dataset, 'data/processed_fast')

print("Fast dataset generated with 128x128 resolution!")