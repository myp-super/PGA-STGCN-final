# scripts/generate_fixed_data.py
"""
Fixed Dataset Generation Script for Benchmark

This script generates a large-scale, diverse dataset (20,000 samples) with:
- 30% Peak Mode samples
- 60% Off-Peak Mode samples  
- 10% Anomaly Mode samples

The dataset is saved to ./data/metro_benchmark.npz for use in training.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import os
from config import Config
from data.scientific_simulator import LineSimulator


def generate_benchmark_dataset():
    """
    Generate 20,000 samples with traffic scenario distribution:
    - 30% Peak Mode
    - 60% Off-Peak Mode
    - 10% Anomaly Mode
    """
    cfg = Config()
    
    print("=" * 70)
    print("Benchmark Dataset Generation")
    print("=" * 70)
    print(f"\nConfiguration:")
    print(f"  - Target Station: {cfg.TARGET_STATION}")
    print(f"  - History Stations: {cfg.HISTORY_STATIONS}")
    print(f"  - Number of Nodes (Carriages): {cfg.NUM_NODES}")
    print(f"  - Number of Stations: {cfg.NUM_STATIONS}")
    print(f"  - Total Samples: 20,000")
    print(f"  - Distribution: 30% Peak, 60% Off-Peak, 10% Anomaly")
    print(f"  - Seed: 42 (Fixed for reproducibility)")
    
    # Initialize simulator with noise
    print("\n" + "=" * 70)
    print("Step 1: Initializing Scientific Simulator...")
    print("=" * 70)
    simulator = LineSimulator(
        num_stations=cfg.NUM_STATIONS,
        num_carriages=cfg.NUM_NODES,
        max_capacity=120,
        noise_level=0.15,  # Add noise for realism
        seed=42
    )
    
    # Calculate sample distribution
    num_samples = 20000
    num_peak = int(num_samples * 0.3)      # 30% = 6,000
    num_off_peak = int(num_samples * 0.6)  # 60% = 12,000
    num_anomaly = num_samples - num_peak - num_off_peak  # 10% = 2,000
    
    print("\n" + "=" * 70)
    print("Step 2: Generating Dataset with Traffic Scenarios...")
    print("=" * 70)
    print(f"  - Peak Mode: {num_peak} samples")
    print(f"  - Off-Peak Mode: {num_off_peak} samples")
    print(f"  - Anomaly Mode: {num_anomaly} samples")
    print(f"  - Total: {num_samples} samples")
    
    # Generate samples for each scenario
    X_list = []
    Y_list = []
    scenario_labels = []  # Store scenario labels for each sample
    
    # Peak Mode (30%)
    print(f"\nGenerating Peak Mode samples ({num_peak})...")
    X_peak, Y_peak = simulator.generate_dataset(
        num_samples=num_peak,
        target_station=cfg.TARGET_STATION,
        history_len=cfg.HISTORY_STATIONS,
        track_passengers=False,
        seed=42,
        scenario='peak',
        noise_level=0.1  # Lower noise in peak mode
    )
    X_list.append(X_peak)
    Y_list.append(Y_peak)
    scenario_labels.extend(['peak'] * num_peak)  # Add labels
    print(f"  ✓ Generated: X shape {X_peak.shape}, Y shape {Y_peak.shape}")
    
    # Off-Peak Mode (60%)
    print(f"\nGenerating Off-Peak Mode samples ({num_off_peak})...")
    X_off_peak, Y_off_peak = simulator.generate_dataset(
        num_samples=num_off_peak,
        target_station=cfg.TARGET_STATION,
        history_len=cfg.HISTORY_STATIONS,
        track_passengers=False,
        seed=43,  # Different seed for diversity
        scenario='off_peak',
        noise_level=0.2  # Higher noise in off-peak mode
    )
    X_list.append(X_off_peak)
    Y_list.append(Y_off_peak)
    scenario_labels.extend(['off_peak'] * num_off_peak)  # Add labels
    print(f"  ✓ Generated: X shape {X_off_peak.shape}, Y shape {Y_off_peak.shape}")
    
    # Anomaly Mode (10%)
    print(f"\nGenerating Anomaly Mode samples ({num_anomaly})...")
    X_anomaly, Y_anomaly = simulator.generate_dataset(
        num_samples=num_anomaly,
        target_station=cfg.TARGET_STATION,
        history_len=cfg.HISTORY_STATIONS,
        track_passengers=False,
        seed=44,  # Different seed for diversity
        scenario='anomaly',
        noise_level=0.15  # Moderate noise in anomaly mode
    )
    X_list.append(X_anomaly)
    Y_list.append(Y_anomaly)
    scenario_labels.extend(['anomaly'] * num_anomaly)  # Add labels
    print(f"  ✓ Generated: X shape {X_anomaly.shape}, Y shape {Y_anomaly.shape}")
    
    # Concatenate all samples
    print("\n" + "=" * 70)
    print("Step 3: Concatenating Samples...")
    print("=" * 70)
    X = np.concatenate(X_list, axis=0)
    Y = np.concatenate(Y_list, axis=0)
    scenario_labels = np.array(scenario_labels, dtype=object)
    
    # Shuffle the dataset (preserve scenario labels)
    print("Shuffling dataset...")
    indices = np.random.RandomState(seed=42).permutation(len(X))
    X = X[indices]
    Y = Y[indices]
    scenario_labels = scenario_labels[indices]
    
    # Normalize data
    print("Normalizing data...")
    MAX_CAPACITY = 120
    X[:, 0, :, :] /= MAX_CAPACITY  # Normalize Load (Channel 0)
    Y /= MAX_CAPACITY
    X[:, 1, :, :] /= 10.0  # Normalize Optical Flow (Channel 1)
    
    # Save dataset
    print("\n" + "=" * 70)
    print("Step 4: Saving Dataset...")
    print("=" * 70)
    output_dir = './data'
    os.makedirs(output_dir, exist_ok=True)
    
    output_path = os.path.join(output_dir, 'metro_benchmark.npz')
    
    np.savez(
        output_path,
        X=X,
        Y=Y,
        scenario_labels=scenario_labels,  # Save scenario labels
        metadata={
            'num_samples': len(X),
            'target_station': cfg.TARGET_STATION,
            'history_stations': cfg.HISTORY_STATIONS,
            'num_nodes': cfg.NUM_NODES,
            'num_stations': cfg.NUM_STATIONS,
            'normalized': True,
            'max_capacity': 120,
            'seed': 42,
            'distribution': {
                'peak': num_peak,
                'off_peak': num_off_peak,
                'anomaly': num_anomaly
            }
        }
    )
    
    print("\n" + "=" * 70)
    print("Dataset Generated Successfully!")
    print("=" * 70)
    print(f"\nOutput file: {output_path}")
    print(f"\nDataset Statistics:")
    print(f"  - Number of samples: {len(X)}")
    print(f"  - X shape: {X.shape} (Batch, Channels, History_Stations, Carriages)")
    print(f"  - Y shape: {Y.shape} (Batch, Carriages)")
    print(f"  - Channel 0: Passenger Load (normalized by 120)")
    print(f"  - Channel 1: Optical Flow (normalized by 10)")
    print(f"\nDistribution:")
    print(f"  - Peak Mode: {num_peak} samples (30%)")
    print(f"  - Off-Peak Mode: {num_off_peak} samples (60%)")
    print(f"  - Anomaly Mode: {num_anomaly} samples (10%)")
    print("\n" + "=" * 70)
    
    # CRUCIAL: Print shape confirmation
    print("\n" + "=" * 70)
    print("SHAPE CONFIRMATION (CRUCIAL)")
    print("=" * 70)
    print(f"X shape: {X.shape}")
    print(f"Y shape: {Y.shape}")
    print(f"Expected X: (20000, 2, {cfg.HISTORY_STATIONS}, {cfg.NUM_NODES})")
    print(f"Expected Y: (20000, {cfg.NUM_NODES})")
    print("=" * 70)


if __name__ == "__main__":
    generate_benchmark_dataset()

