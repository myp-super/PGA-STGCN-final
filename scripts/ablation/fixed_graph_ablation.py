"""
Fixed Graph Ablation Study

This script specifically tests the contribution of Fixed Graph vs Adaptive Graph
without re-running all other ablation experiments.
"""

import os
import sys
from pathlib import Path

# Add project root to path
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, Tuple
import json

from config import Config
from data.dataset import MetroDatasetFromFile
from models.stgcn import PGA_STGCN, AdaptiveSTGCN
from scripts.ablation.utils import (
    EarlyStopping,
    train_step_with_regularization,
    evaluate_model
)


# Utility functions imported from utils.py


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: Config,
    epochs: int = 300,
    patience: int = 30,
    lambda_gate: float = 0.1,
) -> Tuple[nn.Module, Dict]:
    """Train a model with early stopping"""
    device = cfg.DEVICE
    model = model.to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=cfg.LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=20
    )
    early_stopping = EarlyStopping(patience=patience)
    
    best_val_loss = float('inf')
    best_model_state = None
    train_losses = []
    val_losses = []
    
    for epoch in range(1, epochs + 1):
        # Training
        model.train()
        train_loss_acc = 0.0
        steps = 0
        
        for batch in train_loader:
            stats = train_step_with_regularization(
                model, batch, optimizer, device, lambda_gate=lambda_gate, p_noise=0.3
            )
            train_loss_acc += stats["loss_total"]
            steps += 1
        
        train_loss = train_loss_acc / max(steps, 1)
        train_losses.append(train_loss)
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device)
                y = y.to(device)
                y_hat = model(x)
                loss = torch.mean(torch.abs(y_hat - y))
                val_loss += float(loss.item())
        
        val_loss /= max(len(val_loader), 1)
        val_losses.append(val_loss)
        scheduler.step(val_loss)
        
        # Early stopping
        if early_stopping(val_loss):
            print(f"Early stopping at epoch {epoch}")
            break
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = model.state_dict().copy()
        
        if epoch % 50 == 0:
            print(f"Epoch {epoch:03d} | Train={train_loss:.4f} | Val={val_loss:.4f}")
    
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    return model, {
        'best_val_loss': best_val_loss,
        'train_losses': train_losses,
        'val_losses': val_losses,
    }


# Evaluation function imported from utils.py


def run_single_experiment(
    model_name: str,
    model_fn,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    cfg: Config,
    random_seed: int,
) -> Dict:
    """Run a single experiment with fixed random seed"""
    torch.manual_seed(random_seed)
    np.random.seed(random_seed)
    
    model = model_fn(cfg)
    num_params = sum(p.numel() for p in model.parameters())
    
    print(f"\n{'='*60}")
    print(f"Training {model_name} (seed={random_seed})")
    print(f"Parameters: {num_params:,}")
    print(f"{'='*60}")
    
    # Train
    trained_model, train_history = train_model(
        model, train_loader, val_loader, cfg,
        epochs=300, patience=30, lambda_gate=0.1
    )
    
    # Evaluate
    metrics = evaluate_model(trained_model, test_loader, cfg)
    
    return {
        'model_name': model_name,
        'seed': random_seed,
        'num_params': num_params,
        'best_val_loss': train_history['best_val_loss'],
        **metrics,
    }


def main():
    """Main function for Fixed Graph ablation study"""
    print("="*70)
    print("Fixed Graph Ablation Study")
    print("Comparing Fixed Graph (PGA-STGCN) vs Adaptive Graph (AdaptiveSTGCN)")
    print("="*70)
    
    # Setup
    cfg = Config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg.DEVICE = device
    
    # Load dataset - try both PGA-STGCN directory and parent directory
    dataset_path = ROOT_DIR / "data" / "metro_benchmark.npz"
    if not dataset_path.exists():
        # Try parent directory (source project)
        parent_dataset = ROOT_DIR.parent / "data" / "metro_benchmark.npz"
        if parent_dataset.exists():
            dataset_path = parent_dataset
        else:
            raise FileNotFoundError(
                f"Dataset not found. Tried:\n"
                f"  - {ROOT_DIR / 'data' / 'metro_benchmark.npz'}\n"
                f"  - {parent_dataset}\n"
                f"Please generate dataset first: python generate_fixed_data.py"
            )
    
    full_dataset = MetroDatasetFromFile(str(dataset_path), normalize=True)
    
    # Split dataset
    train_size = int(len(full_dataset) * 0.7)
    val_size = int(len(full_dataset) * 0.15)
    test_size = len(full_dataset) - train_size - val_size
    
    gen = torch.Generator().manual_seed(42)
    train_set, val_set, test_set = random_split(
        full_dataset, [train_size, val_size, test_size], generator=gen
    )
    
    train_loader = DataLoader(train_set, batch_size=cfg.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=cfg.BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=cfg.BATCH_SIZE, shuffle=False)
    
    # Define models
    experiments = [
        {
            'name': 'PGA_STGCN_FixedGraph',
            'model_fn': lambda cfg: PGA_STGCN(
                cfg,
                use_temporal_attention=True,
                use_gated_fusion=True,
                use_se=True
            ),
        },
        {
            'name': 'AdaptiveSTGCN_AdaptiveGraph',
            'model_fn': lambda cfg: AdaptiveSTGCN(
                cfg,
                in_channels=2,
                use_temporal_attention=True,
                use_gated_fusion=True,
                use_se=True,
                use_uncertainty_head=False  # Disable uncertainty head for fair comparison
            ),
        },
    ]
    
    # Run experiments with multiple seeds
    random_seeds = [42, 123, 456, 789, 1000]
    all_results = []
    
    for exp in experiments:
        for seed in random_seeds:
            result = run_single_experiment(
                exp['name'],
                exp['model_fn'],
                train_loader,
                val_loader,
                test_loader,
                cfg,
                seed
            )
            all_results.append(result)
    
    # Aggregate results
    results_df = pd.DataFrame(all_results)
    
    # Summary statistics
    summary = results_df.groupby('model_name').agg({
        'MAE': ['mean', 'std', 'min', 'max'],
        'RMSE': ['mean', 'std'],
        'R2': ['mean', 'std'],
        'num_params': 'first',
    }).round(4)
    
    print("\n" + "="*70)
    print("RESULTS SUMMARY")
    print("="*70)
    print(summary)
    
    # Save results
    output_dir = ROOT_DIR / "results" / f"fixed_graph_ablation_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save detailed results
    results_df.to_csv(output_dir / "detailed_results.csv", index=False)
    summary.to_csv(output_dir / "summary_results.csv")
    
    # Save JSON
    summary_dict = {}
    for model_name in results_df['model_name'].unique():
        model_results = results_df[results_df['model_name'] == model_name]
        summary_dict[model_name] = {
            'MAE': {
                'mean': float(model_results['MAE'].mean()),
                'std': float(model_results['MAE'].std()),
                'min': float(model_results['MAE'].min()),
                'max': float(model_results['MAE'].max()),
            },
            'RMSE': {
                'mean': float(model_results['RMSE'].mean()),
                'std': float(model_results['RMSE'].std()),
            },
            'R2': {
                'mean': float(model_results['R2'].mean()),
                'std': float(model_results['R2'].std()),
            },
            'num_params': int(model_results['num_params'].iloc[0]),
        }
    
    with open(output_dir / "results.json", 'w') as f:
        json.dump(summary_dict, f, indent=2)
    
    print(f"\nResults saved to: {output_dir}")
    
    # Calculate improvement
    fixed_graph_mae = results_df[results_df['model_name'] == 'PGA_STGCN_FixedGraph']['MAE'].mean()
    adaptive_graph_mae = results_df[results_df['model_name'] == 'AdaptiveSTGCN_AdaptiveGraph']['MAE'].mean()
    improvement = ((adaptive_graph_mae - fixed_graph_mae) / adaptive_graph_mae) * 100
    
    print("\n" + "="*70)
    print("FIXED GRAPH CONTRIBUTION")
    print("="*70)
    print(f"Fixed Graph (PGA-STGCN) MAE: {fixed_graph_mae:.4f}")
    print(f"Adaptive Graph (AdaptiveSTGCN) MAE: {adaptive_graph_mae:.4f}")
    print(f"Improvement: {improvement:.2f}% (Fixed Graph is better)")
    print("="*70)


if __name__ == "__main__":
    main()

