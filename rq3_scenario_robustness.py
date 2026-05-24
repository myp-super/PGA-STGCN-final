# rq3_scenario_robustness.py
"""
RQ3: 场景鲁棒性分析 (Scenario Robustness Analysis)

研究问题：模型在长尾分布（如突发大客流）下的表现是否优于传统时序模型？

实验设计：
1. 将测试集按场景（peak/off_peak/anomaly）划分
2. 分别评估各模型在不同场景下的性能
3. 分析模型在异常场景下的鲁棒性
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import os
import json
from datetime import datetime
from typing import Dict, List, Tuple
from torch.utils.data import DataLoader, Subset

from config import Config
from data.dataset import MetroDatasetFromFile
from models.stgcn import PGA_STGCN
from models import LSTM, VanillaSTGCN
from models.historical_avg import HistoricalAvg

# Import SimpleLSTM from baselines.py file (not baselines package)
import importlib.util
baselines_file_path = os.path.join(os.path.dirname(__file__), 'models', 'baselines.py')
spec = importlib.util.spec_from_file_location("baselines_module", baselines_file_path)
baselines_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baselines_module)
SimpleLSTM = baselines_module.SimpleLSTM

# Import new baseline models if available
try:
    from models.baselines.staeformer_wrapper import STAEformer_Baseline
    HAS_STAEFORMER = True
except ImportError:
    HAS_STAEFORMER = False

try:
    from models.baselines.stgode_wrapper import STGODE_Baseline
    HAS_STGODE = True
except ImportError:
    HAS_STGODE = False

try:
    from models.baselines.stid_wrapper import STID_Baseline
    HAS_STID = True
except ImportError:
    HAS_STID = False


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Calculate evaluation metrics"""
    y_true = y_true.flatten()
    y_pred = y_pred.flatten()
    
    # Denormalize (multiply by max_capacity)
    MAX_CAPACITY = 120
    y_true = y_true * MAX_CAPACITY
    y_pred = y_pred * MAX_CAPACITY
    
    # MAE
    mae = np.mean(np.abs(y_true - y_pred))
    
    # RMSE
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    
    # MAPE
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100
    
    # R²
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - (ss_res / (ss_tot + 1e-8))
    
    return {
        'MAE': float(mae),
        'RMSE': float(rmse),
        'MAPE': float(mape),
        'R2': float(r2)
    }


def evaluate_model_on_scenario(
    model: nn.Module,
    model_name: str,
    scenario_indices: List[int],
    dataset: MetroDatasetFromFile,
    cfg: Config,
    batch_size: int = 32
) -> Dict[str, float]:
    """Evaluate model on a specific scenario subset"""
    device = cfg.DEVICE
    model = model.to(device)
    model.eval()
    
    # Create subset dataset
    scenario_dataset = Subset(dataset, scenario_indices)
    scenario_loader = DataLoader(scenario_dataset, batch_size=batch_size, shuffle=False)
    
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for x, y in scenario_loader:
            x = x.to(device)
            y = y.to(device)
            pred = model(x)
            
            # Handle different output shapes
            if pred.dim() == 3 and pred.size(1) == 2:
                # Uncertainty head enabled, extract mean
                mu = pred[:, 0, :].cpu().numpy()
            else:
                mu = pred.cpu().numpy()
            
            all_preds.append(mu)
            all_targets.append(y.cpu().numpy())
    
    all_preds = np.concatenate(all_preds, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    
    metrics = calculate_metrics(all_targets, all_preds)
    return metrics


def find_model_checkpoint(model_name: str, benchmark_dir: str = None) -> str:
    """Find model checkpoint in benchmark directory"""
    if benchmark_dir is None:
        # Find latest benchmark directory
        results_root = './results'
        benchmark_dirs = [
            d for d in os.listdir(results_root)
            if d.startswith('benchmark_') and os.path.isdir(os.path.join(results_root, d))
        ]
        if not benchmark_dirs:
            return None
        benchmark_dir = os.path.join(results_root, sorted(benchmark_dirs)[-1])
    
    # Check for checkpoints directory
    checkpoints_dir = os.path.join(benchmark_dir, 'checkpoints')
    if os.path.exists(checkpoints_dir):
        model_file = os.path.join(checkpoints_dir, f'{model_name}_best.pth')
        if os.path.exists(model_file):
            return model_file
        # Try run1 as fallback
        model_file = os.path.join(checkpoints_dir, f'{model_name}_run1.pth')
        if os.path.exists(model_file):
            return model_file
    
    return None


def load_trained_model(model_name: str, model_fn, cfg: Config, benchmark_dir: str = None) -> nn.Module:
    """Load a trained model from benchmark results"""
    model = model_fn()
    
    # Try to find and load checkpoint
    checkpoint_path = find_model_checkpoint(model_name, benchmark_dir)
    if checkpoint_path:
        try:
            model.load_state_dict(torch.load(checkpoint_path, map_location=cfg.DEVICE))
            print(f"  Loaded trained model from: {checkpoint_path}")
            return model
        except Exception as e:
            print(f"  WARNING: Failed to load checkpoint {checkpoint_path}: {e}")
            print(f"  Using untrained model (results may be inaccurate)")
            return model
    else:
        print(f"  WARNING: No checkpoint found for {model_name}")
        print(f"  Using untrained model (results may be inaccurate)")
        return model


def main():
    """Main function for RQ3 scenario robustness analysis"""
    cfg = Config()
    
    print("=" * 70)
    print("RQ3: Scenario Robustness Analysis")
    print("=" * 70)
    print("Research Question: How does the model perform in different traffic scenarios?")
    print("  - Peak Mode (30%): Rush hour traffic")
    print("  - Off-Peak Mode (60%): Normal traffic")
    print("  - Anomaly Mode (10%): Unusual events")
    print()
    
    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join('./results', f'rq3_scenario_robustness_{timestamp}')
    os.makedirs(output_dir, exist_ok=True)
    
    # Load dataset
    print("Loading dataset...")
    dataset_path = './data/metro_benchmark.npz'
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(
            f"Dataset not found: {dataset_path}\n"
            f"Please run: python generate_fixed_data.py"
        )
    
    full_dataset = MetroDatasetFromFile(dataset_path, normalize=True)
    
    # Check if scenario labels are available
    if full_dataset.scenario_labels is None:
        print("WARNING: Scenario labels not found in dataset!")
        print("Please regenerate the dataset with: python generate_fixed_data.py")
        return
    
    # Split dataset: 70% train, 15% val, 15% test
    train_size = int(len(full_dataset) * 0.7)
    val_size = int(len(full_dataset) * 0.15)
    test_size = len(full_dataset) - train_size - val_size
    
    dataset_generator = torch.Generator().manual_seed(42)
    from torch.utils.data import random_split
    train_set, val_set, test_set = random_split(
        full_dataset, [train_size, val_size, test_size],
        generator=dataset_generator
    )
    
    # Get test set indices
    test_indices = test_set.indices
    
    # Group test samples by scenario
    scenario_groups = {
        'peak': [],
        'off_peak': [],
        'anomaly': []
    }
    
    for idx in test_indices:
        scenario = full_dataset.get_scenario_label(idx)
        if scenario in scenario_groups:
            scenario_groups[scenario].append(idx)
    
    print(f"\nTest set scenario distribution:")
    for scenario, indices in scenario_groups.items():
        print(f"  - {scenario}: {len(indices)} samples ({len(indices)/len(test_indices)*100:.1f}%)")
    print()
    
    # Define models to evaluate
    models_to_evaluate = [
        ('PGA_STGCN', lambda: PGA_STGCN(cfg, use_temporal_attention=True, use_gated_fusion=True, use_se=True), True),
        ('LSTM', lambda: LSTM(cfg), True),
        ('SimpleLSTM', lambda: SimpleLSTM(cfg), True),
        ('VanillaSTGCN', lambda: VanillaSTGCN(cfg), True),
        ('HistoricalAvg', lambda: HistoricalAvg(cfg), False),  # Non-trainable
    ]
    
    # Add new baseline models if available
    if HAS_STGODE:
        models_to_evaluate.append((
            'STGODE',
            lambda: STGODE_Baseline(
                num_nodes=cfg.NUM_NODES,
                input_dim=cfg.IN_CHANNELS,
                history_len=cfg.HISTORY_STATIONS if hasattr(cfg, 'HISTORY_STATIONS') else cfg.HISTORY_WINDOW,
                output_len=1,
                device=cfg.DEVICE,
                use_lightweight=True,
            ),
            True
        ))
    
    if HAS_STID:
        models_to_evaluate.append((
            'STID',
            lambda: STID_Baseline(
                num_nodes=cfg.NUM_NODES,
                input_dim=cfg.IN_CHANNELS,
                history_len=cfg.HISTORY_STATIONS if hasattr(cfg, 'HISTORY_STATIONS') else cfg.HISTORY_WINDOW,
                output_len=1,
                embed_dim=32,
                num_layer=2,
                node_dim=16,
                if_node_embedding=True,
                if_time_in_day=False,
                if_day_in_week=False,
            ),
            True
        ))
    
    if HAS_STAEFORMER:
        models_to_evaluate.append((
            'STAEformer',
            lambda: STAEformer_Baseline(
                num_nodes=cfg.NUM_NODES,
                input_dim=cfg.IN_CHANNELS,
                history_len=cfg.HISTORY_STATIONS if hasattr(cfg, 'HISTORY_STATIONS') else cfg.HISTORY_WINDOW,
                output_len=1,
                embed_dim=32,
                num_heads=2,
                num_layers=2,
                steps_per_day=288,
                feed_forward_dim=128,
                dropout=0.1,
                adaptive_embedding_dim=40,
                device=cfg.DEVICE,
            ),
            True
        ))
    
    # Results storage
    all_results = []
    
    # Find latest benchmark directory for loading trained models
    results_root = './results'
    benchmark_dirs = [
        d for d in os.listdir(results_root)
        if d.startswith('benchmark_') and os.path.isdir(os.path.join(results_root, d))
    ]
    benchmark_dir = None
    if benchmark_dirs:
        benchmark_dir = os.path.join(results_root, sorted(benchmark_dirs)[-1])
        print(f"Found benchmark directory: {benchmark_dir}")
        print("Attempting to load trained models from checkpoints...")
    else:
        print("WARNING: No benchmark directory found. Models will be untrained.")
    print()
    
    # Evaluate each model on each scenario
    for model_name, model_fn, is_trainable in models_to_evaluate:
        print("=" * 70)
        print(f"Evaluating {model_name}...")
        print("=" * 70)
        
        if not is_trainable:
            # Non-trainable models (e.g., HistoricalAvg)
            model = model_fn()
        else:
            # For trainable models, try to load from checkpoint
            print(f"  Loading {model_name} model...")
            model = load_trained_model(model_name, model_fn, cfg, benchmark_dir)
        
        # Evaluate on each scenario
        for scenario_name, scenario_indices in scenario_groups.items():
            if len(scenario_indices) == 0:
                continue
            
            print(f"  Evaluating on {scenario_name} scenario ({len(scenario_indices)} samples)...", end=' ', flush=True)
            
            metrics = evaluate_model_on_scenario(
                model, model_name, scenario_indices, full_dataset, cfg
            )
            
            result = {
                'Model': model_name,
                'Scenario': scenario_name,
                'Num_Samples': len(scenario_indices),
                **metrics
            }
            all_results.append(result)
            
            print(f"MAE={metrics['MAE']:.2f}, RMSE={metrics['RMSE']:.2f}, R2={metrics['R2']:.4f}")
        
        print()
    
    # Convert to DataFrame
    results_df = pd.DataFrame(all_results)
    
    # Save results
    results_path = os.path.join(output_dir, 'scenario_robustness_results.csv')
    results_df.to_csv(results_path, index=False)
    
    # Create summary table
    summary_results = []
    for model_name in results_df['Model'].unique():
        model_data = results_df[results_df['Model'] == model_name]
        
        # Calculate performance degradation in anomaly scenario
        if 'off_peak' in model_data['Scenario'].values and 'anomaly' in model_data['Scenario'].values:
            off_peak_mae = model_data[model_data['Scenario'] == 'off_peak']['MAE'].values[0]
            anomaly_mae = model_data[model_data['Scenario'] == 'anomaly']['MAE'].values[0]
            degradation = ((anomaly_mae - off_peak_mae) / off_peak_mae) * 100
        else:
            degradation = None
        
        summary = {
            'Model': model_name,
            'Peak_MAE': model_data[model_data['Scenario'] == 'peak']['MAE'].values[0] if 'peak' in model_data['Scenario'].values else None,
            'Off_Peak_MAE': model_data[model_data['Scenario'] == 'off_peak']['MAE'].values[0] if 'off_peak' in model_data['Scenario'].values else None,
            'Anomaly_MAE': model_data[model_data['Scenario'] == 'anomaly']['MAE'].values[0] if 'anomaly' in model_data['Scenario'].values else None,
            'Anomaly_Degradation_%': degradation
        }
        summary_results.append(summary)
    
    summary_df = pd.DataFrame(summary_results)
    summary_path = os.path.join(output_dir, 'scenario_robustness_summary.csv')
    summary_df.to_csv(summary_path, index=False)
    
    # Print summary
    print("=" * 70)
    print("Scenario Robustness Summary")
    print("=" * 70)
    print(summary_df.to_string(index=False))
    print()
    print(f"Results saved to: {output_dir}")
    print(f"  - Detailed results: {results_path}")
    print(f"  - Summary: {summary_path}")
    
    # Save JSON for LaTeX table generation
    json_path = os.path.join(output_dir, 'scenario_robustness_results.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump({
            'summary': summary_df.to_dict('records'),
            'detailed': results_df.to_dict('records')
        }, f, indent=2, default=str)
    
    print(f"  - JSON: {json_path}")


if __name__ == "__main__":
    main()

