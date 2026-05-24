# rq4_efficiency_evaluation.py
"""
RQ4: 效率评估 (Efficiency Evaluation)

研究问题：模型是否具备更优的参数效率，以适应边缘侧设备的计算约束？

评估指标：
1. 参数量 (Parameters)
2. 推理时间 (Inference Time)
3. FLOPs (Floating Point Operations)
4. 内存占用 (Memory Usage)
5. 模型大小 (Model Size)
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import os
import json
import time
from datetime import datetime
from typing import Dict, List, Tuple
from torch.utils.data import DataLoader

from config import Config
from data.dataset import MetroDatasetFromFile
from models.stgcn import PGA_STGCN
from models import LSTM, VanillaSTGCN
from models.historical_avg import HistoricalAvg
from models.tgcn import TGCN

# Import SimpleLSTM and GAT_LSTM from baselines.py file (not baselines package)
import importlib.util
_baselines_path = os.path.join(os.path.dirname(__file__), 'models', 'baselines.py')
_spec = importlib.util.spec_from_file_location("baselines_module_rq4", _baselines_path)
_baselines_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_baselines_mod)
SimpleLSTM = _baselines_mod.SimpleLSTM
GAT_LSTM = _baselines_mod.GAT_LSTM


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Count model parameters"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        'Total_Params': total_params,
        'Trainable_Params': trainable_params
    }


def measure_inference_time(
    model: nn.Module,
    input_shape: Tuple[int, ...],
    device: torch.device,
    num_warmup: int = 10,
    num_runs: int = 100
) -> Dict[str, float]:
    """Measure inference time"""
    model = model.to(device)
    model.eval()
    
    # Create dummy input
    dummy_input = torch.randn(1, *input_shape).to(device)
    
    # Warmup
    with torch.no_grad():
        for _ in range(num_warmup):
            _ = model(dummy_input)
    
    # Synchronize GPU if CUDA
    if device.type == 'cuda':
        torch.cuda.synchronize()
    
    # Measure inference time
    times = []
    with torch.no_grad():
        for _ in range(num_runs):
            if device.type == 'cuda':
                torch.cuda.synchronize()
            start_time = time.perf_counter()
            _ = model(dummy_input)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            end_time = time.perf_counter()
            times.append((end_time - start_time) * 1000)  # Convert to ms
    
    return {
        'Inference_Time_Mean_ms': np.mean(times),
        'Inference_Time_Std_ms': np.std(times),
        'Inference_Time_Min_ms': np.min(times),
        'Inference_Time_Max_ms': np.max(times),
        'Inference_Time_P50_ms': np.percentile(times, 50),
        'Inference_Time_P95_ms': np.percentile(times, 95),
        'Inference_Time_P99_ms': np.percentile(times, 99)
    }


def estimate_flops(model: nn.Module, input_shape: Tuple[int, ...]) -> int:
    """
    Estimate FLOPs (Floating Point Operations) for the model.
    This is a simplified estimation - for accurate FLOPs, use tools like fvcore or thop.
    """
    # For now, return a placeholder
    # In production, use: from thop import profile, clever_format
    # flops, params = profile(model, inputs=(dummy_input,))
    return 0  # Placeholder


def measure_memory_usage(
    model: nn.Module,
    input_shape: Tuple[int, ...],
    device: torch.device
) -> Dict[str, float]:
    """Measure memory usage during inference"""
    model = model.to(device)
    model.eval()
    
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()
        
        dummy_input = torch.randn(1, *input_shape).to(device)
        
        with torch.no_grad():
            _ = model(dummy_input)
        
        memory_allocated = torch.cuda.max_memory_allocated() / (1024 ** 2)  # MB
        memory_reserved = torch.cuda.max_memory_reserved() / (1024 ** 2)  # MB
        
        return {
            'Memory_Allocated_MB': memory_allocated,
            'Memory_Reserved_MB': memory_reserved
        }
    else:
        # CPU memory measurement is more complex, skip for now
        return {
            'Memory_Allocated_MB': None,
            'Memory_Reserved_MB': None
        }


def get_model_size(model: nn.Module) -> Dict[str, float]:
    """Get model size in MB"""
    param_size = 0
    buffer_size = 0
    
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    
    size_all_mb = (param_size + buffer_size) / (1024 ** 2)
    
    return {
        'Model_Size_MB': size_all_mb,
        'Param_Size_MB': param_size / (1024 ** 2),
        'Buffer_Size_MB': buffer_size / (1024 ** 2)
    }


def evaluate_model_efficiency(
    model: nn.Module,
    model_name: str,
    cfg: Config,
    input_shape: Tuple[int, ...] = (2, 3, 6)  # (channels, history_stations, num_nodes)
) -> Dict:
    """Comprehensive efficiency evaluation"""
    device = cfg.DEVICE
    
    print(f"  Evaluating {model_name}...")
    
    # 1. Parameter count
    param_info = count_parameters(model)
    print(f"    Parameters: {param_info['Total_Params']:,} total, {param_info['Trainable_Params']:,} trainable")
    
    # 2. Model size
    size_info = get_model_size(model)
    print(f"    Model size: {size_info['Model_Size_MB']:.2f} MB")
    
    # 3. Inference time
    print(f"    Measuring inference time...", end=' ', flush=True)
    time_info = measure_inference_time(model, input_shape, device)
    print(f"Done ({time_info['Inference_Time_Mean_ms']:.3f} ms)")
    
    # 4. Memory usage
    if device.type == 'cuda':
        print(f"    Measuring memory usage...", end=' ', flush=True)
        memory_info = measure_memory_usage(model, input_shape, device)
        print(f"Done ({memory_info['Memory_Allocated_MB']:.2f} MB)")
    else:
        memory_info = {'Memory_Allocated_MB': None, 'Memory_Reserved_MB': None}
        print(f"    Memory measurement skipped (CPU mode)")
    
    # 5. FLOPs (placeholder for now)
    flops = estimate_flops(model, input_shape)
    
    # Combine all metrics
    result = {
        'Model': model_name,
        **param_info,
        **size_info,
        **time_info,
        **memory_info,
        'FLOPs_Estimate': flops
    }
    
    return result


def main():
    """Main function for RQ4 efficiency evaluation"""
    cfg = Config()
    
    print("=" * 70)
    print("RQ4: Efficiency Evaluation")
    print("=" * 70)
    print("Research Question: Does the model have better parameter efficiency?")
    print("Evaluation Metrics:")
    print("  1. Parameter count")
    print("  2. Inference time")
    print("  3. Memory usage")
    print("  4. Model size")
    print()
    
    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join('./results', f'rq4_efficiency_{timestamp}')
    os.makedirs(output_dir, exist_ok=True)
    
    # Define models to evaluate
    models_to_evaluate = [
        ('PGA_STGCN', lambda: PGA_STGCN(cfg, use_temporal_attention=True, use_gated_fusion=True, use_se=True)),
        ('LSTM', lambda: LSTM(cfg)),
        ('SimpleLSTM', lambda: SimpleLSTM(cfg)),
        ('VanillaSTGCN', lambda: VanillaSTGCN(cfg)),
        ('GAT_LSTM', lambda: GAT_LSTM(cfg)),
        ('TGCN', lambda: TGCN(cfg)),
    ]
    
    # Input shape: (channels, history_stations, num_nodes)
    input_shape = (2, cfg.HISTORY_STATIONS, cfg.NUM_NODES)
    
    print(f"Input shape: {input_shape}")
    print(f"Device: {cfg.DEVICE}")
    print()
    
    # Evaluate each model
    all_results = []
    
    for model_name, model_fn in models_to_evaluate:
        print("=" * 70)
        print(f"Model: {model_name}")
        print("=" * 70)
        
        model = model_fn()
        result = evaluate_model_efficiency(model, model_name, cfg, input_shape)
        all_results.append(result)
        print()
    
    # Convert to DataFrame
    results_df = pd.DataFrame(all_results)
    
    # Calculate efficiency ratios (relative to PGA_STGCN)
    baseline_params = results_df[results_df['Model'] == 'PGA_STGCN']['Total_Params'].values[0]
    baseline_time = results_df[results_df['Model'] == 'PGA_STGCN']['Inference_Time_Mean_ms'].values[0]
    baseline_size = results_df[results_df['Model'] == 'PGA_STGCN']['Model_Size_MB'].values[0]
    
    results_df['Params_Ratio'] = results_df['Total_Params'] / baseline_params
    results_df['Time_Ratio'] = results_df['Inference_Time_Mean_ms'] / baseline_time
    results_df['Size_Ratio'] = results_df['Model_Size_MB'] / baseline_size
    
    # Save results
    results_path = os.path.join(output_dir, 'efficiency_results.csv')
    results_df.to_csv(results_path, index=False)
    
    # Create summary table (sorted by parameter count)
    summary_df = results_df.sort_values('Total_Params')
    
    # Print summary
    print("=" * 70)
    print("Efficiency Evaluation Summary")
    print("=" * 70)
    print("\nSorted by Parameter Count:")
    display_cols = ['Model', 'Total_Params', 'Model_Size_MB', 'Inference_Time_Mean_ms']
    if cfg.DEVICE.type == 'cuda':
        display_cols.append('Memory_Allocated_MB')
    print(summary_df[display_cols].to_string(index=False))
    
    print("\n" + "=" * 70)
    print("Efficiency Ratios (relative to PGA_STGCN):")
    print("=" * 70)
    ratio_cols = ['Model', 'Params_Ratio', 'Time_Ratio', 'Size_Ratio']
    print(summary_df[ratio_cols].to_string(index=False))
    
    print()
    print(f"Results saved to: {output_dir}")
    print(f"  - CSV: {results_path}")
    
    # Save JSON for LaTeX table generation
    json_path = os.path.join(output_dir, 'efficiency_results.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(results_df.to_dict('records'), f, indent=2, default=str)
    
    print(f"  - JSON: {json_path}")
    
    # Print key findings
    print("\n" + "=" * 70)
    print("Key Findings:")
    print("=" * 70)
    
    mna_row = results_df[results_df['Model'] == 'PGA_STGCN'].iloc[0]
    lstm_row = results_df[results_df['Model'] == 'LSTM'].iloc[0]
    
    param_reduction = ((lstm_row['Total_Params'] - mna_row['Total_Params']) / lstm_row['Total_Params']) * 100
    print(f"1. Parameter Efficiency:")
    print(f"   PGA_STGCN: {mna_row['Total_Params']:,} params")
    print(f"   LSTM: {lstm_row['Total_Params']:,} params")
    print(f"   Reduction: {param_reduction:.1f}%")
    
    if cfg.DEVICE.type == 'cuda':
        print(f"\n2. Memory Efficiency:")
        print(f"   PGA_STGCN: {mna_row['Memory_Allocated_MB']:.2f} MB")
        if not pd.isna(lstm_row['Memory_Allocated_MB']):
            print(f"   LSTM: {lstm_row['Memory_Allocated_MB']:.2f} MB")
    
    print(f"\n3. Inference Speed:")
    print(f"   PGA_STGCN: {mna_row['Inference_Time_Mean_ms']:.3f} ms")
    print(f"   LSTM: {lstm_row['Inference_Time_Mean_ms']:.3f} ms")


if __name__ == "__main__":
    main()

