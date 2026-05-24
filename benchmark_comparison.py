# benchmark_comparison.py
"""
Model Comparison Benchmark Script

This script trains and evaluates the final model and baseline models on the same dataset,
generating a comprehensive comparison table with multiple runs for statistical reliability.

Supported Models:

最终模型 (Final Model):
    - PGA_STGCN: 最终模型（固定图卷积 + 时间注意力 + SE Block + 门控融合）

基准模型 (Baseline):
    - VanillaSTGCN: 最基础的ST-GCN模型（固定图卷积，无其他组件）

其他预测模型 (Other Prediction Models):
    - LSTM: 纯LSTM基线
    - TGCN: T-GCN基线

非训练基线 (Non-trainable Baseline):
    - HistoricalAvg: 历史平均（非训练基线）

实验特性:
    - 每个模型运行5次（使用固定随机种子）
    - 计算均值、标准差、最小值、最大值
    - 按平均MAE排序
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import numpy as np
import os
import json
from datetime import datetime
from typing import Dict, List, Tuple
import pandas as pd

from config import Config
from data.dataset import MetroDatasetFromFile
from models.stgcn import AdaptiveSTGCN, MetroNet, PGA_STGCN
from models import LSTM, TGCN, VanillaSTGCN, GraphWaveNet_Baseline
from models.historical_avg import HistoricalAvg

# Import STID if available
try:
    from models.baselines import STID_Baseline
    STID_AVAILABLE = True
except ImportError:
    STID_AVAILABLE = False
    print("Warning: STID_Baseline not available. Make sure STID-master directory exists.")

# Import PDFormer if available
try:
    from models.baselines.pdformer_wrapper import PDFormer_Baseline, HAS_PDFORMER
    PDFORMER_AVAILABLE = HAS_PDFORMER
    if not PDFORMER_AVAILABLE:
        from models.baselines.pdformer_wrapper import IMPORT_ERROR
        print(f"Warning: PDFormer model skipped. Reason: {IMPORT_ERROR}")
except ImportError as e:
    PDFORMER_AVAILABLE = False
    print(f"Warning: PDFormer_Baseline not available: {e}")

# Import STGODE if available
try:
    from models.baselines.stgode_wrapper import STGODE_Baseline, HAS_STGODE
    STGODE_AVAILABLE = HAS_STGODE
    if not STGODE_AVAILABLE:
        from models.baselines.stgode_wrapper import IMPORT_ERROR
        print(f"Warning: STGODE model skipped. Reason: {IMPORT_ERROR}")
except ImportError as e:
    STGODE_AVAILABLE = False
    print(f"Warning: STGODE_Baseline not available: {e}")

# Import STAEformer if available
try:
    from models.baselines.staeformer_wrapper import STAEformer_Baseline, HAS_STAEFORMER
    STAEFORMER_AVAILABLE = HAS_STAEFORMER
    if not STAEFORMER_AVAILABLE:
        from models.baselines.staeformer_wrapper import IMPORT_ERROR_STAEFORMER
        print(f"Warning: STAEformer model skipped. Reason: {IMPORT_ERROR_STAEFORMER}")
except ImportError as e:
    STAEFORMER_AVAILABLE = False
    print(f"Warning: STAEformer_Baseline not available: {e}")
from models.losses import HeteroscedasticLoss
# Note: SimpleLSTM and GAT_LSTM are in models/baselines.py (file)
# Since models/baselines/ (package) exists, we need to import from the file directly
import importlib.util
spec = importlib.util.spec_from_file_location("baselines_module", "models/baselines.py")
baselines_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baselines_module)
SimpleLSTM = baselines_module.SimpleLSTM
GAT_LSTM = baselines_module.GAT_LSTM


class EarlyStopping:
    """Early stopping utility"""
    def __init__(self, patience=30, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float('inf')
        self.early_stop = False
    
    def __call__(self, val_loss):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        return self.early_stop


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


def train_model(
    model: nn.Module,
    model_name: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: Config,
    use_heteroscedastic: bool = False,
    epochs: int = 300,
    patience: int = 30
) -> Tuple[nn.Module, Dict]:
    """Train a single model"""
    device = cfg.DEVICE
    model = model.to(device)
    
    # Setup loss and optimizer
    if use_heteroscedastic:
        criterion = HeteroscedasticLoss(reduction='mean')
    else:
        criterion = nn.MSELoss()
    
    # Use smaller learning rate for AdaptiveSTGCN (adaptive graph needs finer tuning)
    if use_heteroscedastic:
        lr = cfg.LEARNING_RATE * 0.5  # Half learning rate for AdaptiveSTGCN
    else:
        lr = cfg.LEARNING_RATE
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=20
    )
    
    early_stopping = EarlyStopping(patience=patience)
    
    best_val_loss = float('inf')
    best_model_state = None
    train_losses = []
    val_losses = []
    
    print(f"\nTraining {model_name}...")
    
    for epoch in range(1, epochs + 1):
        # Train
        model.train()
        train_loss = 0.0
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            
            optimizer.zero_grad()
            pred = model(x)
            
            # For AdaptiveSTGCN, pred is (N, 2, V), extract mean
            if use_heteroscedastic:
                mu = pred[:, 0, :]  # Extract mean prediction
                loss = criterion(pred, y)
            else:
                loss = criterion(pred, y)
            
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        train_losses.append(train_loss)
        
        # Validate
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device)
                y = y.to(device)
                pred = model(x)
                
                if use_heteroscedastic:
                    mu = pred[:, 0, :]
                    loss = criterion(pred, y)
                else:
                    loss = criterion(pred, y)
                
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        val_losses.append(val_loss)
        
        scheduler.step(val_loss)
        
        # Early stopping
        if early_stopping(val_loss):
            print(f"  Early stopping at epoch {epoch}")
            break
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = model.state_dict().copy()
        
        if epoch % 50 == 0:
            print(f"  Epoch {epoch}: Train Loss={train_loss:.6f}, Val Loss={val_loss:.6f}")
    
    # Load best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    return model, {
        'best_val_loss': best_val_loss,
        'train_losses': train_losses,
        'val_losses': val_losses
    }


def evaluate_model(
    model: nn.Module,
    model_name: str,
    test_loader: DataLoader,
    cfg: Config,
    use_heteroscedastic: bool = False
) -> Dict[str, float]:
    """Evaluate a trained model"""
    device = cfg.DEVICE
    model.eval()
    
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            y = y.to(device)
            pred = model(x)
            
            # Extract mean prediction based on output shape
            # If use_heteroscedastic=True, pred is (N, 2, V) - extract channel 0
            # If use_heteroscedastic=False, pred is (N, V) - use directly
            # Also handle case where model has use_uncertainty_head attribute
            if hasattr(model, 'use_uncertainty_head') and not model.use_uncertainty_head:
                # Model has uncertainty head disabled, output is (N, V)
                mu = pred.cpu().numpy()
            elif use_heteroscedastic and pred.dim() == 3 and pred.size(1) == 2:
                # Uncertainty head enabled, extract mean from channel 0
                mu = pred[:, 0, :].cpu().numpy()
            else:
                # Standard case, output is (N, V)
                mu = pred.cpu().numpy()
            
            all_preds.append(mu)
            all_targets.append(y.cpu().numpy())
    
    all_preds = np.concatenate(all_preds, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    
    metrics = calculate_metrics(all_targets, all_preds)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    metrics['Total_Params'] = int(total_params)
    metrics['Trainable_Params'] = int(trainable_params)
    
    return metrics


def main():
    """Main benchmark function with multiple runs for stability"""
    cfg = Config()
    
    # Configuration for multiple runs
    NUM_RUNS = 5  # 每个模型运行5次
    RANDOM_SEEDS = [42, 123, 456, 789, 1000]  # 固定随机种子确保可重复性
    
    # ==================== 输出目录与断点续跑 ====================
    # 强制重新训练以生成模型文件（如果已有结果但没有模型文件）
    FORCE_RETRAIN_FOR_MODELS = False  # 设置为 False 以启用断点续跑，只训练新模型
    
    results_root = './results'
    os.makedirs(results_root, exist_ok=True)

    resume = False
    existing_results_df = None
    completed_runs = set()  # (Model, Run)

    # 尝试从有结果的 benchmark 目录中恢复（查找所有有 raw CSV 的目录，选择最新的）
    benchmark_dirs = [
        d for d in os.listdir(results_root)
        if d.startswith('benchmark_') and os.path.isdir(os.path.join(results_root, d))
    ]
    if benchmark_dirs and not FORCE_RETRAIN_FOR_MODELS:
        # 查找所有有 raw CSV 的目录，选择最新的
        dirs_with_results = []
        for d in benchmark_dirs:
            raw_csv_path = os.path.join(results_root, d, 'comparison_results_raw.csv')
            if os.path.exists(raw_csv_path):
                dirs_with_results.append(d)
        
        if dirs_with_results:
            # 使用最新的有结果的目录
            latest_dir = sorted(dirs_with_results)[-1]
            latest_path = os.path.join(results_root, latest_dir)
            raw_csv_path = os.path.join(latest_path, 'comparison_results_raw.csv')
            
            # 发现已有的 raw 结果，启用断点续跑（使用已有结果，只训练新模型）
            resume = True
            output_dir = latest_path
            try:
                existing_results_df = pd.read_csv(raw_csv_path)
                for _, row in existing_results_df.iterrows():
                    model_name = str(row['Model'])
                    run_id = int(row['Run'])
                    completed_runs.add((model_name, run_id))
                # 检查是否有模型文件（可选，用于信息提示）
                checkpoints_dir = os.path.join(latest_path, 'checkpoints')
                has_models = os.path.exists(checkpoints_dir) and len(os.listdir(checkpoints_dir)) > 0 if os.path.exists(checkpoints_dir) else False
                if has_models:
                    print(f"Found existing results in: {latest_dir}")
                    print(f"  - {len(existing_results_df)} completed runs")
                    print(f"  - Models: {', '.join(existing_results_df['Model'].unique())}")
                    print(f"  - Model files found: {has_models}")
                else:
                    print(f"Found existing results in: {latest_dir}")
                    print("  Note: Model files not found. New models will be trained and saved.")
            except Exception as e:
                print(f"Warning: Failed to load existing results from {raw_csv_path}: {e}")
                existing_results_df = None
                completed_runs = set()
                resume = False
        else:
            # 没有找到有 raw CSV 的目录，创建新目录
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_dir = os.path.join(results_root, f'benchmark_{timestamp}')
            os.makedirs(output_dir, exist_ok=True)
            resume = False
    else:
        # 强制重新训练或没有任何 benchmark 结果目录，创建新的
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = os.path.join(results_root, f'benchmark_{timestamp}')
        os.makedirs(output_dir, exist_ok=True)
        resume = False
    
    print("=" * 70)
    print("Model Comparison Benchmark (Multiple Runs with Resume Support)")
    print("=" * 70)
    print(f"Output Directory: {output_dir}")
    print(f"Number of runs per model: {NUM_RUNS}")
    print(f"Random seeds: {RANDOM_SEEDS}")
    print(f"Device: {cfg.DEVICE}")
    print()
    
    # Load dataset
    print("Loading dataset...")
    dataset_path = './data/metro_benchmark.npz'
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(
            f"Dataset not found: {dataset_path}\n"
            f"Please run: python generate_fixed_data.py"
        )
    
    full_dataset = MetroDatasetFromFile(dataset_path, normalize=True)
    
    # Split dataset: 70% train, 15% val, 15% test (使用固定种子确保数据集划分一致)
    train_size = int(len(full_dataset) * 0.7)
    val_size = int(len(full_dataset) * 0.15)
    test_size = len(full_dataset) - train_size - val_size
    
    # 固定数据集划分的随机种子
    dataset_generator = torch.Generator().manual_seed(42)
    train_set, val_set, test_set = random_split(
        full_dataset, [train_size, val_size, test_size],
        generator=dataset_generator
    )
    
    train_loader = DataLoader(train_set, batch_size=cfg.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=cfg.BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=cfg.BATCH_SIZE, shuffle=False)
    
    print(f"Dataset split: Train={train_size}, Val={val_size}, Test={test_size}")
    print()
    
    # Define models to compare
    # 最终模型对比：最终模型 + baseline + 其他预测模型
    models_list = [
        # ========== 最终模型 (Final Model) ==========
        ('PGA_STGCN', lambda: PGA_STGCN(cfg, use_temporal_attention=True, use_gated_fusion=True, use_se=True), False),  # 最终模型：固定图卷积 + 时间注意力 + SE + 门控融合
        
        # ========== 基准模型 (Baseline) ==========
        ('VanillaSTGCN', lambda: VanillaSTGCN(cfg), False),  # 最基础的ST-GCN（固定图卷积，无其他组件）
        
        # ========== 其他预测模型 (Other Prediction Models) ==========
        ('LSTM', lambda: LSTM(cfg), False),              # LSTM基线
        ('SimpleLSTM', lambda: SimpleLSTM(cfg), False),  # Simple LSTM基线（无图结构）
        ('TGCN', lambda: TGCN(cfg), False),              # T-GCN基线
        ('GAT_LSTM', lambda: GAT_LSTM(cfg), False),      # GAT + LSTM 基线
        ('GraphWaveNet', lambda: GraphWaveNet_Baseline(cfg), False),  # Graph WaveNet基线（自适应邻接矩阵，O(N^2)参数）
    ]
    
    # Add STID if available
    if STID_AVAILABLE:
        models_list.append((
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
            False
        ))  # STID基线（SOTA时空预测模型）
    
    # Add PDFormer if available
    if PDFORMER_AVAILABLE:
        models_list.append((
            'PDFormer',
            lambda: PDFormer_Baseline(
                num_nodes=cfg.NUM_NODES,
                input_dim=cfg.IN_CHANNELS,
                history_len=cfg.HISTORY_STATIONS if hasattr(cfg, 'HISTORY_STATIONS') else cfg.HISTORY_WINDOW,
                output_len=1,
                embed_dim=64,
                skip_dim=128,
                enc_depth=2,
                geo_num_heads=4,
                sem_num_heads=2,
                t_num_heads=2,
                s_attn_size=3,
                t_attn_size=3,
                lape_dim=8,
                mlp_ratio=4.0,
                drop=0.1,
                attn_drop=0.1,
                drop_path=0.1,
                device=cfg.DEVICE,
            ),
            False
        ))  # PDFormer基线（Transformer-based SOTA模型）
    
    # Add STGODE if available
    if STGODE_AVAILABLE:
        models_list.append((
            'STGODE',
            lambda: STGODE_Baseline(
                num_nodes=cfg.NUM_NODES,
                input_dim=cfg.IN_CHANNELS,
                history_len=cfg.HISTORY_STATIONS if hasattr(cfg, 'HISTORY_STATIONS') else cfg.HISTORY_WINDOW,
                output_len=cfg.PREDICT_WINDOW,
                device=cfg.DEVICE,
                use_lightweight=True,  # Use smaller dimensions for small graphs
            ),
            False
        ))  # STGODE基线（Graph ODE-based SOTA模型）
    
    # Add STAEformer if available
    if STAEFORMER_AVAILABLE:
        models_list.append((
            'STAEformer',
            lambda: STAEformer_Baseline(
                num_nodes=cfg.NUM_NODES,
                input_dim=cfg.IN_CHANNELS,
                history_len=cfg.HISTORY_STATIONS if hasattr(cfg, 'HISTORY_STATIONS') else cfg.HISTORY_WINDOW,
                output_len=1,  # Always predict 1 step for now
                embed_dim=32,  # Reduced for small graph
                num_heads=2,
                num_layers=2,
                steps_per_day=288,
                feed_forward_dim=128,
                dropout=0.1,
                adaptive_embedding_dim=40,
                device=cfg.DEVICE,
            ),
            False
        ))  # STAEformer基线（CIKM 2023, Transformer-based SOTA模型）
    
    # Add non-trainable baseline
    models_list.append(
        ('HistoricalAvg', lambda: HistoricalAvg(cfg), False)  # 历史平均（非训练基线）
    )
    
    models_to_train = models_list
    
    # 如果是断点续跑，将已有结果预先放入 all_results
    if existing_results_df is not None and resume:
        # 只保留已完成的模型结果，新模型（如GraphWaveNet）会重新训练
        all_results = existing_results_df.to_dict('records')
        print(f"Resume mode: Found {len(all_results)} existing results from previous runs.")
        print(f"Will skip training for {len(completed_runs)} completed (Model, Run) pairs.")
        print(f"New models will be trained from scratch.\n")
    else:
        all_results = []  # 存储所有运行的详细结果
    
    # Define model categories for better organization
    final_model = ['PGA_STGCN']
    baseline_models = ['VanillaSTGCN']
    other_baselines = ['LSTM', 'SimpleLSTM', 'TGCN', 'GAT_LSTM', 'GraphWaveNet']
    if STID_AVAILABLE:
        other_baselines.append('STID')
    if PDFORMER_AVAILABLE:
        other_baselines.append('PDFormer')
    if STGODE_AVAILABLE:
        other_baselines.append('STGODE')
    if STAEFORMER_AVAILABLE:
        other_baselines.append('STAEformer')
    non_trainable = ['HistoricalAvg']
    
    def get_category(model_name):
        if model_name in final_model:
            return 'Final Model'
        elif model_name in baseline_models:
            return 'Baseline'
        elif model_name in other_baselines:
            return 'Other Baseline'
        else:
            return 'Non-trainable'
    
    # Train and evaluate each model (multiple runs, with resume support)
    for model_name, model_fn, use_hetero in models_to_train:
        category = get_category(model_name)
        print("=" * 70)
        print(f"Model: {model_name} [{category}]")
        print("=" * 70)
        
        # HistoricalAvg doesn't need training and only runs once
        if model_name == 'HistoricalAvg':
            # 如果已存在记录，则跳过
            if (model_name, 1) in completed_runs:
                print("  HistoricalAvg is non-trainable, already evaluated previously. Skipping.")
                print()
                continue
            print("  HistoricalAvg is non-trainable, evaluating directly...")
            model = model_fn()
            metrics = evaluate_model(model, model_name, test_loader, cfg, False)
            result = {
                'Model': model_name,
                'Category': category,
                'Run': 1,
                'Seed': 42,
                **metrics
            }
            all_results.append(result)
            print(f"  Test MAE: {metrics['MAE']:.2f} passengers")
            print(f"  Test RMSE: {metrics['RMSE']:.2f} passengers")
            print(f"  Test R²: {metrics['R2']:.4f}")
            print()
            continue
        
        # Multiple runs for trainable models
        model_results = []

        # 如果是断点续跑，把已有结果加入 model_results（用于打印平均值）
        if existing_results_df is not None and resume:
            prev = existing_results_df[existing_results_df['Model'] == model_name]
            for _, row in prev.iterrows():
                model_results.append({
                    'MAE': float(row['MAE']),
                    'RMSE': float(row['RMSE']),
                    'R2': float(row['R2'])
                })
            if len(model_results) > 0:
                print(f"  Found {len(model_results)} existing runs for {model_name}")
        for run_id in range(NUM_RUNS):
            seed = RANDOM_SEEDS[run_id]
            run_index = run_id + 1

            # 如果该 (Model, Run) 已在之前的 raw CSV 中存在，检查是否有模型文件
            if (model_name, run_index) in completed_runs:
                # 检查是否已有模型文件，如果没有则仍然需要训练
                checkpoints_dir = os.path.join(output_dir, 'checkpoints')
                checkpoint_path = os.path.join(checkpoints_dir, f'{model_name}_run{run_index}.pth')
                if os.path.exists(checkpoint_path):
                    print(f"  Run {run_index}/{NUM_RUNS} (seed={seed})... skipped (already completed with model saved).")
                    continue
                else:
                    print(f"  Run {run_index}/{NUM_RUNS} (seed={seed})... retraining (results exist but model missing).")
                    # 继续执行训练和保存逻辑

            print(f"  Run {run_index}/{NUM_RUNS} (seed={seed})...", end=' ', flush=True)
            
            # Set random seed for reproducibility
            torch.manual_seed(seed)
            np.random.seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
            
            # Create model (reinitialize for each run)
            model = model_fn()
            
            # Train model
            trained_model, train_info = train_model(
                model, model_name, train_loader, val_loader, cfg,
                use_heteroscedastic=use_hetero,
                epochs=cfg.EPOCHS,
                patience=30
            )
            
            # Evaluate model
            metrics = evaluate_model(trained_model, model_name, test_loader, cfg, use_hetero)
            
            # Save model checkpoint (save the last run for each model, or best run)
            checkpoints_dir = os.path.join(output_dir, 'checkpoints')
            os.makedirs(checkpoints_dir, exist_ok=True)
            checkpoint_path = os.path.join(checkpoints_dir, f'{model_name}_run{run_index}.pth')
            torch.save(trained_model.state_dict(), checkpoint_path)
            
            # Also save the best model (lowest MAE) for each model
            if run_index == 1 or metrics['MAE'] < min([r['MAE'] for r in model_results], default=float('inf')):
                best_checkpoint_path = os.path.join(checkpoints_dir, f'{model_name}_best.pth')
                torch.save(trained_model.state_dict(), best_checkpoint_path)
            
            # Store result
            result = {
                'Model': model_name,
                'Category': category,
                'Run': run_index,
                'Seed': seed,
                **metrics
            }
            all_results.append(result)
            model_results.append(metrics)
            
            print(f"[OK] MAE={metrics['MAE']:.2f}, RMSE={metrics['RMSE']:.2f}, R2={metrics['R2']:.4f}")
            print(f"  Model saved to: {checkpoint_path}")
        
        # Calculate statistics for this model
        mae_values = [r['MAE'] for r in model_results]
        rmse_values = [r['RMSE'] for r in model_results]
        r2_values = [r['R2'] for r in model_results]
        
        print(f"  Average: MAE={np.mean(mae_values):.2f}+/-{np.std(mae_values):.3f}, "
              f"RMSE={np.mean(rmse_values):.2f}+/-{np.std(rmse_values):.3f}, "
              f"R2={np.mean(r2_values):.4f}+/-{np.std(r2_values):.4f}")
        print()
    
    # Convert to DataFrame
    all_results_df = pd.DataFrame(all_results)
    
    # Save raw results (all runs)
    raw_results_path = os.path.join(output_dir, 'comparison_results_raw.csv')
    all_results_df.to_csv(raw_results_path, index=False)
    
    # Calculate summary statistics (mean ± std)
    summary_results = []
    for model_name in all_results_df['Model'].unique():
        model_data = all_results_df[all_results_df['Model'] == model_name]
        category = model_data['Category'].iloc[0]
        
        summary = {
            'Model': model_name,
            'Category': category,
            'MAE_mean': model_data['MAE'].mean(),
            'MAE_std': model_data['MAE'].std(),
            'MAE_min': model_data['MAE'].min(),
            'MAE_max': model_data['MAE'].max(),
            'RMSE_mean': model_data['RMSE'].mean(),
            'RMSE_std': model_data['RMSE'].std(),
            'MAPE_mean': model_data['MAPE'].mean(),
            'MAPE_std': model_data['MAPE'].std(),
            'R2_mean': model_data['R2'].mean(),
            'R2_std': model_data['R2'].std(),
            'Total_Params': model_data['Total_Params'].iloc[0],  # Same for all runs
            'Trainable_Params': model_data['Trainable_Params'].iloc[0],
        }
        summary_results.append(summary)
    
    # Create summary DataFrame and sort by mean MAE
    summary_df = pd.DataFrame(summary_results)
    summary_df = summary_df.sort_values('MAE_mean')  # Sort by mean MAE (lower is better)
    
    # Save summary results
    summary_path = os.path.join(output_dir, 'comparison_results.csv')
    summary_df.to_csv(summary_path, index=False)
    
    # Save detailed results as JSON (convert numpy types to Python native types)
    json_path = os.path.join(output_dir, 'detailed_results.json')
    try:
        # Convert numpy types to Python native types for JSON serialization
        def convert_to_native(obj):
            """Convert numpy types to Python native types"""
            if isinstance(obj, (np.integer, np.int64, np.int32)):
                return int(obj)
            elif isinstance(obj, (np.floating, np.float64, np.float32)):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {key: convert_to_native(value) for key, value in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_native(item) for item in obj]
            return obj
        
        # Convert summary_results
        summary_results_native = convert_to_native(summary_results)
        
        # Convert raw results - use astype to convert numpy types first
        raw_results_dict = all_results_df.astype({
            'Total_Params': 'int64',
            'Trainable_Params': 'int64',
            'Run': 'int64',
            'Seed': 'int64'
        }).to_dict('records')
        raw_results_native = convert_to_native(raw_results_dict)
        
        with open(json_path, 'w') as f:
            json.dump({
                'summary': summary_results_native,
                'raw_results': raw_results_native
            }, f, indent=2)
    except Exception as e:
        print(f"Warning: Failed to save JSON file: {e}")
        print("CSV files are still saved and can be used.")
        import traceback
        traceback.print_exc()
    
    # Print comparison table
    print("=" * 70)
    print("Comparison Results (sorted by Mean MAE)")
    print("=" * 70)
    print("Format: mean ± std (min - max)")
    print()
    
    # Format output for better readability
    display_df = summary_df.copy()
    display_df['MAE'] = display_df.apply(
        lambda x: f"{x['MAE_mean']:.2f}±{x['MAE_std']:.3f} ({x['MAE_min']:.2f}-{x['MAE_max']:.2f})", axis=1
    )
    display_df['RMSE'] = display_df.apply(
        lambda x: f"{x['RMSE_mean']:.2f}±{x['RMSE_std']:.3f}", axis=1
    )
    display_df['R²'] = display_df.apply(
        lambda x: f"{x['R2_mean']:.4f}±{x['R2_std']:.4f}", axis=1
    )
    
    print(display_df[['Model', 'Category', 'MAE', 'RMSE', 'R²', 'Total_Params']].to_string(index=False))
    print()
    print(f"Results saved to: {output_dir}")
    print(f"  - Summary (mean ± std): {summary_path}")
    print(f"  - Raw results (all runs): {raw_results_path}")
    print(f"  - JSON: {json_path}")


if __name__ == "__main__":
    main()
