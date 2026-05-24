"""
科研级消融实验脚本 - PGA-STGCN模型

本脚本专门针对最终模型 PGA-STGCN 进行彻底的消融研究。

PGA-STGCN 组件：
1. 固定图卷积（Fixed Graph Convolution）：基于物理拓扑的链式连接
2. 时间注意力（Temporal Attention）：学习不同时间步的重要性
3. SE Block：通道注意力机制
4. 门控融合（Gated Fusion）：多模态特征融合

本脚本实现了完整的消融实验框架，包括：
1. 系统化的实验设计矩阵（针对PGA-STGCN的组件）
2. 多次运行以确保结果可重复性
3. 统计显著性检验（t-test, Wilcoxon）
4. 详细的实验报告生成（CSV, JSON, LaTeX表格）
5. 组件贡献度分析
6. 可视化结果

实验设计：
- 完整模型：PGA-STGCN（所有组件）
- 单组件消融：逐个移除每个组件（时间注意力、SE Block、门控融合）
- 组合消融：移除多个组件的组合

作者：Research Team
日期：2025-02-05
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import numpy as np
import os
import json
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from config import Config
from data.dataset import MetroDatasetFromFile
from models.stgcn import AdaptiveSTGCN, MetroNet, PGA_STGCN
from models.losses import HeteroscedasticLoss


# ==================== 实验配置 ====================

class AblationExperimentConfig:
    """消融实验配置类"""
    
    def __init__(self):
        self.num_runs = 5  # 每个实验运行5次（用于统计显著性）
        self.epochs = 300
        self.patience = 30
        self.min_delta = 0.0001
        self.random_seeds = [42, 123, 456, 789, 1000]  # 固定随机种子确保可重复性
        
        # 统计显著性阈值
        self.alpha = 0.05  # p-value阈值
        
        # 实验设计矩阵 - 专门针对 PGA-STGCN
        self.experiments = [
            # ========== 完整模型（基准） ==========
            {
                'name': 'Full_PGA_STGCN',
                'description': '完整模型：固定图卷积 + 时间注意力 + SE Block + 门控融合',
                'model_type': 'metronet_attention',
                'use_temporal_attention': True,
                'use_se': True,
                'use_gated_fusion': True,
                'in_channels': 2,
            },
            
            # ========== 单组件消融实验 ==========
            {
                'name': 'Ablation_NoTemporalAttention',
                'description': '消融：移除时间注意力机制',
                'model_type': 'metronet_attention',
                'use_temporal_attention': False,
                'use_se': True,
                'use_gated_fusion': True,
                'in_channels': 2,
            },
            {
                'name': 'Ablation_NoSEBlock',
                'description': '消融：移除SE Block（通道注意力）',
                'model_type': 'metronet_attention',
                'use_temporal_attention': True,
                'use_se': False,
                'use_gated_fusion': True,
                'in_channels': 2,
            },
            {
                'name': 'Ablation_NoGatedFusion',
                'description': '消融：移除门控融合模块',
                'model_type': 'metronet_attention',
                'use_temporal_attention': True,
                'use_se': True,
                'use_gated_fusion': False,
                'in_channels': 2,
            },
            
            # ========== 组合消融实验 ==========
            {
                'name': 'Ablation_NoTemporalAttention_NoSE',
                'description': '消融：移除时间注意力 + SE Block',
                'model_type': 'metronet_attention',
                'use_temporal_attention': False,
                'use_se': False,
                'use_gated_fusion': True,
                'in_channels': 2,
            },
            {
                'name': 'Ablation_NoTemporalAttention_NoGatedFusion',
                'description': '消融：移除时间注意力 + 门控融合',
                'model_type': 'metronet_attention',
                'use_temporal_attention': False,
                'use_se': True,
                'use_gated_fusion': False,
                'in_channels': 2,
            },
            {
                'name': 'Ablation_NoSE_NoGatedFusion',
                'description': '消融：移除SE Block + 门控融合',
                'model_type': 'metronet_attention',
                'use_temporal_attention': True,
                'use_se': False,
                'use_gated_fusion': False,
                'in_channels': 2,
            },
            {
                'name': 'Ablation_OnlyFixedGraph',
                'description': '消融：只保留固定图卷积（移除所有其他组件）',
                'model_type': 'metronet_attention',
                'use_temporal_attention': False,
                'use_se': False,
                'use_gated_fusion': False,
                'in_channels': 2,
            },
            
            # ========== Fixed Graph vs Adaptive Graph 对比 ==========
            {
                'name': 'Ablation_AdaptiveGraph',
                'description': '消融：使用自适应图卷积替代固定图卷积（评估Fixed Graph的贡献）',
                'model_type': 'adaptive_stgcn',
                'use_temporal_attention': True,
                'use_se': True,
                'use_gated_fusion': True,
                'in_channels': 2,
            },
        ]


# ==================== 训练和评估函数 ====================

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
    """Calculate comprehensive evaluation metrics"""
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
    
    # Mean Absolute Scaled Error (MASE) - 相对于naive forecast
    naive_forecast = np.roll(y_true, 1)
    naive_forecast[0] = y_true[0]
    mase_denominator = np.mean(np.abs(y_true[1:] - naive_forecast[1:]))
    mase = np.mean(np.abs(y_true - y_pred)) / (mase_denominator + 1e-8)
    
    return {
        'MAE': float(mae),
        'RMSE': float(rmse),
        'MAPE': float(mape),
        'R2': float(r2),
        'MASE': float(mase)
    }


def create_model(exp_config: Dict, cfg: Config) -> nn.Module:
    """根据实验配置创建模型（专门针对PGA-STGCN）"""
    if exp_config['model_type'] == 'metronet_attention':
        model = PGA_STGCN(
            cfg,
            use_temporal_attention=exp_config['use_temporal_attention'],
            use_gated_fusion=exp_config['use_gated_fusion'],
            use_se=exp_config['use_se']
        )
    elif exp_config['model_type'] == 'adaptive_stgcn':
        # 使用自适应图卷积替代固定图卷积（评估Fixed Graph的贡献）
        # 注意：AdaptiveSTGCN默认使用uncertainty_head，但为了公平对比，我们禁用它
        model = AdaptiveSTGCN(
            cfg,
            in_channels=exp_config['in_channels'],
            use_temporal_attention=exp_config['use_temporal_attention'],
            use_gated_fusion=exp_config['use_gated_fusion'],
            use_se=exp_config['use_se'],
            use_uncertainty_head=False  # 禁用uncertainty head，只输出mean prediction
        )
    else:
        raise ValueError(f"Unknown model_type: {exp_config['model_type']}. "
                        f"Supported types: 'metronet_attention', 'adaptive_stgcn'.")
    
    return model


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: Config,
    exp_config: Dict,
    epochs: int = 300,
    patience: int = 30
) -> Tuple[nn.Module, Dict]:
    """Train a single model (PGA-STGCN) with SNR-aware gating regularization."""
    device = cfg.DEVICE
    model = model.to(device)
    
    # Use MAE as base detection loss (consistent with regularized training script)
    criterion = nn.L1Loss()
    lr = cfg.LEARNING_RATE
    lambda_gate = 0.1  # weight for gating regularization term
    
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=20
    )
    
    early_stopping = EarlyStopping(patience=patience, min_delta=0.0001)
    
    best_val_loss = float('inf')
    best_model_state = None
    train_losses = []
    val_losses = []
    
    for epoch in range(1, epochs + 1):
        # ---------------- Train ----------------
        model.train()
        train_loss = 0.0
        
        for x, y in train_loader:
            x = x.to(device)  # (B, C, T, V)
            y = y.to(device)  # (B, V)
            
            optimizer.zero_grad()
            
            # Only apply SNR-aware gating regularization when GatedFusion is enabled
            # and input has both channels (count + intent/flow).
            if hasattr(model, 'use_gated_fusion') and getattr(model, 'use_gated_fusion', False) and x.size(1) == 2:
                B, C, T, V = x.shape
                # Progressive fault injection along batch dimension with p=0.3
                num_noisy = int(round(B * 0.3))
                if num_noisy > 0:
                    perm = torch.randperm(B, device=device)[:num_noisy]
                    half = num_noisy // 2
                    idx_zero = perm[:half]
                    idx_gauss = perm[half:]
                    
                    # Fault B: occlusion -> optical flow = 0
                    if idx_zero.numel() > 0:
                        x[idx_zero, 1:2, :, :] = 0.0
                    
                    # Fault A: heavy Gaussian noise N(0, 5.0)
                    if idx_gauss.numel() > 0:
                        noise = torch.randn_like(x[idx_gauss, 1:2, :, :]) * 5.0
                        x[idx_gauss, 1:2, :, :] = x[idx_gauss, 1:2, :, :] + noise
                    
                    noisy_indices = perm
                else:
                    noisy_indices = torch.empty(0, dtype=torch.long, device=device)
                
                # Forward with gate outputs
                pred, G = model(x, True)  # (B, V), (B, T, V, 1)
                
                det_loss = criterion(pred, y)
                if G is not None and noisy_indices.numel() > 0:
                    G_noisy = G[noisy_indices]
                    gate_loss = G_noisy.abs().mean()
                else:
                    gate_loss = torch.tensor(0.0, device=device)
                
                loss = det_loss + lambda_gate * gate_loss
            else:
                # Fallback: standard MAE loss without gating regularization
                pred = model(x)
                loss = criterion(pred, y)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        train_losses.append(train_loss)
        
        # ---------------- Validate ----------------
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device)
                y = y.to(device)
                pred = model(x)  # validation uses clean inputs, no gating regularization
                loss = criterion(pred, y)
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        val_losses.append(val_loss)
        
        scheduler.step(val_loss)
        
        # Early stopping
        if early_stopping(val_loss):
            break
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = model.state_dict().copy()
    
    # Load best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    return model, {
        'best_val_loss': best_val_loss,
        'train_losses': train_losses,
        'val_losses': val_losses,
        'epochs_trained': len(train_losses)
    }


def evaluate_model(
    model: nn.Module,
    test_loader: DataLoader,
    cfg: Config,
    exp_config: Dict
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
            
            # PGA_STGCN outputs (N, V) directly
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


def run_single_experiment(
    exp_config: Dict,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    cfg: Config,
    exp_cfg: AblationExperimentConfig,
    run_id: int,
    seed: int
) -> Dict:
    """运行单个实验的单个run"""
    # Set random seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    
    # Create model
    model = create_model(exp_config, cfg)
    
    # Train
    import time
    start_time = time.time()
    trained_model, train_info = train_model(
        model, train_loader, val_loader, cfg, exp_config,
        epochs=exp_cfg.epochs, patience=exp_cfg.patience
    )
    train_time = time.time() - start_time
    
    # Evaluate
    metrics = evaluate_model(trained_model, test_loader, cfg, exp_config)
    
    result = {
        'experiment_name': exp_config['name'],
        'run_id': run_id,
        'seed': seed,
        'train_time_seconds': train_time,
        'epochs_trained': train_info['epochs_trained'],
        'best_val_loss': train_info['best_val_loss'],
        **metrics,
        **{k: v for k, v in exp_config.items() if k not in ['name', 'description']}
    }
    
    return result


# ==================== 统计显著性检验 ====================

def perform_statistical_tests(
    results_df: pd.DataFrame,
    baseline_name: str = 'Full_PGA_STGCN',
    alpha: float = 0.05
) -> pd.DataFrame:
    """执行统计显著性检验"""
    baseline_results = results_df[results_df['experiment_name'] == baseline_name]
    baseline_mae = baseline_results['MAE'].values
    
    experiments = results_df['experiment_name'].unique()
    significance_results = []
    
    for exp_name in experiments:
        if exp_name == baseline_name:
            continue
        
        exp_results = results_df[results_df['experiment_name'] == exp_name]
        exp_mae = exp_results['MAE'].values
        
        # t-test (假设正态分布)
        t_stat, t_pvalue = stats.ttest_ind(baseline_mae, exp_mae)
        
        # Wilcoxon signed-rank test (非参数，更稳健)
        try:
            # 配对检验需要相同长度，使用独立样本检验
            w_stat, w_pvalue = stats.mannwhitneyu(baseline_mae, exp_mae, alternative='two-sided')
        except:
            w_stat, w_pvalue = np.nan, np.nan
        
        # 计算改进百分比
        baseline_mean = np.mean(baseline_mae)
        exp_mean = np.mean(exp_mae)
        improvement = ((baseline_mean - exp_mean) / baseline_mean) * 100
        
        significance_results.append({
            'experiment_name': exp_name,
            'baseline_mean_mae': baseline_mean,
            'experiment_mean_mae': exp_mean,
            'improvement_percent': improvement,
            't_test_pvalue': t_pvalue,
            'wilcoxon_pvalue': w_pvalue,
            'significant_t_test': t_pvalue < alpha,
            'significant_wilcoxon': w_pvalue < alpha if not np.isnan(w_pvalue) else False,
        })
    
    return pd.DataFrame(significance_results)


# ==================== 组件贡献度分析 ====================

def analyze_component_contributions(results_df: pd.DataFrame) -> pd.DataFrame:
    """分析各组件的贡献度（针对PGA-STGCN）"""
    # 使用完整模型作为基准
    baseline = results_df[results_df['experiment_name'] == 'Full_PGA_STGCN']
    
    if len(baseline) == 0:
        # 如果没有找到完整模型，使用MAE最小的作为基准
        baseline_name = results_df.groupby('experiment_name')['MAE'].mean().idxmin()
        baseline = results_df[results_df['experiment_name'] == baseline_name]
    
    baseline_mae = baseline['MAE'].mean()
    
    contributions = []
    
    # 时间注意力贡献
    no_temporal = results_df[results_df['experiment_name'] == 'Ablation_NoTemporalAttention']
    if len(no_temporal) > 0:
        temporal_contribution = (no_temporal['MAE'].mean() - baseline_mae) / baseline_mae * 100
        contributions.append({
            'Component': 'Temporal Attention',
            'Contribution_MAE_Increase_Percent': temporal_contribution,
            'Absolute_MAE_Increase': no_temporal['MAE'].mean() - baseline_mae
        })
    
    # SE Block贡献
    no_se = results_df[results_df['experiment_name'] == 'Ablation_NoSEBlock']
    if len(no_se) > 0:
        se_contribution = (no_se['MAE'].mean() - baseline_mae) / baseline_mae * 100
        contributions.append({
            'Component': 'SE Block',
            'Contribution_MAE_Increase_Percent': se_contribution,
            'Absolute_MAE_Increase': no_se['MAE'].mean() - baseline_mae
        })
    
    # 门控融合贡献
    no_gated = results_df[results_df['experiment_name'] == 'Ablation_NoGatedFusion']
    if len(no_gated) > 0:
        gated_contribution = (no_gated['MAE'].mean() - baseline_mae) / baseline_mae * 100
        contributions.append({
            'Component': 'Gated Fusion',
            'Contribution_MAE_Increase_Percent': gated_contribution,
            'Absolute_MAE_Increase': no_gated['MAE'].mean() - baseline_mae
        })
    
    # Fixed Graph 贡献（通过对比 Adaptive Graph）
    adaptive_graph = results_df[results_df['experiment_name'] == 'Ablation_AdaptiveGraph']
    if len(adaptive_graph) > 0:
        # 如果使用自适应图卷积的MAE更高，说明Fixed Graph有贡献
        fixed_graph_contribution = (adaptive_graph['MAE'].mean() - baseline_mae) / baseline_mae * 100
        contributions.append({
            'Component': 'Fixed Graph (vs Adaptive)',
            'Contribution_MAE_Increase_Percent': -fixed_graph_contribution,  # 负值表示Fixed Graph降低了MAE
            'Absolute_MAE_Increase': baseline_mae - adaptive_graph['MAE'].mean()  # 负值表示Fixed Graph降低了MAE
        })
    
    return pd.DataFrame(contributions)


# ==================== 报告生成 ====================

def generate_latex_table(results_summary: pd.DataFrame, output_path: str):
    """生成LaTeX格式的表格"""
    latex_str = "\\begin{table*}[t]\n"
    latex_str += "\\centering\n"
    latex_str += "\\caption{Ablation Study Results for AdaptiveSTGCN}\n"
    latex_str += "\\label{tab:ablation}\n"
    latex_str += "\\resizebox{\\textwidth}{!}{\n"
    latex_str += "\\begin{tabular}{l" + "c" * (len(results_summary.columns) - 1) + "}\n"
    latex_str += "\\toprule\n"
    
    # Header
    cols = results_summary.columns.tolist()
    latex_str += "Experiment & " + " & ".join([col.replace('_', '\\_') for col in cols[1:]]) + " \\\\\n"
    latex_str += "\\midrule\n"
    
    # Data rows
    for _, row in results_summary.iterrows():
        row_str = row.iloc[0] + " & "
        for val in row.iloc[1:]:
            if isinstance(val, float):
                if abs(val) < 1:
                    row_str += f"{val:.4f} & "
                else:
                    row_str += f"{val:.2f} & "
            else:
                row_str += f"{val} & "
        row_str = row_str.rstrip(" & ") + " \\\\\n"
        latex_str += row_str
    
    latex_str += "\\bottomrule\n"
    latex_str += "\\end{tabular}\n"
    latex_str += "}\n"
    latex_str += "\\end{table*}\n"
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(latex_str)


def setup_academic_style():
    """设置学术论文级别的图表样式"""
    sns.set_style("white")
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans', 'Liberation Sans']
    plt.rcParams['font.size'] = 10
    plt.rcParams['axes.labelsize'] = 11
    plt.rcParams['axes.titlesize'] = 12
    plt.rcParams['xtick.labelsize'] = 9
    plt.rcParams['ytick.labelsize'] = 9
    plt.rcParams['legend.fontsize'] = 9
    plt.rcParams['axes.grid'] = False
    plt.rcParams['figure.dpi'] = 300
    plt.rcParams['savefig.dpi'] = 300
    plt.rcParams['pdf.fonttype'] = 42
    plt.rcParams['ps.fonttype'] = 42
    plt.rcParams['svg.fonttype'] = 'none'
    plt.rcParams['axes.facecolor'] = 'white'
    plt.rcParams['figure.facecolor'] = 'white'
    plt.rcParams['axes.linewidth'] = 0.8
    plt.rcParams['axes.edgecolor'] = 'black'
    plt.rcParams['axes.spines.top'] = False
    plt.rcParams['axes.spines.right'] = False


def generate_visualizations(results_df: pd.DataFrame, output_dir: str):
    """生成可视化图表（矢量格式、学术样式）"""
    os.makedirs(output_dir, exist_ok=True)
    setup_academic_style()
    
    # 1. 性能对比柱状图
    fig, ax = plt.subplots(figsize=(14, 6))
    summary = results_df.groupby('experiment_name').agg({
        'MAE': ['mean', 'std'],
        'RMSE': ['mean', 'std'],
        'R2': ['mean', 'std']
    }).reset_index()
    summary.columns = ['experiment_name', 'MAE_mean', 'MAE_std', 'RMSE_mean', 'RMSE_std', 'R2_mean', 'R2_std']
    summary = summary.sort_values('MAE_mean')
    
    x_pos = np.arange(len(summary))
    bars = ax.bar(x_pos, summary['MAE_mean'], yerr=summary['MAE_std'], capsize=5, 
                  alpha=0.8, edgecolor='black', linewidth=0.8, color='#4472C4')
    ax.set_xlabel('Experiment', fontsize=11, fontweight='bold')
    ax.set_ylabel('MAE (passengers)', fontsize=11, fontweight='bold')
    ax.set_title('Ablation Study: MAE Comparison', fontsize=12, fontweight='bold')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(summary['experiment_name'], rotation=45, ha='right', fontsize=9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(0.8)
    ax.spines['bottom'].set_linewidth(0.8)
    ax.tick_params(labelsize=9)
    plt.tight_layout()
    
    base_path = os.path.join(output_dir, 'ablation_mae_comparison')
    plt.savefig(f'{base_path}.pdf', dpi=300, bbox_inches='tight', facecolor='white', format='pdf')
    plt.savefig(f'{base_path}.svg', dpi=300, bbox_inches='tight', facecolor='white', format='svg')
    plt.close()
    
    # 2. 组件贡献度分析图
    contributions = analyze_component_contributions(results_df)
    if len(contributions) > 0:
        fig, ax = plt.subplots(figsize=(10, 6))
        contributions = contributions.sort_values('Contribution_MAE_Increase_Percent', ascending=False)
        colors = ['#E74C3C' if x > 0 else '#27AE60' for x in contributions['Contribution_MAE_Increase_Percent']]
        bars = ax.barh(contributions['Component'], contributions['Contribution_MAE_Increase_Percent'], 
                      color=colors, alpha=0.8, edgecolor='black', linewidth=0.8)
        ax.set_xlabel('MAE Increase (%)', fontsize=11, fontweight='bold')
        ax.set_ylabel('Component', fontsize=11, fontweight='bold')
        ax.set_title('Component Contribution Analysis\n(Positive = Performance Degradation)', 
                    fontsize=12, fontweight='bold')
        ax.axvline(x=0, color='black', linestyle='--', linewidth=1)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_linewidth(0.8)
        ax.spines['bottom'].set_linewidth(0.8)
        ax.tick_params(labelsize=9)
        plt.tight_layout()
        
        base_path = os.path.join(output_dir, 'component_contributions')
        plt.savefig(f'{base_path}.pdf', dpi=300, bbox_inches='tight', facecolor='white', format='pdf')
        plt.savefig(f'{base_path}.svg', dpi=300, bbox_inches='tight', facecolor='white', format='svg')
        plt.close()
    
    # 3. 多指标对比热力图
    metrics_to_plot = ['MAE', 'RMSE', 'R2']
    summary_metrics = results_df.groupby('experiment_name')[metrics_to_plot].mean().reset_index()
    summary_metrics = summary_metrics.sort_values('MAE')
    
    # 归一化指标用于热力图（R2需要反转，因为越大越好）
    normalized = summary_metrics[metrics_to_plot].copy()
    for metric in ['MAE', 'RMSE']:
        normalized[metric] = (normalized[metric] - normalized[metric].min()) / (normalized[metric].max() - normalized[metric].min())
    normalized['R2'] = 1 - (normalized['R2'] - normalized['R2'].min()) / (normalized['R2'].max() - normalized['R2'].min())
    
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(normalized.T, 
                xticklabels=summary_metrics['experiment_name'],
                yticklabels=metrics_to_plot,
                annot=True, fmt='.3f', cmap='RdYlGn_r', 
                cbar_kws={'label': 'Normalized Score (Lower is Better)'},
                ax=ax, linewidths=0.5, linecolor='white')
    ax.set_title('Ablation Study: Multi-Metric Comparison', fontsize=12, fontweight='bold')
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right', fontsize=9)
    ax.set_yticklabels(ax.get_yticklabels(), fontsize=9)
    plt.tight_layout()
    
    base_path = os.path.join(output_dir, 'ablation_heatmap')
    plt.savefig(f'{base_path}.pdf', dpi=300, bbox_inches='tight', facecolor='white', format='pdf')
    plt.savefig(f'{base_path}.svg', dpi=300, bbox_inches='tight', facecolor='white', format='svg')
    plt.close()


def generate_report(
    results_df: pd.DataFrame,
    significance_df: pd.DataFrame,
    contributions_df: pd.DataFrame,
    output_dir: str
):
    """生成完整的实验报告"""
    report_path = os.path.join(output_dir, 'ablation_report.txt')
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("PGA-STGCN Ablation Study Report\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        # Summary statistics
        f.write("1. SUMMARY STATISTICS\n")
        f.write("-" * 80 + "\n")
        summary = results_df.groupby('experiment_name').agg({
            'MAE': ['mean', 'std', 'min', 'max'],
            'RMSE': ['mean', 'std'],
            'R2': ['mean', 'std'],
            'Total_Params': 'first'
        }).round(4)
        f.write(summary.to_string())
        f.write("\n\n")
        
        # Statistical significance
        f.write("2. STATISTICAL SIGNIFICANCE TESTS\n")
        f.write("-" * 80 + "\n")
        f.write("Baseline: Full_PGA_STGCN (Complete Model)\n")
        f.write("Alpha level: 0.05\n\n")
        f.write(significance_df.to_string(index=False))
        f.write("\n\n")
        
        # Component contributions
        f.write("3. COMPONENT CONTRIBUTION ANALYSIS\n")
        f.write("-" * 80 + "\n")
        f.write("Positive values indicate performance degradation when component is removed.\n")
        f.write(contributions_df.to_string(index=False))
        f.write("\n\n")
        
        # Key findings
        f.write("4. KEY FINDINGS\n")
        f.write("-" * 80 + "\n")
        
        # Check if full model exists
        full_model_results = results_df[results_df['experiment_name'] == 'Full_PGA_STGCN']
        if len(full_model_results) > 0:
            full_mae = full_model_results['MAE'].mean()
            f.write(f"Full Model (PGA-STGCN): MAE = {full_mae:.4f}\n")
        
        best_model = results_df.groupby('experiment_name')['MAE'].mean().idxmin()
        best_mae = results_df.groupby('experiment_name')['MAE'].mean().min()
        f.write(f"Best performing variant: {best_model} (MAE = {best_mae:.4f})\n")
        
        if len(contributions_df) > 0:
            # Find component with largest positive contribution (most important)
            positive_contributions = contributions_df[contributions_df['Contribution_MAE_Increase_Percent'] > 0]
            if len(positive_contributions) > 0:
                most_important = positive_contributions.loc[positive_contributions['Contribution_MAE_Increase_Percent'].idxmax()]
                f.write(f"Most critical component: {most_important['Component']} "
                       f"(removal increases MAE by {most_important['Contribution_MAE_Increase_Percent']:.2f}%)\n")
            
            # Find component with negative contribution (may be harmful)
            negative_contributions = contributions_df[contributions_df['Contribution_MAE_Increase_Percent'] < 0]
            if len(negative_contributions) > 0:
                least_important = negative_contributions.loc[negative_contributions['Contribution_MAE_Increase_Percent'].idxmin()]
                f.write(f"Component with negative impact: {least_important['Component']} "
                       f"(removal decreases MAE by {abs(least_important['Contribution_MAE_Increase_Percent']):.2f}%)\n")
        
        f.write("\n")


# ==================== 主函数 ====================

def main():
    """主函数：运行完整的消融实验"""
    cfg = Config()
    exp_cfg = AblationExperimentConfig()
    
    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join('./results', f'ablation_study_{timestamp}')
    os.makedirs(output_dir, exist_ok=True)
    
    print("=" * 80)
    print("PGA-STGCN Scientific Ablation Study")
    print("=" * 80)
    print(f"Output Directory: {output_dir}")
    print(f"Number of experiments: {len(exp_cfg.experiments)}")
    print(f"Number of runs per experiment: {exp_cfg.num_runs}")
    print(f"Total runs: {len(exp_cfg.experiments) * exp_cfg.num_runs}")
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
    
    # Split dataset: 70% train, 15% val, 15% test
    train_size = int(len(full_dataset) * 0.7)
    val_size = int(len(full_dataset) * 0.15)
    test_size = len(full_dataset) - train_size - val_size
    
    train_set, val_set, test_set = random_split(
        full_dataset, [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42)  # Fixed seed for reproducibility
    )
    
    train_loader = DataLoader(train_set, batch_size=cfg.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=cfg.BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=cfg.BATCH_SIZE, shuffle=False)
    
    print(f"Dataset split: Train={train_size}, Val={val_size}, Test={test_size}")
    print()
    
    # Run all experiments
    all_results = []
    
    for exp_idx, exp_config in enumerate(exp_cfg.experiments):
        print("=" * 80)
        print(f"Experiment {exp_idx + 1}/{len(exp_cfg.experiments)}: {exp_config['name']}")
        print(f"Description: {exp_config['description']}")
        print("=" * 80)
        
        for run_id in range(exp_cfg.num_runs):
            seed = exp_cfg.random_seeds[run_id]
            print(f"  Run {run_id + 1}/{exp_cfg.num_runs} (seed={seed})...", end=' ', flush=True)
            
            try:
                result = run_single_experiment(
                    exp_config, train_loader, val_loader, test_loader,
                    cfg, exp_cfg, run_id, seed
                )
                all_results.append(result)
                print(f"✓ MAE={result['MAE']:.4f}")
            except Exception as e:
                print(f"✗ Error: {e}")
                import traceback
                traceback.print_exc()
        
        print()
    
    # Convert to DataFrame
    results_df = pd.DataFrame(all_results)
    
    # Check if we have any results
    if len(results_df) == 0:
        print("\n" + "=" * 80)
        print("ERROR: No experiments completed successfully!")
        print("=" * 80)
        print("All experiments failed. Please check the error messages above.")
        print(f"Error logs saved to: {output_dir}")
        return
    
    # Save raw results
    results_df.to_csv(os.path.join(output_dir, 'ablation_results_raw.csv'), index=False)
    
    # Calculate summary statistics
    summary = results_df.groupby('experiment_name').agg({
        'MAE': ['mean', 'std', 'min', 'max'],
        'RMSE': ['mean', 'std'],
        'MAPE': ['mean', 'std'],
        'R2': ['mean', 'std'],
        'MASE': ['mean', 'std'],
        'Total_Params': 'first',
        'Trainable_Params': 'first',
        'train_time_seconds': 'mean'
    }).round(4)
    
    summary.columns = ['_'.join(col).strip() for col in summary.columns.values]
    summary = summary.reset_index()
    summary.to_csv(os.path.join(output_dir, 'ablation_results_summary.csv'), index=False)
    
    # Statistical significance tests
    print("Performing statistical significance tests...")
    significance_df = perform_statistical_tests(results_df, alpha=exp_cfg.alpha)
    significance_df.to_csv(os.path.join(output_dir, 'statistical_significance.csv'), index=False)
    
    # Component contribution analysis
    print("Analyzing component contributions...")
    contributions_df = analyze_component_contributions(results_df)
    contributions_df.to_csv(os.path.join(output_dir, 'component_contributions.csv'), index=False)
    
    # Generate visualizations
    print("Generating visualizations...")
    generate_visualizations(results_df, output_dir)
    
    # Generate LaTeX table
    print("Generating LaTeX table...")
    generate_latex_table(summary, os.path.join(output_dir, 'ablation_table.tex'))
    
    # Generate report
    print("Generating report...")
    generate_report(results_df, significance_df, contributions_df, output_dir)
    
    # Save experiment configuration
    with open(os.path.join(output_dir, 'experiment_config.json'), 'w') as f:
        json.dump({
            'timestamp': timestamp,
            'config': {
                'num_runs': exp_cfg.num_runs,
                'epochs': exp_cfg.epochs,
                'patience': exp_cfg.patience,
                'alpha': exp_cfg.alpha,
                'random_seeds': exp_cfg.random_seeds
            },
            'experiments': exp_cfg.experiments
        }, f, indent=2)
    
    # Print summary
    print("\n" + "=" * 80)
    print("EXPERIMENT SUMMARY")
    print("=" * 80)
    print(summary.to_string(index=False))
    print()
    print(f"Results saved to: {output_dir}")
    print(f"  - Raw results: ablation_results_raw.csv")
    print(f"  - Summary: ablation_results_summary.csv")
    print(f"  - Statistical tests: statistical_significance.csv")
    print(f"  - Component contributions: component_contributions.csv")
    print(f"  - Report: ablation_report.txt")
    print(f"  - LaTeX table: ablation_table.tex")
    print(f"  - Visualizations: *.png")


if __name__ == "__main__":
    main()

