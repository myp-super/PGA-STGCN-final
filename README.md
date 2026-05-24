<!-- Language selector -->
<p align="right">
  <a href="#english">English</a> | <a href="#chinese">中文</a>
</p>

<!-- ============================================================ -->
<!--                          ENGLISH                              -->
<!-- ============================================================ -->

<h1 id="english">PGA-STGCN: Physics-Prior and Gated Attention Spatial-Temporal Graph Convolutional Network for Metro Carriage-Level Passenger Flow Forecasting</h1>

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)]()

Official implementation of **PGA-STGCN**, a lightweight spatio-temporal graph convolutional network for fine-grained metro carriage-level passenger flow forecasting. Accepted at **[Journal/Conference Name]**.

---

## Overview

Accurate carriage-level passenger flow prediction is critical for metro operations — it enables precise crowding control, platform management, and passenger guidance. However, existing methods face two key challenges:

1. They ignore the **physical topology** of metro trains (a chain of connected carriages).
2. They cannot handle **heteroscedastic sensor noise** that varies with passenger density.

PGA-STGCN addresses both through three core innovations:

- **Physics-Prior Topology**: A fixed tridiagonal adjacency matrix encoding the chain structure of 6 metro carriages — no learned parameters, zero overfitting risk.
- **Gated Multi-Modal Fusion**: A contextual gating mechanism that leverages both passenger count statistics and optical flow (alighting intent) to dynamically modulate feature fusion. The gate adapts to input SNR — suppressing noisy flow signals in high-density scenarios while amplifying clean signals.
- **Lightweight Architecture**: Only **~40K parameters** — 75% fewer than Transformer-based baselines — suitable for edge deployment on station-level hardware.

## Model Architecture

```
Input (N, 2, T, V)
    │
    ▼
┌──────────────────────────┐
│  Gated Multi-Modal Fusion │  ◄── Contextual gating: [H_norm, X_norm] → 1×1 Conv → Sigmoid
└──────────────────────────┘
    │
    ▼
┌──────────────────────────┐
│  ST-GCN Block 1 (32 ch)  │  ◄── GraphConv (fixed topology) + TCN + SE Block + Residual
└──────────────────────────┘
    │
    ▼
┌──────────────────────────┐
│  ST-GCN Block 2 (64 ch)  │
└──────────────────────────┘
    │
    ▼
┌──────────────────────────┐
│  ST-GCN Block 3 (64 ch)  │
└──────────────────────────┘
    │
    ▼
┌──────────────────────────┐
│   Temporal Attention      │  ◄── Learn per-time-step importance weights
└──────────────────────────┘
    │
    ▼
┌──────────────────────────┐
│   Output Head (1×1 Conv)  │
└──────────────────────────┘
    │
    ▼
Prediction (N, V)
```

- **N**: Batch size
- **T**: History window (3 preceding stations)
- **V**: Number of carriages (6)
- **2**: Input channels (passenger count + optical flow intensity)

## Key Features

- **Carriage-Level Prediction**: Fine-grained passenger flow forecasting for each of the 6 metro carriages
- **Physics-Informed**: Fixed chain topology adjacency — interpretable, robust, and immune to overfitting
- **SNR-Aware Gating**: Contextual fusion that automatically suppresses noisy optical flow under high passenger density
- **Extremely Lightweight**: 40.4K parameters, ~0.15 MB model size, <0.5 ms inference time
- **Comprehensive Evaluation**: Benchmark comparison against 10+ baselines, component ablation, scenario robustness, efficiency analysis

## Repository Structure

```
PGA-STGCN/
├── config.py                          # Central configuration (all hyperparameters)
├── generate_fixed_data.py             # Generate Metro-Sim20K benchmark dataset
├── train_metro_gated_regularized.py   # Train PGA-STGCN with SNR-aware gating regularization
├── benchmark_comparison.py            # Full benchmark: train + evaluate all models
├── ablation_study_scientific.py       # Component ablation study with significance tests
├── rq3_scenario_robustness.py         # RQ3: Scenario robustness analysis
├── rq4_efficiency_evaluation.py       # RQ4: Model efficiency (params, latency, memory)
├── test_import.py                     # Verify installation and imports
├── requirements.txt                   # Python dependencies
├── README.md                          # This file
├── REPRODUCTION.md                    # Step-by-step reproduction guide
│
├── models/                            # Model definitions
│   ├── stgcn.py                       # PGA_STGCN + all building blocks
│   ├── losses.py                      # HeteroscedasticLoss, CombinedLoss
│   ├── baselines.py                   # SimpleLSTM, GAT_LSTM baselines
│   ├── lstm.py                        # LSTM baseline
│   ├── tgcn.py                        # T-GCN baseline
│   ├── historical_avg.py              # Historical average (non-trainable)
│   └── baselines/                     # SOTA baseline wrappers
│       ├── graph_wavenet.py           # Graph WaveNet
│       ├── stid_wrapper.py            # STID
│       ├── pdformer_wrapper.py        # PDFormer
│       ├── stgode_wrapper.py          # STGODE
│       └── staeformer_wrapper.py      # STAEformer
│
├── data/                              # Data pipeline
│   ├── dataset.py                     # MetroDataset, MetroDatasetFromFile
│   └── scientific_simulator.py        # Physics-based LineSimulator
│
├── utils/                             # Utilities
│   └── graph.py                       # Adjacency matrix generation
│
├── scripts/                           # Analysis & experiments
│   ├── gate_mechanism_validation.py   # Noise-aware gating analysis + paper figures
│   ├── gate_alpha_intervention.py     # Gate strength sweep experiments
│   ├── noise_robustness_eval.py       # Robustness under sensor degradation
│   ├── ablation/
│   │   ├── fixed_graph_ablation.py    # Fixed vs. adaptive graph comparison
│   │   └── utils.py                   # Shared training/evaluation utilities
│   └── zero_shot/                     # Zero-shot transfer to HZMetro (real data)
│       ├── load_hzmetro_data.py       # Data preprocessing
│       ├── evaluate_zero_shot.py      # Degradation family simulation
│       ├── evaluate_zero_shot_real.py # Real-data zero-shot evaluation
│       └── plot_zero_shot_results.py  # Visualization
│
└── results/                           # Created automatically after training
    └── .gitkeep
```

## Installation

### Prerequisites

- Python 3.8+
- PyTorch 2.0+ (CUDA optional but recommended)

### Setup

```bash
git clone https://github.com/yourusername/PGA-STGCN.git
cd PGA-STGCN
pip install -r requirements.txt
```

### Verify Installation

```bash
python test_import.py
```

Expected output:
```
[OK] Config imported successfully
[OK] PGA_STGCN imported successfully
[OK] MetroDatasetFromFile imported successfully
[OK] Graph imported successfully
[OK] Model instantiated successfully
  Model parameters: 41,314

[SUCCESS] All imports and basic functionality tests passed!
```

## Quick Start

### 1. Generate Dataset

Generate the Metro-Sim20K benchmark dataset (20,000 samples):

```bash
python generate_fixed_data.py
```

This creates `data/metro_benchmark.npz` with three traffic scenarios:
- **Peak Mode** (30%): Rush hour, 2× boarding volume
- **Off-Peak Mode** (60%): Normal operation
- **Anomaly Mode** (10%): Random crowding spike in one carriage

### 2. Train PGA-STGCN

```bash
python train_metro_gated_regularized.py
```

Key training features:
- SNR-aware gating regularization: 30% of samples have flow channel corrupted (sensor occlusion or Gaussian noise)
- Joint loss: `L = MAE(pred, y) + λ · mean(|G_noisy|)`
- Early stopping with patience=30
- Best model saved to `results/best_model_regularized.pth`

**Expected training time**: ~30-60 minutes on an NVIDIA RTX 4060.

### 3. Run Benchmark Comparison

Compare PGA-STGCN against all baseline models (5 runs each, fixed seeds):

```bash
python benchmark_comparison.py
```

### 4. Run Ablation Study

Analyze the contribution of each architectural component:

```bash
python ablation_study_scientific.py
```

## Paper Experiments Map

| Paper Section | Script | Description |
|---|---|---|
| **Main Results** | `benchmark_comparison.py` | All models, 5 runs with fixed seeds, MAE/RMSE/MAPE/R² |
| **Ablation Study** | `ablation_study_scientific.py` | Component removal + fixed vs. adaptive graph |
| **RQ3: Scenario Robustness** | `rq3_scenario_robustness.py` | Performance across peak/off-peak/anomaly scenarios |
| **RQ4: Model Efficiency** | `rq4_efficiency_evaluation.py` | Parameter count, FLOPs, latency, memory, model size |
| **Gate Mechanism Analysis** | `scripts/gate_mechanism_validation.py` | Noise-aware gating behavior + multi-panel paper figures |
| **Gate Strength Intervention** | `scripts/gate_alpha_intervention.py` | Gate activation sweep (α ∈ [0, 1]) |
| **Noise Robustness** | `scripts/noise_robustness_eval.py` | Robustness under Gaussian sensor degradation |
| **Fixed Graph Ablation** | `scripts/ablation/fixed_graph_ablation.py` | Fixed physical topology vs. learned adaptive adjacency |
| **Zero-Shot Transfer** | `scripts/zero_shot/evaluate_zero_shot_real.py` | Real-world HZMetro evaluation (requires HZMetro data) |

## Dataset: Metro-Sim20K

The model is trained on **Metro-Sim20K**, a high-fidelity physics-based simulation dataset generated by a three-level model:

| Level | Mechanism | Description |
|-------|-----------|-------------|
| **Macroscopic** | OD-driven flow conservation | Passengers have destinations; alight only at destination station. Trip distances follow a geometric distribution. |
| **Mesoscopic** | Facility-gravity boarding | Passengers prefer carriages near platform stairs. Logit-based choice model. |
| **Microscopic** | Density-coupled optical flow | Flow = k · Count + N(0, σ² · Count). Heteroscedastic noise: σ increases with passenger density. |

### Real-World Data: HZMetro

The `scripts/zero_shot/` directory supports evaluation on the **Hangzhou Metro** (HZMetro) real-world dataset. The data file (`HZMetro/tensor.mat`) is available upon request from the authors. See `scripts/zero_shot/README.md` for details.

## Configuration

Key hyperparameters in `config.py`:

```python
NUM_NODES = 6              # Number of carriages (6-car formation)
IN_CHANNELS = 2            # Input features: [passenger count, optical flow]
HISTORY_STATIONS = 3       # History window (3 preceding stations)
BATCH_SIZE = 32            # Training batch size
LEARNING_RATE = 0.001      # Initial learning rate (Adam optimizer)
EPOCHS = 300               # Maximum training epochs (with early stopping)
```

## Results

### Performance Comparison

| Model | MAE ↓ | RMSE ↓ | MAPE ↓ | R² ↑ | Params |
|-------|-------|--------|--------|------|--------|
| **PGA-STGCN** | **1.73±0.02** | **2.96±0.02** | **7.76±0.24** | **0.9520±0.0005** | **40.4K** |
| STGODE | 1.78±0.02 | 2.99±0.03 | 8.03±0.11 | 0.9508±0.0009 | 407.1K |
| LSTM | 1.79±0.02 | 3.00±0.02 | 8.22±0.20 | 0.9507±0.0005 | 53.6K |
| STAEformer | 1.81±0.02 | 3.01±0.02 | 8.40±0.35 | 0.9504±0.0005 | 160.8K |
| VanillaSTGCN | 1.87±0.04 | 3.07±0.02 | 8.77±0.35 | 0.9482±0.0007 | 48.4K |

*Results averaged over 5 runs (seeds 42, 123, 456, 789, 1000). Metrics denormalized (max capacity = 120 passengers).*

### Ablation Study

| Configuration | MAE ↓ | RMSE ↓ | ΔMAE |
|---------------|-------|--------|------|
| **Full PGA-STGCN** | **1.76±0.02** | **2.98±0.02** | — |
| w/o Gated Fusion | 1.85±0.10 | 3.07±0.08 | +5.1% |
| w/o Temporal Attention | 1.83±0.04 | 3.04±0.04 | +4.0% |
| w/o SE Block | 1.79±0.03 | 3.00±0.03 | +1.7% |
| Fixed Graph → Adaptive | 1.84±0.05 | 3.05±0.05 | +4.5% |

### Efficiency

| Model | Params (K) | Size (MB) | Latency (ms) | Memory (MB) |
|-------|-----------|-----------|-------------|-------------|
| **PGA-STGCN** | **40.4** | **0.15** | **0.42** | **2.3** |
| STID | 76.5 | 0.31 | 0.48 | 2.8 |
| STAEformer | 160.8 | 0.65 | 0.62 | 3.9 |
| STGODE | 407.1 | 1.63 | 8.40 | 12.1 |

## Baseline Models

| Model | Type | Reference |
|-------|------|-----------|
| Historical Average | Non-trainable | Naive mean predictor |
| LSTM | RNN | Hochreiter & Schmidhuber (1997) |
| SimpleLSTM | RNN | Per-carriage independent LSTM |
| T-GCN | GCN+RNN | Zhao et al. (2019) |
| GAT-LSTM | GAT+RNN | Graph Attention + LSTM |
| VanillaSTGCN | ST-GCN | Yu et al. (2018) — without gating/attention |
| Graph WaveNet | GCN+TCN | Wu et al. (2019) |
| STID | Transformer | Shao et al. (2022) |
| PDFormer | Transformer | Jiang et al. (2023) |
| STGODE | Neural ODE | Fang et al. (2021) |
| STAEformer | Transformer | Liu et al. (2023) |

**Note**: STID, PDFormer, STGODE, and STAEformer require their respective external repositories. The wrappers will gracefully skip these baselines if the repos are not present. To enable them, clone into the PGA-STGCN directory:
- [STID](https://github.com/chenzhiyuan199/STID)
- [PDFormer](https://github.com/czyang21/PDFormer)
- [STGODE](https://github.com/square-coder/STGODE)
- [STAEformer](https://github.com/Liu-Hongyu-97/STAEformer)

## Citation

```bibtex
@article{pga_stgcn2024,
  title     = {PGA-STGCN: A Physics-Prior and Gated Attention-Based Spatial-Temporal Graph Convolutional Network for Metro Carriage-Level Passenger Flow Forecasting},
  author    = {Your Name},
  journal   = {IEEE Transactions on Intelligent Transportation Systems},
  year      = {2024},
  doi       = {10.xxxx/xxxxx}
}
```

> Please update with your actual paper details before publishing.

## License

MIT License — see [LICENSE](LICENSE).

## Contact

For questions, please open a GitHub issue or contact the corresponding author.

---

<br>
<p align="center">
  <a href="#chinese">↓ 中文版本 ↓</a>
</p>
<br>

<!-- ============================================================ -->
<!--                          CHINESE                              -->
<!-- ============================================================ -->

<h1 id="chinese">PGA-STGCN：面向地铁车厢级客流预测的物理先验门控注意力时空图卷积网络</h1>

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)]()

**PGA-STGCN** 的官方实现：一种用于地铁车厢级客流预测的轻量化时空图卷积网络。已发表于 **[期刊/会议名称]**。

---

## 概述

精确的车厢级客流预测对地铁运营至关重要——它支撑着拥挤控制、站台管理和乘客引导等关键业务。然而现有方法面临两大挑战：

1. 忽略了地铁列车的**物理拓扑结构**（车厢间链式连接关系）
2. 无法处理随客流密度变化的**异方差传感器噪声**

PGA-STGCN 通过三项核心创新解决上述问题：

- **物理先验拓扑**：采用固定的三对角邻接矩阵编码6节车厢的链式结构——无需学习参数，零过拟合风险。
- **门控多模态融合**：利用乘客计数统计量和光流（下车意图）特征的上下文门控机制，动态调节多模态融合。门控值自适应输入信噪比——在高密度场景下抑制噪声光流信号，同时放大干净信号。
- **轻量化架构**：仅 **~40K 参数**——比 Transformer 基线减少 75%——适合在车站级硬件上进行边缘部署。

## 模型架构

```
输入 (N, 2, T, V)
    │
    ▼
┌──────────────────────────┐
│  门控多模态融合             │  ◄── 上下文门控: [H_norm, X_norm] → 1×1 Conv → Sigmoid
└──────────────────────────┘
    │
    ▼
┌──────────────────────────┐
│  ST-GCN 模块1 (32通道)    │  ◄── 图卷积(固定拓扑) + 时间卷积 + SE模块 + 残差连接
└──────────────────────────┘
    │
    ▼
┌──────────────────────────┐
│  ST-GCN 模块2 (64通道)    │
└──────────────────────────┘
    │
    ▼
┌──────────────────────────┐
│  ST-GCN 模块3 (64通道)    │
└──────────────────────────┘
    │
    ▼
┌──────────────────────────┐
│  时间注意力机制             │  ◄── 学习每个时间步的重要性权重
└──────────────────────────┘
    │
    ▼
┌──────────────────────────┐
│  输出头 (1×1 Conv)        │
└──────────────────────────┘
    │
    ▼
预测结果 (N, V)
```

- **N**：批次大小
- **T**：历史窗口（前3个站点）
- **V**：车厢数量（6节编组）
- **2**：输入通道（乘客计数 + 光流强度）

## 核心特性

- **车厢级预测**：针对6节车厢逐一进行细粒度客流预测
- **物理机理驱动**：固定链式拓扑邻接矩阵——可解释、鲁棒、无过拟合风险
- **信噪比感知门控**：上下文融合在高客流密度下自动抑制噪声光流信号
- **极致轻量化**：40.4K 参数，~0.15 MB 模型大小，<0.5 ms 推理延迟
- **全面评估**：10+ 基线对比、组件消融、场景鲁棒性、效率分析

## 仓库结构

```
PGA-STGCN/
├── config.py                          # 集中配置文件（所有超参数）
├── generate_fixed_data.py             # 生成 Metro-Sim20K 基准数据集
├── train_metro_gated_regularized.py   # 训练 PGA-STGCN（SNR感知门控正则化）
├── benchmark_comparison.py            # 全模型基准对比
├── ablation_study_scientific.py       # 组件消融实验（含显著性检验）
├── rq3_scenario_robustness.py         # RQ3：场景鲁棒性分析
├── rq4_efficiency_evaluation.py       # RQ4：模型效率评估
├── test_import.py                     # 安装验证脚本
├── requirements.txt                   # Python 依赖
├── README.md                          # 本文件
├── REPRODUCTION.md                    # 逐步复现指南
│
├── models/                            # 模型定义
│   ├── stgcn.py                       # PGA_STGCN 及所有构建块
│   ├── losses.py                      # 异方差损失、组合损失
│   ├── baselines.py                   # SimpleLSTM、GAT_LSTM 基线
│   ├── lstm.py                        # LSTM 基线
│   ├── tgcn.py                        # T-GCN 基线
│   ├── historical_avg.py              # 历史均值（非训练基线）
│   └── baselines/                     # SOTA 基线封装器
│       ├── graph_wavenet.py
│       ├── stid_wrapper.py
│       ├── pdformer_wrapper.py
│       ├── stgode_wrapper.py
│       └── staeformer_wrapper.py
│
├── data/                              # 数据流水线
│   ├── dataset.py                     # MetroDataset、MetroDatasetFromFile
│   └── scientific_simulator.py        # 基于物理机理的 LineSimulator
│
├── utils/                             # 工具函数
│   └── graph.py                       # 邻接矩阵生成
│
├── scripts/                           # 分析与实验脚本
│   ├── gate_mechanism_validation.py   # 门控机制分析 + 论文图表
│   ├── gate_alpha_intervention.py     # 门控强度干预实验
│   ├── noise_robustness_eval.py       # 噪声鲁棒性评估
│   ├── ablation/
│   │   ├── fixed_graph_ablation.py    # 固定图 vs 自适应图对比
│   │   └── utils.py                   # 共享训练/评估工具
│   └── zero_shot/                     # HZMetro 零样本迁移
│       ├── load_hzmetro_data.py       # 数据预处理
│       ├── evaluate_zero_shot.py      # 退化家族模拟
│       ├── evaluate_zero_shot_real.py # 真实数据零样本评估
│       └── plot_zero_shot_results.py  # 可视化
│
└── results/                           # 训练后自动创建
    └── .gitkeep
```

## 安装

### 环境要求

- Python 3.8+
- PyTorch 2.0+（推荐使用 CUDA 加速）

### 安装步骤

```bash
git clone https://github.com/yourusername/PGA-STGCN.git
cd PGA-STGCN
pip install -r requirements.txt
```

### 验证安装

```bash
python test_import.py
```

预期输出：
```
[OK] Config imported successfully
[OK] PGA_STGCN imported successfully
[OK] MetroDatasetFromFile imported successfully
[OK] Graph imported successfully
[OK] Model instantiated successfully
  Model parameters: 41,314

[SUCCESS] All imports and basic functionality tests passed!
```

## 快速开始

### 1. 生成数据集

生成 Metro-Sim20K 基准数据集（20,000 条样本）：

```bash
python generate_fixed_data.py
```

该命令会创建 `data/metro_benchmark.npz`，包含三种客流场景：
- **高峰模式**（30%）：通勤高峰，2倍上车量
- **平峰模式**（60%）：正常运营
- **异常模式**（10%）：某节车厢的随机拥挤尖峰

### 2. 训练 PGA-STGCN

```bash
python train_metro_gated_regularized.py
```

关键训练机制：
- SNR 感知门控正则化：30% 样本的光流通道被破坏（传感器遮挡或高斯噪声）
- 联合损失函数：`L = MAE(pred, y) + λ · mean(|G_noisy|)`
- 早停机制（patience=30）
- 最佳模型保存至 `results/best_model_regularized.pth`

**预计训练时间**：NVIDIA RTX 4060 上约 30-60 分钟。

### 3. 运行基准对比

将 PGA-STGCN 与所有基线模型进行对比（各运行5次，固定随机种子）：

```bash
python benchmark_comparison.py
```

### 4. 运行消融实验

分析各架构组件的贡献度：

```bash
python ablation_study_scientific.py
```

## 论文实验对照表

| 论文章节 | 对应脚本 | 说明 |
|---|---|---|
| **主实验结果** | `benchmark_comparison.py` | 全模型 × 5次运行，MAE/RMSE/MAPE/R² |
| **消融实验** | `ablation_study_scientific.py` | 组件移除 + 固定图 vs 自适应图 |
| **RQ3：场景鲁棒性** | `rq3_scenario_robustness.py` | 高峰/平峰/异常场景性能分析 |
| **RQ4：模型效率** | `rq4_efficiency_evaluation.py` | 参数量、FLOPs、延迟、内存、模型大小 |
| **门控机制分析** | `scripts/gate_mechanism_validation.py` | 噪声感知门控行为 + 多面板论文图表 |
| **门控强度干预** | `scripts/gate_alpha_intervention.py` | 门控激活扫描（α ∈ [0, 1]） |
| **噪声鲁棒性** | `scripts/noise_robustness_eval.py` | 高斯传感器退化下的鲁棒性 |
| **固定图消融** | `scripts/ablation/fixed_graph_ablation.py` | 固定物理拓扑 vs 学习自适应邻接 |
| **零样本迁移** | `scripts/zero_shot/evaluate_zero_shot_real.py` | 杭州地铁真实数据评估（需HZMetro数据） |

## 数据集：Metro-Sim20K

模型在 **Metro-Sim20K** 上训练，这是一个由三层模型生成的高保真物理仿真数据集：

| 层级 | 机理 | 说明 |
|------|------|------|
| **宏观** | OD驱动的流量守恒 | 乘客具有目的地，仅在下车站点下车。出行距离服从几何分布。 |
| **中观** | 设施引力上车模型 | 乘客倾向于靠近站台楼梯的车厢。基于 Logit 选择模型。 |
| **微观** | 密度耦合光流 | Flow = k · Count + N(0, σ² · Count)。异方差噪声：σ 随客流密度增大。 |

该仿真器模拟整列车通过所有站点的运行过程，生成（乘客载荷、光流）配对序列。

### 真实数据：HZMetro

`scripts/zero_shot/` 目录支持在 **杭州地铁**（HZMetro）真实数据集上进行评估。数据文件（`HZMetro/tensor.mat`）可向作者索取。详见 `scripts/zero_shot/README.md`。

## 配置参数

`config.py` 中的关键超参数：

```python
NUM_NODES = 6              # 车厢数量（6节编组）
IN_CHANNELS = 2            # 输入特征：[乘客计数, 光流]
HISTORY_STATIONS = 3       # 历史窗口（前3个站点）
BATCH_SIZE = 32            # 训练批次大小
LEARNING_RATE = 0.001      # 初始学习率（Adam优化器）
EPOCHS = 300               # 最大训练轮数（配合早停机制）
```

可修改 `config.py` 调整架构开关（`USE_TEMPORAL_ATTENTION`、`USE_GATED_FUSION`、`USE_SE_BLOCKS`）或训练参数。

## 实验结果

### 性能对比

| 模型 | MAE ↓ | RMSE ↓ | MAPE ↓ | R² ↑ | 参数量 |
|------|-------|--------|--------|------|--------|
| **PGA-STGCN** | **1.73±0.02** | **2.96±0.02** | **7.76±0.24** | **0.9520±0.0005** | **40.4K** |
| STGODE | 1.78±0.02 | 2.99±0.03 | 8.03±0.11 | 0.9508±0.0009 | 407.1K |
| LSTM | 1.79±0.02 | 3.00±0.02 | 8.22±0.20 | 0.9507±0.0005 | 53.6K |
| STAEformer | 1.81±0.02 | 3.01±0.02 | 8.40±0.35 | 0.9504±0.0005 | 160.8K |
| VanillaSTGCN | 1.87±0.04 | 3.07±0.02 | 8.77±0.35 | 0.9482±0.0007 | 48.4K |

*5次运行均值（随机种子 42, 123, 456, 789, 1000）。指标已反归一化（最大容量 = 120人）。*

### 消融实验

| 配置 | MAE ↓ | RMSE ↓ | ΔMAE |
|------|-------|--------|------|
| **完整 PGA-STGCN** | **1.76±0.02** | **2.98±0.02** | — |
| 去除门控融合 | 1.85±0.10 | 3.07±0.08 | +5.1% |
| 去除时间注意力 | 1.83±0.04 | 3.04±0.04 | +4.0% |
| 去除 SE 模块 | 1.79±0.03 | 3.00±0.03 | +1.7% |
| 固定图→自适应图 | 1.84±0.05 | 3.05±0.05 | +4.5% |

### 效率分析

| 模型 | 参数量(K) | 大小(MB) | 延迟(ms) | 显存(MB) |
|------|----------|---------|---------|---------|
| **PGA-STGCN** | **40.4** | **0.15** | **0.42** | **2.3** |
| STID | 76.5 | 0.31 | 0.48 | 2.8 |
| STAEformer | 160.8 | 0.65 | 0.62 | 3.9 |
| STGODE | 407.1 | 1.63 | 8.40 | 12.1 |

## 基线模型

| 模型 | 类型 | 参考文献 |
|------|------|---------|
| 历史均值 | 非训练 | 朴素均值预测 |
| LSTM | RNN | Hochreiter & Schmidhuber (1997) |
| SimpleLSTM | RNN | 逐车厢独立 LSTM |
| T-GCN | GCN+RNN | Zhao et al. (2019) |
| GAT-LSTM | GAT+RNN | 图注意力 + LSTM |
| VanillaSTGCN | ST-GCN | Yu et al. (2018) — 无门控/注意力 |
| Graph WaveNet | GCN+TCN | Wu et al. (2019) |
| STID | Transformer | Shao et al. (2022) |
| PDFormer | Transformer | Jiang et al. (2023) |
| STGODE | 神经常微分方程 | Fang et al. (2021) |
| STAEformer | Transformer | Liu et al. (2023) |

**注意**：STID、PDFormer、STGODE 和 STAEformer 需要对应的外部代码仓库。若仓库不存在，封装器会优雅跳过这些基线。启用方法：将对应仓库克隆至 PGA-STGCN 目录。
- [STID](https://github.com/chenzhiyuan199/STID)
- [PDFormer](https://github.com/czyang21/PDFormer)
- [STGODE](https://github.com/square-coder/STGODE)
- [STAEformer](https://github.com/Liu-Hongyu-97/STAEformer)

## 引用

如果您使用了本代码或认为我们的工作对您有帮助，请引用：

```bibtex
@article{pga_stgcn2024,
  title     = {PGA-STGCN: A Physics-Prior and Gated Attention-Based Spatial-Temporal Graph Convolutional Network for Metro Carriage-Level Passenger Flow Forecasting},
  author    = {Your Name},
  journal   = {IEEE Transactions on Intelligent Transportation Systems},
  year      = {2024},
  doi       = {10.xxxx/xxxxx}
}
```

> 发布前请替换为您的实际论文信息。

## 许可证

本项目采用 MIT 许可证 — 详见 [LICENSE](LICENSE)。

## 联系方式

如有问题，请在 GitHub 提交 Issue 或联系通讯作者。

---

<p align="center">
  <a href="#english">↑ Back to English ↑</a>
</p>
