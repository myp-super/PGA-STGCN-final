# config.py
import torch
from typing import Literal

class Config:
    # 场景设置
    NUM_NODES = 6         # 车厢数量 (6节编组)
    IN_CHANNELS = 2       # 输入特征数: [0:当前车内人数, 1:门口光流强度/下车意图]
    PREDICT_WINDOW = 1    # 预测未来多少个时间步（单步预测，用于训练）
    MULTI_STEP_PREDICT = 3  # 多步预测：预测后几站的人数（例如：5站）
    
    # ===== 新架构：Station-Sequence Based Prediction =====
    # 使用站序历史（而非时间步历史）进行预测
    USE_STATION_SEQUENCE = True  # 是否使用站序输入（新架构）
    HISTORY_STATIONS = 3         # 回看过去多少个站点 (例如：3站 = [N-3, N-2, N-1])
    TARGET_STATION = 10          # 目标预测站点 N (必须 >= HISTORY_STATIONS)
    NUM_STATIONS = 20            # 地铁线路总站数
    
    # 向后兼容：时间步历史（旧架构）
    HISTORY_WINDOW = 12   # 回看过去多少个时间步 (假设每30秒一次，看过去6分钟)
    TIME_PER_STATION = 2  # 每个站点的时间步数（假设每站2个时间步，即1分钟）
    # 多站预测的时间步数 = MULTI_STEP_PREDICT * TIME_PER_STATION
    # 例如：预测5站 = 5 * 2 = 10个时间步
    
    # 模型选择: 'baseline' 或 'attention'
    # 注意: 'baseline' 指 MetroNet（无时间注意力），但仍包含 GatedFusion 和 SE Blocks
    # 'attention' 指 PGA_STGCN（包含时间注意力 + GatedFusion + SE Blocks）
    MODEL_TYPE: Literal['baseline', 'attention'] = 'attention'
    USE_TEMPORAL_ATTENTION = True  # 是否使用时间注意力机制
    
    # 新架构增强模块（默认启用）
    USE_GATED_FUSION = True  # 是否使用门控多模态融合
    USE_SE_BLOCKS = True     # 是否使用Squeeze-and-Excitation块
    
    # TCN Kernel Size (适配站序输入)
    # 如果使用站序输入（HISTORY_STATIONS=3），kernel_size应该 <= 3
    # 如果使用时间步输入（HISTORY_WINDOW=12），kernel_size可以是9
    TCN_KERNEL_SIZE = 3  # 时间卷积核大小（适配站序输入）
    
    # 训练参数
    BATCH_SIZE = 32
    LEARNING_RATE = 0.001
    EPOCHS = 300
    TRAIN_RATIO = 0.8     # 训练集占比
    
    # 硬件
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 路径
    DATA_PATH = 'data/metro_benchmark.npz'
    MODEL_SAVE_PATH = './results/saved_model.pth'
    MODEL_SAVE_PATH_ATTENTION = './results/saved_model_attention.pth'  # 注意力模型保存路径