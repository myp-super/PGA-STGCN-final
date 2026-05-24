# models/stgcn.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple
from utils.graph import Graph, get_physical_adjacency, get_physical_adjacency_sparse


class GatedFusion(nn.Module):
    """
    Gated Multi-Modal Fusion (GMF) Module
    
    Explicitly models the interaction where visual intent (alighting intent) 
    modulates passenger flow dynamics (count).
    
    Architecture:
        - Branch A: Processes passenger count (Channel 0) -> features
        - Branch B: Processes alighting intent (Channel 1) -> gate
        - Output: features * Sigmoid(gate)
    
    This allows the model to learn that high alighting intent should modulate
    (gate) the passenger count features, modeling the physical relationship
    where intent acts as a "valve" for flow.
    """
    def __init__(self, in_channels: int = 2, hidden_channels: int = 32):
        """
        Args:
            in_channels: Input channels (should be 2: count + intent)
            hidden_channels: Output channels after fusion
        """
        super(GatedFusion, self).__init__()
        
        # Branch A: Process passenger count (Channel 0)
        self.branch_count = nn.Conv2d(
            in_channels=1, 
            out_channels=hidden_channels, 
            kernel_size=1
        )
        
        # Branch B (contextual gating): 1x1 Conv using H_c and X_i statistics
        # We concatenate:
        #   - H_norm (hidden_channels)
        #   - X_norm (1 channel)
        # along C, then apply a lightweight 1x1 Conv to produce hidden_channels gates.
        self.gate_conv = nn.Conv2d(
            in_channels=hidden_channels + 1,  # [H_norm, X_norm]
            out_channels=hidden_channels,
            kernel_size=1
        )
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (N, 2, T, V) - Channel 0: count, Channel 1: intent
        Returns:
            out: (N, hidden_channels, T, V) - Gated fusion output
        """
        # Split input into two channels
        x_count = x[:, 0:1, :, :]  # (N, 1, T, V) - Passenger count
        x_intent = x[:, 1:2, :, :]  # (N, 1, T, V) - Alighting intent
        
        # Branch A: Process count -> features H_c
        feat = self.branch_count(x_count)  # (N, hidden_channels, T, V)
        
        # Standardize H_c along channel dimension (z-score per (N,T,V))
        # H_mean, H_std shapes: (N, 1, T, V)
        H_mean = feat.mean(dim=1, keepdim=True)
        H_std = feat.std(dim=1, keepdim=True, unbiased=False) + 1e-5
        H_norm = (feat - H_mean) / H_std  # (N, hidden_channels, T, V)
        
        # Standardize X_i (intent) along its single-channel dimension
        X_mean = x_intent.mean(dim=1, keepdim=True)      # (N, 1, T, V)
        X_std = x_intent.std(dim=1, keepdim=True, unbiased=False) + 1e-5
        X_norm = (x_intent - X_mean) / X_std             # (N, 1, T, V)

        # Branch B: Contextual gate using standardized H_c and standardized intent X_i
        # Concatenate along channel dimension: (N, hidden_channels+1, T, V)
        gate_input = torch.cat([H_norm, X_norm], dim=1)
        # 1x1 Conv to map [H_norm, X_norm] -> hidden_channels, then sigmoid
        gate = torch.sigmoid(self.gate_conv(gate_input))  # (N, hidden_channels, T, V)
        
        # Gated fusion: features modulated by gate
        out = feat * gate  # (N, hidden_channels, T, V)
        
        # Return both fused features and raw gate activations so that
        # callers (e.g., PGA_STGCN) can perform SNR-aware
        # gating regularization based on the Sigmoid outputs.
        return out, gate


class SEBlock(nn.Module):
    """
    Squeeze-and-Excitation (SE) Block for Channel Attention
    
    Adaptively recalibrates channel-wise feature responses by explicitly
    modeling interdependencies between channels.
    
    Architecture:
        1. Squeeze: Global Average Pooling over (T, V) dimensions
        2. Excitation: Two FC layers with ReLU and Sigmoid
        3. Scale: Channel-wise multiplication
    
    This allows the model to emphasize informative features and suppress
    less useful ones, improving representational power.
    """
    def __init__(self, channels: int, reduction: int = 16):
        """
        Args:
            channels: Number of input/output channels
            reduction: Reduction ratio for the bottleneck (default: 16)
        """
        super(SEBlock, self).__init__()
        
        self.channels = channels
        self.reduction = reduction
        
        # Squeeze: Global Average Pooling (over spatial dimensions T and V)
        # Note: For 2D tensors (N, C, T, V), we pool over T and V
        self.squeeze = nn.AdaptiveAvgPool2d(1)  # (N, C, 1, 1)
        
        # Excitation: Two fully connected layers
        self.excitation = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor, return_gate: bool = False) -> torch.Tensor:
        """
        Args:
            x: (N, C, T, V) input features
        Returns:
            out: (N, C, T, V) recalibrated features
        """
        batch_size, channels, T, V = x.size()
        
        # Squeeze: Global Average Pooling
        # (N, C, T, V) -> (N, C, 1, 1)
        squeezed = self.squeeze(x)
        
        # Reshape for FC layers: (N, C, 1, 1) -> (N, C)
        squeezed = squeezed.view(batch_size, channels)
        
        # Excitation: Learn channel attention weights
        # (N, C) -> (N, C)
        attention = self.excitation(squeezed)
        
        # Reshape back: (N, C) -> (N, C, 1, 1)
        attention = attention.view(batch_size, channels, 1, 1)
        
        # Scale: Channel-wise multiplication
        # (N, C, T, V) * (N, C, 1, 1) -> (N, C, T, V)
        out = x * attention
        
        return out


class GraphConv(nn.Module):
    """
    基础图卷积层（优化版：固定物理拓扑 + 稀疏操作）
    
    关键特性：
    1. 固定物理拓扑：使用三对角邻接矩阵（只连接相邻车厢）
    2. 稀疏操作：使用 torch.sparse.mm 提高内存和计算效率
    3. 硬掩码：确保非物理连接的梯度为0（通过稀疏矩阵的零值保证）
    
    参数复杂度：O(C_in × C_out)，而非 O(N²)（与 GraphWaveNet 的自适应邻接矩阵对比）
    """
    def __init__(self, in_channels: int, out_channels: int, A: torch.Tensor, use_sparse: bool = True):
        """
        Args:
            in_channels: 输入通道数
            out_channels: 输出通道数
            A: 邻接矩阵 (V, V)，应该是三对角矩阵（固定物理拓扑）
            use_sparse: 是否使用稀疏矩阵操作（推荐 True，提高效率）
        """
        super(GraphConv, self).__init__()
        
        # 固定邻接矩阵（不学习）
        # 如果是稠密矩阵，转换为稀疏格式以提高效率
        if use_sparse and not A.is_sparse:
            # 转换为稀疏格式（只保留非零元素）
            A_sparse = A.to_sparse()
            self.register_buffer('A', A_sparse)  # 使用 register_buffer 而非 Parameter（不需要梯度）
            self.use_sparse = True
        else:
            self.register_buffer('A', A)  # 固定，不学习
            self.use_sparse = use_sparse
        
        # 特征变换权重（可学习）
        self.W = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        
        # 硬掩码：用于确保非物理连接的梯度为0
        # 创建二进制掩码（1表示物理连接，0表示非物理连接）
        if not A.is_sparse:
            self.register_buffer('mask', (A != 0).float())  # 二进制掩码
        else:
            # 对于稀疏矩阵，掩码就是非零位置
            A_dense = A.to_dense()
            self.register_buffer('mask', (A_dense != 0).float())
    
    def forward(self, x: torch.Tensor, return_gate: bool = False) -> torch.Tensor:
        """
        Args:
            x: (N, C, T, V) - 输入特征
        Returns:
            out: (N, C_out, T, V) - 输出特征
        """
        # x input: (N, C, T, V)
        # 1. 空间聚合: A * x
        # 使用 Einsum 进行图卷积（兼容稀疏和稠密矩阵）
        # Einsum 'vw,nctw->nctv': 
        #   - A[v,w]: 邻接矩阵，A[v,w]!=0 表示节点v从节点w接收信息
        #   - x[n,c,t,w]: 输入特征在节点w
        #   - 输出: x_spatial[n,c,t,v] = sum_w(A[v,w] * x[n,c,t,w])
        #   即每个节点v聚合其邻居w的特征
        
        # 对于稀疏矩阵，转换为稠密格式进行计算（PyTorch的einsum不支持稀疏）
        # 但稀疏矩阵的零值会自动确保非物理连接不参与计算
        A_dense = self.A.to_dense() if self.A.is_sparse else self.A
        x_spatial = torch.einsum('vw,nctw->nctv', A_dense, x)
        
        # 2. 特征变换
        return self.W(x_spatial)


class AdaptiveGraphConv(nn.Module):
    """
    Adaptive Graph Convolution Layer
    
    Physics-Aware: Instead of using a fixed adjacency matrix A (which assumes
    static spatial relationships), this layer learns a dynamic adjacency matrix
    that adapts to the data. This allows the model to discover which carriages
    have stronger interactions in different scenarios (e.g., peak hours vs off-peak).
    
    Architecture:
        - Two learnable node embeddings: nodevec1 (N×k) and nodevec2 (k×N)
        - Adaptive adjacency: adp = softmax(ReLU(nodevec1 @ nodevec2))
        - Graph convolution: x_out = adp @ x @ W
    
    Physical Interpretation:
        - The learned adjacency matrix can capture:
          * Dynamic passenger flow patterns (e.g., carriages near stairs attract more flow)
          * Scenario-dependent interactions (e.g., during peak hours, adjacent carriages
            may have stronger coupling due to passenger redistribution)
          * Non-local dependencies (e.g., carriages 0 and 5 might interact if passengers
            walk through the entire train)
    """
    def __init__(self, in_channels: int, out_channels: int, num_nodes: int = 6, 
                 embed_dim: int = 10):
        """
        Args:
            in_channels: Input feature channels
            out_channels: Output feature channels
            num_nodes: Number of nodes (carriages), default=6
            embed_dim: Embedding dimension k for node vectors, default=10
        """
        super(AdaptiveGraphConv, self).__init__()
        self.num_nodes = num_nodes
        self.embed_dim = embed_dim
        
        # Learnable node embeddings for adaptive adjacency matrix
        # nodevec1: (N, k) - Source node embeddings
        # nodevec2: (k, N) - Target node embeddings
        # Their product gives (N, N) adjacency matrix
        self.nodevec1 = nn.Parameter(torch.randn(num_nodes, embed_dim))
        self.nodevec2 = nn.Parameter(torch.randn(embed_dim, num_nodes))
        
        # Feature transformation (same as standard GCN)
        self.W = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        
        # Initialize embeddings with small values for stability
        nn.init.normal_(self.nodevec1, std=0.1)
        nn.init.normal_(self.nodevec2, std=0.1)
    
    def forward(self, x: torch.Tensor, return_gate: bool = False) -> torch.Tensor:
        """
        Forward pass with adaptive adjacency matrix.
        
        Args:
            x: Input features (N, C, T, V)
               N: batch size
               C: input channels
               T: time steps (or stations)
               V: number of nodes (carriages)
        
        Returns:
            out: Output features (N, out_channels, T, V)
        """
        # Compute adaptive adjacency matrix
        # adp = softmax(ReLU(nodevec1 @ nodevec2), dim=1)
        # Shape: (N_nodes, N_nodes)
        adp = torch.mm(self.nodevec1, self.nodevec2)  # (N, N)
        adp = F.relu(adp)  # Ensure non-negative weights
        adp = F.softmax(adp, dim=1)  # Normalize rows (each node's outgoing weights sum to 1)
        
        # Graph convolution: spatial aggregation using adaptive adjacency
        # Einsum 'vw,nctw->nctv':
        #   - adp[v,w]: Adaptive adjacency weight from node w to node v
        #   - x[n,c,t,w]: Input features at node w
        #   - Output: x_spatial[n,c,t,v] = sum_w(adp[v,w] * x[n,c,t,w])
        x_spatial = torch.einsum('vw,nctw->nctv', adp, x)
        
        # Feature transformation
        out = self.W(x_spatial)
        
        return out

class TemporalAttention(nn.Module):
    """时间注意力机制：学习不同时间步的重要性权重"""
    def __init__(self, in_channels: int, num_time_steps: int):
        super(TemporalAttention, self).__init__()
        self.num_time_steps = num_time_steps
        # 使用全连接层学习注意力权重
        self.attention = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 4, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(in_channels // 4, 1, kernel_size=1),
            nn.Sigmoid()  # 确保权重在 [0, 1]
        )
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (N, C, T, V) 输入特征
        Returns:
            weighted_x: (N, C, T, V) 加权后的特征
            attention_weights: (N, 1, T, V) 注意力权重
        """
        # 计算注意力权重: (N, 1, T, V)
        attn_weights = self.attention(x)
        
        # 应用注意力权重
        weighted_x = x * attn_weights
        
        return weighted_x, attn_weights

class ST_GCN_Block(nn.Module):
    """
    Spatio-Temporal Graph Convolutional Block with SE Attention
    
    Architecture: Spatial GCN + Temporal TCN + SE Block + Residual Connection
    
    The SE block is applied after TCN/GCN path but before residual addition
    for cleaner gradient flow: out = ReLU(SE(TCN(GCN(x))) + Residual(x))
    """
    def __init__(self, in_channels: int, out_channels: int, A: torch.Tensor, 
                 kernel_size: Tuple[int, int] = (9, 1), stride: int = 1, 
                 dropout: float = 0.2, use_se: bool = True, se_reduction: int = 16):
        """
        Args:
            in_channels: Input channels
            out_channels: Output channels
            A: Adjacency matrix
            kernel_size: Temporal convolution kernel size
            stride: Temporal convolution stride
            dropout: Dropout rate
            use_se: Whether to use Squeeze-and-Excitation block
            se_reduction: SE block reduction ratio
        """
        super(ST_GCN_Block, self).__init__()
        
        self.gcn = GraphConv(in_channels, out_channels, A)
        
        # TCN: 在时间维度(T)上进行卷积
        self.tcn = nn.Sequential(
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size, (stride, 1), padding=((kernel_size[0]-1)//2, 0)),
            nn.BatchNorm2d(out_channels),
            nn.Dropout(dropout)
        )
        
        # Squeeze-and-Excitation Block for channel attention
        self.use_se = use_se
        if use_se:
            self.se = SEBlock(out_channels, reduction=se_reduction)
        else:
            self.se = nn.Identity()
        
        # 残差连接 (Residual Connection)
        if in_channels != out_channels:
            self.residual = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.residual = nn.Identity()
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor, return_gate: bool = False) -> torch.Tensor:
        """
        Forward pass:
        1. Compute residual path
        2. Apply GCN -> TCN
        3. Apply SE block for channel attention
        4. Add residual and apply ReLU
        """
        res = self.residual(x)  # Residual path
        
        # Main path: GCN -> TCN -> SE
        x = self.gcn(x)  # (N, in_channels, T, V) -> (N, out_channels, T, V)
        x = self.tcn(x)  # (N, out_channels, T, V) -> (N, out_channels, T, V)
        x = self.se(x)   # (N, out_channels, T, V) -> (N, out_channels, T, V)
        
        # Residual connection + activation
        return self.relu(x + res)


class AdaptiveST_GCN_Block(nn.Module):
    """
    Adaptive Spatio-Temporal Graph Convolutional Block
    
    Uses AdaptiveGraphConv instead of fixed GraphConv, allowing the model to learn
    dynamic spatial relationships between carriages based on current passenger flow patterns.
    
    Architecture: Adaptive Spatial GCN + Temporal TCN + SE Block + Residual Connection
    """
    def __init__(self, in_channels: int, out_channels: int, num_nodes: int = 6,
                 kernel_size: Tuple[int, int] = (9, 1), stride: int = 1, 
                 dropout: float = 0.2, use_se: bool = True, se_reduction: int = 16,
                 embed_dim: int = 10):
        """
        Args:
            in_channels: Input channels
            out_channels: Output channels
            num_nodes: Number of nodes (carriages), default=6
            kernel_size: Temporal convolution kernel size
            stride: Temporal convolution stride
            dropout: Dropout rate
            use_se: Whether to use Squeeze-and-Excitation block
            se_reduction: SE block reduction ratio
            embed_dim: Embedding dimension for adaptive graph convolution
        """
        super(AdaptiveST_GCN_Block, self).__init__()
        
        # Use AdaptiveGraphConv instead of fixed GraphConv
        self.gcn = AdaptiveGraphConv(in_channels, out_channels, num_nodes, embed_dim)
        
        # TCN: 在时间维度(T)上进行卷积
        self.tcn = nn.Sequential(
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size, (stride, 1), padding=((kernel_size[0]-1)//2, 0)),
            nn.BatchNorm2d(out_channels),
            nn.Dropout(dropout)
        )
        
        # Squeeze-and-Excitation Block for channel attention
        self.use_se = use_se
        if use_se:
            self.se = SEBlock(out_channels, reduction=se_reduction)
        else:
            self.se = nn.Identity()
        
        # 残差连接 (Residual Connection)
        if in_channels != out_channels:
            self.residual = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.residual = nn.Identity()
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor, return_gate: bool = False) -> torch.Tensor:
        """
        Forward pass:
        1. Compute residual path
        2. Apply Adaptive GCN -> TCN
        3. Apply SE block for channel attention
        4. Add residual and apply ReLU
        """
        res = self.residual(x)  # Residual path
        
        # Main path: Adaptive GCN -> TCN -> SE
        x = self.gcn(x)  # (N, in_channels, T, V) -> (N, out_channels, T, V)
        x = self.tcn(x)  # (N, out_channels, T, V) -> (N, out_channels, T, V)
        x = self.se(x)   # (N, out_channels, T, V) -> (N, out_channels, T, V)
        
        # Residual connection + activation
        return self.relu(x + res)

class MetroNet(nn.Module):
    """
    Enhanced MetroNet with Gated Multi-Modal Fusion and SE Blocks
    
    Architecture:
        Input (N, 2, T, V) 
        -> GatedFusion (N, 32, T, V)
        -> ST-GCN Block 1 (32->64) with SE
        -> ST-GCN Block 2 (64->64) with SE
        -> ST-GCN Block 3 (64->64) with SE
        -> Output Head (N, 6)
    """
    def __init__(self, cfg, use_gated_fusion: bool = True, use_se: bool = True):
        """
        Args:
            cfg: Configuration object
            use_gated_fusion: Whether to use GatedFusion at input layer
            use_se: Whether to use SE blocks in ST-GCN blocks
        """
        super(MetroNet, self).__init__()
        self.graph = Graph(cfg.NUM_NODES)
        A = self.graph.A.to(cfg.DEVICE)
        
        # 存储输入通道数用于验证
        self.in_channels = cfg.IN_CHANNELS
        self.use_gated_fusion = use_gated_fusion
        
        # Input Layer: Gated Multi-Modal Fusion
        if use_gated_fusion:
            self.gated_fusion = GatedFusion(
                in_channels=cfg.IN_CHANNELS, 
                hidden_channels=32
            )
            # After GatedFusion, we have 32 channels
            layer1_in_channels = 32
        else:
            self.gated_fusion = nn.Identity()
            layer1_in_channels = cfg.IN_CHANNELS
        
        # 定义三层 ST-GCN with SE blocks
        # TCN kernel size: adapt to input sequence length
        tcn_kernel_size = getattr(cfg, 'TCN_KERNEL_SIZE', 9)
        if hasattr(cfg, 'USE_STATION_SEQUENCE') and cfg.USE_STATION_SEQUENCE:
            # For station-sequence input, use smaller kernel
            tcn_kernel_size = min(tcn_kernel_size, getattr(cfg, 'HISTORY_STATIONS', 3))
        kernel_size = (tcn_kernel_size, 1)
        
        self.layer1 = ST_GCN_Block(layer1_in_channels, 32, A, kernel_size=kernel_size, use_se=use_se)
        self.layer2 = ST_GCN_Block(32, 64, A, kernel_size=kernel_size, use_se=use_se)
        self.layer3 = ST_GCN_Block(64, 64, A, kernel_size=kernel_size, use_se=use_se)
        
        # 输出头: 预测下一时刻的人数 (回归)
        self.head = nn.Sequential(
            nn.Conv2d(64, 1, kernel_size=1),  # 映射回1个通道(人数)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with Gated Fusion and SE-enhanced ST-GCN blocks
        
        Args:
            x: (N, 2, T, V) - Channel 0: count, Channel 1: intent
        Returns:
            out: (N, 6) - Predicted passenger count for each carriage
        """
        # Input validation
        assert x.dim() == 4, f"Expected 4D tensor (N,C,T,V), got shape {x.shape}"
        assert x.size(1) == self.in_channels, \
            f"Channel mismatch: expected {self.in_channels}, got {x.size(1)}"
        
        # Step 1: Gated Multi-Modal Fusion
        # (N, 2, T, V) -> (N, 32, T, V) and gate (N, 32, T, V)
        if self.use_gated_fusion:
            x, gate = self.gated_fusion(x)
            # Aggregate gate over channel dimension to obtain a single gate
            # per (batch, time, node): (N, 1, T, V)
            gate_mean = gate.mean(dim=1, keepdim=True)
            # Re-arrange to (N, T, V, 1) for downstream regularization use
            G = gate_mean.permute(0, 2, 3, 1).contiguous()
        else:
            x = self.gated_fusion(x)
            G = None
        
        # Step 2-4: ST-GCN Blocks with SE
        x = self.layer1(x)  # (N, 32, T, V) -> (N, 32, T, V)
        x = self.layer2(x)  # (N, 32, T, V) -> (N, 64, T, V)
        x = self.layer3(x)  # (N, 64, T, V) -> (N, 64, T, V)
        
        # Step 5: Output Head
        # (N, 64, T, V) -> (N, 1, V)
        x = self.head(x)  # (N, 1, T, V)
        x = x[:, :, -1, :]  # 取最后一个时间步 (N, 1, V)
        x = x.squeeze(1)  # (N, V)
        
        return x


class PGA_STGCN(nn.Module):
    """
    PGA-STGCN: A Physics-Prior and Gated Attention-Based Spatial-Temporal Graph Convolutional Network
    for Metro Carriage-Level Passenger Flow Forecasting
    
    Enhanced architecture with Gated Fusion, SE Blocks, and Temporal Attention
    
    Architecture:
        Input (N, 2, T, V)
        -> GatedFusion (N, 32, T, V)
        -> ST-GCN Block 1 (32->32) with SE
        -> ST-GCN Block 2 (32->64) with SE
        -> ST-GCN Block 3 (64->64) with SE
        -> Temporal Attention
        -> Output Head (N, 6)
    """
    def __init__(self, cfg, use_temporal_attention: bool = True, 
                 use_gated_fusion: bool = True, use_se: bool = True):
        """
        Args:
            cfg: Configuration object
            use_temporal_attention: Whether to use temporal attention
            use_gated_fusion: Whether to use GatedFusion at input layer
            use_se: Whether to use SE blocks in ST-GCN blocks
        """
        super(PGA_STGCN, self).__init__()
        self.graph = Graph(cfg.NUM_NODES)
        A = self.graph.A.to(cfg.DEVICE)
        
        # 存储输入通道数用于验证
        self.in_channels = cfg.IN_CHANNELS
        self.use_temporal_attention = use_temporal_attention
        self.use_gated_fusion = use_gated_fusion
        
        # Input Layer: Gated Multi-Modal Fusion
        if use_gated_fusion:
            self.gated_fusion = GatedFusion(
                in_channels=cfg.IN_CHANNELS,
                hidden_channels=32
            )
            layer1_in_channels = 32
        else:
            self.gated_fusion = nn.Identity()
            layer1_in_channels = cfg.IN_CHANNELS
        
        # 定义三层 ST-GCN with SE blocks
        # TCN kernel size: adapt to input sequence length
        tcn_kernel_size = getattr(cfg, 'TCN_KERNEL_SIZE', 9)
        if hasattr(cfg, 'USE_STATION_SEQUENCE') and cfg.USE_STATION_SEQUENCE:
            # For station-sequence input, use smaller kernel
            tcn_kernel_size = min(tcn_kernel_size, getattr(cfg, 'HISTORY_STATIONS', 3))
        kernel_size = (tcn_kernel_size, 1)
        
        self.layer1 = ST_GCN_Block(layer1_in_channels, 32, A, kernel_size=kernel_size, use_se=use_se)
        self.layer2 = ST_GCN_Block(32, 64, A, kernel_size=kernel_size, use_se=use_se)
        self.layer3 = ST_GCN_Block(64, 64, A, kernel_size=kernel_size, use_se=use_se)
        
        # 时间注意力机制（在最后一层之后应用）
        if use_temporal_attention:
            self.temporal_attn = TemporalAttention(64, cfg.HISTORY_WINDOW)
        
        # 输出头
        self.head = nn.Sequential(
            nn.Conv2d(64, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor, return_gate: bool = False) -> torch.Tensor:
        """
        Forward pass with Gated Fusion, SE blocks, and Temporal Attention
        
        Args:
            x: (N, 2, T, V) - Channel 0: count, Channel 1: intent
        Returns:
            out: (N, 6) - Predicted passenger count for each carriage
        """
        # Input validation
        assert x.dim() == 4, f"Expected 4D tensor (N,C,T,V), got shape {x.shape}"
        assert x.size(1) == self.in_channels, \
            f"Channel mismatch: expected {self.in_channels}, got {x.size(1)}"
        
        # Step 1: Gated Multi-Modal Fusion
        # (N, 2, T, V) -> (N, 32, T, V) and gate (N, 32, T, V)
        if self.use_gated_fusion:
            x, gate = self.gated_fusion(x)
            # Aggregate gate over channels to obtain a single gate per (N,T,V)
            # gate: (N, hidden_channels, T, V) -> (N, 1, T, V)
            gate_mean = gate.mean(dim=1, keepdim=True)
            # Rearrange to (N, T, V, 1) for downstream SNR-aware regularization
            G = gate_mean.permute(0, 2, 3, 1).contiguous()
        else:
            x = self.gated_fusion(x)
            G = None
        
        # Step 2-4: ST-GCN Blocks with SE
        x = self.layer1(x)  # (N, 32, T, V) -> (N, 32, T, V)
        x = self.layer2(x)  # (N, 32, T, V) -> (N, 64, T, V)
        x = self.layer3(x)  # (N, 64, T, V) -> (N, 64, T, V)
        
        # Step 5: Temporal Attention (if enabled)
        if self.use_temporal_attention:
            x, attn_weights = self.temporal_attn(x)  # (N, 64, T, V)
            # 可选：保存注意力权重用于可视化
            self.last_attention_weights = attn_weights.detach().cpu()
        
        # Step 6: Output Head
        x = self.head(x)  # (N, 1, T, V)
        x = x[:, :, -1, :]  # (N, 1, V)
        x = x.squeeze(1)  # (N, V)
        
        if return_gate:
            return x, G
        return x


class MetroNetMultiStep(nn.Module):
    """
    多步预测网络：预测未来多站的人数
    
    注意：特征提取层与PGA_STGCN共享，可以加载单步模型的权重
    现在支持 GatedFusion 和 SE blocks
    """
    def __init__(self, cfg, use_temporal_attention: bool = True, 
                 predict_steps: int = None, use_gated_fusion: bool = True, 
                 use_se: bool = True):
        """
        Args:
            cfg: 配置对象
            use_temporal_attention: 是否使用时间注意力
            predict_steps: 预测步数（如果为None，使用cfg.MULTI_STEP_PREDICT * cfg.TIME_PER_STATION）
            use_gated_fusion: 是否使用 GatedFusion
            use_se: 是否使用 SE blocks
        """
        super(MetroNetMultiStep, self).__init__()
        self.graph = Graph(cfg.NUM_NODES)
        A = self.graph.A.to(cfg.DEVICE)
        
        self.in_channels = cfg.IN_CHANNELS
        self.use_temporal_attention = use_temporal_attention
        self.use_gated_fusion = use_gated_fusion
        
        # 计算预测步数
        if predict_steps is None:
            self.predict_steps = cfg.MULTI_STEP_PREDICT * cfg.TIME_PER_STATION
        else:
            self.predict_steps = predict_steps
        
        # Input Layer: Gated Multi-Modal Fusion
        if use_gated_fusion:
            self.gated_fusion = GatedFusion(
                in_channels=cfg.IN_CHANNELS,
                hidden_channels=32
            )
            layer1_in_channels = 32
        else:
            self.gated_fusion = nn.Identity()
            layer1_in_channels = cfg.IN_CHANNELS
        
        # 定义三层 ST-GCN with SE blocks（与PGA_STGCN相同，可以共享权重）
        # TCN kernel size: adapt to input sequence length
        tcn_kernel_size = getattr(cfg, 'TCN_KERNEL_SIZE', 9)
        if hasattr(cfg, 'USE_STATION_SEQUENCE') and cfg.USE_STATION_SEQUENCE:
            # For station-sequence input, use smaller kernel
            tcn_kernel_size = min(tcn_kernel_size, getattr(cfg, 'HISTORY_STATIONS', 3))
        kernel_size = (tcn_kernel_size, 1)
        
        self.layer1 = ST_GCN_Block(layer1_in_channels, 32, A, kernel_size=kernel_size, use_se=use_se)
        self.layer2 = ST_GCN_Block(32, 64, A, kernel_size=kernel_size, use_se=use_se)
        self.layer3 = ST_GCN_Block(64, 64, A, kernel_size=kernel_size, use_se=use_se)
        
        # 时间注意力机制（与PGA_STGCN相同）
        if use_temporal_attention:
            # Adapt attention to input sequence length
            if hasattr(cfg, 'USE_STATION_SEQUENCE') and cfg.USE_STATION_SEQUENCE:
                seq_len = getattr(cfg, 'HISTORY_STATIONS', 3)
            else:
                seq_len = cfg.HISTORY_WINDOW
            self.temporal_attn = TemporalAttention(64, seq_len)
        
        # 多步预测头：使用全连接层预测多个时间步
        self.multi_step_head = nn.Sequential(
            # 先提取最后一个时间步的特征（与单步模型相同）
            # 注意：这里不使用AdaptiveAvgPool2d，而是直接取最后时间步
            nn.Flatten(start_dim=1),  # (N, 64, 12, 6) -> (N, 64*12*6) = (N, 4608)
            nn.Linear(64 * cfg.HISTORY_WINDOW * cfg.NUM_NODES, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, self.predict_steps * cfg.NUM_NODES),  # 预测所有时间步
            # 添加ReLU确保输出非负（人数不能为负）
            nn.ReLU(),
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with Gated Fusion, SE blocks, and Temporal Attention
        
        Args:
            x: (N, 2, T, V) - Channel 0: count, Channel 1: intent
        Returns:
            out: (N, predict_steps, V) - Predicted passenger counts for multiple future time steps
        """
        # Input validation
        assert x.dim() == 4, f"Expected 4D tensor (N,C,T,V), got shape {x.shape}"
        assert x.size(1) == self.in_channels, \
            f"Channel mismatch: expected {self.in_channels}, got {x.size(1)}"
        
        # Step 1: Gated Multi-Modal Fusion
        # (N, 2, T, V) -> (N, 32, T, V)
        x = self.gated_fusion(x)
        
        # Step 2-4: 特征提取（与PGA_STGCN相同）
        x = self.layer1(x)  # (N, 32, T, V) -> (N, 32, T, V)
        x = self.layer2(x)  # (N, 32, T, V) -> (N, 64, T, V)
        x = self.layer3(x)  # (N, 64, T, V) -> (N, 64, T, V)
        
        # Step 5: 应用时间注意力（如果启用）
        if self.use_temporal_attention:
            x, attn_weights = self.temporal_attn(x)  # (N, 64, T, V)
            self.last_attention_weights = attn_weights.detach().cpu()
        
        # Step 6: 多步预测头（使用所有时间步的信息）
        x = self.multi_step_head(x)  # (N, predict_steps * NUM_NODES)
        
        # 重塑为 (N, predict_steps, NUM_NODES)
        batch_size = x.size(0)
        x = x.view(batch_size, self.predict_steps, -1)  # (N, predict_steps, V)
        
        return x
    
    def load_from_single_step_model(self, single_step_model_path: str, cfg):
        """
        从单步预测模型加载特征提取层的权重
        
        Args:
            single_step_model_path: 单步模型的路径
            cfg: 配置对象
        """
        # 加载单步模型
        single_step_model = PGA_STGCN(cfg, use_temporal_attention=self.use_temporal_attention)
        if not torch.cuda.is_available():
            single_step_model.load_state_dict(torch.load(single_step_model_path, map_location=torch.device('cpu')))
        else:
            single_step_model.load_state_dict(torch.load(single_step_model_path))
        
        # 复制特征提取层的权重
        self.layer1.load_state_dict(single_step_model.layer1.state_dict())
        self.layer2.load_state_dict(single_step_model.layer2.state_dict())
        self.layer3.load_state_dict(single_step_model.layer3.state_dict())
        
        if self.use_temporal_attention:
            self.temporal_attn.load_state_dict(single_step_model.temporal_attn.state_dict())
        
        print("已从单步模型加载特征提取层权重")


# Note: STGCN wrapper class was removed as it was a duplicate of MetroNet.
# Use MetroNet directly instead.


class VanillaSTGCN(nn.Module):
    """
    Vanilla ST-GCN (Ablation Baseline)
    
    This is the same backbone as MetroNet, BUT:
    - ONLY accepts Channel 0 (Passenger Load) as input
    - Completely ignores Channel 1 (Optical Flow)
    
    This proves that the "Visual Intent (Optical Flow)" module provides actual value.
    """
    def __init__(self, cfg):
        """
        Args:
            cfg: Configuration object
        """
        super(VanillaSTGCN, self).__init__()
        self.graph = Graph(cfg.NUM_NODES)
        A = self.graph.A.to(cfg.DEVICE)
        
        # Use only Channel 0 (Passenger Load), ignore Channel 1 (Optical Flow)
        self.in_channels = 1  # Only load channel
        
        # TCN kernel size
        tcn_kernel_size = getattr(cfg, 'TCN_KERNEL_SIZE', 9)
        if hasattr(cfg, 'USE_STATION_SEQUENCE') and cfg.USE_STATION_SEQUENCE:
            tcn_kernel_size = min(tcn_kernel_size, getattr(cfg, 'HISTORY_STATIONS', 3))
        kernel_size = (tcn_kernel_size, 1)
        
        # ST-GCN Blocks (same as MetroNet but without GatedFusion)
        self.st_gcn1 = ST_GCN_Block(1, 64, A, kernel_size, stride=1, dropout=0.1, use_se=True)
        self.st_gcn2 = ST_GCN_Block(64, 64, A, kernel_size, stride=1, dropout=0.1, use_se=True)
        self.st_gcn3 = ST_GCN_Block(64, 64, A, kernel_size, stride=1, dropout=0.1, use_se=True)
        
        # Output head
        self.global_pool = nn.AdaptiveAvgPool2d(1)  # (N, 64, 1, 1)
        self.fc = nn.Linear(64, cfg.NUM_NODES)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, 2, T, 6) - Input features (but we only use Channel 0)
        Returns:
            out: (N, 6) - Predicted passenger load per carriage
        """
        # Extract only Channel 0 (Passenger Load)
        x = x[:, 0:1, :, :]  # (N, 1, T, 6)
        
        # ST-GCN Blocks
        x = self.st_gcn1(x)  # (N, 64, T, 6)
        x = self.st_gcn2(x)  # (N, 64, T, 6)
        x = self.st_gcn3(x)  # (N, 64, T, 6)
        
        # Global pooling and output
        x = self.global_pool(x)  # (N, 64, 1, 1)
        x = x.view(x.size(0), -1)  # (N, 64)
        out = self.fc(x)  # (N, 6)
        return out


class AdaptiveSTGCN(nn.Module):
    """
    Physics-Aware Adaptive ST-GCN with Uncertainty Quantification and Temporal Attention
    
    Key Innovations:
    1. Adaptive Graph Convolution: Learns dynamic spatial relationships between carriages
       instead of using fixed adjacency matrix. This allows the model to adapt to different
       passenger flow patterns (peak vs off-peak, different crowding levels).
    
    2. Temporal Attention: Learns importance weights for different time steps, allowing
       the model to focus on more relevant historical observations.
    
    3. Uncertainty Head: Outputs both mean prediction μ and log-variance s = log(σ²),
       enabling heteroscedastic uncertainty quantification. This is crucial for:
       - Identifying high-uncertainty predictions (e.g., during anomalies)
       - Providing confidence intervals for decision-making
       - Improving robustness in edge cases
    
    Architecture:
        Input (N, 3, T, V) - Channel 0: Count, Channel 1: Flow, Channel 2: Occupancy Rate
        -> GatedFusion (optional, if in_channels=2)
        -> AdaptiveST-GCN Block 1 (32->32)
        -> AdaptiveST-GCN Block 2 (32->64)
        -> AdaptiveST-GCN Block 3 (64->64)
        -> TemporalAttention (optional, learns time step importance)
        -> Uncertainty Head: Conv2d(64, 2, 1) -> (N, 2, V)
           - Channel 0: Mean prediction μ
           - Channel 1: Log-variance s = log(σ²)
    
    Physical Interpretation:
        - Adaptive adjacency matrix captures dynamic interactions:
          * Peak hours: Adjacent carriages have stronger coupling
          * Off-peak: More uniform distribution
          * Anomalies: Non-local dependencies may emerge
        - Temporal attention learns which historical time steps are more important:
          * Recent time steps may be more relevant for short-term prediction
          * Certain time steps may indicate critical transitions
        - Uncertainty reflects prediction confidence:
          * Low uncertainty: Model is confident (e.g., stable flow patterns)
          * High uncertainty: Model is uncertain (e.g., rare events, anomalies)
    """
    def __init__(self, cfg, in_channels: int = 3, use_gated_fusion: bool = False,
                 use_se: bool = True, embed_dim: int = 10, use_temporal_attention: bool = True,
                 use_uncertainty_head: bool = True):
        """
        Args:
            cfg: Configuration object
            in_channels: Input channels (default=3: Count, Flow, Occupancy Rate)
            use_gated_fusion: Whether to use GatedFusion (only if in_channels=2)
            use_se: Whether to use SE blocks
            embed_dim: Embedding dimension for adaptive graph convolution
            use_temporal_attention: Whether to use TemporalAttention after ST-GCN blocks
            use_uncertainty_head: Whether to use uncertainty estimation head (output 2 channels: μ and log(σ²))
                                  If False, only outputs mean prediction (1 channel)
        """
        super(AdaptiveSTGCN, self).__init__()
        self.num_nodes = cfg.NUM_NODES
        self.in_channels = in_channels
        self.use_temporal_attention = use_temporal_attention
        self.use_uncertainty_head = use_uncertainty_head
        
        # Input Layer: Gated Multi-Modal Fusion (only if in_channels=2)
        if use_gated_fusion and in_channels == 2:
            self.gated_fusion = GatedFusion(
                in_channels=in_channels,
                hidden_channels=32
            )
            layer1_in_channels = 32
        else:
            self.gated_fusion = nn.Identity()
            layer1_in_channels = in_channels
        
        # TCN kernel size: adapt to input sequence length
        tcn_kernel_size = getattr(cfg, 'TCN_KERNEL_SIZE', 9)
        if hasattr(cfg, 'USE_STATION_SEQUENCE') and cfg.USE_STATION_SEQUENCE:
            tcn_kernel_size = min(tcn_kernel_size, getattr(cfg, 'HISTORY_STATIONS', 3))
        kernel_size = (tcn_kernel_size, 1)
        
        # Three Adaptive ST-GCN Blocks
        self.layer1 = AdaptiveST_GCN_Block(
            layer1_in_channels, 32, self.num_nodes, 
            kernel_size=kernel_size, use_se=use_se, embed_dim=embed_dim
        )
        self.layer2 = AdaptiveST_GCN_Block(
            32, 64, self.num_nodes, 
            kernel_size=kernel_size, use_se=use_se, embed_dim=embed_dim
        )
        self.layer3 = AdaptiveST_GCN_Block(
            64, 64, self.num_nodes, 
            kernel_size=kernel_size, use_se=use_se, embed_dim=embed_dim
        )
        
        # Temporal Attention (after 3 ST-GCN blocks, before Uncertainty Head)
        if use_temporal_attention:
            history_window = getattr(cfg, 'HISTORY_WINDOW', getattr(cfg, 'TCN_KERNEL_SIZE', 9))
            self.temporal_attn = TemporalAttention(64, history_window)
        else:
            self.temporal_attn = None
        
        # Output Head: Either uncertainty head (2 channels) or simple mean head (1 channel)
        if use_uncertainty_head:
            # Uncertainty Head: Output 2 channels (μ and log(σ²))
            # Channel 0: Mean prediction μ (expected passenger count)
            # Channel 1: Log-variance s = log(σ²) (uncertainty measure)
            self.uncertainty_head = nn.Sequential(
                nn.Conv2d(64, 2, kernel_size=1),  # (N, 64, T, V) -> (N, 2, T, V)
            )
        else:
            # Simple Mean Head: Output only mean prediction (1 channel)
            self.uncertainty_head = nn.Sequential(
                nn.Conv2d(64, 1, kernel_size=1),  # (N, 64, T, V) -> (N, 1, T, V)
            )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with adaptive graph convolution and optional uncertainty quantification.
        
        Args:
            x: (N, C, T, V) - Input features
               C = 3: Channel 0 (Count), Channel 1 (Flow), Channel 2 (Occupancy Rate)
               or C = 2: Channel 0 (Count), Channel 1 (Flow)
        
        Returns:
            If use_uncertainty_head=True:
                out: (N, 2, V) - Uncertainty-aware predictions
                   Channel 0: Mean prediction μ (N, V)
                   Channel 1: Log-variance s = log(σ²) (N, V)
            If use_uncertainty_head=False:
                out: (N, V) - Mean prediction only
        """
        # Input validation
        assert x.dim() == 4, f"Expected 4D tensor (N,C,T,V), got shape {x.shape}"
        assert x.size(1) == self.in_channels, \
            f"Channel mismatch: expected {self.in_channels}, got {x.size(1)}"
        
        # Step 1: Gated Multi-Modal Fusion (if enabled)
        x = self.gated_fusion(x)  # (N, C, T, V) -> (N, 32, T, V) or identity
        
        # Step 2-4: Adaptive ST-GCN Blocks
        x = self.layer1(x)  # (N, 32, T, V) -> (N, 32, T, V)
        x = self.layer2(x)  # (N, 32, T, V) -> (N, 64, T, V)
        x = self.layer3(x)  # (N, 64, T, V) -> (N, 64, T, V)
        
        # Step 5: Temporal Attention (if enabled)
        if self.use_temporal_attention and self.temporal_attn is not None:
            x, attn_weights = self.temporal_attn(x)  # (N, 64, T, V) -> (N, 64, T, V)
            # Store attention weights for visualization (optional)
            self.last_attention_weights = attn_weights.detach().cpu()
        
        # Step 6: Output Head
        x = self.uncertainty_head(x)  # (N, 64, T, V) -> (N, C_out, T, V) where C_out=2 or 1
        
        # Take the last time step
        x = x[:, :, -1, :]  # (N, C_out, V) where C_out=2 or 1
        
        # If uncertainty head is disabled, squeeze the channel dimension
        if not self.use_uncertainty_head:
            x = x.squeeze(1)  # (N, V)
        
        return x
    
    def predict_mean(self, x: torch.Tensor) -> torch.Tensor:
        """
        Convenience method to extract only the mean prediction.
        
        Args:
            x: (N, C, T, V) - Input features
        
        Returns:
            mu: (N, V) - Mean prediction
        """
        out = self.forward(x)  # (N, 2, V) or (N, V)
        if self.use_uncertainty_head:
            return out[:, 0, :]  # (N, V) - Mean prediction (Channel 0)
        else:
            return out  # (N, V) - Already mean prediction
    
    def predict_uncertainty(self, x: torch.Tensor) -> torch.Tensor:
        """
        Convenience method to extract uncertainty (standard deviation).
        
        Args:
            x: (N, C, T, V) - Input features
        
        Returns:
            sigma: (N, V) - Standard deviation (exp(0.5 * log(σ²)))
                   Returns zeros if use_uncertainty_head=False
        """
        if not self.use_uncertainty_head:
            # Return zeros if uncertainty head is disabled
            out = self.forward(x)  # (N, V)
            return torch.zeros_like(out)
        
        out = self.forward(x)  # (N, 2, V)
        log_var = out[:, 1, :]  # (N, V) - Log-variance s = log(σ²)
        sigma = torch.exp(0.5 * log_var)  # (N, V) - Standard deviation σ
        return sigma