# models/baselines.py
"""
Baseline Models for Comparative Evaluation

This module implements industry-standard spatio-temporal models
to serve as baselines for evaluating DeepMetro-Flow.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple
from utils.graph import Graph


class GraphConv(nn.Module):
    """
    Graph Convolutional Layer
    
    Implements: H' = A H W (equivalent to stgcn.py's einsum implementation)
    Uses the same approach as stgcn.py for consistency.
    """
    def __init__(self, in_channels: int, out_channels: int, A: torch.Tensor):
        super(GraphConv, self).__init__()
        self.register_buffer('A', A)  # Register as buffer to move with model
        # Use Conv2d for feature transformation (same as stgcn.py)
        self.W = nn.Conv2d(in_channels, out_channels, kernel_size=1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, C, T, V) - Input features
        Returns:
            out: (N, C_out, T, V) - Output features
        """
        # Use einsum for spatial aggregation (same as stgcn.py)
        # x_spatial[n,c,t,v] = sum_w(A[v,w] * x[n,c,t,w])
        x_spatial = torch.einsum('vw,nctw->nctv', self.A, x)
        # Feature transformation
        return self.W(x_spatial)


class GraphAttentionLayer(nn.Module):
    """
    Graph Attention Network (GAT) Layer
    
    Standard GAT implementation with proper attention mechanism.
    Computes attention scores between nodes and aggregates neighbor information.
    """
    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.1, alpha: float = 0.2):
        super(GraphAttentionLayer, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.dropout = dropout
        self.alpha = alpha
        
        # Linear transformation for node features
        self.W = nn.Linear(in_channels, out_channels, bias=False)
        
        # Attention mechanism: a^T [Wh_i || Wh_j]
        self.a = nn.Parameter(torch.empty(size=(2 * out_channels, 1)))
        self.reset_parameters()
        
        self.leaky_relu = nn.LeakyReLU(alpha)
    
    def reset_parameters(self):
        nn.init.xavier_uniform_(self.W.weight)
        nn.init.xavier_uniform_(self.a)
    
    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, T, V, C_in) - Input features
            adj: (V, V) - Adjacency matrix
        Returns:
            out: (N, T, V, C_out) - Output features
        """
        N, T, V, C_in = x.shape
        
        # Linear transformation: Wh
        h = self.W(x)  # (N, T, V, C_out)
        
        # Compute attention scores for all node pairs
        # Standard GAT: e_ij = LeakyReLU(a^T [Wh_i || Wh_j])
        # More efficient computation using broadcasting
        h_i = h.unsqueeze(3).expand(N, T, V, V, self.out_channels)  # (N, T, V, V, C_out)
        h_j = h.unsqueeze(2).expand(N, T, V, V, self.out_channels)  # (N, T, V, V, C_out)
        
        # Concatenate: [Wh_i || Wh_j]
        h_concat = torch.cat([h_i, h_j], dim=-1)  # (N, T, V, V, 2*C_out)
        
        # Compute attention scores: e_ij = a^T [Wh_i || Wh_j]
        e = self.leaky_relu(torch.matmul(h_concat, self.a).squeeze(-1))  # (N, T, V, V)
        
        # Mask with adjacency matrix (only attend to neighbors)
        adj_mask = adj.unsqueeze(0).unsqueeze(0)  # (1, 1, V, V)
        e = torch.where(adj_mask > 0, e, torch.tensor(-9e15, dtype=e.dtype, device=e.device))
        
        # Softmax to get attention weights
        attention = F.softmax(e, dim=-1)  # (N, T, V, V)
        attention = F.dropout(attention, self.dropout, training=self.training)
        
        # Aggregate: h'_i = sum_j(alpha_ij * Wh_j)
        h_prime = torch.matmul(attention, h)  # (N, T, V, C_out)
        
        return h_prime


class TGCN(nn.Module):
    """
    Temporal Graph Convolutional Network (T-GCN)
    
    Standard TGCN Architecture:
        - Spatial: Graph Convolution (GCN) aggregates neighbor information
        - Temporal: GRU captures temporal dependencies
        - Each node processes its temporal sequence independently (standard TGCN approach)
    
    Input: (N, C, T, V)
    Output: (N, V)
    """
    def __init__(self, cfg, hidden_dim: int = 64):
        super(TGCN, self).__init__()
        self.graph = Graph(cfg.NUM_NODES)
        self.register_buffer('A', self.graph.A)
        
        self.in_channels = cfg.IN_CHANNELS
        self.hidden_dim = hidden_dim
        
        # Graph Convolution Layer (spatial aggregation)
        self.gcn = GraphConv(self.in_channels, hidden_dim, self.A)
        
        # GRU for temporal modeling (per node)
        # Standard TGCN: each node processes its temporal sequence
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=0.1
        )
        
        # Output projection
        self.fc = nn.Linear(hidden_dim, 1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, C, T, V) - Input features
        Returns:
            out: (N, V) - Predicted passenger load per carriage
        """
        N, C, T, V = x.shape
        
        # Step 1: Graph Convolution (spatial aggregation)
        # (N, C, T, V) -> (N, hidden_dim, T, V)
        x_gcn = self.gcn(x)
        
        # Step 2: Reshape for temporal processing
        # (N, hidden_dim, T, V) -> (N, T, V, hidden_dim)
        x_gcn = x_gcn.permute(0, 2, 3, 1).contiguous()  # (N, T, V, hidden_dim)
        
        # Step 3: Process each node's temporal sequence through GRU
        # Reshape: (N, T, V, hidden_dim) -> (N*V, T, hidden_dim)
        x_seq = x_gcn.view(N * V, T, self.hidden_dim)  # (N*V, T, hidden_dim)
        
        # GRU: (N*V, T, hidden_dim) -> (N*V, hidden_dim)
        _, h_n = self.gru(x_seq)  # h_n: (num_layers, N*V, hidden_dim)
        h_n = h_n[-1]  # Take last layer: (N*V, hidden_dim)
        
        # Step 4: Output projection
        out = self.fc(h_n)  # (N*V, 1)
        out = out.view(N, V)  # (N, V)
        
        return out


class GAT_LSTM(nn.Module):
    """
    Graph Attention Network + LSTM
    
    Architecture:
        - Spatial: Graph Attention Layer to compute dynamic spatial correlations
        - Temporal: LSTM to capture temporal dependencies
    
    Input: (N, C, T, V)
    Output: (N, V)
    """
    def __init__(self, cfg, hidden_dim: int = 64, num_heads: int = 4):
        super(GAT_LSTM, self).__init__()
        self.graph = Graph(cfg.NUM_NODES)
        self.register_buffer('A', self.graph.A)  # Register as buffer to move with model
        
        self.in_channels = cfg.IN_CHANNELS
        self.hidden_dim = hidden_dim
        
        # Graph Attention Layer
        self.gat = GraphAttentionLayer(self.in_channels, hidden_dim, dropout=0.1)
        
        # LSTM for temporal modeling
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=0.1
        )
        
        # Output projection
        self.fc = nn.Linear(hidden_dim, 1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, C, T, V) - Input features
        Returns:
            out: (N, V) - Predicted passenger load per carriage
        """
        N, C, T, V = x.shape
        
        # Reshape for GAT: (N, C, T, V) -> (N, T, V, C)
        x = x.permute(0, 2, 3, 1).contiguous()  # (N, T, V, C)
        
        # Graph Attention: (N, T, V, C) -> (N, T, V, hidden_dim)
        x = self.gat(x, self.A)
        
        # Process each node through LSTM
        # Reshape to (N*V, T, hidden_dim)
        x = x.view(N * V, T, -1)
        
        # LSTM: (N*V, T, hidden_dim) -> (N*V, hidden_dim)
        _, (h_n, _) = self.lstm(x)  # h_n: (num_layers, N*V, hidden_dim)
        h_n = h_n[-1]  # Take last layer: (N*V, hidden_dim)
        
        # Output projection: (N*V, hidden_dim) -> (N*V, 1)
        out = self.fc(h_n)  # (N*V, 1)
        
        # Reshape back: (N*V, 1) -> (N, V)
        out = out.view(N, V)
        
        return out


class VanillaSTGCN(nn.Module):
    """
    Vanilla ST-GCN (Ablation Baseline)
    
    This is the same backbone as MetroNet, BUT:
    - ONLY accepts Channel 0 (Passenger Load) as input
    - Completely ignores Channel 1 (Optical Flow)
    
    This proves that the "Visual Intent (Optical Flow)" module provides actual value.
    """
    def __init__(self, cfg):
        super(VanillaSTGCN, self).__init__()
        # Import here to avoid circular imports
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).parent.parent))
        from models.stgcn import ST_GCN_Block
        
        self.graph = Graph(cfg.NUM_NODES)
        self.register_buffer('A', self.graph.A)  # Register as buffer to move with model
        
        # Use only Channel 0 (Passenger Load), ignore Channel 1 (Optical Flow)
        self.in_channels = 1  # Only load channel
        
        # TCN kernel size
        tcn_kernel_size = getattr(cfg, 'TCN_KERNEL_SIZE', 9)
        if hasattr(cfg, 'USE_STATION_SEQUENCE') and cfg.USE_STATION_SEQUENCE:
            tcn_kernel_size = min(tcn_kernel_size, getattr(cfg, 'HISTORY_STATIONS', 3))
        kernel_size = (tcn_kernel_size, 1)
        
        # ST-GCN Blocks (same as MetroNet but without GatedFusion)
        # Note: A will be moved to device when model is moved
        self.st_gcn1 = ST_GCN_Block(1, 64, self.A, kernel_size, stride=1, dropout=0.1, use_se=True)
        self.st_gcn2 = ST_GCN_Block(64, 64, self.A, kernel_size, stride=1, dropout=0.1, use_se=True)
        self.st_gcn3 = ST_GCN_Block(64, 64, self.A, kernel_size, stride=1, dropout=0.1, use_se=True)
        
        # Output head
        self.global_pool = nn.AdaptiveAvgPool2d(1)  # (N, 64, 1, 1)
        self.fc = nn.Linear(64, cfg.NUM_NODES)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, 2, T, V) - Input features (but we only use Channel 0)
        Returns:
            out: (N, V) - Predicted passenger load per carriage
        """
        # Extract only Channel 0 (Passenger Load)
        x = x[:, 0:1, :, :]  # (N, 1, T, V)
        
        # ST-GCN Blocks
        x = self.st_gcn1(x)  # (N, 64, T, V)
        x = self.st_gcn2(x)  # (N, 64, T, V)
        x = self.st_gcn3(x)  # (N, 64, T, V)
        
        # Global pooling and output
        x = self.global_pool(x)  # (N, 64, 1, 1)
        x = x.view(x.size(0), -1)  # (N, 64)
        out = self.fc(x)  # (N, V)
        
        return out


class SimpleLSTM(nn.Module):
    """
    Simple LSTM Baseline (No Graph Structure)
    
    A simple LSTM that processes each carriage independently,
    without any spatial modeling. This serves as a minimal baseline.
    """
    def __init__(self, cfg, hidden_dim: int = 64):
        super(SimpleLSTM, self).__init__()
        self.in_channels = cfg.IN_CHANNELS
        
        # LSTM
        self.lstm = nn.LSTM(
            input_size=self.in_channels,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=0.1
        )
        
        # Output projection
        self.fc = nn.Linear(hidden_dim, 1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, C, T, V) - Input features
        Returns:
            out: (N, V) - Predicted passenger load per carriage
        """
        N, C, T, V = x.shape
        
        # Reshape: (N, C, T, V) -> (N*V, T, C)
        x = x.permute(0, 3, 2, 1).contiguous()  # (N, V, T, C)
        x = x.view(N * V, T, C)  # (N*V, T, C)
        
        # LSTM: (N*V, T, C) -> (N*V, hidden_dim)
        _, (h_n, _) = self.lstm(x)  # h_n: (num_layers, N*V, hidden_dim)
        h_n = h_n[-1]  # Take last layer: (N*V, hidden_dim)
        
        # Output projection: (N*V, hidden_dim) -> (N*V, 1)
        out = self.fc(h_n)  # (N*V, 1)
        
        # Reshape back: (N*V, 1) -> (N, V)
        out = out.view(N, V)
        
        return out

