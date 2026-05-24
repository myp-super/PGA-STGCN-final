# models/tgcn.py
"""
Temporal Graph Convolutional Network (T-GCN) Baseline

Standard TGCN Architecture:
    - Spatial: Graph Convolution (GCN) aggregates neighbor information
    - Temporal: GRU captures temporal dependencies
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.graph import Graph


class GraphConv(nn.Module):
    """
    Graph Convolutional Layer
    """
    def __init__(self, in_channels: int, out_channels: int, A: torch.Tensor):
        super(GraphConv, self).__init__()
        self.register_buffer('A', A)  # Register as buffer to move with model
        self.W = nn.Conv2d(in_channels, out_channels, kernel_size=1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, C, T, V) - Input features
        Returns:
            out: (N, C_out, T, V) - Output features
        """
        # Spatial aggregation: x_spatial[n,c,t,v] = sum_w(A[v,w] * x[n,c,t,w])
        x_spatial = torch.einsum('vw,nctw->nctv', self.A, x)
        # Feature transformation
        return self.W(x_spatial)


class TGCN(nn.Module):
    """
    Temporal Graph Convolutional Network (T-GCN)
    
    Architecture:
        Input (N, 2, T, 6)
        -> Graph Convolution (spatial): (N, 2, T, 6) -> (N, hidden_dim, T, 6)
        -> Reshape: (N, hidden_dim, T, 6) -> (N*6, T, hidden_dim)
        -> GRU (temporal): (N*6, T, hidden_dim) -> (N*6, hidden_dim)
        -> Output: (N, 6)
    """
    
    def __init__(self, cfg, hidden_dim: int = 64):
        """
        Args:
            cfg: Configuration object (must have NUM_NODES, IN_CHANNELS)
            hidden_dim: Hidden dimension for GRU
        """
        super(TGCN, self).__init__()
        self.graph = Graph(cfg.NUM_NODES)
        self.register_buffer('A', self.graph.A)
        
        self.in_channels = cfg.IN_CHANNELS
        self.num_nodes = cfg.NUM_NODES
        self.hidden_dim = hidden_dim
        
        # Graph Convolution Layer (spatial aggregation)
        self.gcn = GraphConv(self.in_channels, hidden_dim, self.A)
        
        # GRU for temporal modeling (per node)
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
            x: (N, 2, T, 6) - Input features
        Returns:
            out: (N, 6) - Predicted passenger load per carriage
        """
        N, C, T, V = x.shape
        assert C == self.in_channels, f"Expected {self.in_channels} channels, got {C}"
        assert V == self.num_nodes, f"Expected {self.num_nodes} nodes, got {V}"
        
        # Step 1: Graph Convolution (spatial aggregation)
        # (N, 2, T, 6) -> (N, hidden_dim, T, 6)
        x_gcn = self.gcn(x)
        
        # Step 2: Reshape for temporal processing
        # (N, hidden_dim, T, 6) -> (N, T, 6, hidden_dim)
        x_gcn = x_gcn.permute(0, 2, 3, 1).contiguous()  # (N, T, V, hidden_dim)
        
        # Step 3: Process each node's temporal sequence through GRU
        # Reshape: (N, T, 6, hidden_dim) -> (N*6, T, hidden_dim)
        x_seq = x_gcn.view(N * V, T, self.hidden_dim)  # (N*V, T, hidden_dim)
        
        # GRU: (N*6, T, hidden_dim) -> (N*6, hidden_dim)
        _, h_n = self.gru(x_seq)  # h_n: (num_layers, N*V, hidden_dim)
        h_n = h_n[-1]  # Take last layer: (N*V, hidden_dim)
        
        # Step 4: Output projection
        out = self.fc(h_n)  # (N*V, 1)
        out = out.view(N, V)  # (N, 6)
        
        return out

