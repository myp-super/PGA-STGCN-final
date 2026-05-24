# models/baselines/graph_wavenet.py
"""
Graph WaveNet Baseline Model

This module implements a simplified but effective Graph WaveNet model as a strong baseline
for comparing against the proposed MetroNet model.

Key Features:
    - Adaptive Adjacency Matrix: Uses learnable node embeddings (E1, E2) to generate
      a soft graph structure, contrasting with fixed physical topology.
    - Dilated Causal Convolutions: For temporal modeling
    - Graph Convolutions: For spatial modeling
    - Spatio-Temporal Blocks: Combines both spatial and temporal operations

Parameter Complexity:
    - Graph Parameters: O(N^2) for adaptive adjacency matrix
      (N nodes × embedding_dim for E1, E2, generating N×N soft adjacency)
    - This contrasts with fixed graph convolution which uses O(N) parameters
      (only edge weights, not full adjacency matrix)

Reference:
    Wu, Z., Pan, S., Chen, F., Long, G., Zhang, C., & Yu, P. S. (2019).
    Graph WaveNet for Deep Spatial-Temporal Graph Modeling.
    IJCAI 2019.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class AdaptiveGraphConv(nn.Module):
    """
    Adaptive Graph Convolution Layer with Learnable Adjacency Matrix
    
    This layer learns a soft adjacency matrix using node embeddings:
        A_adaptive = softmax(ReLU(E1 @ E2^T))
    
    where E1, E2 are learnable node embeddings.
    
    Parameter Complexity: O(N^2)
        - E1: (N, embed_dim) → N × embed_dim parameters
        - E2: (embed_dim, N) → embed_dim × N parameters
        - Total: ~2 × N × embed_dim parameters
        - For N=6, embed_dim=10: ~120 parameters
        - But generates N×N=36 adjacency values (soft graph structure)
    
    Contrast with Fixed Graph Convolution (O(N)):
        - Fixed adjacency: Only stores edge weights (sparse, ~N edges)
        - No learnable parameters for graph structure
        - Total: O(N) parameters
    """
    
    def __init__(self, in_channels: int, out_channels: int, num_nodes: int, 
                 embed_dim: int = 10, dropout: float = 0.3):
        """
        Args:
            in_channels: Input feature channels
            out_channels: Output feature channels
            num_nodes: Number of nodes (carriages), N=6
            embed_dim: Embedding dimension for adaptive adjacency (default: 10)
            dropout: Dropout rate
        """
        super(AdaptiveGraphConv, self).__init__()
        self.num_nodes = num_nodes
        self.embed_dim = embed_dim
        
        # Learnable node embeddings for adaptive adjacency matrix
        # E1: (N, embed_dim) - Source node embeddings
        # E2: (embed_dim, N) - Target node embeddings
        # Their product gives (N, N) adaptive adjacency matrix
        self.nodevec1 = nn.Parameter(torch.randn(num_nodes, embed_dim))
        self.nodevec2 = nn.Parameter(torch.randn(embed_dim, num_nodes))
        
        # Feature transformation (1×1 convolution)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Initialize embeddings with small values for stability
        nn.init.normal_(self.nodevec1, std=0.1)
        nn.init.normal_(self.nodevec2, std=0.1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with adaptive adjacency matrix.
        
        Args:
            x: (N, C_in, T, V) - Input features
               N: batch size
               C_in: input channels
               T: time steps
               V: number of nodes (carriages)
        
        Returns:
            out: (N, C_out, T, V) - Output features
        """
        # Compute adaptive adjacency matrix
        # A_adaptive = softmax(ReLU(E1 @ E2))
        # Shape: (N_nodes, N_nodes)
        adaptive_adj = torch.mm(self.nodevec1, self.nodevec2)  # (N, N)
        adaptive_adj = F.relu(adaptive_adj)  # Ensure non-negative weights
        adaptive_adj = F.softmax(adaptive_adj, dim=1)  # Normalize rows
        
        # Graph convolution: spatial aggregation using adaptive adjacency
        # x_spatial[n,c,t,v] = sum_w(A_adaptive[v,w] * x[n,c,t,w])
        x_spatial = torch.einsum('vw,nctw->nctv', adaptive_adj, x)
        
        # Feature transformation
        out = self.conv(x_spatial)
        out = self.dropout(out)
        
        return out


class DilatedCausalConv1d(nn.Module):
    """
    Dilated Causal Convolution for Temporal Modeling
    
    Uses dilated convolutions to capture long-range temporal dependencies
    while maintaining causality (no future information leakage).
    """
    
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 2, 
                 dilation: int = 1, dropout: float = 0.3):
        """
        Args:
            in_channels: Input channels
            out_channels: Output channels
            kernel_size: Convolution kernel size (default: 2)
            dilation: Dilation rate (default: 1)
            dropout: Dropout rate
        """
        super(DilatedCausalConv1d, self).__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        
        # Causal padding: (kernel_size - 1) * dilation
        padding = (kernel_size - 1) * dilation
        
        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            padding=padding, dilation=dilation
        )
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, C, T, V) - Input features
        Returns:
            out: (N, C_out, T, V) - Output features
        """
        N, C, T, V = x.shape
        
        # Reshape for 1D convolution: (N, C, T, V) -> (N*V, C, T)
        x = x.permute(0, 3, 1, 2).contiguous()  # (N, V, C, T)
        x = x.view(N * V, C, T)  # (N*V, C, T)
        
        # Dilated causal convolution
        x = self.conv(x)  # (N*V, C_out, T)
        
        # Remove extra padding from the end (causal padding adds to the beginning)
        if x.size(2) > T:
            x = x[:, :, :T]
        
        # Reshape back: (N*V, C_out, T) -> (N, C_out, T, V)
        x = x.view(N, V, -1, T)  # (N, V, C_out, T)
        x = x.permute(0, 2, 3, 1).contiguous()  # (N, C_out, T, V)
        
        x = self.dropout(x)
        return x


class SpatioTemporalBlock(nn.Module):
    """
    Spatio-Temporal Block combining Graph Convolution and Temporal Convolution
    
    Architecture:
        Input -> Temporal Conv -> Graph Conv -> Residual -> Output
    """
    
    def __init__(self, in_channels: int, out_channels: int, num_nodes: int,
                 kernel_size: int = 2, dilation: int = 1, embed_dim: int = 10,
                 dropout: float = 0.3):
        """
        Args:
            in_channels: Input channels
            out_channels: Output channels
            num_nodes: Number of nodes
            kernel_size: Temporal convolution kernel size
            dilation: Dilation rate for temporal convolution
            embed_dim: Embedding dimension for adaptive adjacency
            dropout: Dropout rate
        """
        super(SpatioTemporalBlock, self).__init__()
        
        # Temporal convolution (dilated causal)
        self.temporal_conv = DilatedCausalConv1d(
            in_channels, out_channels, kernel_size, dilation, dropout
        )
        
        # Graph convolution (adaptive)
        self.graph_conv = AdaptiveGraphConv(
            out_channels, out_channels, num_nodes, embed_dim, dropout
        )
        
        # Residual connection (if channel dimensions match)
        self.residual = None
        if in_channels != out_channels:
            self.residual = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        
        self.relu = nn.ReLU()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, C_in, T, V) - Input features
        Returns:
            out: (N, C_out, T, V) - Output features
        """
        # Temporal convolution
        x_temporal = self.temporal_conv(x)  # (N, C_out, T, V)
        
        # Graph convolution
        x_spatial = self.graph_conv(x_temporal)  # (N, C_out, T, V)
        
        # Residual connection
        if self.residual is not None:
            x_residual = self.residual(x)  # (N, C_out, T, V)
        else:
            x_residual = x
        
        # Add residual and apply activation
        out = self.relu(x_spatial + x_residual)
        
        return out


class GraphWaveNet_Baseline(nn.Module):
    """
    Graph WaveNet Baseline Model
    
    A simplified but effective implementation of Graph WaveNet for metro passenger
    flow prediction. This model serves as a strong baseline to compare against the
    proposed MetroNet model.
    
    Architecture:
        Input (N, 2, T, V)
        -> Input Projection (2 -> 32)
        -> Spatio-Temporal Block 1 (dilation=1)
        -> Spatio-Temporal Block 2 (dilation=2)
        -> Spatio-Temporal Block 3 (dilation=4)
        -> Output Head (N, V)
    
    Key Differences from MetroNet:
        1. Adaptive Adjacency Matrix (O(N^2) parameters)
           vs Fixed Physical Topology (O(N) parameters)
        2. Dilated Causal Convolutions for temporal modeling
           vs TCN with fixed kernel size
        3. No Gated Fusion or SE Blocks (simpler architecture)
    
    Parameter Complexity Analysis:
        - Adaptive Graph: O(N^2) = 2 × N × embed_dim ≈ 120 params (for N=6, embed_dim=10)
        - Fixed Graph: O(N) = number of edges ≈ 10 params (for chain graph with N=6)
        - This demonstrates the parameter efficiency of fixed topology approach
    """
    
    def __init__(self, cfg, num_layers: int = 3, hidden_channels: int = 32,
                 embed_dim: int = 10, dropout: float = 0.3):
        """
        Args:
            cfg: Configuration object
            num_layers: Number of spatio-temporal blocks (default: 3)
            hidden_channels: Hidden channel dimension (default: 32)
            embed_dim: Embedding dimension for adaptive adjacency (default: 10)
            dropout: Dropout rate (default: 0.3)
        """
        super(GraphWaveNet_Baseline, self).__init__()
        
        self.num_nodes = cfg.NUM_NODES
        self.in_channels = cfg.IN_CHANNELS
        
        # Input projection: (2 channels -> hidden_channels)
        self.input_proj = nn.Conv2d(
            self.in_channels, hidden_channels, kernel_size=1
        )
        
        # Spatio-temporal blocks with increasing dilation rates
        # Dilation: [1, 2, 4] for capturing multi-scale temporal patterns
        self.st_blocks = nn.ModuleList()
        for i in range(num_layers):
            dilation = 2 ** i  # 1, 2, 4, ...
            self.st_blocks.append(
                SpatioTemporalBlock(
                    hidden_channels, hidden_channels, self.num_nodes,
                    kernel_size=2, dilation=dilation, embed_dim=embed_dim,
                    dropout=dropout
                )
            )
        
        # Output head: predict passenger load for each carriage
        self.output_head = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv2d(hidden_channels, 1, kernel_size=1),  # (N, 1, T, V)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: (N, 2, T, V) - Input features
               N: batch size
               2: channels (Load, Optical Flow)
               T: time steps (history stations)
               V: number of nodes (carriages, V=6)
        
        Returns:
            out: (N, V) - Predicted passenger load for each carriage
        """
        # Input validation
        assert x.dim() == 4, f"Expected 4D tensor (N,C,T,V), got shape {x.shape}"
        assert x.size(1) == self.in_channels, \
            f"Channel mismatch: expected {self.in_channels}, got {x.size(1)}"
        assert x.size(3) == self.num_nodes, \
            f"Node mismatch: expected {self.num_nodes}, got {x.size(3)}"
        
        # Input projection: (N, 2, T, V) -> (N, hidden_channels, T, V)
        x = self.input_proj(x)
        
        # Spatio-temporal blocks
        for st_block in self.st_blocks:
            x = st_block(x)  # (N, hidden_channels, T, V)
        
        # Output head: (N, hidden_channels, T, V) -> (N, 1, T, V)
        x = self.output_head(x)
        
        # Take the last time step: (N, 1, T, V) -> (N, 1, V)
        x = x[:, :, -1, :]  # (N, 1, V)
        
        # Squeeze channel dimension: (N, 1, V) -> (N, V)
        x = x.squeeze(1)  # (N, V)
        
        return x
    
    def get_adaptive_adjacency(self) -> torch.Tensor:
        """
        Get the learned adaptive adjacency matrix.
        
        Returns:
            adaptive_adj: (V, V) - Learned soft adjacency matrix
        """
        # Get adaptive adjacency from the first graph conv layer
        first_graph_conv = self.st_blocks[0].graph_conv
        adaptive_adj = torch.mm(first_graph_conv.nodevec1, first_graph_conv.nodevec2)
        adaptive_adj = F.relu(adaptive_adj)
        adaptive_adj = F.softmax(adaptive_adj, dim=1)
        return adaptive_adj.detach().cpu()

