# models/lstm.py
"""
Pure LSTM Baseline Model

A simple LSTM that processes spatial and channel dimensions by flattening,
then uses LSTM for temporal modeling.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LSTM(nn.Module):
    """
    Pure LSTM Baseline
    
    Architecture:
        Input (N, 2, T, 6)
        -> Flatten spatial/channel dims: (N, T, 2*6) = (N, T, 12)
        -> LSTM: (N, T, 12) -> (N, hidden_dim)
        -> Output: (N, 6)
    """
    
    def __init__(self, cfg, hidden_dim: int = 64, num_layers: int = 2):
        """
        Args:
            cfg: Configuration object (must have NUM_NODES, IN_CHANNELS)
            hidden_dim: Hidden dimension for LSTM
            num_layers: Number of LSTM layers
        """
        super(LSTM, self).__init__()
        self.in_channels = cfg.IN_CHANNELS
        self.num_nodes = cfg.NUM_NODES
        self.hidden_dim = hidden_dim
        
        # Flatten spatial and channel dimensions
        # Input: (N, 2, T, 6) -> (N, T, 2*6) = (N, T, 12)
        input_size = self.in_channels * self.num_nodes
        
        # LSTM for temporal modeling
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.1 if num_layers > 1 else 0
        )
        
        # Output projection: (hidden_dim) -> (num_nodes)
        self.fc = nn.Linear(hidden_dim, self.num_nodes)
    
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
        
        # Flatten spatial and channel dimensions
        # (N, 2, T, 6) -> (N, T, 2*6) = (N, T, 12)
        x = x.permute(0, 2, 1, 3).contiguous()  # (N, T, C, V)
        x = x.view(N, T, -1)  # (N, T, C*V)
        
        # LSTM: (N, T, 12) -> (N, hidden_dim)
        _, (h_n, _) = self.lstm(x)  # h_n: (num_layers, N, hidden_dim)
        h_n = h_n[-1]  # Take last layer: (N, hidden_dim)
        
        # Output projection: (N, hidden_dim) -> (N, 6)
        out = self.fc(h_n)  # (N, 6)
        
        return out

