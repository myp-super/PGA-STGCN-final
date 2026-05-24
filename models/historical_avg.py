# models/historical_avg.py
"""
Historical Average (HA) Baseline

A non-trainable baseline that predicts the average of historical load values.
This serves as a simple baseline for comparison.
"""

import torch
import torch.nn as nn


class HistoricalAvg(nn.Module):
    """
    Historical Average Baseline
    
    Predicts the average load across historical time steps.
    This is a non-trainable baseline for comparison.
    
    Architecture:
        Input (N, 2, T, 6)
        -> Extract Channel 0 (Load): (N, T, 6)
        -> Average over time: (N, 6)
        -> Output: (N, 6)
    """
    
    def __init__(self, cfg):
        """
        Args:
            cfg: Configuration object (not used, but kept for interface consistency)
        """
        super(HistoricalAvg, self).__init__()
        # This is a non-trainable baseline
        for param in self.parameters():
            param.requires_grad = False
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, 2, T, 6) - Input features
        Returns:
            out: (N, 6) - Predicted passenger load per carriage (average of historical load)
        """
        # Extract Channel 0 (Passenger Load)
        # (N, 2, T, 6) -> (N, T, 6)
        load = x[:, 0, :, :]  # (N, T, 6)
        
        # Average over time dimension
        # (N, T, 6) -> (N, 6)
        out = load.mean(dim=1)  # Average over time steps
        
        return out

