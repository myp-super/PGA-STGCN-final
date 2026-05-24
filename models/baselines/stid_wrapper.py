"""
STID Baseline Wrapper

This module provides a wrapper for the STID (Spatial-Temporal Identity) model
to integrate it into the metro passenger flow prediction pipeline.

STID Paper: https://arxiv.org/abs/2208.05233
Original Code: https://github.com/zezhishao/STID
"""

import sys
import os
from pathlib import Path

# Add STID to path
stid_path = Path(__file__).parent.parent.parent / 'STID-master'
if stid_path.exists():
    sys.path.insert(0, str(stid_path))

import torch
import torch.nn as nn
from typing import Optional

try:
    from stid.arch.stid_arch import STID
except ImportError:
    raise ImportError(
        "STID model not found. Please ensure STID-master directory is in the project root.\n"
        "Expected path: <project_root>/STID-master/stid/arch/stid_arch.py"
    )


class STID_Baseline(nn.Module):
    """
    STID Baseline Wrapper for Metro Passenger Flow Prediction
    
    This wrapper adapts the STID model to work with the metro dataset:
    - Input: (Batch, History_Len, Num_Nodes, Channels)
    - Output: (Batch, Num_Nodes) for single-step prediction
    
    The wrapper handles:
    1. Dimension transformations (STID expects specific input format)
    2. Temporal embeddings (disabled for simplicity)
    3. Output shape conversion
    """
    
    def __init__(
        self,
        num_nodes: int = 6,
        input_dim: int = 2,
        history_len: int = 3,
        output_len: int = 1,
        embed_dim: int = 32,
        num_layer: int = 2,
        node_dim: int = 16,
        if_node_embedding: bool = True,
        if_time_in_day: bool = False,  # Disable temporal embeddings for simplicity
        if_day_in_week: bool = False,   # Disable temporal embeddings for simplicity
    ):
        """
        Initialize STID Baseline
        
        Args:
            num_nodes: Number of nodes (carriages), default=6
            input_dim: Number of input channels, default=2 (count + flow)
            history_len: Length of input sequence, default=3
            output_len: Length of output sequence, default=1 (single-step)
            embed_dim: Embedding dimension, default=32
            num_layer: Number of MLP layers, default=2
            node_dim: Node embedding dimension, default=16
            if_node_embedding: Whether to use spatial (node) embeddings, default=True
            if_time_in_day: Whether to use time-in-day embeddings, default=False
            if_day_in_week: Whether to use day-in-week embeddings, default=False
        """
        super(STID_Baseline, self).__init__()
        
        self.num_nodes = num_nodes
        self.input_dim = input_dim
        self.history_len = history_len
        self.output_len = output_len
        
        # STID model arguments
        model_args = {
            "num_nodes": num_nodes,
            "node_dim": node_dim,
            "input_len": history_len,
            "input_dim": input_dim,
            "embed_dim": embed_dim,
            "output_len": output_len,
            "num_layer": num_layer,
            "temp_dim_tid": 16,  # Not used if if_time_in_day=False
            "temp_dim_diw": 16,  # Not used if if_day_in_week=False
            "time_of_day_size": 288,  # Not used if if_time_in_day=False
            "day_of_week_size": 7,    # Not used if if_day_in_week=False
            "if_T_i_D": if_time_in_day,
            "if_D_i_W": if_day_in_week,
            "if_node": if_node_embedding,
        }
        
        # Initialize STID model
        self.stid_model = STID(**model_args)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input tensor with shape (Batch, History_Len, Num_Nodes, Channels)
               or (Batch, Channels, History_Len, Num_Nodes) - will auto-detect
        
        Returns:
            Output tensor with shape (Batch, Num_Nodes) for single-step prediction
        """
        # Handle different input formats
        if x.dim() == 4:
            if x.shape[1] == self.input_dim:
                # Input is (B, C, T, N) - need to permute to (B, T, N, C)
                x = x.permute(0, 2, 3, 1).contiguous()
            # Now x should be (B, T, N, C)
            batch_size, seq_len, num_nodes, channels = x.shape
        else:
            raise ValueError(f"Expected 4D tensor, got shape {x.shape}")
        
        # STID expects history_data with shape [B, L, N, C]
        # For temporal embeddings, STID expects additional channels, but we disable them
        # So we just pass the input data as-is
        
        # Create dummy future_data (STID requires it but doesn't use it in forward)
        future_data = torch.zeros(
            batch_size, self.output_len, num_nodes, 1,
            device=x.device, dtype=x.dtype
        )
        
        # STID forward pass
        # Note: STID's forward signature is:
        # forward(history_data, future_data, batch_seen, epoch, train, **kwargs)
        prediction = self.stid_model(
            history_data=x,
            future_data=future_data,
            batch_seen=0,
            epoch=0,
            train=self.training
        )
        
        # STID output shape: (B, output_len, N, 1)
        # We need: (B, N) for single-step prediction
        if prediction.dim() == 4:
            # Take the first (and only) prediction step
            prediction = prediction[:, 0, :, 0]  # (B, N)
        elif prediction.dim() == 3:
            # Already (B, N, 1) or (B, output_len, N)
            if prediction.shape[-1] == 1:
                prediction = prediction.squeeze(-1)  # (B, N)
            else:
                prediction = prediction[:, 0, :]  # Take first step
        
        return prediction  # (B, N)


def create_stid_model(cfg) -> STID_Baseline:
    """
    Factory function to create STID model from config
    
    Args:
        cfg: Config object with model parameters
    
    Returns:
        STID_Baseline model instance
    """
    return STID_Baseline(
        num_nodes=cfg.NUM_NODES,
        input_dim=cfg.IN_CHANNELS,
        history_len=cfg.HISTORY_STATIONS if hasattr(cfg, 'HISTORY_STATIONS') else cfg.HISTORY_WINDOW,
        output_len=1,  # Single-step prediction
        embed_dim=32,
        num_layer=2,   # Small model for small dataset
        node_dim=16,
        if_node_embedding=True,
        if_time_in_day=False,  # Disable for simplicity
        if_day_in_week=False,  # Disable for simplicity
    )

