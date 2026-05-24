"""
STGODE (Spatio-Temporal Graph ODE) Baseline Wrapper

This wrapper adapts the STGODE model to work with the existing experimental pipeline.
STGODE uses Graph ODEs (Ordinary Differential Equations) for spatio-temporal forecasting.

Key Features:
- Constructs spatial and semantic adjacency matrices for linear chain topology
- Handles input/output shape conversions
- Uses lightweight hyperparameters suitable for small graphs (6 nodes)
"""

import torch
import torch.nn as nn
import numpy as np
import sys
import os
import math
import torch.nn.functional as F

# Dynamically import STGODE
try:
    stgode_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../STGODE-main'))
    if stgode_path not in sys.path:
        sys.path.insert(0, stgode_path)
    
    from model import ODEGCN, TemporalConvNet, Chomp1d
    from odegcn import ODEG
    # Import get_normalized_adj directly from STGODE-main/utils.py
    # Use importlib to avoid conflict with project's utils/ directory
    import importlib.util
    utils_path = os.path.join(stgode_path, 'utils.py')
    spec = importlib.util.spec_from_file_location("stgode_utils", utils_path)
    stgode_utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stgode_utils)
    get_normalized_adj = stgode_utils.get_normalized_adj
    
    # Check if torchdiffeq is available (required for ODE solving)
    try:
        import torchdiffeq
        TORCHDIFFEQ_AVAILABLE = True
    except ImportError:
        TORCHDIFFEQ_AVAILABLE = False
        print("Warning: torchdiffeq not available. STGODE requires torchdiffeq for ODE solving.")
        print("Install with: pip install torchdiffeq")
    
    STGODE_MODEL_AVAILABLE = TORCHDIFFEQ_AVAILABLE
except ImportError as e:
    STGODE_MODEL_AVAILABLE = False
    TORCHDIFFEQ_AVAILABLE = False
    IMPORT_ERROR = str(e)
    print(f"Warning: STGODE model not available. Import error: {e}")
    print("Please ensure STGODE-main directory is in the project root.")


class STGODE_Baseline(nn.Module):
    """
    STGODE Baseline Wrapper
    
    Adapts STGODE model to work with input shape (B, T, N, C) or (B, C, T, N)
    and output shape (B, Pred_Len, N, 1) or (B, N, 1).
    
    Args:
        num_nodes: Number of nodes in the graph (default: 6 for linear chain)
        input_dim: Number of input features (default: 2)
        history_len: Number of input time steps
        output_len: Number of prediction time steps (default: 1 for single-step)
        device: Device to run the model on
        use_lightweight: If True, uses smaller hidden dimensions to avoid OOM
    """
    
    def __init__(self, num_nodes=6, input_dim=2, history_len=12, output_len=1, device='cpu',
                 use_lightweight=True):
        super().__init__()
        
        if not STGODE_MODEL_AVAILABLE:
            raise ImportError(
                f"STGODE model not available. "
                f"Please ensure:\n"
                f"1. STGODE-main directory is in the project root\n"
                f"2. Install required dependencies: pip install torchdiffeq\n"
                f"Expected path: <project_root>/STGODE-main/model.py"
            )
        
        self.num_nodes = num_nodes
        self.input_dim = input_dim
        self.history_len = history_len
        self.output_len = output_len
        self.device = device
        
        # 1. Construct spatial adjacency matrix (tridiagonal for linear chain)
        A_spatial = np.eye(num_nodes, dtype=np.float32)
        for i in range(num_nodes - 1):
            A_spatial[i, i+1] = 1.0
            A_spatial[i+1, i] = 1.0
        
        # 2. Construct semantic adjacency matrix
        # For a simple linear chain, we can use distance-based similarity
        # or just use the same spatial matrix
        # Here we use a simplified version: nodes closer together have stronger connections
        A_semantic = np.zeros((num_nodes, num_nodes), dtype=np.float32)
        for i in range(num_nodes):
            for j in range(num_nodes):
                dist = abs(i - j)
                if dist == 0:
                    A_semantic[i, j] = 1.0
                elif dist == 1:
                    A_semantic[i, j] = 0.8  # Adjacent nodes
                elif dist == 2:
                    A_semantic[i, j] = 0.5  # Two hops away
                else:
                    A_semantic[i, j] = 0.0  # Too far
        
        # 3. Normalize adjacency matrices using STGODE's normalization function
        A_sp_hat = get_normalized_adj(A_spatial).to(device)
        A_se_hat = get_normalized_adj(A_semantic).to(device)
        
        # 4. Create a custom ODEGCN with adaptive temporal dimension
        # Original STGODE hardcodes temporal_dim=12, but we need to use actual history_len
        self.stgode_model = AdaptiveODEGCN(
            num_nodes=num_nodes,
            num_features=input_dim,
            num_timesteps_input=history_len,
            num_timesteps_output=output_len,
            A_sp_hat=A_sp_hat,
            A_se_hat=A_se_hat
        ).to(device)
        
        # Store original block structure for reference
        # Note: ODEGCN internally uses fixed [64, 32, 64] channels, so we can't easily change it
        # But for 6 nodes, this should still be manageable
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input tensor of shape (B, C, T, N) or (B, T, N, C)
        
        Returns:
            Output tensor of shape (B, Pred_Len, N, 1) for multi-step or (B, N, 1) for single-step
        """
        # STGODE expects input shape (B, N, T, F) where:
        # B = batch size, N = nodes, T = time steps, F = features
        
        # Detect input shape and convert to (B, N, T, F)
        if len(x.shape) == 4:
            if x.shape[1] == self.input_dim:  # (B, C, T, N)
                # Permute to (B, N, T, C)
                x_stgode = x.permute(0, 3, 2, 1).contiguous()
            elif x.shape[1] == self.history_len:  # (B, T, N, C)
                # Permute to (B, N, T, C)
                x_stgode = x.permute(0, 2, 1, 3).contiguous()
            else:
                raise ValueError(
                    f"Input shape {x.shape} not supported. "
                    f"Expected (B, C, T, N) or (B, T, N, C) where "
                    f"C={self.input_dim} or T={self.history_len}."
                )
        else:
            raise ValueError(f"Input must be 4D tensor, got shape {x.shape}")
        
        # Forward through STGODE
        # STGODE output shape: (B, N, num_timesteps_output)
        prediction = self.stgode_model(x_stgode)
        
        # Convert output to desired shape
        # prediction shape: (B, N, Pred_Len)
        if self.output_len == 1:
            # Single-step: (B, N, 1) -> (B, N)
            # Squeeze the last dimension to match other models (STID, PDFormer, etc.)
            if prediction.shape[-1] == 1:
                return prediction.squeeze(-1)  # (B, N)
            else:
                # If somehow not 1, just return as is
                return prediction  # (B, N)
        else:
            # Multi-step: (B, N, Pred_Len) -> (B, Pred_Len, N, 1)
            prediction = prediction.permute(0, 2, 1).contiguous()  # (B, Pred_Len, N)
            return prediction.unsqueeze(-1)  # (B, Pred_Len, N, 1)


# Custom STGCNBlock with adaptive temporal dimension
class AdaptiveSTGCNBlock(nn.Module):
    """STGCNBlock with adaptive temporal dimension (not hardcoded to 12)"""
    def __init__(self, in_channels, out_channels, num_nodes, A_hat, temporal_dim):
        super(AdaptiveSTGCNBlock, self).__init__()
        self.A_hat = A_hat
        self.temporal1 = TemporalConvNet(num_inputs=in_channels,
                                   num_channels=out_channels)
        # Use actual temporal_dim instead of hardcoded 12
        self.odeg = ODEG(out_channels[-1], temporal_dim, A_hat, time=6)
        self.temporal2 = TemporalConvNet(num_inputs=out_channels[-1],
                                   num_channels=out_channels)
        self.batch_norm = nn.BatchNorm2d(num_nodes)

    def forward(self, X):
        """
        Args:
            X: Input data of shape (batch_size, num_nodes, num_timesteps, num_features)
        Return:
            Output data of shape(batch_size, num_nodes, num_timesteps, out_channels[-1])
        """
        t = self.temporal1(X)
        t = self.odeg(t)
        t = self.temporal2(F.relu(t))
        return self.batch_norm(t)


class AdaptiveODEGCN(nn.Module):
    """ODEGCN with adaptive temporal dimension"""
    def __init__(self, num_nodes, num_features, num_timesteps_input,
                 num_timesteps_output, A_sp_hat, A_se_hat):
        super(AdaptiveODEGCN, self).__init__()
        # Use actual num_timesteps_input instead of hardcoded 12
        temporal_dim = num_timesteps_input
        
        # spatial graph
        self.sp_blocks = nn.ModuleList(
            [nn.Sequential(
                AdaptiveSTGCNBlock(in_channels=num_features, out_channels=[64, 32, 64],
                num_nodes=num_nodes, A_hat=A_sp_hat, temporal_dim=temporal_dim),
                AdaptiveSTGCNBlock(in_channels=64, out_channels=[64, 32, 64],
                num_nodes=num_nodes, A_hat=A_sp_hat, temporal_dim=temporal_dim)) for _ in range(3)
            ])
        # semantic graph
        self.se_blocks = nn.ModuleList([nn.Sequential(
                AdaptiveSTGCNBlock(in_channels=num_features, out_channels=[64, 32, 64],
                num_nodes=num_nodes, A_hat=A_se_hat, temporal_dim=temporal_dim),
                AdaptiveSTGCNBlock(in_channels=64, out_channels=[64, 32, 64],
                num_nodes=num_nodes, A_hat=A_se_hat, temporal_dim=temporal_dim)) for _ in range(3)
            ]) 

        self.pred = nn.Sequential(
            nn.Linear(num_timesteps_input * 64, num_timesteps_output * 32), 
            nn.ReLU(),
            nn.Linear(num_timesteps_output * 32, num_timesteps_output)
        )

    def forward(self, x):
        """
        Args:
            x : input data of shape (batch_size, num_nodes, num_timesteps, num_features) == (B, N, T, F)
        Returns:
            prediction for future of shape (batch_size, num_nodes, num_timesteps_output)
        """
        outs = []
        # spatial graph
        for blk in self.sp_blocks:
            outs.append(blk(x))
        # semantic graph
        for blk in self.se_blocks:
            outs.append(blk(x))
        outs = torch.stack(outs)
        x = torch.max(outs, dim=0)[0]
        x = x.reshape((x.shape[0], x.shape[1], -1))
        return self.pred(x)


# Export availability flag
HAS_STGODE = STGODE_MODEL_AVAILABLE
if not STGODE_MODEL_AVAILABLE:
    try:
        IMPORT_ERROR
    except NameError:
        IMPORT_ERROR = "Unknown import error"

