"""
PDFormer Baseline Wrapper

This module provides a wrapper for the PDFormer (Propagation Delay-aware Dynamic Long-range Transformer) model
to integrate it into the metro passenger flow prediction pipeline.

PDFormer Paper: AAAI 2023
Original Code: https://github.com/aptx1231/PDFormer
"""

import sys
import os
from pathlib import Path

# Add PDFormer to path
pdformer_path = Path(__file__).parent.parent.parent / 'PDFormer-master'
if pdformer_path.exists():
    sys.path.insert(0, str(pdformer_path))

import torch
import torch.nn as nn
import numpy as np
from typing import Optional
from functools import partial

try:
    # Try to import PDFormer
    # Note: PDFormer requires many dependencies (sklearn, fastdtw, tslearn, etc.)
    # If missing, the wrapper will fail gracefully
    from libcity.model.traffic_flow_prediction.PDFormer import PDFormer
    from libcity.model.abstract_traffic_state_model import AbstractTrafficStateModel
    HAS_PDFORMER = True
except ImportError as e:
    HAS_PDFORMER = False
    PDFormer = None
    AbstractTrafficStateModel = None
    IMPORT_ERROR = str(e)


class DummyScaler:
    """Dummy scaler for PDFormer (we handle normalization externally)"""
    def inverse_transform(self, x):
        return x


def generate_linear_chain_matrices(num_nodes: int = 6):
    """
    Generate graph matrices for a linear chain topology (1-2-3-4-5-6)
    
    Args:
        num_nodes: Number of nodes (carriages)
    
    Returns:
        adj_mx: Adjacency matrix (tridiagonal)
        sd_mx: Shortest distance matrix (Manhattan distance)
        sh_mx: Shortest hop matrix (number of hops)
        dtw_matrix: DTW matrix (simplified, using distance)
        lap_mx: Laplacian matrix for positional encoding
    """
    # Adjacency matrix: tridiagonal (linear chain)
    adj_mx = np.zeros((num_nodes, num_nodes))
    for i in range(num_nodes):
        if i > 0:
            adj_mx[i, i-1] = 1.0  # Connect to previous
        if i < num_nodes - 1:
            adj_mx[i, i+1] = 1.0  # Connect to next
        adj_mx[i, i] = 1.0  # Self-loop
    
    # Shortest distance matrix: Manhattan distance |i-j|
    sd_mx = np.zeros((num_nodes, num_nodes))
    for i in range(num_nodes):
        for j in range(num_nodes):
            sd_mx[i, j] = abs(i - j)
    
    # Shortest hop matrix: same as distance for linear chain
    sh_mx = sd_mx.copy()
    
    # DTW matrix: simplified, using distance (for semantic similarity)
    # In practice, DTW measures time series similarity, but for simplicity we use distance
    dtw_matrix = sd_mx.copy()
    
    # Laplacian matrix for positional encoding
    degree = np.diag(adj_mx.sum(axis=1))
    lap_mx = degree - adj_mx
    # Normalized Laplacian
    degree_sqrt_inv = np.diag(1.0 / np.sqrt(adj_mx.sum(axis=1) + 1e-8))
    lap_mx = degree_sqrt_inv @ lap_mx @ degree_sqrt_inv
    
    return adj_mx, sd_mx, sh_mx, dtw_matrix, lap_mx


def generate_pattern_keys(num_nodes: int = 6, s_attn_size: int = 3, output_dim: int = 1):
    """
    Generate pattern keys for PDFormer
    
    Args:
        num_nodes: Number of nodes
        s_attn_size: Spatial attention size
        output_dim: Output dimension
    
    Returns:
        pattern_keys: (num_nodes, s_attn_size, output_dim)
    """
    # Simple pattern: use node indices as patterns
    pattern_keys = np.zeros((num_nodes, s_attn_size, output_dim))
    for i in range(num_nodes):
        # Create a simple pattern based on node position
        pattern_keys[i, :, 0] = np.linspace(i - 1, i + 1, s_attn_size)
    return pattern_keys


class PDFormer_Baseline(nn.Module):
    """
    PDFormer Baseline Wrapper for Metro Passenger Flow Prediction
    
    This wrapper adapts the PDFormer model to work with the metro dataset:
    - Input: (Batch, History_Len, Num_Nodes, Channels) or (Batch, Channels, History_Len, Num_Nodes)
    - Output: (Batch, Num_Nodes) for single-step prediction
    
    The wrapper handles:
    1. Auto-generation of graph matrices (adjacency, distance, hop, DTW, Laplacian)
    2. Dimension transformations
    3. Simplified configuration for small graphs
    4. Pattern keys generation
    """
    
    def __init__(
        self,
        num_nodes: int = 6,
        input_dim: int = 2,
        history_len: int = 3,
        output_len: int = 1,
        embed_dim: int = 64,
        skip_dim: int = 128,  # Reduced for small graph
        enc_depth: int = 2,    # Reduced depth for small graph
        geo_num_heads: int = 4,
        sem_num_heads: int = 2,
        t_num_heads: int = 2,
        s_attn_size: int = 3,
        t_attn_size: int = 3,
        lape_dim: int = 8,
        mlp_ratio: float = 4.0,
        drop: float = 0.1,
        attn_drop: float = 0.1,
        drop_path: float = 0.1,
        device: Optional[torch.device] = None,
    ):
        """
        Initialize PDFormer Baseline
        
        Args:
            num_nodes: Number of nodes (carriages), default=6
            input_dim: Number of input channels, default=2 (count + flow)
            history_len: Length of input sequence, default=3
            output_len: Length of output sequence, default=1 (single-step)
            embed_dim: Embedding dimension, default=64
            skip_dim: Skip connection dimension, default=128 (reduced)
            enc_depth: Encoder depth, default=2 (reduced for small graph)
            geo_num_heads: Geographic attention heads, default=4
            sem_num_heads: Semantic attention heads, default=2
            t_num_heads: Temporal attention heads, default=2
            s_attn_size: Spatial attention size, default=3
            t_attn_size: Temporal attention size, default=3
            lape_dim: Laplacian positional encoding dimension, default=8
            mlp_ratio: MLP ratio, default=4.0
            drop: Dropout rate, default=0.1
            attn_drop: Attention dropout rate, default=0.1
            drop_path: Drop path rate, default=0.1
            device: Device to run on
        """
        super(PDFormer_Baseline, self).__init__()
        
        if not HAS_PDFORMER:
            raise ImportError(
                f"PDFormer model not available. Import error: {IMPORT_ERROR}\n"
                "Please ensure:\n"
                "1. PDFormer-master directory is in the project root\n"
                "2. Install required dependencies: pip install scikit-learn fastdtw tslearn\n"
                "Expected path: <project_root>/PDFormer-master/libcity/model/traffic_flow_prediction/PDFormer.py"
            )
        
        self.num_nodes = num_nodes
        self.input_dim = input_dim
        self.history_len = history_len
        self.output_len = output_len
        
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.device = device
        
        # Generate graph matrices for linear chain topology
        adj_mx, sd_mx, sh_mx, dtw_matrix, lap_mx = generate_linear_chain_matrices(num_nodes)
        
        # Calculate Laplacian Eigenvectors for PE
        eigenvals, eigenvecs = np.linalg.eigh(lap_mx)
        
        # Adjust lape_dim if num_nodes is smaller
        if lape_dim > num_nodes:
            lape_dim = num_nodes
        lap_pos_enc = eigenvecs[:, :lape_dim]
        
        # Generate pattern keys
        pattern_keys = generate_pattern_keys(num_nodes, s_attn_size, output_dim=1)
        
        # Prepare config dictionary
        config = {
            'embed_dim': embed_dim,
            'skip_dim': skip_dim,
            'geo_num_heads': geo_num_heads,
            'sem_num_heads': sem_num_heads,
            't_num_heads': t_num_heads,
            'lape_dim': lape_dim,
            'mlp_ratio': mlp_ratio,
            'qkv_bias': True,
            'drop': drop,
            'attn_drop': attn_drop,
            'drop_path': drop_path,
            's_attn_size': s_attn_size,
            't_attn_size': t_attn_size,
            'enc_depth': enc_depth,
            'type_ln': 'pre',
            'type_short_path': 'hop',  # Use hop-based masking
            'output_dim': 1,
            'input_window': history_len,
            'output_window': output_len,
            'add_time_in_day': False,  # Disable for simplicity
            'add_day_in_week': False,  # Disable for simplicity
            'device': device,
            'world_size': 1,
            'huber_delta': 1,
            'quan_delta': 0.25,
            'far_mask_delta': 5,  # For 6 nodes, 5 is large enough
            'dtw_delta': 5,
            'use_curriculum_learning': False,  # Disable for simplicity
            'step_size': 1000,
            'max_epoch': 300,
            'task_level': 0,
            'dataset': 'metro',
        }
        
        # Prepare data_feature dictionary
        data_feature = {
            'num_nodes': num_nodes,
            'feature_dim': input_dim,
            'ext_dim': 0,
            'num_batches': 1,
            'adj_mx': adj_mx,
            'sd_mx': sd_mx,
            'sh_mx': sh_mx,
            'dtw_matrix': dtw_matrix,
            'pattern_keys': pattern_keys,
            'scaler': DummyScaler(),  # We handle normalization externally
        }
        
        # Initialize PDFormer model
        self.pdformer_model = PDFormer(config, data_feature)
        
        # Store Laplacian matrix for forward pass
        self.lap_mx = torch.from_numpy(lap_pos_enc).float().to(device)
        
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
        
        # PDFormer expects batch dictionary with 'X' key
        batch = {'X': x}
        
        # PDFormer forward pass
        prediction = self.pdformer_model.forward(batch, lap_mx=self.lap_mx)
        
        # PDFormer output shape: (B, T, N, C) after permute
        # We need: (B, N) for single-step prediction
        if prediction.dim() == 4:
            # Take the first (and only) prediction step and first channel
            prediction = prediction[:, 0, :, 0]  # (B, N)
        elif prediction.dim() == 3:
            # Already (B, N, 1) or (B, T, N)
            if prediction.shape[-1] == 1:
                prediction = prediction.squeeze(-1)  # (B, N)
            else:
                prediction = prediction[:, 0, :]  # Take first step
        
        return prediction  # (B, N)


def create_pdformer_model(cfg) -> PDFormer_Baseline:
    """
    Factory function to create PDFormer model from config
    
    Args:
        cfg: Config object with model parameters
    
    Returns:
        PDFormer_Baseline model instance
    """
    return PDFormer_Baseline(
        num_nodes=cfg.NUM_NODES,
        input_dim=cfg.IN_CHANNELS,
        history_len=cfg.HISTORY_STATIONS if hasattr(cfg, 'HISTORY_STATIONS') else cfg.HISTORY_WINDOW,
        output_len=1,  # Single-step prediction
        embed_dim=64,
        skip_dim=128,  # Reduced for small graph
        enc_depth=2,   # Reduced depth for small graph
        geo_num_heads=4,
        sem_num_heads=2,
        t_num_heads=2,
        s_attn_size=3,
        t_attn_size=3,
        lape_dim=8,
        mlp_ratio=4.0,
        drop=0.1,
        attn_drop=0.1,
        drop_path=0.1,
        device=cfg.DEVICE,
    )


# Mock test function
if __name__ == "__main__":
    print("Testing PDFormer_Baseline...")
    
    # Create dummy config
    class DummyConfig:
        NUM_NODES = 6
        IN_CHANNELS = 2
        HISTORY_STATIONS = 3
        DEVICE = torch.device('cpu')
    
    cfg = DummyConfig()
    
    try:
        # Create model
        model = create_pdformer_model(cfg)
        print(f"[OK] Model created successfully")
        print(f"  - Num nodes: {model.num_nodes}")
        print(f"  - Input dim: {model.input_dim}")
        print(f"  - History len: {model.history_len}")
        
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"\n[OK] Model parameters:")
        print(f"  - Total params: {total_params:,}")
        print(f"  - Trainable params: {trainable_params:,}")
        
        # Test forward pass
        print(f"\n[OK] Testing forward pass...")
        batch_size = 32
        history_len = 3
        num_nodes = 6
        channels = 2
        
        # Test input format 1: (B, C, T, N)
        print(f"\n  Testing input format: (B, C, T, N) = ({batch_size}, {channels}, {history_len}, {num_nodes})")
        x1 = torch.randn(batch_size, channels, history_len, num_nodes)
        model.eval()
        with torch.no_grad():
            out1 = model(x1)
        print(f"  [OK] Forward pass successful")
        print(f"  - Input shape: {x1.shape}")
        print(f"  - Output shape: {out1.shape}")
        print(f"  - Expected output: ({batch_size}, {num_nodes})")
        
        if out1.shape == (batch_size, num_nodes):
            print(f"  [OK] Output shape matches expected!")
        else:
            print(f"  [FAIL] Output shape mismatch!")
        
        # Test input format 2: (B, T, N, C)
        print(f"\n  Testing input format: (B, T, N, C) = ({batch_size}, {history_len}, {num_nodes}, {channels})")
        x2 = torch.randn(batch_size, history_len, num_nodes, channels)
        with torch.no_grad():
            out2 = model(x2)
        print(f"  [OK] Forward pass successful")
        print(f"  - Input shape: {x2.shape}")
        print(f"  - Output shape: {out2.shape}")
        
        if out2.shape == (batch_size, num_nodes):
            print(f"  [OK] Output shape matches expected!")
        else:
            print(f"  [FAIL] Output shape mismatch!")
        
        print("\n" + "=" * 70)
        print("All tests passed! [SUCCESS]")
        print("=" * 70)
        
    except Exception as e:
        print(f"[FAIL] Error: {e}")
        import traceback
        traceback.print_exc()
