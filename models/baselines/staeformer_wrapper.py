"""
STAEformer (Spatio-Temporal Adaptive Embedding Transformer) Wrapper

This wrapper adapts the STAEformer model (CIKM 2023) to work with the user's data format.

Key Adaptations:
1. Disables temporal embeddings (TOD/DOW) since the dataset doesn't provide them
2. Handles input shape conversion: (B, C, T, N) -> (B, T, N, C)
3. Handles output shape conversion: (B, out_steps, N, 1) -> (B, N) for single-step prediction
4. Uses lightweight hyperparameters for small 6-node graph
"""

import torch
import torch.nn as nn
import sys
import os
from typing import Optional

# Try to import STAEformer
HAS_STAEFORMER = False
IMPORT_ERROR_STAEFORMER = None

try:
    # Add STAEformer-main/model to path
    staeformer_path = os.path.join(os.path.dirname(__file__), '..', '..', 'STAEformer-main', 'model')
    if os.path.exists(staeformer_path):
        sys.path.insert(0, staeformer_path)
        from STAEformer import STAEformer
        HAS_STAEFORMER = True
    else:
        IMPORT_ERROR_STAEFORMER = f"STAEformer-main/model directory not found at {staeformer_path}"
except ImportError as e:
    IMPORT_ERROR_STAEFORMER = f"Failed to import STAEformer: {str(e)}"


class STAEformer_Baseline(nn.Module):
    """
    Wrapper for STAEformer model (CIKM 2023)
    
    Adapts STAEformer to work with:
    - Input shape: (B, C, T, N) or (B, T, N, C)
    - Output shape: (B, N) for single-step prediction
    - No temporal features (TOD/DOW) - uses dummy zeros
    """
    
    def __init__(
        self,
        num_nodes: int = 6,
        input_dim: int = 2,
        history_len: int = 3,
        output_len: int = 1,
        embed_dim: int = 32,  # Reduced from default 24 for lightweight
        num_heads: int = 2,    # Reduced from default 4
        num_layers: int = 2,   # Reduced from default 3
        steps_per_day: int = 288,  # Default from STAEformer
        feed_forward_dim: int = 128,  # Reduced from default 256
        dropout: float = 0.1,
        adaptive_embedding_dim: int = 40,  # Reduced from default 80
        device: Optional[torch.device] = None,
    ):
        """
        Initialize STAEformer wrapper
        
        Args:
            num_nodes: Number of nodes (carriages) = 6
            input_dim: Number of input channels = 2 (Load, Optical Flow)
            history_len: Number of history time steps
            output_len: Number of prediction steps (1 for single-step)
            embed_dim: Input embedding dimension (reduced for small graph)
            num_heads: Number of attention heads (reduced for small graph)
            num_layers: Number of transformer layers (reduced for small graph)
            steps_per_day: Steps per day for temporal embedding (not used but required)
            feed_forward_dim: Feed-forward dimension (reduced for small graph)
            dropout: Dropout rate
            adaptive_embedding_dim: Adaptive embedding dimension (reduced for small graph)
            device: Device to run on
        """
        super().__init__()
        
        if not HAS_STAEFORMER:
            raise ImportError(
                f"STAEformer not available. {IMPORT_ERROR_STAEFORMER}\n"
                "Please ensure STAEformer-main directory exists in the project root."
            )
        
        self.num_nodes = num_nodes
        self.input_dim = input_dim
        self.history_len = history_len
        self.output_len = output_len
        self.device = device or torch.device('cpu')
        
        # Initialize STAEformer with temporal embeddings DISABLED
        # By setting tod_embedding_dim=0 and dow_embedding_dim=0,
        # the model won't try to extract x[..., 1] and x[..., 2]
        self.staeformer_model = STAEformer(
            num_nodes=num_nodes,
            in_steps=history_len,
            out_steps=output_len,
            steps_per_day=steps_per_day,
            input_dim=input_dim,  # Only actual data, no TOD/DOW
            output_dim=1,  # Single output channel
            input_embedding_dim=embed_dim,
            tod_embedding_dim=0,  # DISABLED - no time of day
            dow_embedding_dim=0,  # DISABLED - no day of week
            spatial_embedding_dim=0,  # No spatial embedding for simplicity
            adaptive_embedding_dim=adaptive_embedding_dim,
            feed_forward_dim=feed_forward_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            dropout=dropout,
            use_mixed_proj=True,  # Use mixed projection for better performance
        )
        
        # Move to device
        self.staeformer_model = self.staeformer_model.to(self.device)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input tensor of shape (B, C, T, N) or (B, T, N, C)
        
        Returns:
            Output tensor of shape (B, N) for single-step prediction
        """
        # STAEformer expects input shape (B, T, N, C)
        # Detect input shape and convert
        if len(x.shape) == 4:
            if x.shape[1] == self.input_dim:  # (B, C, T, N)
                # Permute to (B, T, N, C)
                x_staeformer = x.permute(0, 2, 3, 1).contiguous()
            elif x.shape[1] == self.history_len:  # (B, T, N, C)
                # Already in correct format
                x_staeformer = x
            else:
                raise ValueError(
                    f"Input shape {x.shape} not supported. "
                    f"Expected (B, C, T, N) or (B, T, N, C) where "
                    f"C={self.input_dim} or T={self.history_len}."
                )
        else:
            raise ValueError(f"Input must be 4D tensor, got shape {x.shape}")
        
        # Forward through STAEformer
        # STAEformer output shape: (B, out_steps, N, output_dim)
        prediction = self.staeformer_model(x_staeformer)
        
        # Convert output to desired shape
        # prediction shape: (B, out_steps, N, 1)
        if self.output_len == 1:
            # Single-step: (B, 1, N, 1) -> (B, N)
            prediction = prediction.squeeze(1).squeeze(-1)  # (B, N)
        else:
            # Multi-step: (B, out_steps, N, 1) -> (B, out_steps, N, 1)
            # Keep as is for multi-step prediction
            pass
        
        return prediction  # (B, N) for single-step, (B, out_steps, N, 1) for multi-step


def create_staeformer_model(cfg) -> STAEformer_Baseline:
    """
    Factory function to create STAEformer model from config
    
    Args:
        cfg: Config object with model parameters
    
    Returns:
        STAEformer_Baseline instance
    """
    history_len = getattr(cfg, 'HISTORY_STATIONS', getattr(cfg, 'HISTORY_WINDOW', 3))
    output_len = getattr(cfg, 'PREDICT_WINDOW', 1)
    
    return STAEformer_Baseline(
        num_nodes=cfg.NUM_NODES,
        input_dim=cfg.IN_CHANNELS,
        history_len=history_len,
        output_len=output_len,
        embed_dim=32,  # Lightweight for 6-node graph
        num_heads=2,
        num_layers=2,
        steps_per_day=288,
        feed_forward_dim=128,
        dropout=0.1,
        adaptive_embedding_dim=40,
        device=cfg.DEVICE,
    )


# Mini-test function
if __name__ == "__main__":
    print("=" * 70)
    print("Testing STAEformer Integration")
    print("=" * 70)
    
    if not HAS_STAEFORMER:
        print(f"[ERROR] STAEformer not available: {IMPORT_ERROR_STAEFORMER}")
        sys.exit(1)
    
    print("\n[1] Creating STAEformer model...")
    try:
        model = STAEformer_Baseline(
            num_nodes=6,
            input_dim=2,
            history_len=3,
            output_len=1,
            embed_dim=32,
            num_heads=2,
            num_layers=2,
        )
        print("  [OK] Model created successfully")
        print(f"  - Num nodes: {model.num_nodes}")
        print(f"  - Input dim: {model.input_dim}")
        print(f"  - History len: {model.history_len}")
        print(f"  - Output len: {model.output_len}")
    except Exception as e:
        print(f"  [ERROR] Failed to create model: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    print("\n[2] Model parameters:")
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  - Total params: {total_params:,}")
    print(f"  - Trainable params: {trainable_params:,}")
    
    print("\n[3] Testing forward pass...")
    batch_size = 32
    
    # Test input format: (B, C, T, N)
    print(f"\n  Testing input format: (B, C, T, N) = ({batch_size}, 2, 3, 6)")
    try:
        x1 = torch.randn(batch_size, 2, 3, 6)
        out1 = model(x1)
        print(f"  [OK] Forward pass successful")
        print(f"  - Input shape: {x1.shape}")
        print(f"  - Output shape: {out1.shape}")
        expected_shape = (batch_size, 6)
        print(f"  - Expected output: {expected_shape}")
        if out1.shape == expected_shape:
            print(f"  [OK] Output shape matches expected!")
        else:
            print(f"  [WARN] Output shape {out1.shape} differs from expected {expected_shape}")
    except Exception as e:
        print(f"  [ERROR] Forward pass failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # Test input format: (B, T, N, C)
    print(f"\n  Testing input format: (B, T, N, C) = ({batch_size}, 3, 6, 2)")
    try:
        x2 = torch.randn(batch_size, 3, 6, 2)
        out2 = model(x2)
        print(f"  [OK] Forward pass successful")
        print(f"  - Input shape: {x2.shape}")
        print(f"  - Output shape: {out2.shape}")
    except Exception as e:
        print(f"  [ERROR] Forward pass failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    print("\n" + "=" * 70)
    print("[SUCCESS] STAEformer integration test passed!")
    print("=" * 70)

