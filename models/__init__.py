# models/__init__.py
"""
Model Package - Unified Interface

All models accept input shape (Batch, 2, T, 6) and output (Batch, 6).

Available Models:
    - MetroNet: DeepMetro-Flow model with Gated Fusion and SE blocks (use this instead of STGCN)
    - LSTM: Pure LSTM baseline (flattens spatial/channel dims)
    - TGCN: T-GCN baseline (GCN + GRU)
    - VanillaSTGCN: Ablation baseline (only uses Channel 0, ignores Channel 1)
    - HistoricalAvg: Non-trainable baseline (average of historical load)
    - GraphWaveNet_Baseline: Graph WaveNet with adaptive adjacency matrix (O(N^2) parameters)

Note: STGCN was removed as it was a duplicate wrapper of MetroNet.
      Use MetroNet directly instead.
"""

from .stgcn import MetroNet, PGA_STGCN, VanillaSTGCN
from .lstm import LSTM
from .tgcn import TGCN
from .historical_avg import HistoricalAvg
from .baselines.graph_wavenet import GraphWaveNet_Baseline

__all__ = [
    'MetroNet',
    'PGA_STGCN',
    'LSTM',
    'TGCN',
    'VanillaSTGCN',
    'HistoricalAvg',
    'GraphWaveNet_Baseline'
]

