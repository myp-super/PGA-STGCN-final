# models/baselines/__init__.py
"""
Baseline Models Package
"""

from .graph_wavenet import GraphWaveNet_Baseline

try:
    from .stid_wrapper import STID_Baseline
    __all__ = ['GraphWaveNet_Baseline', 'STID_Baseline']
except ImportError as e:
    # STID not available (STID-master directory not found)
    __all__ = ['GraphWaveNet_Baseline']
    print(f"Warning: STID_Baseline not available: {e}")

try:
    from .pdformer_wrapper import PDFormer_Baseline
    __all__.append('PDFormer_Baseline')
except ImportError as e:
    # PDFormer not available (PDFormer-master directory not found or missing dependencies)
    pass  # Don't print warning, will be handled in benchmark_comparison.py

try:
    from .stgode_wrapper import STGODE_Baseline
    __all__.append('STGODE_Baseline')
except ImportError as e:
    # STGODE not available (STGODE-main directory not found or missing dependencies)
    pass  # Don't print warning, will be handled in benchmark_comparison.py

try:
    from .staeformer_wrapper import STAEformer_Baseline
    __all__.append('STAEformer_Baseline')
except ImportError as e:
    # STAEformer not available (STAEformer-main directory not found or missing dependencies)
    pass  # Don't print warning, will be handled in benchmark_comparison.py

