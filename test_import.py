#!/usr/bin/env python
"""
Quick test script to verify all imports work correctly
"""

import sys
from pathlib import Path

# Add current directory to path
sys.path.insert(0, str(Path(__file__).parent))

try:
    from config import Config
    print("[OK] Config imported successfully")
except ImportError as e:
    print(f"[FAIL] Failed to import Config: {e}")
    sys.exit(1)

try:
    from models.stgcn import PGA_STGCN
    print("[OK] PGA_STGCN imported successfully")
except ImportError as e:
    print(f"[FAIL] Failed to import PGA_STGCN: {e}")
    sys.exit(1)

try:
    from data.dataset import MetroDatasetFromFile
    print("[OK] MetroDatasetFromFile imported successfully")
except ImportError as e:
    print(f"[FAIL] Failed to import MetroDatasetFromFile: {e}")
    sys.exit(1)

try:
    from utils.graph import Graph
    print("[OK] Graph imported successfully")
except ImportError as e:
    print(f"[FAIL] Failed to import Graph: {e}")
    sys.exit(1)

# Test model instantiation
try:
    cfg = Config()
    model = PGA_STGCN(cfg, use_temporal_attention=True, use_gated_fusion=True, use_se=True)
    print(f"[OK] Model instantiated successfully")
    print(f"  Model parameters: {sum(p.numel() for p in model.parameters()):,}")
except Exception as e:
    print(f"[FAIL] Failed to instantiate model: {e}")
    sys.exit(1)

print("\n[SUCCESS] All imports and basic functionality tests passed!")

