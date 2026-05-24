import csv
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Literal

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_path(p: str, anchor: Path) -> Path:
    pth = Path(p)
    if pth.exists():
        return pth
    cand = anchor / p
    if cand.exists():
        return cand
    return pth  # best effort


def _resolve_dataset_path(cfg, project_root: Path) -> Path:
    """
    Resolve metro_benchmark.npz path robustly across repo layouts.

    Priority:
    1) cfg.DATA_PATH if it exists
    2) <project_root>/PGA-STGCN/data/metro_benchmark.npz
    3) <project_root>/data/metro_benchmark.npz
    """
    cfg_path = getattr(cfg, "DATA_PATH", None)
    if isinstance(cfg_path, str) and cfg_path.strip():
        rp = resolve_path(cfg_path, project_root)
        if rp.exists():
            return rp

    candidates = [
        project_root / "PGA-STGCN" / "data" / "metro_benchmark.npz",
        project_root / "data" / "metro_benchmark.npz",
    ]
    for c in candidates:
        if c.exists():
            return c

    # Fall back to the most likely location for an error message
    return candidates[0]


def build_split_loaders(cfg, split: Literal["val", "test"]) -> DataLoader:
    """
    Build the deterministic 70/15/15 split (seed=42) used by benchmark scripts,
    and return either the val or test DataLoader.
    """
    from data.dataset import MetroDatasetFromFile  # type: ignore

    project_root = Path(__file__).resolve().parents[2]
    data_path = _resolve_dataset_path(cfg, project_root)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    dataset = MetroDatasetFromFile(str(data_path), normalize=True)
    n = len(dataset)
    train_size = int(n * 0.7)
    val_size = int(n * 0.15)
    test_size = n - train_size - val_size

    gen = torch.Generator().manual_seed(42)
    _, val_set, test_set = random_split(dataset, [train_size, val_size, test_size], generator=gen)

    batch_size = int(getattr(cfg, "BATCH_SIZE", 32))
    if split == "val":
        return DataLoader(val_set, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=0)
    if split == "test":
        return DataLoader(test_set, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=0)
    raise ValueError(f"Unknown split: {split}")


def load_model(cfg, device: torch.device, ckpt_path: Optional[Path]) -> nn.Module:
    from models.stgcn import PGA_STGCN  # type: ignore

    model = PGA_STGCN(
        cfg,
        use_temporal_attention=getattr(cfg, "USE_TEMPORAL_ATTENTION", True),
        use_gated_fusion=getattr(cfg, "USE_GATED_FUSION", True),
        use_se=getattr(cfg, "USE_SE_BLOCKS", True),
    ).to(device)

    if ckpt_path is not None and ckpt_path.exists():
        state = torch.load(str(ckpt_path), map_location=device)
        # Support both full state_dict and wrapper dicts
        if isinstance(state, dict) and "state_dict" in state:
            state_dict = state["state_dict"]
        else:
            state_dict = state

        # ---------------- Compatibility: old branch_intent -> new gate_conv ----------------
        # Older checkpoints store:
        #   gated_fusion.branch_intent.0.{weight,bias}  (Conv2d: 1 -> hidden)
        # New code expects:
        #   gated_fusion.gate_conv.{weight,bias}        (Conv2d: (hidden+1) -> hidden)
        #
        # We can port intent-only conv weights into the last input channel slice of gate_conv,
        # leaving the feat (hidden) channels at zero => behavior close to old gating.
        bi_w_key = "gated_fusion.branch_intent.0.weight"
        bi_b_key = "gated_fusion.branch_intent.0.bias"
        gc_w_key = "gated_fusion.gate_conv.weight"
        gc_b_key = "gated_fusion.gate_conv.bias"

        if (bi_w_key in state_dict) and (gc_w_key not in state_dict):
            old_w = state_dict[bi_w_key]  # (hidden, 1, 1, 1)
            old_b = state_dict.get(bi_b_key, None)  # (hidden,)

            hidden = int(old_w.shape[0])
            new_w = torch.zeros((hidden, hidden + 1, 1, 1), dtype=old_w.dtype, device=old_w.device)
            # concat order in current GatedFusion is [feat (hidden), x_intent (1)]
            new_w[:, hidden : hidden + 1, :, :] = old_w
            state_dict[gc_w_key] = new_w
            if old_b is not None:
                state_dict[gc_b_key] = old_b

            # Remove old keys to avoid "unexpected key(s)"
            state_dict.pop(bi_w_key, None)
            state_dict.pop(bi_b_key, None)

        model.load_state_dict(state_dict, strict=False)
        print(f"Loaded weights from: {ckpt_path}")
    else:
        print("Warning: No checkpoint found; evaluating randomly initialized model (for debugging only).")
    model.eval()
    return model


def _randn_like(x: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    # torch.randn_like(..., generator=...) is not supported in some torch versions;
    # use torch.randn with explicit shape + generator for max compatibility.
    return torch.randn(x.shape, dtype=x.dtype, device=x.device, generator=g)


def _metrics_passenger_space(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Compute MAE/RMSE in passenger space (denormalized by MAX_CAPACITY=120).
    Keep consistent with eval scripts used for benchmark tables.
    """
    y_true = y_true.reshape(-1)
    y_pred = y_pred.reshape(-1)
    max_capacity = 120.0
    y_true = y_true * max_capacity
    y_pred = y_pred * max_capacity
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    return {"MAE": mae, "RMSE": rmse}


def eval_with_noise(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    sigma: float,
    noise_seed: int = 42,
) -> Tuple[float, float]:
    """
    Evaluate model on val set with Gaussian noise injected into inputs at test time.
    Keeps model weights fixed and does not modify targets.
    Returns (MAE, RMSE).
    """
    # Deterministic noise generator
    g = torch.Generator(device=device).manual_seed(noise_seed + int(sigma * 1000))

    all_preds: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []

    with torch.no_grad():
        for x, y in data_loader:
            x = x.to(device)
            y = y.to(device)

            if sigma > 0:
                noise = _randn_like(x, g) * sigma
                x_noisy = x + noise
            else:
                x_noisy = x

            y_hat = model(x_noisy)  # (B, V)
            all_preds.append(y_hat.detach().cpu().numpy())
            all_targets.append(y.detach().cpu().numpy())

    preds = np.concatenate(all_preds, axis=0) if all_preds else np.zeros((0,))
    targets = np.concatenate(all_targets, axis=0) if all_targets else np.zeros((0,))
    m = _metrics_passenger_space(targets, preds)
    return float(m["MAE"]), float(m["RMSE"])


def main() -> None:
    # Project roots and config
    project_root = Path(__file__).resolve().parents[2]
    import sys
    sys.path.insert(0, str(project_root / "PGA-STGCN"))

    from config import Config  # type: ignore
    cfg = Config()
    device = cfg.DEVICE

    # Reproducibility
    set_global_seed(42)

    # Data (benchmark-consistent split)
    val_loader = build_split_loaders(cfg, split="val")
    test_loader = build_split_loaders(cfg, split="test")

    # Try to resolve a checkpoint path
    candidate_paths: List[str] = [
        getattr(cfg, "MODEL_SAVE_PATH_ATTENTION", "./results/saved_model_attention.pth"),
        getattr(cfg, "MODEL_SAVE_PATH", "./results/saved_model.pth"),
        "./results/best_model_regularized.pth",
    ]
    ckpt_path: Optional[Path] = None
    for p in candidate_paths:
        rp = resolve_path(p, project_root)
        if rp.exists():
            ckpt_path = rp
            break

    # Model
    model = load_model(cfg, device, ckpt_path)

    # Noise levels
    sigmas = [0.0, 0.05, 0.1, 0.2]

    # Evaluate
    results: Dict[str, List[Dict[str, float]]] = {"val": [], "test": []}
    for split_name, loader in [("val", val_loader), ("test", test_loader)]:
        print(f"\n=== Noise robustness on {split_name} split (no retraining) ===")
        for s in sigmas:
            mae, rmse = eval_with_noise(model, loader, device, sigma=s, noise_seed=42)
            row = {"sigma": float(s), "MAE": float(mae), "RMSE": float(rmse)}
            results[split_name].append(row)
            print(f"sigma={s:.2f} -> MAE={mae:.4f}, RMSE={rmse:.4f}")

    # Save table
    out_dir = project_root / "results" / "robustness"
    out_dir.mkdir(parents=True, exist_ok=True)
    for split_name in ["val", "test"]:
        out_csv = out_dir / f"noise_robustness_{split_name}.csv"
        with out_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["sigma", "MAE", "RMSE"])
            writer.writeheader()
            for row in results[split_name]:
                writer.writerow(row)
        print(f"\nSaved noise robustness table to: {out_csv}")

    # Also print as JSON for easy copy/paste
    print("\nTable (JSON):")
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()


