"""
Gated fusion mechanism validation: noise-aware gating analysis + paper figure.

Loads PGA_STGCN or legacy MetroNetWithAttention (no structural changes).
Panels: (a) mean(G), std(G), Delta_G vs sigma; (b) low/high case study;
(c) gate histogram, KDE, suppression mean(G_clean-G_noisy) vs sigma.
Optional gate-only fine-tune: `scripts/finetune_gate_noise_aware.py`.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, random_split

# PGA-STGCN package root
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import Config  # type: ignore
from data.dataset import MetroDatasetFromFile  # type: ignore
from models.stgcn import PGA_STGCN  # type: ignore


def resolve_dataset_path(project_root: Path) -> Path:
    candidates = [
        ROOT / "data" / "metro_benchmark.npz",
        project_root / "data" / "metro_benchmark.npz",
        project_root / "PGA-STGCN" / "data" / "metro_benchmark.npz",
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        "metro_benchmark.npz not found. Tried:\n  " + "\n  ".join(str(c) for c in candidates)
    )


def resolve_checkpoint(project_root: Path, explicit: Optional[str]) -> Path:
    if explicit:
        raw = Path(explicit)
        # Relative paths: cwd may be project root or PGA-STGCN; try both anchors.
        tried = [raw, project_root / raw, ROOT / raw]
        for cand in tried:
            if cand.exists():
                return cand.resolve()
        raise FileNotFoundError(
            "--checkpoint not found: "
            + str(explicit)
            + "\nTried:\n  "
            + "\n  ".join(str(t) for t in tried)
        )
    candidates = [
        ROOT / "results" / "gate_noise_aware_finetune.pth",
        ROOT / "results" / "best_model_regularized.pth",
        project_root / "PGA-STGCN" / "results" / "gate_noise_aware_finetune.pth",
        project_root / "PGA-STGCN" / "results" / "best_model_regularized.pth",
        project_root / "results" / "best_model_regularized.pth",
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        "No checkpoint found. Train with train_metro_gated_regularized.py or pass --checkpoint. Tried:\n  "
        + "\n  ".join(str(c) for c in candidates)
    )


def _raw_state_dict(ckpt: Path, device: torch.device) -> Dict[str, torch.Tensor]:
    state = torch.load(str(ckpt), map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise TypeError(f"Unexpected checkpoint format in {ckpt}")
    return state  # type: ignore[return-value]


def _import_metro_net_with_attention(project_root: Path):
    """Load MetroNetWithAttention from repo root without shadowing PGA-STGCN's `models` package."""
    pr = str(project_root.resolve())
    path = project_root / "models" / "stgcn.py"
    if not path.is_file():
        raise FileNotFoundError(f"Root model file not found: {path}")
    if pr not in sys.path:
        sys.path.insert(0, pr)
    try:
        spec = importlib.util.spec_from_file_location("metro_root_stgcn", path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load spec for {path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.MetroNetWithAttention
    finally:
        if sys.path and sys.path[0] == pr:
            sys.path.pop(0)


def _is_legacy_gated_fusion(keys: List[str]) -> bool:
    return any("gated_fusion.branch_intent" in k for k in keys)


def load_model(
    cfg: Config,
    ckpt: Path,
    device: torch.device,
    arch: str = "auto",
) -> nn.Module:
    raw = _raw_state_dict(ckpt, device)
    key_list = list(raw.keys())
    if arch == "auto":
        arch = "metronet" if _is_legacy_gated_fusion(key_list) else "pga"
    elif arch == "metronet" and not _is_legacy_gated_fusion(key_list):
        print("[WARN] --arch metronet but checkpoint has no branch_intent keys; loading MetroNet anyway.")

    if arch == "metronet":
        MetroNetWithAttention = _import_metro_net_with_attention(ROOT.parent)
        model = MetroNetWithAttention(
            cfg,
            use_temporal_attention=getattr(cfg, "USE_TEMPORAL_ATTENTION", True),
            use_gated_fusion=getattr(cfg, "USE_GATED_FUSION", True),
            use_se=getattr(cfg, "USE_SE_BLOCKS", True),
        ).to(device)
        print("[INFO] Architecture: MetroNetWithAttention (legacy checkpoint, branch_intent gating).")
        print("[INFO] Legacy GatedFusion uses branch_intent (Conv+Sigmoid); flow noise can affect G.")
    else:
        model = PGA_STGCN(
            cfg,
            use_temporal_attention=getattr(cfg, "USE_TEMPORAL_ATTENTION", True),
            use_gated_fusion=getattr(cfg, "USE_GATED_FUSION", True),
            use_se=getattr(cfg, "USE_SE_BLOCKS", True),
        ).to(device)
        print("[INFO] Architecture: PGA_STGCN (gate_conv gating).")
        print(
            "[INFO] PGA GatedFusion: intent normalized along C=1 -> X_norm ~0; "
            "gate may be invariant to optical-flow noise (sigma on ch1)."
        )

    # Dense A in ckpt vs sparse A in model — skip fixed topology buffers.
    state = {
        k: v
        for k, v in raw.items()
        if not (k.endswith(".A") or k.endswith(".mask"))
    }
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"[WARN] load_state_dict missing keys (first 8): {missing[:8]}")
    if unexpected:
        print(f"[WARN] load_state_dict unexpected keys (first 8): {unexpected[:8]}")
    model.eval()
    return model


def density_labels_and_proxy(data: Any) -> Tuple[Optional[np.ndarray], Optional[str]]:
    for key in ("density", "crowd_level", "occupancy", "density_level"):
        if key in data:
            return data[key], key
    return None, None


def compute_density_split(
    X: np.ndarray, test_indices: np.ndarray, frac: float = 0.3
) -> Tuple[np.ndarray, np.ndarray]:
    """Per-sample density = mean load channel over (T, V). Bottom/top frac on test subset."""
    x_test = X[test_indices]
    dens = x_test[:, 0, :, :].mean(axis=(1, 2))
    order = np.argsort(dens)
    n = len(order)
    k = max(1, int(frac * n))
    low_local = order[:k]
    high_local = order[-k:]
    idx_low = test_indices[low_local]
    idx_high = test_indices[high_local]
    return idx_low, idx_high


def compute_density_groups(
    data: Any,
    X: np.ndarray,
    test_indices: np.ndarray,
    frac: float = 0.3,
) -> Tuple[np.ndarray, np.ndarray, str]:
    """
    Step 0:
      1) Try existing density partition labels (low/medium/high or numeric bins).
      2) If unavailable, fallback to density_score=mean(X_c) and quantile split.
    """
    labels, label_key = density_labels_and_proxy(data)
    if labels is not None:
        labels = np.asarray(labels)
        labels_test = labels[test_indices]
        if labels_test.dtype.kind in ("U", "S", "O"):
            labels_str = np.array([str(x).strip().lower() for x in labels_test], dtype=object)
            low_mask = np.isin(labels_str, ["low", "low_density", "low-density"])
            high_mask = np.isin(labels_str, ["high", "high_density", "high-density"])
            if low_mask.any() and high_mask.any():
                return test_indices[low_mask], test_indices[high_mask], f"existing_label:{label_key}"
        elif labels_test.dtype.kind in ("i", "u", "f"):
            uniq = np.unique(labels_test)
            if uniq.size >= 3:
                # assume ordinal labels: min->low, max->high
                return (
                    test_indices[labels_test == uniq.min()],
                    test_indices[labels_test == uniq.max()],
                    f"existing_numeric:{label_key}",
                )
    low, high = compute_density_split(X, test_indices, frac=frac)
    return low, high, "proxy_mean_Xc_quantile30"


@torch.no_grad()
def collect_paired_metrics(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    sigma: float,
) -> Dict[str, Any]:
    """
    Step 1 + Step 2:
      For each sample with paired inputs (clean/noisy):
        G_mean = mean(G_noisy)
        G_std = std(G_noisy)
        Delta_G = mean(G_clean - G_noisy)
    Also compute noisy-region stats requested in additional analysis:
      noise_map = |X_i_noisy - X_i_clean|
      mask = noise_map > percentile(70)
      mean_G_noisy_region, p10/p50/p90 on G_noisy[mask]
    """
    g_mean_samples: List[torch.Tensor] = []
    g_std_samples: List[torch.Tensor] = []
    delta_g_samples: List[torch.Tensor] = []
    g_noisy_region_vals: List[torch.Tensor] = []

    for x, _y in loader:
        x_clean = x.to(device).clone()
        x_noisy = x_clean.clone()
        if sigma > 0:
            x_noisy[:, 1:2, :, :] = x_noisy[:, 1:2, :, :] + sigma * torch.randn_like(
                x_noisy[:, 1:2, :, :]
            )

        _pred_clean, G_clean = model(x_clean, True)
        _pred_noisy, G_noisy = model(x_noisy, True)
        if G_clean is None or G_noisy is None:
            raise RuntimeError("G is None; ensure use_gated_fusion=True.")
        # G: (B, T, V, 1) -> (B, T, V)
        Gc = G_clean.detach().squeeze(-1)
        Gn = G_noisy.detach().squeeze(-1)

        noise_map = (x_noisy[:, 1, :, :] - x_clean[:, 1, :, :]).abs()  # (B, T, V)
        B = noise_map.shape[0]
        for b in range(B):
            gnb = Gn[b]
            gcb = Gc[b]
            g_mean_samples.append(gnb.mean())
            g_std_samples.append(gnb.std(unbiased=False))
            delta_g_samples.append((gcb - gnb).mean())

            flat = noise_map[b].reshape(-1)
            thr = torch.quantile(flat, 0.7)
            mask = noise_map[b] > thr
            # sigma==0 can produce all-zero map and empty mask; fallback to all cells.
            if not mask.any():
                mask = torch.ones_like(mask, dtype=torch.bool)
            g_noisy_region_vals.append(gnb[mask].reshape(-1))

    g_mean_t = torch.stack(g_mean_samples)
    g_std_t = torch.stack(g_std_samples)
    delta_g_t = torch.stack(delta_g_samples)
    g_noisy_region_t = torch.cat(g_noisy_region_vals, dim=0)
    p10, p50, p90 = torch.quantile(
        g_noisy_region_t, torch.tensor([0.1, 0.5, 0.9], device=g_noisy_region_t.device)
    )
    return {
        "mean_G_mean": float(g_mean_t.mean().item()),
        "std_G_mean": float(g_mean_t.std(unbiased=False).item()),
        "mean_G_std": float(g_std_t.mean().item()),
        "std_G_std": float(g_std_t.std(unbiased=False).item()),
        "mean_Delta_G": float(delta_g_t.mean().item()),
        "std_Delta_G": float(delta_g_t.std(unbiased=False).item()),
        "mean_G_noisy_region": float(g_noisy_region_t.mean().item()),
        "p10": float(p10.item()),
        "p50": float(p50.item()),
        "p90": float(p90.item()),
    }


@torch.no_grad()
def collect_flat_g_by_sigma(
    model: nn.Module,
    full: MetroDatasetFromFile,
    sample_indices: np.ndarray,
    device: torch.device,
    sigma_list: List[float],
    batch_size: int = 64,
    max_batches: int = 30,
) -> Dict[float, np.ndarray]:
    """Flatten all gate values under each noise level (for histogram / KDE)."""
    subset = Subset(full, sample_indices.tolist())
    loader = DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=0)
    buckets: Dict[float, List[np.ndarray]] = {s: [] for s in sigma_list}
    for bi, (x, _y) in enumerate(loader):
        if bi >= max_batches:
            break
        x = x.to(device)
        for sigma in sigma_list:
            xb = x.clone()
            if sigma > 0:
                xb[:, 1:2, :, :] = xb[:, 1:2, :, :] + sigma * torch.randn_like(xb[:, 1:2, :, :])
            _p, G = model(xb, True)
            if G is None:
                raise RuntimeError("G is None")
            buckets[sigma].append(G.detach().cpu().numpy().ravel())
    return {s: np.concatenate(v) if v else np.array([]) for s, v in buckets.items()}


@torch.no_grad()
def forward_one(
    model: nn.Module, x: torch.Tensor, device: torch.device, sigma: float
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x = x.to(device).unsqueeze(0).clone()
    if sigma > 0:
        x[:, 1:2, :, :] = x[:, 1:2, :, :] + sigma * torch.randn_like(x[:, 1:2, :, :])
    pred, G = model(x, True)
    if G is None:
        raise RuntimeError("G is None")
    # G: (1, T, V, 1) -> (T, V)
    G2 = G.squeeze(0).squeeze(-1)
    return x.squeeze(0).cpu(), G2.cpu(), pred.squeeze(0).cpu()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--arch",
        type=str,
        choices=("auto", "pga", "metronet"),
        default="auto",
        help="auto: infer from checkpoint (branch_intent -> metronet, else pga).",
    )
    parser.add_argument(
        "--dist_max_batches",
        type=int,
        default=30,
        help="Max batches from test split for gate distribution panels (c1/c2).",
    )
    args = parser.parse_args()

    project_root = ROOT.parent
    data_path = resolve_dataset_path(project_root)
    ckpt_path = resolve_checkpoint(project_root, args.checkpoint)
    out_dir = Path(args.output_dir) if args.output_dir else ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cfg = Config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg.DEVICE = device

    print(f"[INFO] Dataset: {data_path}")
    print(f"[INFO] Checkpoint: {ckpt_path}")
    print(f"[INFO] Device: {device}")
    print(
        "[AUDIT Step 1] Existing project loss: `PGA-STGCN/train_metro_gated_regularized.py` uses\n"
        "  total_loss = MAE(y_hat, y) + lambda_gate * mean(|G|) on noisy-batch samples,\n"
        "  lambda_gate=0.1 (>0), included in backward (not disabled by default).\n"
        "  Optional experiment-only objective: `scripts/finetune_gate_noise_aware.py` "
        "(MSE between G_mean and target=1-sigma/sigma_max, gate params only)."
    )

    raw = np.load(str(data_path), allow_pickle=True)

    full = MetroDatasetFromFile(str(data_path), normalize=True)
    n = len(full)
    train_size = int(n * 0.7)
    val_size = int(n * 0.15)
    test_size = n - train_size - val_size
    gen = torch.Generator().manual_seed(42)
    _train_set, _val_set, test_set = random_split(
        full, [train_size, val_size, test_size], generator=gen
    )
    test_indices = np.array(test_set.indices, dtype=np.int64)
    idx_low, idx_high, density_mode = compute_density_groups(raw, full.X, test_indices, frac=0.3)
    print(f"[INFO] Density grouping mode: {density_mode}")
    print(f"[INFO] Test size={len(test_indices)}, low-density subset={len(idx_low)}, high-density subset={len(idx_high)}")

    model = load_model(cfg, ckpt_path, device, arch=args.arch)

    sigma_list = [0.0, 0.05, 0.10, 0.20]
    results: Dict[str, List[Dict[str, float]]] = {
        "low_density": [],
        "high_density": [],
    }

    for sigma in sigma_list:
        for name, idx in [("low_density", idx_low), ("high_density", idx_high)]:
            subset = Subset(full, idx.tolist())
            loader = DataLoader(
                subset, batch_size=args.batch_size, shuffle=False, num_workers=0
            )
            stats = collect_paired_metrics(model, loader, device, sigma)
            stats["sigma"] = float(sigma)
            results[name].append(stats)
            print(
                f"  sigma={sigma:.2f} | {name}: "
                f"G_mean={stats['mean_G_mean']:.6f}±{stats['std_G_mean']:.6f}, "
                f"G_std={stats['mean_G_std']:.6f}±{stats['std_G_std']:.6f}, "
                f"Delta_G={stats['mean_Delta_G']:.6f}±{stats['std_Delta_G']:.6f}, "
                f"noisy_region_mean={stats['mean_G_noisy_region']:.6f}, "
                f"p10/p50/p90={stats['p10']:.6f}/{stats['p50']:.6f}/{stats['p90']:.6f}"
            )

    # Distribution data for panel (c): pooled test indices
    g_flat_by_sigma = collect_flat_g_by_sigma(
        model,
        full,
        test_indices,
        device,
        sigma_list,
        batch_size=args.batch_size,
        max_batches=args.dist_max_batches,
    )

    # ---- Figure layout (a) + (b) + (c) ----
    macaron_low = "#A7C7E7"
    macaron_high = "#FFB7B2"
    macaron_mint = "#B5EAD7"
    macaron_peach = "#FFD8B1"

    fig = plt.figure(figsize=(14, 34))
    # Row 0~1: (a1,a2,a3), Row2: b header, Row3~6 low case, Row7~10 high case, Row11: (c) — last row taller to avoid (c) overlap
    gs = fig.add_gridspec(
        12,
        2,
        height_ratios=[0.85, 0.85, 0.08, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.15],
        hspace=0.52,
        wspace=0.35,
    )
    sigmas = [t["sigma"] for t in results["low_density"]]
    xtick_labels = ["0", "0.05", "0.1", "0.2"]

    def _line_with_error(ax, metric_mean: str, metric_std: str, title: str, ylabel: str) -> None:
        yl = [t[metric_mean] for t in results["low_density"]]
        yh = [t[metric_mean] for t in results["high_density"]]
        el = [t[metric_std] for t in results["low_density"]]
        eh = [t[metric_std] for t in results["high_density"]]
        ax.errorbar(sigmas, yl, yerr=el, fmt="-o", color=macaron_low, label="low_density", capsize=3)
        ax.errorbar(sigmas, yh, yerr=eh, fmt="-o", color=macaron_high, label="high_density", capsize=3)
        ax.set_xticks(sigma_list)
        ax.set_xticklabels(xtick_labels)
        ax.set_xlim(-0.01, max(sigma_list) + 0.02)
        ax.set_xlabel("sigma")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.set_title(title, fontsize=10)
        ax.legend(loc="best", fontsize=8)

    ax_a1 = fig.add_subplot(gs[0, 0])
    ax_a2 = fig.add_subplot(gs[0, 1])
    ax_a3 = fig.add_subplot(gs[1, :])
    _line_with_error(ax_a1, "mean_G_mean", "std_G_mean", "(a1) mean(G) vs σ", "mean(G)")
    _line_with_error(ax_a2, "mean_G_std", "std_G_std", "(a2) std(G) vs σ", "std(G)")
    _line_with_error(ax_a3, "mean_Delta_G", "std_Delta_G", "(a3) ΔG vs σ", "ΔG")

    ax_b_hdr = fig.add_subplot(gs[2, :])
    ax_b_hdr.axis("off")
    ax_b_hdr.text(
        0.5,
        0.5,
        "(b) Case study: heatmaps = T×V (rows=history stations, cols=carriages)",
        ha="center",
        va="center",
        fontsize=11,
        transform=ax_b_hdr.transAxes,
    )

    def _case_data(case_idx: int, sigma_a: float = 0.05, sigma_b: float = 0.2) -> Dict[str, np.ndarray]:
        x0, y0 = full[case_idx]
        x_a, G_a, pred_a = forward_one(model, x0, device, sigma_a)
        torch.manual_seed(args.seed)
        x_b, G_b, pred_b = forward_one(model, x0, device, sigma_b)
        dg_ab = np.abs(G_a.numpy() - G_b.numpy())
        return {
            "Xi_a": x_a[1].numpy(),
            "Xi_b": x_b[1].numpy(),
            "G_a": G_a.numpy(),
            "G_b": G_b.numpy(),
            "DG_a": np.abs(G_a.numpy() - G_b.numpy()),
            "DG_b": dg_ab,
            "y": y0.numpy(),
            "pred_a": pred_a.numpy(),
            "pred_b": pred_b.numpy(),
        }

    low_case = _case_data(int(idx_low[0]), sigma_a=0.05, sigma_b=0.2)
    high_case = _case_data(int(idx_high[0]), sigma_a=0.05, sigma_b=0.2)

    def _heatmap_tv(ax, arr: np.ndarray, title: str, cmap: str, cbar_label: str) -> None:
        """arr: (T, V) — rows=station history index, cols=carriage."""
        T, V = arr.shape
        im = ax.imshow(arr, aspect="auto", cmap=cmap, origin="upper")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("carriage index v")
        ax.set_ylabel("history station t")
        ax.set_xticks(np.arange(V))
        ax.set_yticks(np.arange(T))
        cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, shrink=0.75)
        cb.ax.tick_params(labelsize=7)
        if cbar_label:
            cb.set_label(cbar_label, fontsize=7)

    def _draw_case_block(row_start: int, tag: str, d: Dict[str, np.ndarray]) -> None:
        V = d["y"].shape[0]
        carriages = np.arange(V)
        # Row 1: Optical Flow (channel 1, normalized flow)
        ax1 = fig.add_subplot(gs[row_start + 0, 0])
        ax2 = fig.add_subplot(gs[row_start + 0, 1])
        _heatmap_tv(
            ax1,
            d["Xi_a"],
            f"{tag}\nOptical flow X_i (σ=0.05)",
            "viridis",
            "flow (norm.)",
        )
        _heatmap_tv(
            ax2,
            d["Xi_b"],
            f"{tag}\nOptical flow X_i (σ=0.2)",
            "viridis",
            "flow (norm.)",
        )

        # Row 2: Gate G (mean over hidden C → T×V)
        ax3 = fig.add_subplot(gs[row_start + 1, 0])
        ax4 = fig.add_subplot(gs[row_start + 1, 1])
        g1_min, g1_max = d["G_a"].min(), d["G_a"].max()
        g2_min, g2_max = d["G_b"].min(), d["G_b"].max()
        _heatmap_tv(
            ax3,
            d["G_a"],
            f"{tag}\nGate G (σ=0.05)\nrange [{g1_min:.3f}, {g1_max:.3f}]",
            "viridis",
            "G",
        )
        _heatmap_tv(
            ax4,
            d["G_b"],
            f"{tag}\nGate G (σ=0.2)\nrange [{g2_min:.3f}, {g2_max:.3f}]",
            "viridis",
            "G",
        )

        # Row 3: single spanning panel |G(0.05)−G(0.2)| (avoid duplicate identical maps)
        ax5 = fig.add_subplot(gs[row_start + 2, :])
        dg = np.abs(d["G_a"] - d["G_b"])
        _heatmap_tv(
            ax5,
            dg,
            f"{tag}\n|G(σ=0.05) − G(σ=0.2)|  (gate change magnitude, T×V)",
            "coolwarm",
            "|ΔG|",
        )

        # Row 4: Prediction vs GT
        ax7 = fig.add_subplot(gs[row_start + 3, 0])
        ax8 = fig.add_subplot(gs[row_start + 3, 1])
        ax7.plot(carriages, d["y"], label="GT", color="#1f77b4")
        ax7.plot(carriages, d["pred_a"], label="Prediction", color="#ff7f0e")
        ax7.set_title(f"{tag} Prediction vs GT (sigma=0.05)")
        ax7.set_xlabel("carriage")
        ax7.set_ylabel("normalized load")
        ax7.grid(True, alpha=0.3)
        ax7.legend(fontsize=7)
        ax8.plot(carriages, d["y"], label="GT", color="#1f77b4")
        ax8.plot(carriages, d["pred_b"], label="Prediction", color="#ff7f0e")
        ax8.set_title(f"{tag} Prediction vs GT (sigma=0.2)")
        ax8.set_xlabel("carriage")
        ax8.set_ylabel("normalized load")
        ax8.grid(True, alpha=0.3)
        ax8.legend(fontsize=7)

    _draw_case_block(row_start=3, tag="Low-density", d=low_case)
    _draw_case_block(row_start=7, tag="High-density", d=high_case)

    # ---- (c) Gate distribution shift ----
    gs_c = gs[11, :].subgridspec(1, 3, wspace=0.42)
    ax_c1 = fig.add_subplot(gs_c[0, 0])
    ax_c2 = fig.add_subplot(gs_c[0, 1])
    ax_c3 = fig.add_subplot(gs_c[0, 2])
    sigma_colors = [macaron_low, macaron_peach, macaron_mint, macaron_high]
    for i, s in enumerate(sigma_list):
        arr = g_flat_by_sigma[s]
        if arr.size == 0:
            continue
        ax_c1.hist(
            arr,
            bins=40,
            density=True,
            alpha=0.42,
            color=sigma_colors[i % len(sigma_colors)],
            label=f"σ={s:g}",
        )
    ax_c1.set_xlabel("G (flattened)")
    ax_c1.set_ylabel("density")
    ax_c1.legend(fontsize=7, loc="upper left", framealpha=0.92)
    ax_c1.grid(True, alpha=0.3)
    ax_c1.set_title("(c1) Histogram of G (flattened)", fontsize=10)
    ax_c1.tick_params(labelsize=8)

    xs_grid = None
    try:
        from scipy.stats import gaussian_kde  # type: ignore

        lo = min(float(g_flat_by_sigma[s].min()) for s in sigma_list if g_flat_by_sigma[s].size)
        hi = max(float(g_flat_by_sigma[s].max()) for s in sigma_list if g_flat_by_sigma[s].size)
        xs_grid = np.linspace(lo, hi, 200)
        for i, s in enumerate(sigma_list):
            arr = g_flat_by_sigma[s]
            if arr.size < 5:
                continue
            sub = arr
            if sub.size > 4000:
                rng = np.random.default_rng(args.seed)
                sub = rng.choice(sub, size=4000, replace=False)
            kde = gaussian_kde(sub)
            ax_c2.plot(xs_grid, kde(xs_grid), color=sigma_colors[i % len(sigma_colors)], label=f"σ={s:g}")
    except Exception:
        ax_c2.text(0.5, 0.5, "scipy not available:\nKDE skipped", ha="center", va="center", transform=ax_c2.transAxes)
    ax_c2.set_xlabel("G")
    ax_c2.set_ylabel("KDE density")
    ax_c2.legend(fontsize=7, loc="upper left", framealpha=0.92)
    ax_c2.grid(True, alpha=0.3)
    ax_c2.set_title("(c2) KDE of G", fontsize=10)
    ax_c2.tick_params(labelsize=8)

    # Suppression mean(G_clean - G_noisy) vs sigma (same as Delta_G aggregate)
    supp_low_m = [t["mean_Delta_G"] for t in results["low_density"]]
    supp_low_e = [t["std_Delta_G"] for t in results["low_density"]]
    supp_high_m = [t["mean_Delta_G"] for t in results["high_density"]]
    supp_high_e = [t["std_Delta_G"] for t in results["high_density"]]
    ax_c3.errorbar(
        sigmas,
        supp_low_m,
        yerr=supp_low_e,
        fmt="-o",
        color=macaron_low,
        capsize=3,
        label="low_density",
    )
    ax_c3.errorbar(
        sigmas,
        supp_high_m,
        yerr=supp_high_e,
        fmt="-o",
        color=macaron_high,
        capsize=3,
        label="high_density",
    )
    ax_c3.set_xticks(sigma_list)
    ax_c3.set_xticklabels(["0", "0.05", "0.1", "0.2"])
    ax_c3.set_xlim(-0.01, max(sigma_list) + 0.02)
    ax_c3.set_xlabel("sigma")
    ax_c3.set_ylabel("mean(G_clean - G_noisy)")
    ax_c3.grid(True, alpha=0.3)
    ax_c3.legend(fontsize=8)
    ax_c3.set_title("(c3) mean(G_clean−G_noisy) vs σ", fontsize=10)
    ax_c3.tick_params(labelsize=8)

    # tight_layout clashes with nested gridspec + colorbars; use manual margins
    fig.subplots_adjust(left=0.07, right=0.96, top=0.96, bottom=0.03, hspace=0.58, wspace=0.38)
    fig.suptitle("Gate mechanism analysis", fontsize=14, y=0.995)

    # ---- Alternative case view: convert former heatmaps into line plots ----
    def _plot_line_case_panel(
        ax,
        a: np.ndarray,
        b: np.ndarray,
        title: str,
        ylabel: str,
        c_a: str = "#A7C7E7",
        c_b: str = "#FFB7B2",
    ) -> None:
        # a,b shape: (T, V) -> show per-time-step lines + mean profile
        T, V = a.shape
        x = np.arange(V)
        for t in range(T):
            ax.plot(x, a[t], color=c_a, alpha=0.25, linewidth=1.0)
            ax.plot(x, b[t], color=c_b, alpha=0.25, linewidth=1.0)
        ax.plot(x, a.mean(axis=0), color=c_a, linewidth=2.0, marker="o", label="sigma=0.05 mean")
        ax.plot(x, b.mean(axis=0), color=c_b, linewidth=2.0, marker="o", label="sigma=0.2 mean")
        ax.set_title(title)
        ax.set_xlabel("carriage")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="best")

    fig_line = plt.figure(figsize=(16, 18))
    gs_line = fig_line.add_gridspec(7, 2, height_ratios=[0.12, 1, 1, 1, 0.12, 1, 1], hspace=0.45, wspace=0.3)
    ax_lhdr = fig_line.add_subplot(gs_line[0, :])
    ax_lhdr.axis("off")
    ax_lhdr.text(0.5, 0.5, "(b-line) Case study in line plots", ha="center", va="center", fontsize=13, transform=ax_lhdr.transAxes)

    # Low-density block (3 rows x 2 cols)
    ax_l1 = fig_line.add_subplot(gs_line[1, 0])
    _plot_line_case_panel(ax_l1, low_case["Xi_a"], low_case["Xi_b"], "Low-density Optical Flow", "flow")
    ax_l2 = fig_line.add_subplot(gs_line[1, 1])
    _plot_line_case_panel(ax_l2, low_case["G_a"], low_case["G_b"], "Low-density Gate G", "gate")
    ax_l3 = fig_line.add_subplot(gs_line[2, 0])
    _plot_line_case_panel(
        ax_l3,
        np.abs(low_case["G_a"] - low_case["G_b"]),
        np.abs(low_case["G_a"] - low_case["G_b"]),
        "Low-density |G(0.05)-G(0.2)|",
        "|ΔG|",
        c_a="#B5EAD7",
        c_b="#B5EAD7",
    )
    ax_l4 = fig_line.add_subplot(gs_line[2, 1])
    v = np.arange(low_case["y"].shape[0])
    ax_l4.plot(v, low_case["y"], color="#1f77b4", marker="o", label="GT")
    ax_l4.plot(v, low_case["pred_a"], color="#FFD8B1", marker="o", label="Pred sigma=0.05")
    ax_l4.plot(v, low_case["pred_b"], color="#FFB7B2", marker="o", label="Pred sigma=0.2")
    ax_l4.set_title("Low-density Prediction vs GT")
    ax_l4.set_xlabel("carriage")
    ax_l4.set_ylabel("normalized load")
    ax_l4.grid(True, alpha=0.3)
    ax_l4.legend(fontsize=8)

    # High-density header + block
    ax_hhdr = fig_line.add_subplot(gs_line[4, :])
    ax_hhdr.axis("off")
    ax_hhdr.text(0.5, 0.5, "High-density sample", ha="center", va="center", fontsize=12, transform=ax_hhdr.transAxes)
    ax_h1 = fig_line.add_subplot(gs_line[5, 0])
    _plot_line_case_panel(ax_h1, high_case["Xi_a"], high_case["Xi_b"], "High-density Optical Flow", "flow")
    ax_h2 = fig_line.add_subplot(gs_line[5, 1])
    _plot_line_case_panel(ax_h2, high_case["G_a"], high_case["G_b"], "High-density Gate G", "gate")
    ax_h3 = fig_line.add_subplot(gs_line[6, 0])
    _plot_line_case_panel(
        ax_h3,
        np.abs(high_case["G_a"] - high_case["G_b"]),
        np.abs(high_case["G_a"] - high_case["G_b"]),
        "High-density |G(0.05)-G(0.2)|",
        "|ΔG|",
        c_a="#B5EAD7",
        c_b="#B5EAD7",
    )
    ax_h4 = fig_line.add_subplot(gs_line[6, 1])
    vh = np.arange(high_case["y"].shape[0])
    ax_h4.plot(vh, high_case["y"], color="#1f77b4", marker="o", label="GT")
    ax_h4.plot(vh, high_case["pred_a"], color="#FFD8B1", marker="o", label="Pred sigma=0.05")
    ax_h4.plot(vh, high_case["pred_b"], color="#FFB7B2", marker="o", label="Pred sigma=0.2")
    ax_h4.set_title("High-density Prediction vs GT")
    ax_h4.set_xlabel("carriage")
    ax_h4.set_ylabel("normalized load")
    ax_h4.grid(True, alpha=0.3)
    ax_h4.legend(fontsize=8)

    # Final checks
    warnings: List[str] = []
    # 1) not flat: at least one metric has visible range
    ranges = {}
    for metric in ("mean_G_mean", "mean_G_std", "mean_Delta_G"):
        ranges[f"low_{metric}"] = max(t[metric] for t in results["low_density"]) - min(
            t[metric] for t in results["low_density"]
        )
        ranges[f"high_{metric}"] = max(t[metric] for t in results["high_density"]) - min(
            t[metric] for t in results["high_density"]
        )
    if max(ranges.values()) <= 1e-4:
        warnings.append("Gate curves remain near-flat across sigma.")
    # 2) high_density gate lower than low_density for at least one indicator
    avg_low_gmean = float(np.mean([t["mean_G_mean"] for t in results["low_density"]]))
    avg_high_gmean = float(np.mean([t["mean_G_mean"] for t in results["high_density"]]))
    avg_low_gstd = float(np.mean([t["mean_G_std"] for t in results["low_density"]]))
    avg_high_gstd = float(np.mean([t["mean_G_std"] for t in results["high_density"]]))
    if not ((avg_high_gmean < avg_low_gmean) or (avg_high_gstd < avg_low_gstd)):
        warnings.append("high_density is not lower than low_density in Gate Mean/Std.")
    # 3) Delta_G rises with sigma
    low_d0 = results["low_density"][0]["mean_Delta_G"]
    low_d2 = results["low_density"][-1]["mean_Delta_G"]
    high_d0 = results["high_density"][0]["mean_Delta_G"]
    high_d2 = results["high_density"][-1]["mean_Delta_G"]
    if not ((low_d2 > low_d0) and (high_d2 > high_d0)):
        warnings.append("Delta_G does not increase from sigma=0 to sigma=0.2.")
    # 4) Case-study structural hint: high-density suppression map should be stronger on average
    if float(high_case["DG_b"].mean()) <= float(low_case["DG_b"].mean()):
        warnings.append("Case study does not show stronger suppression structure for high-density sample.")

    if warnings:
        print("[WARN] Final checks not fully satisfied:")
        for w in warnings:
            print(f"  - {w}")
        print("[WARN] Suggestion: adjust gate design if stronger noise sensitivity is required.")
    else:
        print("[OK] Final checks passed.")

    for pdf_path, png_path, svg_path in (
        (
            out_dir / "fig_gate_mechanism_final.pdf",
            out_dir / "fig_gate_mechanism_final.png",
            out_dir / "fig_gate_mechanism_final.svg",
        ),
        (
            out_dir / "fig_gate_noise_aware_paper.pdf",
            out_dir / "fig_gate_noise_aware_paper.png",
            out_dir / "fig_gate_noise_aware_paper.svg",
        ),
    ):
        fig.savefig(pdf_path, dpi=300, bbox_inches="tight")
        fig.savefig(png_path, dpi=300, bbox_inches="tight")
        fig.savefig(svg_path, bbox_inches="tight")
        print(f"[OK] Saved {pdf_path}")
        print(f"[OK] Saved {png_path}")
        print(f"[OK] Saved {svg_path}")
    plt.close(fig)

    # Save line-plot variant for mechanism readability
    for pdf_path, png_path, svg_path in (
        (
            out_dir / "fig_gate_mechanism_linecase.pdf",
            out_dir / "fig_gate_mechanism_linecase.png",
            out_dir / "fig_gate_mechanism_linecase.svg",
        ),
    ):
        fig_line.savefig(pdf_path, dpi=300, bbox_inches="tight")
        fig_line.savefig(png_path, dpi=300, bbox_inches="tight")
        fig_line.savefig(svg_path, bbox_inches="tight")
        print(f"[OK] Saved {pdf_path}")
        print(f"[OK] Saved {png_path}")
        print(f"[OK] Saved {svg_path}")
    plt.close(fig_line)


if __name__ == "__main__":
    main()
