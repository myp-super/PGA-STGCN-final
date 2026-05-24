"""
Gate strength intervention + full reporting aligned with `gate_mechanism_validation.py`.

Intervention (inference only): in GatedFusion, effective gate
    G' = (1 - alpha) * 1 + alpha * G
alpha=0: no learned multiplicative gating; alpha=1: nominal checkpoint behaviour.

-------------------------------------------------------------------------------
EXPERIMENT PROTOCOL (for paper / appendix)
-------------------------------------------------------------------------------
E1  Prediction grid (same train/val/test split as gate_mechanism_validation, seed=42).
    For each flow-noise level sigma in S (Gaussian on channel 1 only) and each
    alpha in A, record on three subsets:
      - full test split
      - low-density test subset  (bottom 30% of mean(load) on test, unless labels exist)
      - high-density test subset (top 30%)
    Metrics per cell: MAE, RMSE, MAPE (MAPE = mean(|err|/(|y|+eps))*100).

E2  Gate-contribution summaries (full test only, per sigma):
      Delta_* = metric(alpha=0) - metric(alpha=1)
      rel_gain_* = Delta_* / (metric(alpha=0) + eps)

E3  Nominal gate behaviour (alpha fixed at 1, no patch): paired clean vs noisy
    forward on low/high loaders — same statistics as validation (a1–a3):
      mean(G_noisy), std(G_noisy) per sample then mean±std across samples;
      Delta_G = mean(G_clean - G_noisy) per sample.

E4  Marginal distribution of G (alpha=1): subsample test batches, histogram + KDE
    over flattened G at each sigma (optional scipy).

E5  Case study: one low- and one high-density index; optical flow T×V at two
    sigmas; G at alpha=1; |G(0.05)-G(0.2)|; line plots GT vs pred at alpha=0
    and alpha=1 under the same sigma (isolates intervention effect on output).

Outputs:
  - fig_gate_alpha_intervention.{pdf,png,svg}   (metric + nominal-gate panels)
  - fig_gate_alpha_intervention_cases.{pdf,png,svg}  (optional, --no_cases to skip)
  - gate_alpha_intervention_metrics.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, random_split

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import Config  # type: ignore
from data.dataset import MetroDatasetFromFile  # type: ignore


def _load_gmv():
    p = ROOT / "scripts" / "gate_mechanism_validation.py"
    spec = importlib.util.spec_from_file_location("gmv", p)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {p}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _pga_gated_fusion_forward_with_alpha(
    self: nn.Module, x: torch.Tensor, alpha: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    x_count = x[:, 0:1, :, :]
    x_intent = x[:, 1:2, :, :]
    feat = self.branch_count(x_count)
    H_mean = feat.mean(dim=1, keepdim=True)
    H_std = feat.std(dim=1, keepdim=True, unbiased=False) + 1e-5
    H_norm = (feat - H_mean) / H_std
    X_mean = x_intent.mean(dim=1, keepdim=True)
    X_std = x_intent.std(dim=1, keepdim=True, unbiased=False) + 1e-5
    X_norm = (x_intent - X_mean) / X_std
    gate_input = torch.cat([H_norm, X_norm], dim=1)
    gate = torch.sigmoid(self.gate_conv(gate_input))
    ones = torch.ones_like(gate)
    gate_p = (1.0 - alpha) * ones + alpha * gate
    out = feat * gate_p
    return out, gate_p


def _legacy_gated_fusion_forward_with_alpha(
    self: nn.Module, x: torch.Tensor, alpha: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    x_count = x[:, 0:1, :, :]
    x_intent = x[:, 1:2, :, :]
    feat = self.branch_count(x_count)
    gate = self.branch_intent(x_intent)
    ones = torch.ones_like(gate)
    gate_p = (1.0 - alpha) * ones + alpha * gate
    out = feat * gate_p
    return out, gate_p


def _bind_gated_fusion_alpha(model: nn.Module, alpha: float) -> Tuple[Callable, Callable]:
    gf = getattr(model, "gated_fusion", None)
    if gf is None or isinstance(gf, nn.Identity):
        raise RuntimeError("Model has no GatedFusion; alpha intervention undefined.")

    orig = gf.forward
    if hasattr(gf, "gate_conv"):
        gf.forward = lambda x, a=alpha: _pga_gated_fusion_forward_with_alpha(gf, x, a)  # type: ignore[method-assign]
    elif hasattr(gf, "branch_intent"):
        gf.forward = lambda x, a=alpha: _legacy_gated_fusion_forward_with_alpha(gf, x, a)  # type: ignore[method-assign]
    else:
        raise RuntimeError("Unknown GatedFusion variant.")

    def restore() -> None:
        gf.forward = orig  # type: ignore[method-assign]

    return restore, orig


@torch.no_grad()
def eval_prediction_metrics(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    sigma: float,
    mape_eps: float = 1e-6,
) -> Dict[str, float]:
    model.eval()
    sum_abs = 0.0
    sum_sq = 0.0
    sum_ape = 0.0
    n = 0
    for x, y in loader:
        x = x.to(device).clone()
        y = y.to(device)
        if sigma > 0:
            x[:, 1:2, :, :] = x[:, 1:2, :, :] + sigma * torch.randn_like(x[:, 1:2, :, :])
        pred = model(x, False)
        err = pred - y
        sum_abs += err.abs().sum().item()
        sum_sq += (err * err).sum().item()
        sum_ape += (err.abs() / (y.abs() + mape_eps)).sum().item()
        n += y.numel()
    n = max(n, 1)
    return {
        "mae": sum_abs / n,
        "rmse": math.sqrt(sum_sq / n),
        "mape": 100.0 * sum_ape / n,
    }


@torch.no_grad()
def forward_one_alpha(
    model: nn.Module,
    x0: torch.Tensor,
    device: torch.device,
    sigma: float,
    alpha: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single sample: returns x (C,T,V) on CPU, G (T,V) or zeros, pred (V,) on CPU."""
    restore, _ = _bind_gated_fusion_alpha(model, alpha)
    try:
        x = x0.to(device).unsqueeze(0).clone()
        if sigma > 0:
            x[:, 1:2, :, :] = x[:, 1:2, :, :] + sigma * torch.randn_like(x[:, 1:2, :, :])
        pred, G = model(x, True)
        if G is None:
            raise RuntimeError("G is None; need gated fusion.")
        G2 = G.squeeze(0).squeeze(-1).cpu()
        return x.squeeze(0).cpu(), G2, pred.squeeze(0).cpu()
    finally:
        restore()


def _heatmap_tv(
    fig: plt.Figure,
    ax: plt.Axes,
    arr: np.ndarray,
    title: str,
    cmap: str,
    cbar_label: str,
    *,
    show_xlabel: bool = True,
    title_pad: float = 10.0,
) -> None:
    T, V = arr.shape
    im = ax.imshow(arr, aspect="auto", cmap=cmap, origin="upper")
    ax.set_title(title, fontsize=9, pad=title_pad)
    ax.set_ylabel("history station t")
    if show_xlabel:
        ax.set_xlabel("carriage index v")
    else:
        ax.set_xlabel("")
        ax.tick_params(axis="x", labelbottom=False)
    ax.set_xticks(np.arange(V))
    ax.set_yticks(np.arange(T))
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, shrink=0.75)
    cb.ax.tick_params(labelsize=7)
    if cbar_label:
        cb.set_label(cbar_label, fontsize=7)


def _print_protocol() -> None:
    print(
        "[PROTOCOL] Gate alpha intervention (see module docstring).\n"
        "  E1: MAE/RMSE/MAPE grid (test + low/high density) x (sigma, alpha).\n"
        "  E2: Delta & relative gain vs nominal gate (alpha=1).\n"
        "  E3: Nominal paired G stats vs sigma (same as gate_mechanism_validation panels a1-a3).\n"
        "  E4: Histogram/KDE of G at alpha=1.\n"
        "  E5: Case figure: flow + G + |G_high_sigma - G_low_sigma| + pred(alpha=0 vs 1) vs GT."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Alpha gate intervention with metrics aligned to gate_mechanism_validation.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--arch", type=str, choices=("auto", "pga", "metronet"), default="auto")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--alphas", type=str, default="0,0.25,0.5,0.75,1")
    parser.add_argument("--sigmas", type=str, default="0,0.05,0.1,0.2")
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument("--no_cases", action="store_true", help="Skip case-study figure.")
    parser.add_argument(
        "--dist_max_batches",
        type=int,
        default=30,
        help="Max batches for G histogram/KDE (test subsample).",
    )
    args = parser.parse_args()

    _print_protocol()
    gmv = _load_gmv()
    project_root = ROOT.parent
    data_path = gmv.resolve_dataset_path(project_root)
    ckpt_path = gmv.resolve_checkpoint(project_root, args.checkpoint)
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    alphas_user = [float(x) for x in args.alphas.split(",") if x.strip()]
    sigmas = [float(x) for x in args.sigmas.split(",") if x.strip()]
    alphas = sorted(set(alphas_user) | {0.0, 1.0})

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = Config()
    cfg.DEVICE = device

    full = MetroDatasetFromFile(str(data_path), normalize=True)
    n = len(full)
    train_size = int(n * 0.7)
    val_size = int(n * 0.15)
    test_size = n - train_size - val_size
    gen = torch.Generator().manual_seed(42)
    _tr, _va, test_set = random_split(full, [train_size, val_size, test_size], generator=gen)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=0)

    raw = np.load(str(data_path), allow_pickle=True)
    test_idx = np.array(test_set.indices, dtype=np.int64)
    idx_low, idx_high, density_mode = gmv.compute_density_groups(raw, full.X, test_idx, frac=0.3)
    low_loader = DataLoader(Subset(full, idx_low.tolist()), batch_size=args.batch_size, shuffle=False)
    high_loader = DataLoader(Subset(full, idx_high.tolist()), batch_size=args.batch_size, shuffle=False)

    print(f"[INFO] Dataset: {data_path}")
    print(f"[INFO] Checkpoint: {ckpt_path}")
    print(f"[INFO] Density mode: {density_mode} | test={len(test_idx)} low={len(idx_low)} high={len(idx_high)}")
    print(f"[INFO] Sigmas={sigmas} alphas={alphas}")

    model = gmv.load_model(cfg, ckpt_path, device, arch=args.arch)
    if isinstance(model.gated_fusion, nn.Identity):
        print("[ERROR] Identity gated_fusion; abort.")
        sys.exit(1)

    # ---- E1: prediction metrics grid ----
    Split = str
    metrics: Dict[Tuple[Split, float, float], Dict[str, float]] = {}
    loaders: Dict[Split, DataLoader] = {
        "test": test_loader,
        "low_density": low_loader,
        "high_density": high_loader,
    }
    for sigma in sigmas:
        for alpha in alphas:
            restore, _ = _bind_gated_fusion_alpha(model, alpha)
            try:
                for split, ld in loaders.items():
                    m = eval_prediction_metrics(model, ld, device, sigma)
                    metrics[(split, sigma, alpha)] = m
            finally:
                restore()
            m_t = metrics[("test", sigma, alpha)]
            print(
                f"sigma={sigma:g} alpha={alpha:g} | test MAE={m_t['mae']:.6f} "
                f"RMSE={m_t['rmse']:.6f} MAPE={m_t['mape']:.4f}%"
            )

    eps = 1e-8

    def _summary_for_metric(name: str) -> List[Dict[str, float]]:
        rows = []
        for sigma in sigmas:
            m0 = metrics[("test", sigma, 0.0)][name]
            m1 = metrics[("test", sigma, 1.0)][name]
            d = m0 - m1
            rows.append(
                {
                    "sigma": sigma,
                    f"{name}_a0": m0,
                    f"{name}_a1": m1,
                    f"delta_{name}": d,
                    f"rel_gain_{name}": d / (m0 + eps),
                }
            )
        return rows

    summary_mae = _summary_for_metric("mae")
    summary_rmse = _summary_for_metric("rmse")
    summary_mape = _summary_for_metric("mape")

    # ---- E3: nominal paired G (alpha=1, no patch) ----
    gate_paired: Dict[str, List[Dict[str, Any]]] = {"low_density": [], "high_density": []}
    for sigma in sigmas:
        for name, idx in [("low_density", idx_low), ("high_density", idx_high)]:
            ld = DataLoader(Subset(full, idx.tolist()), batch_size=args.batch_size, shuffle=False, num_workers=0)
            st = gmv.collect_paired_metrics(model, ld, device, sigma)
            st["sigma"] = float(sigma)
            gate_paired[name].append(st)

    # ---- E4: G marginals at alpha=1 ----
    g_flat_by_sigma = gmv.collect_flat_g_by_sigma(
        model,
        full,
        test_idx,
        device,
        sigmas,
        batch_size=args.batch_size,
        max_batches=args.dist_max_batches,
    )

    # ---- JSON ----
    def _serial_metrics() -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for (sp, s, a), v in metrics.items():
            out[f"{sp}_{s}_{a}"] = v
        return out

    metrics_path = out_dir / "gate_alpha_intervention_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "experiment": "E1–E5 see script docstring",
                "alphas": alphas,
                "sigmas": sigmas,
                "density_mode": density_mode,
                "per_split_sigma_alpha": _serial_metrics(),
                "summary_test_delta": {"mae": summary_mae, "rmse": summary_rmse, "mape": summary_mape},
                "gate_paired_nominal": gate_paired,
                "checkpoint": str(ckpt_path),
                "data": str(data_path),
            },
            f,
            indent=2,
        )
    print(f"[OK] Saved {metrics_path}")

    # ---- Main figure (aligned panels) ----
    macaron_low = "#A7C7E7"
    macaron_high = "#FFB7B2"
    macaron_mint = "#B5EAD7"
    macaron_peach = "#FFD8B1"
    sigma_colors = [macaron_low, macaron_peach, macaron_mint, macaron_high]

    fig = plt.figure(figsize=(14, 22))
    gs = fig.add_gridspec(
        7,
        2,
        height_ratios=[1, 1, 1, 1, 1, 0.95, 0.95],
        hspace=0.42,
        wspace=0.32,
    )

    def _plot_pred_vs_alpha(ax: plt.Axes, split: Split, ykey: str, title: str) -> None:
        for i, sigma in enumerate(sigmas):
            ys = [metrics[(split, sigma, a)][ykey] for a in alphas]
            ax.plot(
                alphas,
                ys,
                "-o",
                color=sigma_colors[i % len(sigma_colors)],
                label=f"σ={sigma:g}",
                linewidth=1.6,
            )
        ax.set_xlabel(r"$\alpha$ in $G^\prime=(1-\alpha)\mathbf{1}+\alpha G$")
        ax.set_ylabel(ykey.upper())
        ax.grid(True, alpha=0.3)
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=7, loc="best")

    ax00 = fig.add_subplot(gs[0, 0])
    ax01 = fig.add_subplot(gs[0, 1])
    _plot_pred_vs_alpha(ax00, "test", "mae", "(A1) MAE vs α — full test")
    _plot_pred_vs_alpha(ax01, "test", "rmse", "(A2) RMSE vs α — full test")

    ax10 = fig.add_subplot(gs[1, 0])
    ax11 = fig.add_subplot(gs[1, 1])
    _plot_pred_vs_alpha(ax10, "low_density", "mae", "(A3) MAE vs α — low density")
    _plot_pred_vs_alpha(ax11, "high_density", "mae", "(A4) MAE vs α — high density")

    ax20 = fig.add_subplot(gs[2, 0])
    ax21 = fig.add_subplot(gs[2, 1])
    _plot_pred_vs_alpha(ax20, "low_density", "rmse", "(A5) RMSE vs α — low density")
    _plot_pred_vs_alpha(ax21, "high_density", "rmse", "(A6) RMSE vs α — high density")

    # (B) Delta MAE / RMSE vs sigma
    ax30 = fig.add_subplot(gs[3, 0])
    xs = np.arange(len(sigmas))
    w = 0.35
    d_mae = [r["delta_mae"] for r in summary_mae]
    d_rmse = [r["delta_rmse"] for r in summary_rmse]
    ax30.bar(xs - w / 2, d_mae, width=w, color=macaron_low, label="ΔMAE")
    ax30.bar(xs + w / 2, d_rmse, width=w, color=macaron_high, label="ΔRMSE")
    ax30.set_xticks(xs)
    ax30.set_xticklabels([f"{s:g}" for s in sigmas])
    ax30.set_xlabel("Flow noise σ")
    ax30.set_ylabel("test Δmetric = metric(α=0) − metric(α=1)")
    ax30.set_title("(B1) Gate contribution vs σ (test)")
    ax30.legend(fontsize=8)
    ax30.grid(True, axis="y", alpha=0.3)

    ax31 = fig.add_subplot(gs[3, 1])
    ax31.plot(xs, [r["rel_gain_mae"] for r in summary_mae], "-o", color=macaron_low, label="MAE rel. gain")
    ax31.plot(xs, [r["rel_gain_rmse"] for r in summary_rmse], "-s", color=macaron_high, label="RMSE rel. gain")
    ax31.set_xticks(xs)
    ax31.set_xticklabels([f"{s:g}" for s in sigmas])
    ax31.set_xlabel("Flow noise σ")
    ax31.set_ylabel(r"$\Delta$ / metric($\alpha$=0)")
    ax31.set_title("(B2) Relative gain vs σ (test)")
    ax31.grid(True, alpha=0.3)
    ax31.legend(fontsize=8)

    # (C) Nominal G: same spirit as validation (a1–a3)
    gs_c = gs[4, :].subgridspec(1, 3, wspace=0.38)
    sigmas_l = [t["sigma"] for t in gate_paired["low_density"]]

    def _err_g(metric_mean: str, metric_std: str, title: str, yl: str, ax_c: plt.Axes) -> None:
        ylo = [t[metric_mean] for t in gate_paired["low_density"]]
        yhi = [t[metric_mean] for t in gate_paired["high_density"]]
        elo = [t[metric_std] for t in gate_paired["low_density"]]
        ehi = [t[metric_std] for t in gate_paired["high_density"]]
        ax_c.errorbar(sigmas_l, ylo, yerr=elo, fmt="-o", color=macaron_low, capsize=3, label="low")
        ax_c.errorbar(sigmas_l, yhi, yerr=ehi, fmt="-o", color=macaron_high, capsize=3, label="high")
        ax_c.set_xticks(sigmas)
        ax_c.set_xticklabels([f"{s:g}" for s in sigmas])
        ax_c.set_xlabel("σ")
        ax_c.set_ylabel(yl)
        ax_c.set_title(title, fontsize=9)
        ax_c.grid(True, alpha=0.3)
        ax_c.legend(fontsize=7)

    ax_c0 = fig.add_subplot(gs_c[0, 0])
    ax_c1 = fig.add_subplot(gs_c[0, 1])
    ax_c2 = fig.add_subplot(gs_c[0, 2])
    _err_g("mean_G_mean", "std_G_mean", "(C1) mean(G_noisy) vs σ", "mean(G)", ax_c0)
    _err_g("mean_G_std", "std_G_std", "(C2) std(G_noisy) vs σ", "std(G)", ax_c1)
    _err_g("mean_Delta_G", "std_Delta_G", "(C3) ΔG vs σ", "mean(G_clean−G_noisy)", ax_c2)

    # (D) Histogram + KDE
    gs_d = gs[5, :].subgridspec(1, 2, wspace=0.35)
    ax_d0 = fig.add_subplot(gs_d[0, 0])
    ax_d1 = fig.add_subplot(gs_d[0, 1])
    for i, s in enumerate(sigmas):
        arr = g_flat_by_sigma[s]
        if arr.size == 0:
            continue
        ax_d0.hist(
            arr,
            bins=40,
            density=True,
            alpha=0.42,
            color=sigma_colors[i % len(sigma_colors)],
            label=f"σ={s:g}",
        )
    ax_d0.set_xlabel("G (flattened, α=1)")
    ax_d0.set_ylabel("density")
    ax_d0.legend(fontsize=7, loc="upper left")
    ax_d0.grid(True, alpha=0.3)
    ax_d0.set_title("(D1) Histogram of G", fontsize=10)

    try:
        from scipy.stats import gaussian_kde  # type: ignore

        lo = min(float(g_flat_by_sigma[s].min()) for s in sigmas if g_flat_by_sigma[s].size)
        hi = max(float(g_flat_by_sigma[s].max()) for s in sigmas if g_flat_by_sigma[s].size)
        xs_grid = np.linspace(lo, hi, 200)
        for i, s in enumerate(sigmas):
            arr = g_flat_by_sigma[s]
            if arr.size < 5:
                continue
            sub = arr
            if sub.size > 4000:
                rng = np.random.default_rng(args.seed)
                sub = rng.choice(sub, size=4000, replace=False)
            kde = gaussian_kde(sub)
            ax_d1.plot(xs_grid, kde(xs_grid), color=sigma_colors[i % len(sigma_colors)], label=f"σ={s:g}")
    except Exception:
        ax_d1.text(0.5, 0.5, "scipy unavailable:\nKDE skipped", ha="center", va="center", transform=ax_d1.transAxes)
    ax_d1.set_xlabel("G")
    ax_d1.set_ylabel("KDE density")
    ax_d1.legend(fontsize=7, loc="upper left")
    ax_d1.grid(True, alpha=0.3)
    ax_d1.set_title("(D2) KDE of G (α=1)", fontsize=10)

    # (E) MAPE summary strip
    ax_e = fig.add_subplot(gs[6, :])
    for i, sigma in enumerate(sigmas):
        ys = [metrics[("test", sigma, a)]["mape"] for a in alphas]
        ax_e.plot(alphas, ys, "-o", color=sigma_colors[i % len(sigma_colors)], label=f"σ={sigma:g}", linewidth=1.6)
    ax_e.set_xlabel(r"$\alpha$")
    ax_e.set_ylabel("MAPE (%)")
    ax_e.set_title("(E) MAPE vs α — full test")
    ax_e.grid(True, alpha=0.3)
    ax_e.legend(fontsize=7, ncol=2, loc="best")

    fig.subplots_adjust(left=0.07, right=0.97, top=0.97, bottom=0.04)
    fig.suptitle(
        "Gate α intervention + nominal gate statistics (aligned with gate mechanism validation)",
        fontsize=12,
        y=0.995,
    )

    base = out_dir / "fig_gate_alpha_intervention"
    for ext in ("pdf", "png", "svg"):
        p = base.with_suffix(f".{ext}")
        kwargs = {"dpi": 300, "bbox_inches": "tight"} if ext != "svg" else {"bbox_inches": "tight"}
        fig.savefig(p, **kwargs)
        print(f"[OK] Saved {p}")
    plt.close(fig)

    # ---- E5: case figure ----
    if args.no_cases:
        return

    torch.manual_seed(args.seed)

    def _case_pack(case_idx: int) -> Dict[str, Any]:
        x0, y0 = full[case_idx]
        # G and noisy flow at two sigmas (alpha=1); set seed so σ=0.05 / 0.2 noise is reproducible
        torch.manual_seed(args.seed)
        x_a, G_a, _ = forward_one_alpha(model, x0, device, 0.05, 1.0)
        torch.manual_seed(args.seed + 1)
        x_b, G_b, _ = forward_one_alpha(model, x0, device, 0.2, 1.0)
        y_np = y0.numpy()
        V = y_np.shape[0]
        carriages = np.arange(V)
        # Predictions alpha=0 vs 1 at sigma=0.05 and 0.2 (same noise seeds as heatmaps)
        preds: Dict[Tuple[float, float], np.ndarray] = {}
        for sig, seed_off in ((0.05, 0), (0.2, 1)):
            for al in (0.0, 1.0):
                torch.manual_seed(args.seed + seed_off)
                _, _, pr = forward_one_alpha(model, x0, device, sig, al)
                preds[(sig, al)] = pr.numpy()
        return {
            "Xi_a": x_a[1].numpy(),
            "Xi_b": x_b[1].numpy(),
            "G_a": G_a.numpy(),
            "G_b": G_b.numpy(),
            "y": y_np,
            "carriages": carriages,
            "preds": preds,
        }

    low_pack = _case_pack(int(idx_low[0]))
    high_pack = _case_pack(int(idx_high[0]))

    fig_c = plt.figure(figsize=(14, 20))
    gs_c2 = fig_c.add_gridspec(
        10,
        2,
        height_ratios=[0.06, 1, 1, 1, 1.1, 0.08, 1, 1, 1, 1.1],
        hspace=0.62,
        wspace=0.32,
    )
    hdr0 = fig_c.add_subplot(gs_c2[0, :])
    hdr0.axis("off")
    hdr0.text(
        0.5,
        0.5,
        "(cases) Heatmaps: T×V — rows=history stations, cols=carriages; lines: GT vs pred under α intervention",
        ha="center",
        va="center",
        fontsize=11,
        transform=hdr0.transAxes,
    )

    def _draw_block(row0: int, tag: str, pack: Dict[str, Any]) -> None:
        ax1 = fig_c.add_subplot(gs_c2[row0, 0])
        ax2 = fig_c.add_subplot(gs_c2[row0, 1])
        _heatmap_tv(
            fig_c,
            ax1,
            pack["Xi_a"],
            f"{tag}\nOptical flow (σ=0.05)",
            "viridis",
            "flow",
            show_xlabel=False,
        )
        _heatmap_tv(
            fig_c,
            ax2,
            pack["Xi_b"],
            f"{tag}\nOptical flow (σ=0.2)",
            "viridis",
            "flow",
            show_xlabel=False,
        )
        ax3 = fig_c.add_subplot(gs_c2[row0 + 1, 0])
        ax4 = fig_c.add_subplot(gs_c2[row0 + 1, 1])
        _heatmap_tv(
            fig_c,
            ax3,
            pack["G_a"],
            f"{tag}\nG (α=1, σ=0.05)",
            "viridis",
            "G",
            show_xlabel=False,
        )
        _heatmap_tv(
            fig_c,
            ax4,
            pack["G_b"],
            f"{tag}\nG (α=1, σ=0.2)",
            "viridis",
            "G",
            show_xlabel=False,
        )
        ax5 = fig_c.add_subplot(gs_c2[row0 + 2, :])
        dg = np.abs(pack["G_a"] - pack["G_b"])
        _heatmap_tv(
            fig_c,
            ax5,
            dg,
            f"{tag}\n|G(σ=0.05)−G(σ=0.2)|  (hotspots = local sensitivity)",
            "coolwarm",
            "|ΔG|",
            show_xlabel=True,
            title_pad=12.0,
        )
        ax6 = fig_c.add_subplot(gs_c2[row0 + 3, 0])
        ax7 = fig_c.add_subplot(gs_c2[row0 + 3, 1])
        c = pack["carriages"]
        y = pack["y"]
        for ax, sig, title_s in [
            (ax6, 0.05, "σ=0.05"),
            (ax7, 0.2, "σ=0.2"),
        ]:
            ax.plot(c, y, "k-", label="GT", linewidth=2)
            ax.plot(c, pack["preds"][(sig, 1.0)], "-", color="#1f77b4", label="pred α=1", linewidth=1.5)
            ax.plot(c, pack["preds"][(sig, 0.0)], "--", color="#ff7f0e", label="pred α=0", linewidth=1.5)
            ax.set_title(f"{tag} {title_s}")
            ax.set_xlabel("carriage")
            ax.set_ylabel("normalized load")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=7)

    _draw_block(1, "Low-density", low_pack)
    _draw_block(6, "High-density", high_pack)

    fig_c.subplots_adjust(left=0.07, right=0.96, top=0.95, bottom=0.04, hspace=0.35)
    fig_c.suptitle("Case study: nominal G under noise + prediction with α=0 vs α=1", fontsize=12, y=0.998)

    base_c = out_dir / "fig_gate_alpha_intervention_cases"
    for ext in ("pdf", "png", "svg"):
        p = base_c.with_suffix(f".{ext}")
        kwargs = {"dpi": 300, "bbox_inches": "tight"} if ext != "svg" else {"bbox_inches": "tight"}
        fig_c.savefig(p, **kwargs)
        print(f"[OK] Saved {p}")
    plt.close(fig_c)


if __name__ == "__main__":
    main()
