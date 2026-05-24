"""
Modal sensitivity analysis on real HZMetro zero-shot protocol.

Outputs:
1) results/zero_shot/modal_sensitivity_table_real.csv
2) results/zero_shot/fig_modal_sensitivity_real.pdf/.png
3) results/zero_shot/fig_mae_alpha_real.pdf/.png
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from scripts.zero_shot.evaluate_zero_shot_real import (  # type: ignore
    build_segmented_dataset,
    discover_checkpoints,
    eval_historical_avg,
    forward_eval,
    load_processed_data,
    metric_triplet,
    model_factories,
)
from config import Config  # type: ignore


def run() -> None:
    out_dir = project_root / "results" / "zero_shot"
    out_dir.mkdir(parents=True, exist_ok=True)

    tensor_20 = load_processed_data("results/zero_shot/hzmetro_processed.npz")
    X, Y = build_segmented_dataset(
        tensor_20,
        history_window=3,
        segment_nodes=6,
        flow_feature_idx=1,
        use_diff_flow=False,
        max_capacity=120.0,
    )
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X).float(), torch.from_numpy(Y).float()),
        batch_size=128,
        shuffle=False,
        num_workers=0,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = Config()
    cfg.DEVICE = device
    cfg.NUM_NODES = 6
    cfg.HISTORY_STATIONS = 3
    cfg.HISTORY_WINDOW = 3

    fac = model_factories(cfg)
    ckpt_map = discover_checkpoints(project_root / "results/benchmark_20260206_091753/checkpoints")

    model_names = ["LSTM", "SimpleLSTM", "GraphWaveNet", "TGCN", "GAT_LSTM", "HistoricalAvg"]

    rows: List[Dict[str, float]] = []
    alpha_grid = [1.0, 0.5, 0.0]

    for name in model_names:
        if name not in fac:
            continue
        if name == "HistoricalAvg":
            yt, yp = eval_historical_avg(loader)
            m_base = metric_triplet(yt, yp)["MAE"]
            # HistoricalAvg does not use flow channel by design.
            m_flow0 = m_base
            # count=0 diagnostic for HistoricalAvg
            preds = []
            trues = []
            with torch.no_grad():
                for xb, yb in loader:
                    xb = xb.clone()
                    xb[:, 0:1] = 0
                    yp2 = xb[:, 0].mean(dim=1)
                    preds.append(yp2.numpy())
                    trues.append(yb.numpy())
            yt2 = np.concatenate(trues, axis=0)
            yp2 = np.concatenate(preds, axis=0)
            m_count0 = metric_triplet(yt2, yp2)["MAE"]
            mae_alpha = {1.0: m_base, 0.5: m_base, 0.0: m_base}
        else:
            ckpt = ckpt_map.get(name)
            if ckpt is None:
                continue
            model = fac[name]().to(device)
            state = torch.load(str(ckpt), map_location=device)
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            model.load_state_dict(state, strict=True)
            model.eval()

            # MAE(alpha)
            mae_alpha = {}
            for a in alpha_grid:
                yt, yp = forward_eval(
                    model,
                    loader,
                    device,
                    alpha=a,
                    sigma=0.2,
                    seed=0,
                    degrade_mode="realistic",
                    mask_with_alpha=True,
                )
                mae_alpha[a] = metric_triplet(yt, yp)["MAE"]

            m_base = mae_alpha[1.0]
            m_flow0 = mae_alpha[0.0]

            # count=0 diagnostic
            preds = []
            trues = []
            with torch.no_grad():
                for xb, yb in loader:
                    xb = xb.to(device).clone()
                    yb = yb.to(device)
                    xb[:, 0:1] = 0
                    yp2 = model(xb)
                    if isinstance(yp2, tuple):
                        yp2 = yp2[0]
                    preds.append(yp2.detach().cpu().numpy())
                    trues.append(yb.detach().cpu().numpy())
            yt2 = np.concatenate(trues, axis=0)
            yp2 = np.concatenate(preds, axis=0)
            m_count0 = metric_triplet(yt2, yp2)["MAE"]

        s_flow = (m_flow0 - m_base) / (m_base + 1e-12) * 100.0
        s_count = (m_count0 - m_base) / (m_base + 1e-12) * 100.0

        rows.append(
            {
                "Model": name,
                "MAE_base_alpha1": m_base,
                "MAE_alpha0_flow_zero": m_flow0,
                "MAE_count_zero": m_count0,
                "S_flow_percent": s_flow,
                "S_count_percent": s_count,
                "MAE_alpha_1.0": mae_alpha[1.0],
                "MAE_alpha_0.5": mae_alpha[0.5],
                "MAE_alpha_0.0": mae_alpha[0.0],
            }
        )

    # Save table
    csv_path = out_dir / "modal_sensitivity_table_real.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[OK] Saved {csv_path}")

    # Figure A: S_flow vs S_count
    display = ["PGA-STGCN" if r["Model"] == "PGA_STGCN" else r["Model"] for r in rows]
    x = np.arange(len(rows))
    w = 0.36
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    ax.bar(x - w / 2, [r["S_flow_percent"] for r in rows], width=w, label="S_flow (%)", color="#AA96DA", edgecolor="black", linewidth=0.4)
    ax.bar(x + w / 2, [r["S_count_percent"] for r in rows], width=w, label="S_count (%)", color="#A8D8EA", edgecolor="black", linewidth=0.4)
    ax.axhline(0, color="black", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(display, rotation=35, ha="right")
    ax.set_ylabel("Relative MAE increase (%)")
    ax.set_title("Modal sensitivity: flow vs count")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.legend()
    plt.tight_layout()
    fig.savefig(out_dir / "fig_modal_sensitivity_real.pdf", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / "fig_modal_sensitivity_real.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {out_dir / 'fig_modal_sensitivity_real.pdf'}")

    # Figure B: MAE(alpha)
    fig2, ax2 = plt.subplots(figsize=(9.8, 5.2))
    for r in rows:
        ys = [r["MAE_alpha_1.0"], r["MAE_alpha_0.5"], r["MAE_alpha_0.0"]]
        label = "PGA-STGCN" if r["Model"] == "PGA_STGCN" else r["Model"]
        ax2.plot(alpha_grid, ys, marker="o", linewidth=2, label=label)
    ax2.set_xlabel("alpha")
    ax2.set_ylabel("MAE (passengers)")
    ax2.set_title("MAE under progressive flow degradation")
    ax2.grid(True, linestyle="--", alpha=0.3)
    ax2.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    fig2.savefig(out_dir / "fig_mae_alpha_real.pdf", dpi=300, bbox_inches="tight")
    fig2.savefig(out_dir / "fig_mae_alpha_real.png", dpi=300, bbox_inches="tight")
    plt.close(fig2)
    print(f"[OK] Saved {out_dir / 'fig_mae_alpha_real.pdf'}")


if __name__ == "__main__":
    run()
