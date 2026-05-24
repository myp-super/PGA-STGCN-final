"""
Plot real HZMetro zero-shot results from evaluation_results_real.json.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

project_root = Path(__file__).parent.parent.parent

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["font.size"] = 12
plt.rcParams["axes.unicode_minus"] = False


def main() -> None:
    in_path = project_root / "results/zero_shot/evaluation_results_real.json"
    if not in_path.exists():
        raise FileNotFoundError(f"Run evaluate_zero_shot_real.py first: {in_path}")

    with open(in_path, "r", encoding="utf-8") as f:
        results = json.load(f)

    alphas = [float(a) for a in results["alpha_levels"]]
    by_alpha = results["results_by_alpha"]
    sort_alpha = "1.0" if "1.0" in by_alpha else str(alphas[0])
    models = list(by_alpha[sort_alpha].keys())
    models = sorted(models, key=lambda m: by_alpha[sort_alpha][m]["MAE"])
    display = ["PGA-STGCN" if m == "PGA_STGCN" else m for m in models]

    colors = {1.0: "#A8D8EA", 0.5: "#AA96DA", 0.0: "#FCBAD3"}
    labels = {1.0: "alpha=1.0 (normal)", 0.5: "alpha=0.5 (partial)", 0.0: "alpha=0.0 (failure)"}

    x = np.arange(len(models))
    width = 0.23 if len(alphas) > 1 else 0.6
    offsets = np.linspace(-width, width, len(alphas)) if len(alphas) > 1 else [0.0]

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.8))
    ax = axes[0]
    ymax = 0.0
    for off, alpha in zip(offsets, alphas):
        key = str(alpha)
        vals = [by_alpha[key][m]["MAE"] for m in models]
        errs = [by_alpha[key][m].get("MAE_ci95", 0.0) for m in models]
        ymax = max(ymax, max(vals))
        bars = ax.bar(
            x + off,
            vals,
            width=width,
            color=colors.get(alpha, "#CFCFCF"),
            edgecolor="black",
            linewidth=0.4,
            yerr=errs,
            capsize=2,
            alpha=0.9,
            label=labels.get(alpha, f"alpha={alpha:g}"),
        )
        for i, b in enumerate(bars):
            if models[i] == "PGA_STGCN":
                b.set_linewidth(1.4)
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                b.get_height() + ymax * 0.012,
                f"{vals[i]:.2f}",
                ha="center",
                va="bottom",
                fontsize=6.5,
            )

    ax.set_xlabel("Model", fontsize=12, fontweight="bold")
    ax.set_ylabel("MAE (passengers)", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(display, rotation=40, ha="right", fontsize=10)
    ax.grid(axis="y", linestyle="--", alpha=0.3, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.legend(fontsize=9, frameon=True, loc="upper left")
    ax.set_ylim(0, ymax * 1.25)
    ax.set_title("Absolute MAE under flow degradation")

    # Relative degradation panel: ((MAE_alpha - MAE_1.0)/MAE_1.0)*100
    ax2 = axes[1]
    base = [by_alpha["1.0"][m]["MAE"] for m in models] if "1.0" in by_alpha else [by_alpha[str(alphas[0])][m]["MAE"] for m in models]
    for alpha in alphas:
        if alpha == 1.0:
            continue
        key = str(alpha)
        vals = [by_alpha[key][m]["MAE"] for m in models]
        rel = [((v - b) / (b + 1e-12)) * 100.0 for v, b in zip(vals, base)]
        ax2.plot(x, rel, marker="o", linewidth=2.0, label=labels.get(alpha, f"alpha={alpha:g}"))
    ax2.axhline(0.0, linestyle="--", linewidth=1.0, alpha=0.6)
    ax2.set_xticks(x)
    ax2.set_xticklabels(display, rotation=40, ha="right", fontsize=10)
    ax2.set_ylabel("Relative MAE change (%)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Model", fontsize=12, fontweight="bold")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.3)
    ax2.legend(fontsize=9, frameon=True, loc="best")
    ax2.set_title("Sensitivity to flow degradation")

    plt.tight_layout(pad=1.2)

    out_pdf = project_root / "results/zero_shot/zero_shot_comparison_real.pdf"
    out_png = project_root / "results/zero_shot/zero_shot_comparison_real.png"
    fig.savefig(out_pdf, format="pdf", dpi=300, bbox_inches="tight")
    fig.savefig(out_png, format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {out_pdf}")
    print(f"[OK] Saved {out_png}")


if __name__ == "__main__":
    main()
