"""
Real HZMetro zero-shot evaluation (no mock inference).

Protocol:
1) Keep trained 6-node checkpoints unchanged.
2) Build HZMetro samples by sliding both time and station segments:
   - history window: H
   - station segment length: 6 (matches checkpoints)
   - for each time t and station start s, predict next-step load for s:s+6
3) Apply visual degradation family on flow channel:
   X_i' = alpha * X_i + sigma * N(0,1)
4) Report mean/std/95%CI over random seeds.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

project_root = Path(__file__).parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))


def load_processed_data(data_path: str = "results/zero_shot/hzmetro_processed.npz") -> np.ndarray:
    full_path = project_root / data_path
    if not full_path.exists():
        raise FileNotFoundError(f"Processed data not found at {full_path}")
    data = np.load(str(full_path), allow_pickle=True)
    tensor_20 = data["tensor_20"]  # (V,T,F)
    print(f"Loaded HZMetro tensor: {tensor_20.shape}")
    return tensor_20


def build_segmented_dataset(
    tensor_20: np.ndarray,
    history_window: int = 3,
    segment_nodes: int = 6,
    flow_feature_idx: int = 1,
    use_diff_flow: bool = False,
    max_capacity: float = 120.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert (20 stations) to many 6-node zero-shot samples.
    X: (N,2,H,6), Y: (N,6), both normalized in training-like scale.
    """
    v_total, t_total, f_dim = tensor_20.shape
    if v_total < segment_nodes:
        raise ValueError(f"Need at least {segment_nodes} stations, got {v_total}")
    if t_total <= history_window:
        raise ValueError(f"Need T > history_window, got T={t_total}, H={history_window}")

    count_full = tensor_20[:, :, 0].astype(np.float32)
    if use_diff_flow or flow_feature_idx < 0 or flow_feature_idx >= f_dim:
        flow_full = np.diff(count_full, axis=1, prepend=count_full[:, [0]])
    else:
        flow_full = tensor_20[:, :, flow_feature_idx].astype(np.float32)

    xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []

    n_starts = v_total - segment_nodes + 1
    for t in range(history_window, t_total):
        for s in range(n_starts):
            c_hist = count_full[s : s + segment_nodes, t - history_window : t].T  # (H,6)
            f_hist = flow_full[s : s + segment_nodes, t - history_window : t].T
            y_next = count_full[s : s + segment_nodes, t]  # (6,)

            x = np.zeros((2, history_window, segment_nodes), dtype=np.float32)
            x[0] = c_hist / max_capacity
            # Flow channel standardized globally to stabilize model input.
            x[1] = f_hist
            xs.append(x)
            ys.append((y_next / max_capacity).astype(np.float32))

    X = np.stack(xs, axis=0)
    Y = np.stack(ys, axis=0)

    flow_mu = float(X[:, 1].mean())
    flow_sd = float(X[:, 1].std() + 1e-6)
    X[:, 1] = (X[:, 1] - flow_mu) / flow_sd

    print(f"Segmented zero-shot dataset: X={X.shape}, Y={Y.shape}")
    return X, Y


def _load_baselines_file_module():
    p = project_root / "models" / "baselines.py"
    spec = importlib.util.spec_from_file_location("baselines_file_module", p)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {p}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def discover_checkpoints(checkpoints_dir: Path) -> Dict[str, Path]:
    if not checkpoints_dir.exists():
        raise FileNotFoundError(f"Checkpoints directory not found: {checkpoints_dir}")
    out: Dict[str, Path] = {}
    for p in checkpoints_dir.glob("*_best.pth"):
        out[p.name.replace("_best.pth", "")] = p
    return out


def model_factories(cfg) -> Dict[str, Callable[[], nn.Module]]:
    from models import PGA_STGCN, VanillaSTGCN, LSTM, TGCN, GraphWaveNet_Baseline  # type: ignore
    from models.historical_avg import HistoricalAvg  # type: ignore

    fac: Dict[str, Callable[[], nn.Module]] = {
        "PGA_STGCN": lambda: PGA_STGCN(
            cfg, use_temporal_attention=True, use_gated_fusion=True, use_se=True
        ),
        "VanillaSTGCN": lambda: VanillaSTGCN(cfg),
        "LSTM": lambda: LSTM(cfg),
        "TGCN": lambda: TGCN(cfg),
        "GraphWaveNet": lambda: GraphWaveNet_Baseline(cfg),
        "HistoricalAvg": lambda: HistoricalAvg(cfg),
    }

    mod = _load_baselines_file_module()
    fac["SimpleLSTM"] = lambda: mod.SimpleLSTM(cfg)
    fac["GAT_LSTM"] = lambda: mod.GAT_LSTM(cfg)

    try:
        from models.baselines.stid_wrapper import STID_Baseline  # type: ignore

        fac["STID"] = lambda: STID_Baseline(cfg)
    except Exception:
        pass
    try:
        from models.baselines.pdformer_wrapper import PDFormer_Baseline  # type: ignore

        fac["PDFormer"] = lambda: PDFormer_Baseline(cfg)
    except Exception:
        pass
    try:
        from models.baselines.stgode_wrapper import STGODE_Baseline  # type: ignore

        fac["STGODE"] = lambda: STGODE_Baseline(cfg)
    except Exception:
        pass
    try:
        from models.baselines.staeformer_wrapper import STAEformer_Baseline  # type: ignore

        fac["STAEformer"] = lambda: STAEformer_Baseline(cfg)
    except Exception:
        pass

    return fac


def strict_load(model: nn.Module, ckpt: Path, device: torch.device) -> None:
    state = torch.load(str(ckpt), map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise TypeError(f"Unexpected checkpoint format: {ckpt}")
    model.load_state_dict(state, strict=True)


def metric_triplet(y_true: np.ndarray, y_pred: np.ndarray, max_capacity: float = 120.0) -> Dict[str, float]:
    yt = (y_true.reshape(-1) * max_capacity).astype(np.float64)
    yp = (y_pred.reshape(-1) * max_capacity).astype(np.float64)
    mae = float(np.mean(np.abs(yt - yp)))
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
    nz = np.abs(yt) > 1e-8
    mape = float(np.mean(np.abs((yt[nz] - yp[nz]) / yt[nz])) * 100.0) if np.any(nz) else float("nan")
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape}


def summarize(seed_metrics: List[Dict[str, float]]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    n = max(1, len(seed_metrics))
    z = 1.96
    for k in ("MAE", "RMSE", "MAPE"):
        vals = np.array([m[k] for m in seed_metrics], dtype=np.float64)
        mean = float(np.nanmean(vals))
        std = float(np.nanstd(vals))
        ci95 = float(z * std / math.sqrt(n))
        out[k] = mean
        out[f"{k}_std"] = std
        out[f"{k}_ci95"] = ci95
    return out


@torch.no_grad()
def forward_eval(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    alpha: float,
    sigma: float,
    seed: int,
    degrade_mode: str = "realistic",
    mask_with_alpha: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    preds: List[np.ndarray] = []
    trues: List[np.ndarray] = []
    model.eval()
    for xb, yb in loader:
        xb = xb.to(device).clone()
        yb = yb.to(device)
        flow = xb[:, 1:2]
        flow = alpha * flow

        if degrade_mode == "realistic":
            # Sensor dropout/occlusion: when alpha decreases, keep probability decreases.
            if mask_with_alpha and alpha < 1.0:
                keep = torch.rand(flow.shape, generator=g, device=device) < alpha
                flow = flow * keep.to(flow.dtype)
            # Additive corruption proportional to degradation severity.
            if sigma > 0:
                flow = flow + (1.0 - alpha) * sigma * torch.randn(
                    flow.shape, generator=g, device=device, dtype=flow.dtype
                )
        else:
            if sigma > 0:
                flow = flow + sigma * torch.randn(
                    flow.shape, generator=g, device=device, dtype=flow.dtype
                )

        xb[:, 1:2] = flow
        yp = model(xb)
        if isinstance(yp, tuple):
            yp = yp[0]
        preds.append(yp.detach().cpu().numpy())
        trues.append(yb.detach().cpu().numpy())
    return np.concatenate(trues, axis=0), np.concatenate(preds, axis=0)


@torch.no_grad()
def eval_historical_avg(loader: DataLoader) -> Tuple[np.ndarray, np.ndarray]:
    preds: List[np.ndarray] = []
    trues: List[np.ndarray] = []
    for xb, yb in loader:
        yp = xb[:, 0].mean(dim=1)
        preds.append(yp.numpy())
        trues.append(yb.numpy())
    return np.concatenate(trues, axis=0), np.concatenate(preds, axis=0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real HZMetro zero-shot evaluation (segmented 6-node protocol).")
    parser.add_argument("--data_path", type=str, default="results/zero_shot/hzmetro_processed.npz")
    parser.add_argument("--output_path", type=str, default="results/zero_shot/evaluation_results_real.json")
    parser.add_argument("--checkpoints_dir", type=str, default="results/benchmark_20260206_091753/checkpoints")
    parser.add_argument("--history_window", type=int, default=3)
    parser.add_argument("--flow_feature_idx", type=int, default=1)
    parser.add_argument("--use_diff_flow", action="store_true")
    parser.add_argument("--alphas", type=str, default="1.0,0.5,0.0")
    parser.add_argument("--sigmas", type=str, default="0.0")
    parser.add_argument("--seeds", type=str, default="0,1,2,3,4")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--max_capacity", type=float, default=120.0)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--include_historical_avg", action="store_true")
    parser.add_argument(
        "--degrade_mode",
        type=str,
        default="realistic",
        choices=["scale_only", "realistic"],
        help="scale_only: X_i'=alpha*X_i; realistic: scale + masking + noise.",
    )
    parser.add_argument(
        "--mask_with_alpha",
        action="store_true",
        default=True,
        help="In realistic mode, apply Bernoulli mask on flow with keep_prob=alpha.",
    )
    return parser.parse_args()


def main() -> Dict[str, Any]:
    args = parse_args()
    tensor_20 = load_processed_data(args.data_path)
    X, Y = build_segmented_dataset(
        tensor_20,
        history_window=args.history_window,
        segment_nodes=6,
        flow_feature_idx=args.flow_feature_idx,
        use_diff_flow=args.use_diff_flow,
        max_capacity=args.max_capacity,
    )
    dataset = TensorDataset(torch.from_numpy(X).float(), torch.from_numpy(Y).float())
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from config import Config

    cfg = Config()
    cfg.DEVICE = device
    cfg.NUM_NODES = 6
    cfg.HISTORY_STATIONS = args.history_window
    cfg.HISTORY_WINDOW = args.history_window

    ckpts = discover_checkpoints(project_root / args.checkpoints_dir)
    fac = model_factories(cfg)

    requested = [
        "PGA_STGCN",
        "STGODE",
        "LSTM",
        "STID",
        "STAEformer",
        "SimpleLSTM",
        "VanillaSTGCN",
        "HistoricalAvg",
        "GraphWaveNet",
        "TGCN",
        "GAT_LSTM",
        "PDFormer",
    ]

    models: Dict[str, nn.Module] = {}
    skipped: Dict[str, str] = {}
    for name in requested:
        if name not in fac:
            skipped[name] = "factory/dependency unavailable"
            continue
        if name == "HistoricalAvg":
            if args.include_historical_avg:
                m = fac[name]().to(device)
                m.eval()
                models[name] = m
            else:
                skipped[name] = "disabled (use --include_historical_avg)"
            continue
        ckpt = ckpts.get(name)
        if ckpt is None:
            skipped[name] = f"checkpoint missing in {args.checkpoints_dir}"
            continue
        try:
            m = fac[name]().to(device)
            strict_load(m, ckpt, device)
            m.eval()
            models[name] = m
        except Exception as e:
            skipped[name] = f"load failed: {e}"

    if args.strict:
        failed = [m for m in requested if m != "HistoricalAvg" and m not in models]
        if failed:
            raise RuntimeError(f"Strict mode failure, missing/incompatible models: {failed}")

    alphas = [float(x) for x in args.alphas.split(",") if x.strip()]
    sigmas = [float(x) for x in args.sigmas.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]

    results: Dict[str, Any] = {
        "protocol": "real_hzmetro_segmented6_zeroshot",
        "alpha_levels": alphas,
        "sigmas": sigmas,
        "seeds": seeds,
        "alpha_descriptions": {
            str(a): ("normal" if a == 1.0 else "complete_failure" if a == 0.0 else "partial_degradation")
            for a in alphas
        },
        "results_by_alpha": {},
        "raw_by_alpha_sigma_seed": {},
        "requested_models": requested,
        "available_models": list(models.keys()),
        "skipped_models": skipped,
        "meta": {
            "data_path": str((project_root / args.data_path).resolve()),
            "checkpoints_dir": str((project_root / args.checkpoints_dir).resolve()),
            "num_samples": int(X.shape[0]),
            "history_window": int(args.history_window),
            "segment_nodes": 6,
            "degrade_mode": args.degrade_mode,
            "mask_with_alpha": bool(args.mask_with_alpha),
        },
    }

    print("\n" + "=" * 80)
    print("Real HZMetro zero-shot (segmented 6-node protocol)")
    print("=" * 80)
    print(f"Available models: {list(models.keys())}")
    if skipped:
        print(f"Skipped models: {skipped}")

    for alpha in alphas:
        akey = str(alpha)
        results["results_by_alpha"][akey] = {}
        for sigma in sigmas:
            per_model: Dict[str, List[Dict[str, float]]] = {}
            for name, model in models.items():
                one_model_seed_metrics: List[Dict[str, float]] = []
                for seed in seeds:
                    if name == "HistoricalAvg":
                        yt, yp = eval_historical_avg(loader)
                    else:
                        yt, yp = forward_eval(
                            model,
                            loader,
                            device,
                            alpha=alpha,
                            sigma=sigma,
                            seed=seed,
                            degrade_mode=args.degrade_mode,
                            mask_with_alpha=args.mask_with_alpha,
                        )
                    one_model_seed_metrics.append(metric_triplet(yt, yp, max_capacity=args.max_capacity))
                per_model[name] = one_model_seed_metrics
            results["raw_by_alpha_sigma_seed"][f"{alpha}_{sigma}"] = per_model
            if sigma == 0.0:
                for name, vals in per_model.items():
                    results["results_by_alpha"][akey][name] = summarize(vals)

            print(f"\nalpha={alpha:g}, sigma={sigma:g}")
            for name, vals in per_model.items():
                sm = summarize(vals)
                print(
                    f"  {name:<20} MAE={sm['MAE']:.3f}±{sm['MAE_ci95']:.3f} "
                    f"RMSE={sm['RMSE']:.3f}±{sm['RMSE_ci95']:.3f}"
                )

    out_path = project_root / args.output_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved real zero-shot results to: {out_path}")
    return results


if __name__ == "__main__":
    main()
