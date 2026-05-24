"""
train_metro_gated_regularized.py

Training script for PGA-STGCN with **SNR-Aware Gating Regularization**.

Implements a `train_step` that:
  - With probability p=0.3 along the batch dimension, selects a subset of samples
    and corrupts their optical-flow channel (Channel 1 of X):
        * half zeroed-out (sensor occlusion)
        * half replaced with heavy Gaussian noise N(0, 5.0)
  - Calls PGA_STGCN forward with `return_gate=True`, obtaining
        y_hat: (B, V)
        G:     (B, T, V, 1)      # aggregated gate activations
  - Computes joint loss:
        L_det  = MAE(y_hat, y)
        L_gate = mean(|G_noisy|) over noisy samples
        L_tot  = L_det + lambda_gate * L_gate

Best model (lowest validation loss) is saved to:
    results/best_model_regularized.pth
"""

import os
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split

from config import Config  # type: ignore
from data.dataset import MetroDatasetFromFile  # type: ignore
from models.stgcn import PGA_STGCN  # type: ignore


ROOT_DIR = Path(__file__).resolve().parent


def train_step(
    model: nn.Module,
    batch,
    optimizer: optim.Optimizer,
    device: torch.device,
    lambda_gate: float = 0.1,
    p_noise: float = 0.3,
) -> Dict[str, float]:
    """
    Single training step with SNR-aware gating regularization.

    Args:
        model: PGA_STGCN instance (must support return_gate=True)
        batch: (x, y) from DataLoader
        optimizer: optimizer
        device: torch.device
        lambda_gate: weighting for gate regularization term
        p_noise: probability of a sample being corrupted along batch dimension

    Returns:
        dict with scalar losses and number of noisy samples
    """
    model.train()
    x, y = batch
    x = x.to(device)  # (B, C, T, V)
    y = y.to(device)  # (B, V)

    B, C, T, V = x.shape
    assert C == 2, f"Expected 2-channel input (count + optical flow), got {C}."

    # ---------------- Progressive fault injection along batch dimension ----------------
    num_noisy = int(round(B * p_noise))
    noisy_indices = None
    if num_noisy > 0:
        perm = torch.randperm(B, device=device)[:num_noisy]
        half = num_noisy // 2
        idx_zero = perm[:half]
        idx_gauss = perm[half:]

        # Fault B: occlusion -> optical flow = 0
        if idx_zero.numel() > 0:
            x[idx_zero, 1:2, :, :] = 0.0

        # Fault A: heavy Gaussian noise N(0, 5.0)
        if idx_gauss.numel() > 0:
            noise = torch.randn_like(x[idx_gauss, 1:2, :, :]) * 5.0
            x[idx_gauss, 1:2, :, :] = x[idx_gauss, 1:2, :, :] + noise

        noisy_indices = perm
    else:
        noisy_indices = torch.empty(0, dtype=torch.long, device=device)

    # ---------------- Forward pass with gate outputs ----------------
    optimizer.zero_grad(set_to_none=True)

    # Use positional arg to avoid issues if older code paths don't recognize
    # the `return_gate` keyword explicitly.
    y_hat, G = model(x, True)
    # y_hat: (B, V), G: (B, T, V, 1) or None if gating disabled

    # Base detection loss (MAE)
    det_loss = torch.mean(torch.abs(y_hat - y))

    # Gating penalty: encourage low gates on noisy samples
    if G is not None and noisy_indices.numel() > 0:
        G_noisy = G[noisy_indices]  # (B_noisy, T, V, 1)
        gate_loss = G_noisy.abs().mean()
    else:
        gate_loss = torch.tensor(0.0, device=device)

    total_loss = det_loss + lambda_gate * gate_loss

    total_loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()

    return {
        "loss_total": float(total_loss.item()),
        "loss_det": float(det_loss.item()),
        "loss_gate": float(gate_loss.item()),
        "num_noisy": int(noisy_indices.numel() if noisy_indices is not None else 0),
    }


def main():
    os.environ.setdefault("WANDB_MODE", "disabled")

    cfg = Config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg.DEVICE = device

    print("=" * 70)
    print("Training PGA-STGCN with SNR-Aware Gating Regularization")
    print("=" * 70)
    print(f"[INFO] Device: {device}")

    dataset_path = ROOT_DIR / "data" / "metro_benchmark.npz"
    if not dataset_path.exists():
        alt = ROOT_DIR.parent / "data" / "metro_benchmark.npz"
        if alt.exists():
            dataset_path = alt
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {ROOT_DIR / 'data' / 'metro_benchmark.npz'} or {ROOT_DIR.parent / 'data' / 'metro_benchmark.npz'}")

    full_dataset = MetroDatasetFromFile(str(dataset_path), normalize=True)

    # Dataset split (same as benchmark & ablation scripts)
    train_size = int(len(full_dataset) * 0.7)
    val_size = int(len(full_dataset) * 0.15)
    test_size = len(full_dataset) - train_size - val_size

    gen = torch.Generator().manual_seed(42)
    train_set, val_set, _ = random_split(
        full_dataset, [train_size, val_size, test_size], generator=gen
    )

    train_loader = DataLoader(train_set, batch_size=cfg.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=cfg.BATCH_SIZE, shuffle=False)

    model = PGA_STGCN(
        cfg, use_temporal_attention=True, use_gated_fusion=True, use_se=True
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=cfg.LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=20
    )

    best_val_loss = float("inf")
    best_state = None

    max_epochs = int(os.environ.get("METRO_TRAIN_EPOCHS", str(getattr(cfg, "EPOCHS", 50))))
    lambda_gate = 0.1

    for epoch in range(1, max_epochs + 1):
        # ---------------- Train ----------------
        model.train()
        train_loss_acc = 0.0
        det_loss_acc = 0.0
        gate_loss_acc = 0.0
        steps = 0

        for batch in train_loader:
            stats = train_step(
                model,
                batch,
                optimizer,
                device=device,
                lambda_gate=lambda_gate,
                p_noise=0.3,
            )
            train_loss_acc += stats["loss_total"]
            det_loss_acc += stats["loss_det"]
            gate_loss_acc += stats["loss_gate"]
            steps += 1

        train_loss = train_loss_acc / max(steps, 1)
        det_loss = det_loss_acc / max(steps, 1)
        gate_loss = gate_loss_acc / max(steps, 1)

        # ---------------- Validation ----------------
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device)
                y = y.to(device)
                y_hat = model(x)  # standard forward (no gate needed in val)
                loss = torch.mean(torch.abs(y_hat - y))
                val_loss += float(loss.item())

        val_loss /= max(len(val_loader), 1)
        scheduler.step(val_loss)

        print(
            f"Epoch {epoch:03d} | "
            f"Train L_tot={train_loss:.4f} (det={det_loss:.4f}, gate={gate_loss:.4f}) | "
            f"Val MAE={val_loss:.4f}"
        )

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = model.state_dict().copy()

    # Save best checkpoint
    if best_state is not None:
        out_dir = ROOT_DIR / "results"
        out_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = out_dir / "best_model_regularized.pth"
        torch.save(best_state, ckpt_path)
        print(f"[OK] Saved best regularized model to {ckpt_path}")
    else:
        print("[WARN] No best state captured; nothing saved.")


if __name__ == "__main__":
    main()


