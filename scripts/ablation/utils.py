"""
Utility functions for ablation studies
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Dict
import numpy as np

from config import Config


class EarlyStopping:
    """Early stopping utility"""
    def __init__(self, patience=30, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float('inf')
        self.early_stop = False
    
    def __call__(self, val_loss):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        return self.early_stop


def train_step_with_regularization(
    model: nn.Module,
    batch,
    optimizer: optim.Optimizer,
    device: torch.device,
    lambda_gate: float = 0.1,
    p_noise: float = 0.3,
) -> Dict[str, float]:
    """
    Training step with SNR-aware gating regularization.
    
    Supports both PGA_STGCN (with return_gate) and AdaptiveSTGCN (without).
    """
    model.train()
    x, y = batch
    x = x.to(device)
    y = y.to(device)
    
    B, C, T, V = x.shape
    
    # Noise injection
    num_noisy = int(round(B * p_noise))
    noisy_indices = None
    if num_noisy > 0:
        perm = torch.randperm(B, device=device)[:num_noisy]
        half = num_noisy // 2
        idx_zero = perm[:half]
        idx_gauss = perm[half:]
        
        if idx_zero.numel() > 0:
            x[idx_zero, 1:2, :, :] = 0.0
        if idx_gauss.numel() > 0:
            noise = torch.randn_like(x[idx_gauss, 1:2, :, :]) * 5.0
            x[idx_gauss, 1:2, :, :] = x[idx_gauss, 1:2, :, :] + noise
        
        noisy_indices = perm
    else:
        noisy_indices = torch.empty(0, dtype=torch.long, device=device)
    
    # Forward pass
    optimizer.zero_grad(set_to_none=True)
    
    # Check if model supports return_gate (only PGA_STGCN supports it)
    from models.stgcn import PGA_STGCN
    if isinstance(model, PGA_STGCN):
        try:
            y_hat, G = model(x, True)  # return_gate=True
        except:
            y_hat = model(x)
            G = None
    else:
        # AdaptiveSTGCN doesn't support return_gate
        y_hat = model(x)
        G = None
    
    # Detection loss
    det_loss = torch.mean(torch.abs(y_hat - y))
    
    # Gating regularization (only for models that support it)
    if G is not None and noisy_indices.numel() > 0:
        G_noisy = G[noisy_indices]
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
    }


def evaluate_model(model: nn.Module, test_loader: DataLoader, cfg: Config) -> Dict[str, float]:
    """Evaluate model on test set"""
    device = cfg.DEVICE
    model.eval()
    
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            y = y.to(device)
            pred = model(x)
            
            all_preds.append(pred.cpu().numpy())
            all_targets.append(y.cpu().numpy())
    
    all_preds = np.concatenate(all_preds, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    
    # Denormalize
    MAX_CAPACITY = 120
    all_preds = all_preds * MAX_CAPACITY
    all_targets = all_targets * MAX_CAPACITY
    
    # Calculate metrics
    mae = np.mean(np.abs(all_targets - all_preds))
    rmse = np.sqrt(np.mean((all_targets - all_preds) ** 2))
    mape = np.mean(np.abs((all_targets - all_preds) / (all_targets + 1e-8))) * 100
    
    ss_res = np.sum((all_targets - all_preds) ** 2)
    ss_tot = np.sum((all_targets - np.mean(all_targets)) ** 2)
    r2 = 1 - (ss_res / (ss_tot + 1e-8))
    
    return {
        'MAE': float(mae),
        'RMSE': float(rmse),
        'MAPE': float(mape),
        'R2': float(r2),
    }

