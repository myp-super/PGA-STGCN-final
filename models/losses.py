# models/losses.py
"""
Loss Functions for Metro Passenger Flow Prediction

This module contains specialized loss functions for uncertainty-aware prediction,
including heteroscedastic loss for physics-aware adaptive ST-GCN models.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class HeteroscedasticLoss(nn.Module):
    """
    Heteroscedastic Loss for Uncertainty Quantification
    
    This loss function is designed for models that output both mean prediction μ
    and log-variance s = log(σ²). It implements the negative log-likelihood of
    a Gaussian distribution with learnable variance.
    
    Mathematical Formulation:
        Given:
            - μ (mean prediction): pred[:, 0]
            - s = log(σ²) (log-variance): pred[:, 1]
            - y (ground truth target)
        
        Loss = 0.5 * exp(-s) * (y - μ)² + 0.5 * s
        
    Physical Interpretation:
        - The first term: exp(-s) * (y - μ)²
          * When uncertainty is high (large s, small exp(-s)), the prediction error
            (y - μ)² is down-weighted. This prevents the model from over-penalizing
            errors in high-uncertainty scenarios (e.g., anomalies, rare events).
          * When uncertainty is low (small s, large exp(-s)), the prediction error
            is fully weighted. The model is confident and should be accurate.
        
        - The second term: 0.5 * s
          * Regularization term that prevents the model from always predicting
            infinite uncertainty (s → ∞) to minimize the first term.
          * Encourages the model to learn appropriate uncertainty levels.
    
    Properties:
        - Automatically balances prediction accuracy and uncertainty calibration
        - Handles heteroscedastic noise (variance depends on input/context)
        - Provides well-calibrated uncertainty estimates
    
    Usage:
        >>> criterion = HeteroscedasticLoss()
        >>> pred = model(x)  # (N, 2, V) - [μ, log(σ²)]
        >>> target = y  # (N, V) - Ground truth
        >>> loss = criterion(pred, target)
    """
    def __init__(self, reduction: str = 'mean'):
        """
        Args:
            reduction: Specifies the reduction to apply to the output.
                      'mean': Returns mean loss (default)
                      'sum': Returns sum of loss
                      'none': Returns loss per sample
        """
        super(HeteroscedasticLoss, self).__init__()
        assert reduction in ['mean', 'sum', 'none'], \
            f"reduction must be 'mean', 'sum', or 'none', got {reduction}"
        self.reduction = reduction
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute heteroscedastic loss.
        
        Args:
            pred: (N, 2, V) - Model predictions
                  Channel 0: Mean prediction μ
                  Channel 1: Log-variance s = log(σ²)
            target: (N, V) - Ground truth passenger counts
        
        Returns:
            loss: Scalar loss value (if reduction='mean' or 'sum')
                  or (N, V) tensor (if reduction='none')
        """
        # Extract mean and log-variance
        mu = pred[:, 0, :]  # (N, V) - Mean prediction
        log_var = pred[:, 1, :]  # (N, V) - Log-variance s = log(σ²)
        
        # Ensure target has the same shape
        if target.dim() == 1:
            target = target.unsqueeze(0)  # (1, V) -> (N, V) if needed
        elif target.dim() == 2 and target.size(0) != mu.size(0):
            # Handle batch dimension mismatch
            target = target.view(-1, target.size(-1))  # Flatten if needed
        
        # Compute heteroscedastic loss
        # Loss = 0.5 * exp(-s) * (y - μ)² + 0.5 * s
        squared_error = (target - mu) ** 2  # (N, V)
        precision = torch.exp(-log_var)  # exp(-s) = 1/σ² (precision)
        loss = 0.5 * precision * squared_error + 0.5 * log_var  # (N, V)
        
        # Apply reduction
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:  # 'none'
            return loss
    
    def compute_uncertainty_metrics(self, pred: torch.Tensor, target: torch.Tensor) -> dict:
        """
        Compute additional uncertainty-related metrics for analysis.
        
        Args:
            pred: (N, 2, V) - Model predictions [μ, log(σ²)]
            target: (N, V) - Ground truth
        
        Returns:
            metrics: Dictionary containing:
                - 'mean_uncertainty': Average standard deviation across all predictions
                - 'mean_squared_error': MSE between μ and target
                - 'calibration_error': Average absolute difference between predicted
                  uncertainty and actual error (how well uncertainty matches reality)
        """
        mu = pred[:, 0, :]  # (N, V)
        log_var = pred[:, 1, :]  # (N, V)
        sigma = torch.exp(0.5 * log_var)  # (N, V) - Standard deviation
        
        # Ensure target shape
        if target.dim() == 1:
            target = target.unsqueeze(0)
        elif target.dim() == 2 and target.size(0) != mu.size(0):
            target = target.view(-1, target.size(-1))
        
        # Mean uncertainty (average standard deviation)
        mean_uncertainty = sigma.mean().item()
        
        # Mean squared error
        mse = ((target - mu) ** 2).mean().item()
        
        # Calibration error: |predicted_uncertainty - actual_error|
        # Good calibration: predicted σ should match |target - μ|
        actual_error = torch.abs(target - mu)  # (N, V)
        calibration_error = torch.abs(sigma - actual_error).mean().item()
        
        return {
            'mean_uncertainty': mean_uncertainty,
            'mean_squared_error': mse,
            'calibration_error': calibration_error
        }


class CombinedLoss(nn.Module):
    """
    Combined Loss: Heteroscedastic Loss + Optional Regularization
    
    This loss combines the heteroscedastic loss with optional regularization terms
    to improve training stability and uncertainty calibration.
    
    Loss = α * HeteroscedasticLoss + β * UncertaintyRegularization
    
    Where UncertaintyRegularization prevents:
        - Over-confident predictions (very small σ)
        - Under-confident predictions (very large σ)
    """
    def __init__(self, hetero_weight: float = 1.0, 
                 uncertainty_reg_weight: float = 0.01,
                 reduction: str = 'mean'):
        """
        Args:
            hetero_weight: Weight for heteroscedastic loss (default: 1.0)
            uncertainty_reg_weight: Weight for uncertainty regularization (default: 0.01)
            reduction: Reduction method for loss computation
        """
        super(CombinedLoss, self).__init__()
        self.hetero_loss = HeteroscedasticLoss(reduction=reduction)
        self.hetero_weight = hetero_weight
        self.uncertainty_reg_weight = uncertainty_reg_weight
        self.reduction = reduction
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute combined loss.
        
        Args:
            pred: (N, 2, V) - [μ, log(σ²)]
            target: (N, V) - Ground truth
        
        Returns:
            loss: Combined loss value
        """
        # Heteroscedastic loss
        hetero_loss = self.hetero_loss(pred, target)
        
        # Uncertainty regularization: penalize extreme log-variance values
        log_var = pred[:, 1, :]  # (N, V)
        # Penalize both very negative (over-confident) and very positive (under-confident) log-variance
        uncertainty_reg = torch.mean(log_var ** 2)
        
        # Combined loss
        total_loss = self.hetero_weight * hetero_loss + \
                     self.uncertainty_reg_weight * uncertainty_reg
        
        return total_loss

