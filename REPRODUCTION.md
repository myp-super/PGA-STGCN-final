# Reproduction Guide

This guide provides step-by-step instructions to reproduce the results reported in the paper.

## Prerequisites

- Python 3.8+
- PyTorch 2.0+
- CUDA-capable GPU (recommended, but CPU will work)

## Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

## Step 2: Generate Dataset

Generate the Metro-Sim20K benchmark dataset:

```bash
python generate_fixed_data.py
```

This will create `data/metro_benchmark.npz` containing 20,000 samples with:
- 30% Peak Mode samples
- 60% Off-Peak Mode samples  
- 10% Anomaly Mode samples

**Expected output:**
```
Generating benchmark dataset...
Peak Mode: 6000 samples
Off-Peak Mode: 12000 samples
Anomaly Mode: 2000 samples
Total: 20000 samples
Dataset saved to: data/metro_benchmark.npz
```

## Step 3: Train PGA-STGCN

Train the model with SNR-aware gating regularization:

```bash
python train_metro_gated_regularized.py
```

**Expected training time:** ~30-60 minutes on NVIDIA RTX 4060 GPU

**Key hyperparameters:**
- Learning rate: 0.001
- Batch size: 32
- Epochs: 300 (with early stopping patience=30)
- Lambda (gating regularization): 0.10
- Noise injection probability: 0.3

**Output:** Model checkpoint saved to `results/best_model_regularized.pth`

## Step 4: Run Benchmark Comparison

Compare PGA-STGCN against baseline models:

```bash
python benchmark_comparison.py
```

**Expected runtime:** ~2-4 hours (trains multiple models, each with 5 runs)

**Output:** Results saved to `results/benchmark_<timestamp>/`:
- `comparison_results.csv`: Detailed comparison table
- `detailed_results.json`: Full results in JSON format
- `comparison_table.tex`: LaTeX table for paper

**Expected results (approximate):**
- PGA-STGCN: MAE ≈ 1.73, RMSE ≈ 2.96
- STGODE: MAE ≈ 1.78, RMSE ≈ 2.99
- LSTM: MAE ≈ 1.79, RMSE ≈ 3.00

## Step 5: Run Ablation Study

Analyze component contributions:

```bash
python ablation_study_scientific.py
```

**Expected runtime:** ~1-2 hours

**Output:** Results saved to `results/ablation_study_<timestamp>/`:
- `ablation_results_summary.csv`: Summary table
- `ablation_report.txt`: Detailed analysis
- `ablation_table.tex`: LaTeX table
- Visualization plots (SVG/PNG)

**Expected results:**
- Full Model: MAE ≈ 1.76
- w/o Gated Fusion: MAE ≈ 1.85
- w/o Temporal Attention: MAE ≈ 1.83
- w/o SE Block: MAE ≈ 1.79

## Verification

Run the import test to verify all dependencies are correctly installed:

```bash
python test_import.py
```

**Expected output:**
```
[OK] Config imported successfully
[OK] PGA_STGCN imported successfully
[OK] MetroDatasetFromFile imported successfully
[OK] Graph imported successfully
[OK] Model instantiated successfully
  Model parameters: 40,290

[SUCCESS] All imports and basic functionality tests passed!
```

## Notes

1. **Random Seeds**: All experiments use fixed random seeds for reproducibility. Results should match within small numerical variations (±0.01-0.02).

2. **GPU Memory**: Training requires ~2-4GB GPU memory. If you encounter OOM errors, reduce `BATCH_SIZE` in `config.py`.

3. **Baseline Models**: Some baseline models (STID, STGODE) require additional dependencies. Warnings about missing baselines are normal if you haven't set up those external repositories.

4. **Dataset**: The generated dataset is deterministic given the same random seed. If you need to regenerate with different parameters, modify `generate_fixed_data.py`.

## Troubleshooting

### Import Errors
- Ensure you're in the `PGA-STGCN` directory
- Check that all dependencies are installed: `pip install -r requirements.txt`

### CUDA Errors
- Verify CUDA installation: `python -c "import torch; print(torch.cuda.is_available())"`
- If CUDA is not available, the code will automatically fall back to CPU (slower)

### Dataset Generation Issues
- Ensure you have write permissions in the `data/` directory
- Check available disk space (dataset is ~50-100MB)

### Training Issues
- Reduce batch size if running out of memory
- Check that `data/metro_benchmark.npz` exists before training

## Citation

If you use this code, please cite:

```bibtex
@article{pga_stgcn2024,
  title={PGA-STGCN: A Physics-Prior and Gated Attention-Based Spatial-Temporal Graph Convolutional Network for Metro Carriage-Level Passenger Flow Forecasting},
  author={Your Name},
  journal={IEEE Transactions on ...},
  year={2024}
}
```

