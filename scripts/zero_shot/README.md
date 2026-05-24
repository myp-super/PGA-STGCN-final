# Zero-Shot Transfer Experiment for HZMetro Dataset

This directory contains scripts for running a Zero-Shot transfer experiment on the HZMetro dataset, simulating visual sensor failure scenarios.

## Overview

The experiment evaluates model robustness when visual sensors fail (optical flow data becomes unavailable), testing the model's ability to rely solely on macro-modality (passenger count) data.

## Scripts

### 1. `load_hzmetro_data.py`
**Task**: Data Processing
- Loads MATLAB `tensor.mat` file from HZMetro directory
- Extracts 20 consecutive stations (indices 0-19)
- Generates a 20×20 tridiagonal adjacency matrix (linear chain topology)
- Saves processed data to `results/zero_shot/hzmetro_processed.npz`

**Usage**:
```bash
python scripts/zero_shot/load_hzmetro_data.py
```

### 2. `evaluate_zero_shot.py`
**Task**: Model Inference Simulation
- Constructs model inputs:
  - `X_c`: Real passenger count data (macro modality)
  - `X_i`: All zeros (visual modality, simulating sensor failure)
- Evaluates models and calculates MAE, RMSE, MAPE
- Currently uses mock data for demonstration (replace with actual model inference)

**Usage**:
```bash
python scripts/zero_shot/evaluate_zero_shot.py
```

**Note**: This script currently uses mock predictions. To use actual models:
1. Load trained model checkpoints
2. Replace `mock_model_evaluation()` with actual model inference
3. Ensure input format matches: `(B, C=2, T, V=20)`

### 3. `plot_zero_shot_results.py`
**Task**: Visualization
- Generates IEEE Transactions-style bar chart
- Compares all baseline models vs. our model (PGA-STGCN)
- Uses Times New Roman font, 300 DPI, PDF output
- Low-saturation Morandi color palette

**Usage**:
```bash
python scripts/zero_shot/plot_zero_shot_results.py
```

### 4. `run_zero_shot_experiment.py`
**Main Pipeline Script**
- Orchestrates all steps in sequence
- Runs data processing → evaluation → plotting

**Usage**:
```bash
python scripts/zero_shot/run_zero_shot_experiment.py
```

## Step-by-Step Execution

### Option 1: Run Complete Pipeline
```bash
cd C:\Users\Lenovo\Desktop\project_Metro
python scripts/zero_shot/run_zero_shot_experiment.py
```

### Option 2: Run Steps Individually
```bash
# Step 1: Process data
python scripts/zero_shot/load_hzmetro_data.py

# Step 2: Evaluate models
python scripts/zero_shot/evaluate_zero_shot.py

# Step 3: Generate plots
python scripts/zero_shot/plot_zero_shot_results.py
```

## Output Files

All outputs are saved to `results/zero_shot/`:
- `hzmetro_processed.npz`: Processed tensor and adjacency matrix
- `adjacency_20x20.csv`: Adjacency matrix (CSV format for inspection)
- `evaluation_results.json`: Evaluation metrics for all models
- `zero_shot_comparison.pdf`: IEEE-style comparison bar chart
- `zero_shot_comparison.png`: Preview image

## Data Format

### Input (HZMetro/tensor.mat)
- Expected shape: `(80, T, Features)`
- 80 stations, T time steps, Features dimensions

### Processed Data
- `tensor_20`: Shape `(20, T, Features)` - extracted 20 stations
- `adjacency`: Shape `(20, 20)` - tridiagonal matrix

### Model Inputs
- `X_c`: Shape `(B, C=2, T, V=20)` - Macro modality (real data)
- `X_i`: Shape `(B, C=2, T, V=20)` - Visual modality (all zeros)

## Model Integration

To integrate actual model inference, modify `evaluate_zero_shot.py`:

```python
def evaluate_model_actual(X_c, X_i, model_path, model_class):
    """Replace mock evaluation with actual model inference."""
    import torch
    from models.stgcn import PGA_STGCN
    from config import Config
    
    cfg = Config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load model
    model = model_class(cfg, ...).to(device)
    model.load_state_dict(torch.load(model_path))
    model.eval()
    
    # Prepare input (concatenate X_c and X_i)
    X_input = torch.tensor(X_c, dtype=torch.float32).to(device)
    
    # Inference
    with torch.no_grad():
        y_pred = model(X_input)
    
    # Calculate metrics
    # ... (use actual ground truth)
    
    return metrics
```

## Notes

- The current implementation uses **mock data** for demonstration
- Replace mock evaluation functions with actual model loading and inference
- Ensure model inputs match expected format: `(Batch, Channels=2, Time, Nodes=20)`
- Adjust normalization/scaling as needed for HZMetro data characteristics

