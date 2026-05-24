# Zero-Shot Transfer Experiment - Usage Guide

## Quick Start

### Complete Pipeline (Recommended)
```powershell
cd C:\Users\Lenovo\Desktop\project_Metro
python scripts/zero_shot/run_zero_shot_experiment.py
```

This will automatically:
1. Load and process HZMetro data
2. Evaluate all models (currently with mock data)
3. Generate IEEE-style comparison plot

## Step-by-Step Execution

### Step 1: Data Processing
```powershell
python scripts/zero_shot/load_hzmetro_data.py
```

**What it does:**
- Loads `HZMetro/tensor.mat` (MATLAB format)
- Extracts 20 consecutive stations (indices 0-19)
- Generates 20×20 tridiagonal adjacency matrix
- Saves to `results/zero_shot/hzmetro_processed.npz`

**Output:**
- `results/zero_shot/hzmetro_processed.npz`
- `results/zero_shot/adjacency_20x20.csv`

### Step 2: Model Evaluation
```powershell
python scripts/zero_shot/evaluate_zero_shot.py
```

**What it does:**
- Constructs model inputs:
  - `X_c`: Real passenger count data (macro modality)
  - `X_i`: All zeros (visual modality, simulating sensor failure)
- Evaluates all baseline models + our model
- Calculates MAE, RMSE, MAPE metrics
- **Note**: Currently uses mock predictions (replace with actual model inference)

**Output:**
- `results/zero_shot/evaluation_results.json`

### Step 3: Visualization
```powershell
python scripts/zero_shot/plot_zero_shot_results.py
```

**What it does:**
- Generates IEEE Transactions-style bar chart
- Compares all models on MAE metric
- Uses Times New Roman font, 300 DPI, PDF format
- Low-saturation Morandi color palette

**Output:**
- `results/zero_shot/zero_shot_comparison.pdf`
- `results/zero_shot/zero_shot_comparison.png` (preview)

## Expected Data Structure

### Input: `HZMetro/tensor.mat`
- Format: MATLAB .mat file
- Expected shape: `(80, T, Features)`
  - 80 stations
  - T time steps
  - Features dimensions

### Processed Data: `hzmetro_processed.npz`
```python
data = np.load('results/zero_shot/hzmetro_processed.npz')
tensor_20 = data['tensor_20']  # Shape: (20, T, Features)
adjacency = data['adjacency']   # Shape: (20, 20)
```

### Model Inputs
- `X_c`: Shape `(B, C=2, T, V=20)`
  - Channel 0: Passenger count (real data)
  - Channel 1: Optical flow (can be real or zero)
- `X_i`: Shape `(B, C=2, T, V=20)`
  - Channel 0: Passenger count (all zeros)
  - Channel 1: Optical flow (all zeros)

## Integrating Real Models

To replace mock evaluation with actual model inference, modify `evaluate_zero_shot.py`:

### Example: PGA_STGCN
```python
import torch
from models.stgcn import PGA_STGCN
from config import Config

def evaluate_metronet_actual(X_c, X_i, model_path):
    cfg = Config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Adjust config for 20 nodes
    cfg.NUM_NODES = 20
    
    # Load model
    model = PGA_STGCN(
        cfg,
        use_temporal_attention=True,
        use_gated_fusion=True,
        use_se=True
    ).to(device)
    
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    # Convert to tensor
    X_input = torch.tensor(X_c, dtype=torch.float32).to(device)
    
    # Inference
    with torch.no_grad():
        y_pred = model(X_input)  # Shape: (B, V=20)
    
    # Calculate metrics (need ground truth Y)
    # metrics = calculate_metrics(y_true, y_pred.cpu().numpy())
    
    return metrics
```

## Troubleshooting

### Issue: `tensor.mat` not found
**Solution**: Ensure `HZMetro/tensor.mat` exists in the project root.

### Issue: Import errors
**Solution**: Run from project root:
```powershell
cd C:\Users\Lenovo\Desktop\project_Metro
python scripts/zero_shot/run_zero_shot_experiment.py
```

### Issue: Shape mismatches
**Solution**: Check tensor.mat structure:
```python
import scipy.io
mat = scipy.io.loadmat('HZMetro/tensor.mat')
for key in mat.keys():
    if not key.startswith('__'):
        print(f"{key}: {mat[key].shape}")
```

## Output Files Summary

```
results/zero_shot/
├── hzmetro_processed.npz          # Processed data
├── adjacency_20x20.csv           # Adjacency matrix (CSV)
├── evaluation_results.json       # Evaluation metrics
├── zero_shot_comparison.pdf      # IEEE-style plot (PDF)
└── zero_shot_comparison.png      # Preview (PNG)
```

## Next Steps

1. **Replace mock evaluation** with actual model inference
2. **Adjust data normalization** based on HZMetro data characteristics
3. **Add more evaluation metrics** (R², inference latency, etc.)
4. **Extend to other scenarios** (partial sensor failure, noise injection, etc.)

