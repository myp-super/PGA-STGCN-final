"""
Task 1: Load HZMetro dataset and process for Zero-Shot transfer experiment.

This script:
1. Loads MATLAB tensor.mat file
2. Extracts 20 consecutive stations (indices 0-19)
3. Generates a 20x20 tridiagonal adjacency matrix
"""

import numpy as np
import scipy.io
from pathlib import Path
import sys

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))


def load_hzmetro_tensor(data_dir: str = "HZMetro") -> np.ndarray:
    """
    Load MATLAB tensor.mat file.
    
    Args:
        data_dir: Directory containing tensor.mat
        
    Returns:
        tensor: Loaded tensor data, shape (80, T, Features)
    """
    data_path = project_root / data_dir / "tensor.mat"
    
    if not data_path.exists():
        raise FileNotFoundError(f"tensor.mat not found at {data_path}")
    
    print(f"Loading tensor from {data_path}...")
    mat_data = scipy.io.loadmat(str(data_path))
    
    # Find the tensor key (usually the largest array)
    tensor = None
    tensor_key = None
    max_size = 0
    
    for key in mat_data.keys():
        if key.startswith('__'):  # Skip MATLAB metadata
            continue
        data = mat_data[key]
        if isinstance(data, np.ndarray):
            size = data.size
            if size > max_size:
                max_size = size
                tensor = data
                tensor_key = key
    
    if tensor is None:
        raise ValueError("Could not find tensor data in .mat file")
    
    print(f"Found tensor '{tensor_key}' with shape {tensor.shape}")
    return tensor


def extract_20_stations(tensor: np.ndarray, start_idx: int = 0, num_stations: int = 20) -> np.ndarray:
    """
    Extract consecutive stations from tensor.
    
    Args:
        tensor: Original tensor, shape (80, T, Features)
        start_idx: Starting station index
        num_stations: Number of stations to extract
        
    Returns:
        extracted: Extracted tensor, shape (num_stations, T, Features)
    """
    if tensor.shape[0] < start_idx + num_stations:
        raise ValueError(f"Cannot extract {num_stations} stations starting from {start_idx}")
    
    extracted = tensor[start_idx:start_idx + num_stations, :, :]
    print(f"Extracted stations {start_idx} to {start_idx + num_stations - 1}")
    print(f"  Shape: {extracted.shape}")
    
    return extracted


def generate_tridiagonal_adjacency(num_nodes: int = 20) -> np.ndarray:
    """
    Generate a tridiagonal adjacency matrix (only main diagonal and two sub-diagonals are 1).
    
    For a linear chain topology:
    - A[i, i] = 1 (self-connection)
    - A[i, i+1] = 1 (forward connection)
    - A[i, i-1] = 1 (backward connection)
    - All other entries = 0
    
    Args:
        num_nodes: Number of nodes (stations)
        
    Returns:
        A: Adjacency matrix, shape (num_nodes, num_nodes)
    """
    A = np.zeros((num_nodes, num_nodes), dtype=np.float32)
    
    # Main diagonal (self-connections)
    np.fill_diagonal(A, 1.0)
    
    # Upper diagonal (i -> i+1)
    for i in range(num_nodes - 1):
        A[i, i + 1] = 1.0
    
    # Lower diagonal (i -> i-1)
    for i in range(1, num_nodes):
        A[i, i - 1] = 1.0
    
    print(f"Generated {num_nodes}x{num_nodes} tridiagonal adjacency matrix")
    print(f"  Non-zero entries: {np.count_nonzero(A)}")
    
    return A


def save_processed_data(tensor_20: np.ndarray, adjacency: np.ndarray, output_dir: str = "results/zero_shot"):
    """
    Save processed data for later use.
    
    Args:
        tensor_20: Extracted 20-station tensor
        adjacency: Tridiagonal adjacency matrix
        output_dir: Output directory
    """
    output_path = project_root / output_dir
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Save as .npz
    npz_path = output_path / "hzmetro_processed.npz"
    np.savez_compressed(
        str(npz_path),
        tensor_20=tensor_20,
        adjacency=adjacency
    )
    print(f"\nSaved processed data to {npz_path}")
    
    # Also save adjacency as CSV for inspection
    csv_path = output_path / "adjacency_20x20.csv"
    np.savetxt(str(csv_path), adjacency, delimiter=',', fmt='%.0f')
    print(f"Saved adjacency matrix to {csv_path}")


def main():
    """Main processing pipeline."""
    print("=" * 70)
    print("HZMetro Data Processing for Zero-Shot Transfer")
    print("=" * 70)
    
    # Step 1: Load tensor
    tensor = load_hzmetro_tensor()
    
    # Step 2: Extract 20 stations (indices 0-19)
    tensor_20 = extract_20_stations(tensor, start_idx=0, num_stations=20)
    
    # Step 3: Generate tridiagonal adjacency matrix
    adjacency = generate_tridiagonal_adjacency(num_nodes=20)
    
    # Step 4: Save processed data
    save_processed_data(tensor_20, adjacency)
    
    print("\n" + "=" * 70)
    print("Data processing completed successfully!")
    print("=" * 70)
    
    return tensor_20, adjacency


if __name__ == "__main__":
    tensor_20, adjacency = main()

