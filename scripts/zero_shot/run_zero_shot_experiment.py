"""
Main script to run the complete Zero-Shot Transfer experiment pipeline.

This script orchestrates all steps:
1. Load and process HZMetro data
2. Evaluate models
3. Generate plots

Run this script to execute the full pipeline.
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))


def main():
    """Run complete Zero-Shot Transfer experiment."""
    print("=" * 70)
    print("Zero-Shot Transfer Experiment Pipeline")
    print("=" * 70)
    
    # Step 1: Load and process data
    print("\n[Step 1/3] Loading and processing HZMetro data...")
    print("-" * 70)
    try:
        from load_hzmetro_data import main as load_main
        tensor_20, adjacency = load_main()
        print("✓ Data processing completed")
    except Exception as e:
        print(f"✗ Error in data processing: {e}")
        print("Please ensure HZMetro/tensor.mat exists and is readable.")
        return
    
    # Step 2: Evaluate models
    print("\n[Step 2/3] Evaluating models...")
    print("-" * 70)
    try:
        from evaluate_zero_shot import main as eval_main
        results = eval_main()
        print("✓ Model evaluation completed")
    except Exception as e:
        print(f"✗ Error in model evaluation: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Step 3: Generate plots
    print("\n[Step 3/3] Generating plots...")
    print("-" * 70)
    try:
        from plot_zero_shot_results import main as plot_main
        plot_main()
        print("✓ Plotting completed")
    except Exception as e:
        print(f"✗ Error in plotting: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print("\n" + "=" * 70)
    print("Zero-Shot Transfer Experiment Completed Successfully!")
    print("=" * 70)
    print("\nOutput files:")
    print("  - Processed data: results/zero_shot/hzmetro_processed.npz")
    print("  - Evaluation results: results/zero_shot/evaluation_results.json")
    print("  - Comparison plot: results/zero_shot/zero_shot_comparison.pdf")
    print("=" * 70)


if __name__ == "__main__":
    main()

