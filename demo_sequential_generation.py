"""
Demonstration of Sequential Anomaly Generation

This script shows how to generate datasets for specific anomaly types systematically.
Run this from the project root directory.
"""

import os
import sys
import numpy as np

# Add chatts directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'chatts'))

def main():
    print("Sequential Anomaly Generation Demonstration")
    print("=" * 50)
    
    # Show available anomaly types
    try:
        from sequential_anomaly_generator import AnomalyTypeManager
        
        manager = AnomalyTypeManager()
        all_types = manager.get_all_anomaly_types()
        
        print(f"\nTotal available anomaly types:")
        print(f"- Seasonal anomalies: {len(all_types['seasonal'])}")
        print(f"- Change anomalies: {len(all_types['change'])}")
        print(f"- Normal (no anomaly): 1")
        print(f"- Total: {len(all_types['seasonal']) + len(all_types['change']) + 1}")
        
        print(f"\nFirst 5 seasonal anomaly types:")
        for i, (wave_type, anomaly_type) in enumerate(all_types['seasonal'][:5]):
            print(f"  {i+1}. {wave_type} - {anomaly_type}")
        
        print(f"\nFirst 5 change anomaly types:")
        for i, change_type in enumerate(all_types['change'][:5]):
            print(f"  {i+1}. {change_type}")
            
    except ImportError as e:
        print(f"Import error: {e}")
        print("Make sure you're running this from the project root directory")
        return
    
    # Generate a few examples
    print(f"\n" + "=" * 50)
    print("Generating example datasets...")
    print("=" * 50)
    
    try:
        from generate_dataset_update import generate_dataset_by_anomaly_type
        
        # Example 1: Normal data (no anomalies)
        print("\n1. Generating normal data (no anomalies)...")
        normal_dataset = generate_dataset_by_anomaly_type(
            anomaly_type='normal',
            num_samples=3,
            seq_len=500
        )
        print(f"   Generated {len(normal_dataset)} normal samples")
        if len(normal_dataset) > 0:
            sample = normal_dataset[0]
            print(f"   Sample info: {sample['labels'].sum()} anomaly points")
        
        # Example 2: Specific seasonal anomaly
        print("\n2. Generating seasonal anomaly (sin waveform_change)...")
        seasonal_dataset = generate_dataset_by_anomaly_type(
            anomaly_type='seasonal_sin_waveform_change',
            num_samples=3,
            seq_len=500
        )
        print(f"   Generated {len(seasonal_dataset)} seasonal anomaly samples")
        if len(seasonal_dataset) > 0:
            sample = seasonal_dataset[0]
            print(f"   Sample info: {sample['labels'].sum()} anomaly points")
            print(f"   Anomaly types: {list(sample['attribute'].get('anomalies', {}).keys())}")
        
        # Example 3: Specific change anomaly
        print("\n3. Generating change anomaly (outlier)...")
        change_dataset = generate_dataset_by_anomaly_type(
            anomaly_type='change_outlier',
            num_samples=3,
            seq_len=500
        )
        print(f"   Generated {len(change_dataset)} change anomaly samples")
        if len(change_dataset) > 0:
            sample = change_dataset[0]
            print(f"   Sample info: {sample['labels'].sum()} anomaly points")
            print(f"   Anomaly types: {list(sample['attribute'].get('anomalies', {}).keys())}")
        
    except Exception as e:
        print(f"Error during generation: {e}")
        import traceback
        traceback.print_exc()
    
    print(f"\n" + "=" * 50)
    print("Demonstration completed!")
    print("=" * 50)
    
    print(f"\nTo generate full datasets for all anomaly types, you can:")
    print(f"1. Use generate_all_anomaly_types_datasets() function")
    print(f"2. Use generate_sequential_dataset() function")
    print(f"3. Call generate_dataset_by_anomaly_type() for each specific type")
    
    print(f"\nExample usage in code:")
    print(f"```python")
    print(f"from generate_dataset_update import generate_all_anomaly_types_datasets")
    print(f"")
    print(f"# Generate 10 samples for each anomaly type")
    print(f"generate_all_anomaly_types_datasets(")
    print(f"    output_dir='data_generate/by_anomaly_type',")
    print(f"    num_samples_per_type=10,")
    print(f"    seq_len=2500")
    print(f")")
    print(f"```")


if __name__ == "__main__":
    main()
