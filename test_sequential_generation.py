#!/usr/bin/env python3
"""
Test Sequential Anomaly Generation

This script demonstrates how to generate test datasets for specific anomaly types
systematically instead of randomly.

Usage examples:
1. Generate all anomaly types: python test_sequential_generation.py --all
2. Generate specific types: python test_sequential_generation.py --types seasonal change
3. Generate single type: python test_sequential_generation.py --single "change_outlier"
"""

import argparse
import os
import sys
sys.path.append('/Users/oliverle/Documents/2024/Huawei/AnomalyLlava-Dataset-master/chatts')

from sequential_anomaly_generator import (
    generate_sequential_dataset, 
    generate_specific_univariate_timeseries, 
    AnomalyTypeManager
)
from generate_dataset_update import generate_all_anomaly_types_datasets, generate_dataset_by_anomaly_type


def print_available_anomaly_types():
    """Print all available anomaly types."""
    manager = AnomalyTypeManager()
    all_types = manager.get_all_anomaly_types()
    
    print("Available Anomaly Types:")
    print("=" * 50)
    
    print("\n1. Normal (no anomalies):")
    print("   - normal")
    
    print("\n2. Seasonal Anomalies:")
    for wave_type, anomaly_type in all_types['seasonal']:
        print(f"   - seasonal_{wave_type}_{anomaly_type}")
    
    print("\n3. Change Anomalies:")
    for change_type in all_types['change']:
        safe_change_type = change_type.replace(' ', '_').replace('/', '_')
        print(f"   - change_{safe_change_type}")
    
    print("\nTotal anomaly types:", 1 + len(all_types['seasonal']) + len(all_types['change']))


def test_single_anomaly_generation():
    """Test generation of a single specific anomaly type."""
    print("Testing single anomaly generation...")
    
    # Test seasonal anomaly
    try:
        normal_ts, anomaly_ts, labels, attribute = generate_specific_univariate_timeseries(
            seq_len=500,
            seasonal_anomaly=('sin', 'waveform_change'),
            change_anomaly=None
        )
        print("✓ Successfully generated seasonal anomaly (sin waveform_change)")
        print(f"  - Time series shape: {anomaly_ts.shape}")
        print(f"  - Number of anomaly points: {labels.sum()}")
        print(f"  - Anomalies detected: {list(attribute.get('anomalies', {}).keys())}")
    except Exception as e:
        print(f"✗ Failed to generate seasonal anomaly: {e}")
    
    # Test change anomaly
    try:
        normal_ts, anomaly_ts, labels, attribute = generate_specific_univariate_timeseries(
            seq_len=500,
            seasonal_anomaly=None,
            change_anomaly='outlier'
        )
        print("✓ Successfully generated change anomaly (outlier)")
        print(f"  - Time series shape: {anomaly_ts.shape}")
        print(f"  - Number of anomaly points: {labels.sum()}")
        print(f"  - Anomalies detected: {list(attribute.get('anomalies', {}).keys())}")
    except Exception as e:
        print(f"✗ Failed to generate change anomaly: {e}")


def main():
    parser = argparse.ArgumentParser(description='Test sequential anomaly generation')
    parser.add_argument('--list', action='store_true', help='List all available anomaly types')
    parser.add_argument('--test-single', action='store_true', help='Test single anomaly generation')
    parser.add_argument('--all', action='store_true', help='Generate datasets for all anomaly types')
    parser.add_argument('--types', nargs='+', choices=['normal', 'seasonal', 'change'], 
                       help='Generate datasets for specific categories')
    parser.add_argument('--single', type=str, help='Generate dataset for a single anomaly type')
    parser.add_argument('--samples', type=int, default=5, help='Number of samples per anomaly type')
    parser.add_argument('--seq-len', type=int, default=1000, help='Sequence length')
    parser.add_argument('--output-dir', type=str, default='data_generate/test_sequential', 
                       help='Output directory')
    
    args = parser.parse_args()
    
    if args.list:
        print_available_anomaly_types()
        return
    
    if args.test_single:
        test_single_anomaly_generation()
        return
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    if args.single:
        # Generate dataset for a single anomaly type
        print(f"Generating dataset for single anomaly type: {args.single}")
        try:
            dataset = generate_dataset_by_anomaly_type(
                anomaly_type=args.single,
                num_samples=args.samples,
                seq_len=args.seq_len
            )
            
            if len(dataset) > 0:
                import pickle
                output_path = os.path.join(args.output_dir, f'{args.single}_{len(dataset)}samples_{args.seq_len}len.pkl')
                with open(output_path, 'wb') as f:
                    pickle.dump(dataset, f)
                print(f"✓ Dataset saved to {output_path} with {len(dataset)} samples")
            else:
                print("✗ No samples generated")
        except Exception as e:
            print(f"✗ Failed to generate dataset: {e}")
    
    elif args.all:
        # Generate datasets for all anomaly types
        print("Generating datasets for all anomaly types...")
        generate_all_anomaly_types_datasets(
            output_dir=args.output_dir,
            num_samples_per_type=args.samples,
            seq_len=args.seq_len
        )
    
    elif args.types:
        # Generate datasets for specific categories
        print(f"Generating datasets for categories: {args.types}")
        generate_sequential_dataset(
            output_dir=args.output_dir,
            num_samples_per_type=args.samples,
            seq_len=args.seq_len,
            anomaly_types=args.types
        )
    
    else:
        # Default: show help and available types
        parser.print_help()
        print("\n")
        print_available_anomaly_types()


if __name__ == "__main__":
    main()
