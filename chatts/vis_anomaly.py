import matplotlib.pyplot as plt
import numpy as np
import random
import torch
from ts_generator import *
import os
import copy

from chatts.config import ALL_ATTRIBUTE_SET
all_attribute_set = ALL_ATTRIBUTE_SET

SEED = 123
np.random.seed(SEED)
random.seed(SEED)
torch.manual_seed(SEED)


def generate_seasonal_anomaly_examples():
    """Generate and visualize examples of all seasonal anomaly types"""
    # Get all seasonal anomaly types from the dictionary
    anomaly_types = (list(all_attribute_set["seasonal_anomalies"]['wavelet'].keys())
                     + list(all_attribute_set["seasonal_anomalies"]['common'].keys()))

    # Create output directory for images
    os.makedirs("anomaly_examples", exist_ok=True)

    # Skip 'none' anomaly type as it's just normal data
    # anomaly_types = [a for a in anomaly_types if a != 'none']
    anomaly_types = [a for a in anomaly_types]

    rows = len(anomaly_types)

    # Create a comprehensive visualization of all anomalies
    fig, axes = plt.subplots(rows, 1, figsize=(20, 30))

    # Generate and plot each anomaly type
    for i, anomaly_type in enumerate(anomaly_types):
        # Generate baseline time series with consistent parameters
        attribute_pool = generate_controlled_attributes({
            'seasonal': {
                'attributes': ['wavelet periodic fluctuation'],
                'amplitude': {'min': 2.0, 'max': 2.0},
                'period': {'min': 30.0, 'max': 30.0}
            },
            'trend': {
                'attributes': ['keep steady'],
                'start': {'min': 0.0, 'max': 0.0},
                'amplitude': {'min': 0.0, 'max': 0.0}
            },
            'change': {
                'attributes': ['shake'],
                'amplitude': {'min': 0.0, 'max': 0.0}
            },
            'noise': {
                'attributes': ['almost no noise']
            }
        })

        seq_len = 512

        # Generate time series with specific anomaly
        # Force one anomaly of the desired type at a specific position
        attribute_pool_anomaly = copy.deepcopy(attribute_pool)
        period = attribute_pool_anomaly['frequency']['period']
        start_pos = int(seq_len // 3)
        end_pos = min(start_pos + int(period * 1.5), seq_len)

        # Create a custom dictionary to specify the anomaly
        attribute_pool_anomaly["seasonal_anomalies"] = [{
            "type": anomaly_type,
            "start": start_pos,
            "end": end_pos,
            "details": f"Example of {anomaly_type}"
        }]

        # Generate time series with the anomaly
        y_anomaly, _, final_attribute_pool = generate_time_series(attribute_pool_anomaly, seq_len)

        # Plot the anomaly in the corresponding subplot
        ax = axes[i]
        ax.plot(range(seq_len), y_anomaly)
        if len(final_attribute_pool['seasonal_anomalies']) > 0:
            ax.set_title(f"Seasonal: {final_attribute_pool['seasonal_anomalies'][0]['type']}")
        else:
            ax.set_title('Seasonal: normal')

        # Highlight the anomaly region
        for item in final_attribute_pool['seasonal_anomalies']:
            start_pos = item['start']
            end_pos = item['end']
            ax.axvspan(start_pos, end_pos, alpha=0.2, color='red')
            ax.axvline(x=start_pos, color='r', linestyle='--', alpha=0.7)
            ax.axvline(x=end_pos, color='r', linestyle='--', alpha=0.7)

    plt.tight_layout()
    plt.savefig("anomaly_examples/seasonal_anomalies.png")
    plt.show()

    return anomaly_types


def generate_local_anomaly_examples():
    """Generate and visualize examples of all local anomaly types (change anomalies)"""
    # Get all local anomaly types from the change dictionary
    anomaly_types = list(all_attribute_set["change"].keys())

    # Create output directory for images
    os.makedirs("anomaly_examples", exist_ok=True)

    # Filter out 'shake' and 'outlier' for cleaner visualization
    anomaly_types = [a for a in anomaly_types]

    rows = len(anomaly_types)

    # Create a comprehensive visualization of all local anomalies
    fig, axes = plt.subplots(rows, 1, figsize=(20, 35))

    # Generate and plot each anomaly type
    for i, anomaly_type in enumerate(anomaly_types):
        # Generate baseline time series with consistent parameters
        attribute_pool = generate_controlled_attributes({
            'seasonal': {
                'attributes': ['no periodic fluctuation'],
                'amplitude': {'min': 0.0, 'max': 0.0},
                'period': {'min': 0.0, 'max': 0.0}
            },
            'trend': {
                'attributes': ['keep steady'],
                'start': {'min': 0.0, 'max': 0.0},
                'amplitude': {'min': 0.0, 'max': 0.0}
            },
            'change': {
                'attributes': [anomaly_type],
                'amplitude': {'min': 1.0, 'max': 1.0}
            },
            'noise': {
                'attributes': ['almost no noise']
            }
        })
        seq_len = 512

        _, y_anomaly, final_attribute_pool = generate_time_series(attribute_pool, seq_len)
            
        # Plot the anomaly in the corresponding subplot
        ax = axes[i]
        ax.plot(range(seq_len), y_anomaly)
        ax.set_title(f"Local: {anomaly_type}")

        # Highlight the anomaly regions if they exist in the final_attribute_pool
        if 'local' in final_attribute_pool and len(final_attribute_pool['local']) > 0:
            for item in final_attribute_pool['local']:
                start_pos = item.get('position_start', 0)
                end_pos = item.get('position_end', seq_len)
                print(start_pos, end_pos)
                ax.axvspan(start_pos, end_pos, alpha=0.2, color='blue')
                ax.axvline(x=start_pos, color='b', linestyle='--', alpha=0.7)
                ax.axvline(x=end_pos, color='b', linestyle='--', alpha=0.7)

    plt.tight_layout()
    plt.savefig("anomaly_examples/local_anomalies.png")
    plt.show()

    return anomaly_types


def generate_combined_anomaly_examples():
    """Generate examples with both seasonal and local anomalies"""
    # Create output directory for images
    os.makedirs("anomaly_examples", exist_ok=True)

    # Select some representative anomaly combinations
    seasonal_types = ['amplitude_scaling', 'frequency_change', 'waveform_inversion']
    local_types = ['upward spike', 'downward spike', 'sudden increase', 'sudden decrease']
    
    combinations = []
    for s_type in seasonal_types:
        for l_type in local_types[:2]:  # Limit to 2 local types per seasonal type
            combinations.append((s_type, l_type))

    rows = len(combinations)
    fig, axes = plt.subplots(rows, 1, figsize=(20, 25))

    for i, (seasonal_type, local_type) in enumerate(combinations):
        # Generate baseline time series
        attribute_pool = generate_controlled_attributes({
            'seasonal': {
                'attributes': ['wavelet periodic fluctuation'],
                'amplitude': {'min': 2.0, 'max': 2.0},
                'period': {'min': 30.0, 'max': 30.0}
            },
            'trend': {
                'attributes': ['keep steady'],
                'start': {'min': 0.0, 'max': 0.0},
                'amplitude': {'min': 0.0, 'max': 0.0}
            },
            'change': {
                'attributes': [local_type],
                'amplitude': {'min': 3.0, 'max': 3.0}
            },
            'noise': {
                'attributes': ['almost no noise']
            }
        })

        seq_len = 512

        # Add seasonal anomaly
        attribute_pool_combined = copy.deepcopy(attribute_pool)
        period = attribute_pool_combined['frequency']['period']
        start_pos = int(seq_len // 4)
        end_pos = min(start_pos + int(period * 2), seq_len * 3 // 4)

        attribute_pool_combined["seasonal_anomalies"] = [{
            "type": seasonal_type,
            "start": start_pos,
            "end": end_pos,
            "details": f"Combined example: {seasonal_type} + {local_type}"
        }]

        # Generate time series with combined anomalies
        y_combined, _, final_attribute_pool = generate_time_series(attribute_pool_combined, seq_len)

        # Plot the combined anomaly
        ax = axes[i]
        ax.plot(range(seq_len), y_combined)
        ax.set_title(f"Combined: {seasonal_type} + {local_type}")

        # Highlight seasonal anomaly regions
        for item in final_attribute_pool.get('seasonal_anomalies', []):
            start_pos = item['start']
            end_pos = item['end']
            ax.axvspan(start_pos, end_pos, alpha=0.2, color='red', label='Seasonal')
            ax.axvline(x=start_pos, color='r', linestyle='--', alpha=0.7)
            ax.axvline(x=end_pos, color='r', linestyle='--', alpha=0.7)

        # Highlight local anomaly regions
        for item in final_attribute_pool.get('change', []):
            start_pos = item.get('start', 0)
            end_pos = item.get('end', seq_len)
            ax.axvspan(start_pos, end_pos, alpha=0.2, color='blue', label='Local')
            ax.axvline(x=start_pos, color='b', linestyle='--', alpha=0.7)
            ax.axvline(x=end_pos, color='b', linestyle='--', alpha=0.7)

        if i == 0:  # Add legend only to first subplot
            ax.legend()

    plt.tight_layout()
    plt.savefig("anomaly_examples/combined_anomalies.png")
    plt.show()

    return combinations


if __name__ == '__main__':
    print("Generating seasonal anomaly examples...")
    seasonal_types = generate_seasonal_anomaly_examples()
    
    print("\nGenerating local anomaly examples...")
    local_types = generate_local_anomaly_examples()
    
    print("\nGenerating combined anomaly examples...")
    combined_types = generate_combined_anomaly_examples()

    # Print list of all anomaly types for reference
    print("\nAll seasonal anomaly types:")
    for anomaly in seasonal_types:
        print(f"- {anomaly}")
        
    print("\nAll local anomaly types:")
    for anomaly in local_types:
        print(f"- {anomaly}")
        
    print(f"\nGenerated {len(combined_types)} combined anomaly examples")