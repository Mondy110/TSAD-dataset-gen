"""
Sequential Anomaly Dataset Generator

This module provides functionality to generate test datasets with specific anomaly types
in a controlled, sequential manner rather than random selection.
"""

import json
import os
import pickle
import numpy as np
from tqdm import tqdm
from typing import Dict, List, Tuple, Optional, Union
from ts_multi_generator import generate_univariate_timeseries, generate_multivariate_timeseries
from ts_generator_update import generate_controlled_attributes, generate_time_series
from attribute_utils import metric_to_controlled_attributes
from config import CONFIG_PATH


class AnomalyTypeManager:
    """Manages all anomaly types and provides systematic iteration through them."""
    
    def __init__(self):
        self.seasonal_anomalies = {
            # "common": {
            #     "none": [],  # no anomaly
            #     "waveform_inversion": [],
            #     "amplitude_scaling": [],
            #     "noise_injection": [],
            #     "frequency_change": []
            # },
            "sin": {
                "waveform_change": [],
                "phase_shift": [],
                "add_harmonic": [],
                "remove_harmonic": [],
                "modify_harmonic_phase": [],
                "modify_harmonic_amp_mod": [],
                "modify_harmonic_mod_freq": [],
                "modify_harmonic_mod_phase": []
            },
            "square": {
                "pulse_shift": [],
                "pulse_width_modulation": []
            },
            "triangle": {
                "pulse_shift": [],
                "pulse_width_modulation": []
            },
            "wavelet": {
                "family_change": [],
                "scale_change": [],
                "shift_change": [],
                "amplitude_change": [],
                "add_wavelet": [],
                "remove_wavelet": []
            }
        }
        
        self.change_anomalies = {
            "shake": [],
            "upward spike": [],
            "downward spike": [],
            "continuous upward spike": [],
            "continuous downward spike": [],
            "upward convex": [],
            "downward convex": [],
            "sudden increase": [],
            "sudden decrease": [],
            "rapid rise followed by slow decline": [],
            "slow rise followed by rapid decline": [],
            "rapid decline followed by slow rise": [],
            "slow decline followed by rapid rise": [],
            "decrease after upward spike": [],
            "increase after downward spike": [],
            "increase after upward spike": [],
            "decrease after downward spike": [],
            "wide upward spike": [],
            "wide downward spike": [],
            "outlier": []
        }
    
    def get_all_seasonal_combinations(self) -> List[Tuple[str, str]]:
        """Get all possible seasonal anomaly type combinations (wave_type, anomaly_type)."""
        combinations = []
        for wave_type, anomalies in self.seasonal_anomalies.items():
            for anomaly_type in anomalies.keys():
                combinations.append((wave_type, anomaly_type))
        return combinations
    
    def get_all_change_types(self) -> List[str]:
        """Get all possible change anomaly types."""
        return list(self.change_anomalies.keys())
    
    def get_all_anomaly_types(self) -> Dict[str, List]:
        """Get all anomaly types organized by category."""
        return {
            "seasonal": self.get_all_seasonal_combinations(),
            "change": self.get_all_change_types()
        }


def create_controlled_attribute_pool(metric: str, 
                                   seasonal_anomaly: Optional[Tuple[str, str]] = None,
                                   change_anomaly: Optional[str] = None,
                                   num_change_positions: int = 1) -> Dict:
    """
    Create a controlled attribute pool with specific anomaly types.
    
    Args:
        metric: The metric name to use as base
        seasonal_anomaly: Tuple of (wave_type, anomaly_type) for seasonal anomaly
        change_anomaly: Specific change anomaly type
        num_change_positions: Number of change positions to create
        
    Returns:
        Modified attribute pool with specified anomaly types
    """
    # Get base attributes for the metric
    base_attributes = metric_to_controlled_attributes(metric)
    if base_attributes is None:
        raise ValueError(f"No attributes found for metric: {metric}")
    
    # Create a copy to modify
    controlled_attributes = base_attributes.copy()
    
    # Handle seasonal anomaly specification
    if seasonal_anomaly is not None:
        wave_type, anomaly_type = seasonal_anomaly
        
        # Modify seasonal_anomalies to only include the specified type
        if 'seasonal_anomalies' not in controlled_attributes:
            controlled_attributes['seasonal_anomalies'] = {}
        
        # Clear existing seasonal anomalies and set the specific one
        controlled_attributes['seasonal_anomalies'] = {
            wave_type: {anomaly_type: 1}  # Set probability to 1 for the specific type
        }
        
        # If wave_type is not 'common', also need to specify the wave form in seasonal
        if wave_type != 'common':
            if 'seasonal' not in controlled_attributes:
                controlled_attributes['seasonal'] = {}
            controlled_attributes['seasonal'] = {wave_type: 1}
    
    # Handle change anomaly specification
    if change_anomaly is not None:
        controlled_attributes['change'] = {change_anomaly: 1}
    
    return controlled_attributes


def generate_specific_univariate_timeseries(seq_len: int = 512,
                                          seasonal_anomaly: Optional[Tuple[str, str]] = None,
                                          change_anomaly: Optional[str] = None,
                                          metric: Optional[str] = None,
                                          max_retries: int = 100) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict]:
    """
    Generate a univariate time series with specific anomaly types.
    
    Args:
        seq_len: Length of the time series
        seasonal_anomaly: Tuple of (wave_type, anomaly_type) for seasonal anomaly
        change_anomaly: Specific change anomaly type
        metric: Specific metric to use (if None, will be randomly selected)
        max_retries: Maximum number of retries if generation fails
        
    Returns:
        Tuple of (normal_timeseries, timeseries_with_anomalies, labels, attributes)
    """
    # Load metric configuration
    with open(CONFIG_PATH, 'r') as f:
        metric_config = json.load(f)
    
    # Select metric if not specified
    if metric is None:
        sample = np.random.choice(metric_config)
        metric = np.random.choice(sample['metrics'])
    
    # Determine number of change positions
    num_change_positions = 1 if change_anomaly is not None else 0
    change_positions = [(None, None) for _ in range(num_change_positions)] if num_change_positions > 0 else None
    
    for attempt in range(max_retries):
        # try:
            # Create controlled attribute pool
        controlled_attributes = create_controlled_attribute_pool(
            metric, seasonal_anomaly, change_anomaly, num_change_positions
        )
        
        # Generate attribute pool
        attribute_pool = generate_controlled_attributes(controlled_attributes, change_positions)
        
        # Generate time series
        num_seasonal_anomalies = 1 if seasonal_anomaly is not None else 0
        print("Here are the attribute pool")
        print(attribute_pool)
        if attribute_pool['seasonal_anomalies'] is not None:
            normal_timeseries, timeseries, attribute_pool = generate_time_series(
            attribute_pool, seq_len, num_seasonal_anomalies, contrast=False, is_multi=False, is_seasonal_anomaly=True,
            )
        else:
            normal_timeseries, timeseries, attribute_pool = generate_time_series(
                attribute_pool, seq_len, num_seasonal_anomalies, contrast=False, is_multi=False, is_local_anomaly=True,
            )
        
        # Process time series
        from ts_multi_generator import process_timeseries
        uni_ts = process_timeseries(timeseries, attribute_pool)
        
        if uni_ts:
            # Scale the time series
            mean = np.mean(timeseries)
            scaled_normal_timeseries = normal_timeseries - mean
            scaled_timeseries = timeseries - mean
            scale_factor = 1.0
            if np.any(np.abs(scaled_timeseries) >= 3.0):
                scale_factor = np.max(np.abs(scaled_timeseries)) / 3.0
                scaled_timeseries /= scale_factor
                scaled_normal_timeseries /= scale_factor
            
            labels = uni_ts['labels']
            attribute = uni_ts['attribute_pool']
            
            # Verify that the correct anomaly type was generated
            if seasonal_anomaly is not None or change_anomaly is not None:
                if len(attribute.get('anomalies', {})) == 0:
                    continue  # No anomalies generated, retry
            
            return scaled_normal_timeseries, scaled_timeseries, labels, attribute
            
        # except Exception as e:
        #     continue  # Retry on any exception
    
    raise RuntimeError(f"Failed to generate time series with specified anomalies after {max_retries} attempts")


def generate_sequential_dataset(output_dir: str = 'data_generate/sequential_samples',
                              num_samples_per_type: int = 10,
                              seq_len: int = 2500,
                              anomaly_types: Optional[List[str]] = None) -> None:
    """
    Generate datasets for each anomaly type sequentially.
    
    Args:
        output_dir: Directory to save the generated datasets
        num_samples_per_type: Number of samples to generate for each anomaly type
        seq_len: Length of each time series
        anomaly_types: List of anomaly types to generate ('seasonal', 'change', 'both')
                      If None, generates for all types
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Initialize anomaly type manager
    manager = AnomalyTypeManager()
    
    if anomaly_types is None:
        anomaly_types = ['seasonal', 'change', 'normal']
    
    # Generate normal samples (no anomalies)
    if 'normal' in anomaly_types:
        print("Generating normal samples (no anomalies)...")
        normal_dataset = []
        pbar = tqdm(total=num_samples_per_type, desc="Normal samples")
        
        for i in range(num_samples_per_type):
            try:
                normal_ts, anomaly_ts, labels, attribute = generate_specific_univariate_timeseries(
                    seq_len=seq_len,
                    seasonal_anomaly=None,
                    change_anomaly=None
                )
                
                sample = {
                    'normal_time_series': normal_ts,
                    'time_series': normal_ts,  # Use normal time series for no anomaly case
                    'labels': np.zeros(seq_len, dtype=int),  # All zeros for normal
                    'attribute': attribute,
                    'anomaly_type': 'normal'
                }
                normal_dataset.append(sample)
                pbar.update(1)
                
            except Exception as e:
                print(f"Failed to generate normal sample {i}: {e}")
                continue
        
        pbar.close()
        
        # Save normal dataset
        output_path = os.path.join(output_dir, f'normal_dataset_{num_samples_per_type}samples_{seq_len}len.pkl')
        with open(output_path, 'wb') as f:
            pickle.dump(normal_dataset, f)
        print(f"Normal dataset saved to {output_path}")
    
    # Generate seasonal anomaly samples
    if 'seasonal' in anomaly_types:
        print("Generating seasonal anomaly samples...")
        seasonal_combinations = manager.get_all_seasonal_combinations()
        
        for wave_type, anomaly_type in seasonal_combinations:
            print(f"Generating {wave_type} - {anomaly_type} samples...")
            dataset = []
            pbar = tqdm(total=num_samples_per_type, desc=f"{wave_type}-{anomaly_type}")
            
            for i in range(num_samples_per_type):
                # try:
                normal_ts, anomaly_ts, labels, attribute = generate_univariate_timeseries(
                    seq_len=seq_len,
                    seasonal_anomalies=(wave_type, anomaly_type),
                )
                
                sample = {
                    'normal_time_series': normal_ts,
                    'time_series': anomaly_ts,
                    'labels': labels,
                    'attribute': attribute,
                    'anomaly_type': f'seasonal_{wave_type}_{anomaly_type}'
                }
                dataset.append(sample)
                pbar.update(1)
                    
                # except Exception as e:
                # print(f"Failed to generate {wave_type}-{anomaly_type} sample {i}: {e}")
                    # continue
            
            pbar.close()
            
            if len(dataset) > 0:
                # Save dataset for this anomaly type
                output_path = os.path.join(output_dir, f'seasonal_{wave_type}_{anomaly_type}_{len(dataset)}samples_{seq_len}len.pkl')
                with open(output_path, 'wb') as f:
                    pickle.dump(dataset, f)
                print(f"Dataset saved to {output_path}")
            else:
                print(f"No samples generated for {wave_type}-{anomaly_type}")
    
    # Generate change anomaly samples
    if 'change' in anomaly_types:
        print("Generating change anomaly samples...")
        change_types = manager.get_all_change_types()
        
        for change_type in change_types:
            print(f"Generating {change_type} samples...")
            dataset = []
            pbar = tqdm(total=num_samples_per_type, desc=f"change-{change_type}")
            
            for i in range(num_samples_per_type):
                # try:
                normal_ts, anomaly_ts, labels, attribute = generate_univariate_timeseries(
                    seq_len=seq_len,
                    seasonal_anomalies=None,
                    local_anomaly=change_type
                )
                
                sample = {
                    'normal_time_series': normal_ts,
                    'time_series': anomaly_ts,
                    'labels': labels,
                    'attribute': attribute,
                    'anomaly_type': f'change_{change_type}'
                }
                dataset.append(sample)
                pbar.update(1)
                    
                # except Exception as e:
                #     print(f"Failed to generate {change_type} sample {i}: {e}")
                #     continue
            
            pbar.close()
            
            if len(dataset) > 0:
                # Save dataset for this anomaly type
                safe_change_type = change_type.replace(" ", "_").replace("/", "_")
                output_path = os.path.join(output_dir, f'change_{safe_change_type}_{len(dataset)}samples_{seq_len}len.pkl')
                with open(output_path, 'wb') as f:
                    pickle.dump(dataset, f)
                print(f"Dataset saved to {output_path}")
            else:
                print(f"No samples generated for {change_type}")


if __name__ == "__main__":
    # Example usage: Generate 5 samples for each anomaly type
    generate_sequential_dataset(
        output_dir='data_generate/sequential_samples',
        num_samples_per_type=50,
        seq_len=5000,
        anomaly_types=['change']  # Generate all types
    )
    
    print("Sequential dataset generation completed!")
