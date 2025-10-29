import numpy as np

def check_anomaly(time_series, attribute_pool):
    seasonal_anomalies = attribute_pool.get('seasonal_anomalies', [])
    local_anomalies = attribute_pool.get('local', [])
    attribute_type = {
            'seasonal': attribute_pool.get('seasonal', {}).get('type', ''),
            'trend': attribute_pool.get('trend', {}).get('type', ''),
            'frequency': attribute_pool.get('frequency', {}).get('type', ''),
            'noise': attribute_pool.get('noise', {}).get('type', '')
        }
    all_anomalies = local_anomalies + seasonal_anomalies

    # Filter valid anomalies (must have description and position fields)
    valid_anomalies = []
    for anomaly in all_anomalies:
        has_positions = ('position_start' in anomaly and 'position_end' in anomaly) or \
                        ('start' in anomaly and 'end' in anomaly)
        if has_positions:
            valid_anomalies.append(anomaly)
        else:
            print(f"Warning: Skipping anomaly without required fields: {anomaly}")
            return False
    if not valid_anomalies:
        print("Warning: No valid anomalies found in the attribute pool.")
        return False

    n = len(time_series)
    labels_ts = [0] * n

    # Assign labels to positions
    anomaly_dict = {}
    for j, anomaly in enumerate(valid_anomalies):
        if 'position_start' in anomaly:
            start = anomaly['position_start']
            end = anomaly['position_end']
        else:  # Seasonal anomalies use 'start' and 'end'
            start = anomaly['start']
            end = anomaly['end']
        anomaly_type = anomaly['type']
        anomaly_dict[f'{j}_{anomaly_type}'] = (start, end)

        # Validate positions
        if start < 0 or end >= n or start > end:
            print(f"Warning: Invalid positions for anomaly={j}, start={start}, end={end}, n={n}")
            return False

        # Check for overlaps before assignment
        positions = np.arange(start, end)
        if np.any(np.array(labels_ts)[positions] != 0):
            overlap_positions = positions[np.array(labels_ts)[positions] != 0]
            print(f"Warning: Overlapping anomalies at positions {overlap_positions}")
            return False
        
        # Vectorized assignment
        labels_array = np.array(labels_ts)
        labels_array[positions] = 1
        labels_ts = labels_array.tolist()
    
    sample = {
                'time_series': time_series,
                'labels': labels_ts,
                'attribute_type': attribute_type,
                'anomalies': anomaly_dict
                }
    print("Anomaly check passed.")
    return sample