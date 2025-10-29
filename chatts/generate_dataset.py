import json
import numpy as np
import pickle
import os

def read_jsonl_file(file_path):
    entries = []
    with open(file_path, 'r') as f:
        for line in f:
            entries.append(json.loads(line.strip()))
    return entries

def read_json_file(file_path):
    with open(file_path, 'r') as f:
        data = json.load(f)
    return data

def create_datasets(result, labels):
    dataset = []
    skipped_high_ratio = 0  # Counter for samples skipped due to high anomaly ratio
    for i in range(len(result)):
        # Extract time series and compute length
        raw_series = result[i]['timeseries'][0]
        time_series = np.array([x[0] for x in raw_series if x != [1.0]], dtype=np.float32)
        raw_normal_time_series = result[i]['normal_timeseries'][0]
        normal_time_series = np.array([x[0] for x in raw_normal_time_series if x != [1.0]], dtype=np.float32)
        n = len(time_series)

        # Extract instruction and anomaly lists
        instruction = labels[i].get('instruction', "Identify the anomaly in the time series: ")
        local_anomalies = labels[i]['attribute_pool'][0]['local']
        seasonal_anomalies = labels[i]['attribute_pool'][0].get('seasonal_anomalies', [])

        # Extract attribute types into a single dictionary
        attribute_type = {
            'seasonal': labels[i]['attribute_pool'][0].get('seasonal', {}).get('type', ''),
            'trend': labels[i]['attribute_pool'][0].get('trend', {}).get('type', ''),
            'frequency': labels[i]['attribute_pool'][0].get('frequency', {}).get('type', ''),
            'noise': labels[i]['attribute_pool'][0].get('noise', {}).get('type', '')
        }

        # Combine all anomalies
        all_anomalies = local_anomalies + seasonal_anomalies

        # Filter valid anomalies (must have description and position fields)
        valid_anomalies = []
        for anomaly in all_anomalies:
            has_description = 'detail' in anomaly or 'details' in anomaly
            has_positions = ('position_start' in anomaly and 'position_end' in anomaly) or \
                            ('start' in anomaly and 'end' in anomaly)
            if has_description and has_positions:
                valid_anomalies.append(anomaly)
            else:
                print(f"Warning: Skipping anomaly without required fields at i={i}: {anomaly}")

        # Initialize descriptions with "no anomalies" case
        descriptions = [instruction + " " + "There are no anomalies in this time series."]

        # Build descriptions for valid anomalies
        for anomaly in valid_anomalies:
            detail = anomaly.get('detail', anomaly.get('details', ''))
            description = instruction + " " + detail
            descriptions.append(description)

        # Initialize labels_ts with zeros
        labels_ts = [0] * n
        not_good = 0

        # Assign labels to positions
        for j, anomaly in enumerate(valid_anomalies):
            label = j + 1  # Labels start from 1

            # Determine start and end positions
            if 'position_start' in anomaly:
                start = anomaly['position_start']
                end = anomaly['position_end']
            else:  # Seasonal anomalies use 'start' and 'end'
                start = anomaly['start']
                end = anomaly['end']

            # Validate positions
            if start < 0 or end >= n or start > end:
                print(f"Warning: Invalid positions for i={i}, anomaly={j}, start={start}, end={end}, n={n}")
                not_good = 1
                continue

            # Check for overlaps before assignment
            positions = np.arange(start, end)
            if np.any(np.array(labels_ts)[positions] != 0):
                overlap_positions = positions[np.array(labels_ts)[positions] != 0]
                print(f"Warning: Overlapping anomalies at positions {overlap_positions} for i={i}")
                not_good = 1
            
            # Vectorized assignment
            labels_array = np.array(labels_ts)
            labels_array[positions] = label
            labels_ts = labels_array.tolist()

        # Check anomaly ratio only if no other issues
        if not_good == 0:
            anomaly_count = sum(label != 0 for label in labels_ts)
            anomaly_ratio = anomaly_count / n if n > 0 else 0
            if anomaly_ratio > 0.35:
                not_good = 1
                skipped_high_ratio += 1
                print(f"Skipping sample {i} due to high anomaly ratio: {anomaly_ratio:.2f}")

        # Create sample if no issues
        if not_good == 0:
            sample = {
                'descriptions': descriptions,
                'normal_time_series': normal_time_series,
                'time_series': time_series,
                'labels': labels_ts,
                'attribute_type': attribute_type
            }
            dataset.append(sample)

    # Print summary
    print(f"Total samples processed: {len(result)}")
    print(f"Samples skipped due to high anomaly ratio: {skipped_high_ratio}")
    print(f"Samples included in dataset: {len(dataset)}")

    return dataset

if __name__ == '__main__':
    print('start')
    result_file = '/home2/lijinbo/Projects/AnomalyLlava-Dataset-master/data_generate/result/template_qa_10_sp.jsonl'
    labels_file = '/home2/lijinbo/Projects/AnomalyLlava-Dataset-master/data_generate/labels/template_qa_10_sp.json'
    result = read_jsonl_file(result_file)
    labels = read_json_file(labels_file)
    print('read finished')
    # 创建数据集
    dataset = create_datasets(result, labels)
    print(f"数据集中的样本数量: {len(dataset)}")

    # 保存数据集到正确的路径
    # Save to pickle file
    output_file_pkl = os.path.join(os.path.dirname(result_file), 'processed_dataset_test.pkl')
    with open(output_file_pkl, 'wb') as f:
        pickle.dump(dataset, f)
    print(f"数据集已保存到: {output_file_pkl}")
    
    # Save to jsonl file
    output_file_jsonl = os.path.join(os.path.dirname(result_file), 'processed_dataset_test.jsonl')
    with open(output_file_jsonl, 'w') as f:
        for sample in dataset:
            # Convert numpy arrays to lists for JSON serialization
            sample_json = {
                'descriptions': sample['descriptions'],
                'normal_time_series': sample['normal_time_series'].tolist() if isinstance(sample['normal_time_series'], np.ndarray) else sample['normal_time_series'],
                'time_series': sample['time_series'].tolist() if isinstance(sample['time_series'], np.ndarray) else sample['time_series'],
                'labels': sample['labels'],
                'attribute_type': sample['attribute_type']
            }
            f.write(json.dumps(sample_json) + '\n')
    print(f"数据集已保存到: {output_file_jsonl}")