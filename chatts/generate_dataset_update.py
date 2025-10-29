from ts_multi_generator import generate_univariate_timeseries, generate_multivariate_timeseries
import numpy as np
import os
import pickle
import random
from tqdm import tqdm


def random_seq_len(low=100, high=10000):
    """
    Generate a random sequence length in a specific range under geometric distribution.
    """
    while True:
        seq_len = np.random.geometric(0.0004)
        if low <= seq_len <= high:
            break
    return seq_len

def generate_dataset(num_samples=1000, seq_len=None, anomaly_sample_ratio=0.5, is_multi=False, num_features=None, multi_activate=False, metrics=None):
    """
    Generate a synthetic dataset for testing purposes.

    Parameters:
    - num_samples (int): Number of samples to generate.
    - seq_len (int): Length of each sequence. If None, defaults to 10.
    - anomaly_sample_ratio (float): Ratio of samples that will contain anomalies.
    - is_multi (bool): If True, generates multi-dimensional data.
    - num_features (int): Number of features per sample. If None, different samples may have different number of features.
    - metrics (list): A list of metrics to use for generating anomalies.

    Returns:
    - dataset (list): A list of generated samples (dict) containing 'time_series', 'labels', and 'attribute'.
    """
    assert num_samples > 0, "Number of samples must be greater than 0"
    assert seq_len is None or seq_len > 0, "Sequence length must be greater than 0"
    assert 0 <= anomaly_sample_ratio <= 1, "Anomaly sample ratio must be between 0 and 1"
    if is_multi and num_features is None:
        print("=" * 50)
        print("Warning: different samples may have different number of features if num_features is not specified.")
        print("=" * 50)

    dataset = []

    if not is_multi:
        if anomaly_sample_ratio == 1:
            pbar = tqdm(total=num_samples, desc="Generating univariate anomaly samples")
            count = 0
            while count < num_samples:
                try:
                    # current_seq_len = seq_len if seq_len is not None else random.randint(128, 1024)
                    current_seq_len = seq_len if seq_len is not None else random_seq_len()
                    while True:
                        metric_to_use = random.choice(metrics) if metrics else None
                        normal_time_series, timeseries, labels, attribute = generate_univariate_timeseries(current_seq_len, metric=metric_to_use)
                        if len(attribute['anomalies']) > 0:
                            break
                    sample = {
                        'normal_time_series': normal_time_series,
                        'time_series': timeseries,
                        'labels': labels,
                        'attribute': attribute
                    }
                    dataset.append(sample)
                    count += 1
                    pbar.update(1)
                except Exception as e:
                    continue
            pbar.close()
        else:
            pbar = tqdm(total=num_samples, desc="Generating univariate mixed samples")
            count = 0
            while count < num_samples:
                try:
                    # current_seq_len = seq_len if seq_len is not None else random.randint(128, 1024)
                    current_seq_len = seq_len if seq_len is not None else random_seq_len()
                    metric_to_use = random.choice(metrics) if metrics else None
                    normal_timeseries, timeseries, labels, attribute = generate_univariate_timeseries(current_seq_len)
                    if random.random() < anomaly_sample_ratio:
                        sample = {
                            'normal_time_series': normal_timeseries,
                            'time_series': timeseries,
                            'labels': labels,
                            'attribute': attribute
                        }
                    else:
                        sample = {
                            'normal_time_series': normal_timeseries,
                            'time_series': normal_timeseries,
                            'labels': np.zeros(current_seq_len),
                            'attribute': attribute
                        }
                    dataset.append(sample)
                    count += 1
                    pbar.update(1)
                except Exception as e:
                    continue
            pbar.close()
    else:
        pbar = tqdm(total=num_samples, desc=f"Generating multivariate samples with {num_features} features " if num_features else "Generating multivariate samples")
        count = 0
        while count < num_samples:
            try:
                # current_seq_len = seq_len if seq_len is not None else random.randint(128, 1024)
                current_seq_len = seq_len if seq_len is not None else random_seq_len()
                normal_ts, abnormal_ts, labels, isendo, attri, dag = generate_multivariate_timeseries(current_seq_len, num_nodes=num_features, activate_fun=multi_activate)
                attribute = {
                    'attribute_list': attri,
                    'num_features': dag.number_of_nodes(),
                    'is_endogenous': isendo,
                    'dag': str(dag.edges())
                } 
                if random.random() < anomaly_sample_ratio:
                    sample = {
                        'normal_time_series': normal_ts,
                        'time_series': abnormal_ts,
                        'labels': labels,
                        'attribute': attribute
                    }
                else:
                    attribute['is_endogenous'] = None
                    sample = {
                        'normal_time_series': normal_ts,
                        'time_series': normal_ts,
                        'labels': np.zeros(current_seq_len),
                        'attribute': attribute
                    }
                dataset.append(sample)
                count += 1
                pbar.update(1)
            except Exception as e:
                continue
        pbar.close()

    return dataset


if __name__ == "__main__":
    OUTPUT_DIR = 'data_generate/samples'
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
    
    num_samples = 1
    seq_len = 2500
    anomaly_sample_ratio = 0.1
    is_multi = False
    num_features = None

    dataset = generate_dataset(num_samples, seq_len, anomaly_sample_ratio, is_multi, num_features)
    num_variate = f'{num_features if num_features is not None else "random_"}features' if is_multi else 'univariate'
    output_path = os.path.join(OUTPUT_DIR, f'dataset_{num_samples}samples_{seq_len}len_{anomaly_sample_ratio}ratio_{num_variate}.pkl')
    with open(output_path, 'wb') as f:
        pickle.dump(dataset, f)
    print(f"Dataset generated and saved to '{output_path}'.")
    print(f"Generated {len(dataset)} samples with sequence length {seq_len} and anomaly sample ratio {anomaly_sample_ratio}.")


                        
