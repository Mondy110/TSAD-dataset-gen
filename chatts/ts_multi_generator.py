import networkx as nx
import random
import json
import numpy as np
from typing import *
from ts_generator_update import generate_controlled_attributes, generate_time_series, attribute_to_text
from attribute_utils import metric_to_controlled_attributes
from config import CONFIG_PATH

def convert_str_to_float(obj):
    if isinstance(obj, dict):
        return {k: convert_str_to_float(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_str_to_float(item) for item in obj]
    elif isinstance(obj, str):
        try:
            return float(obj)
        except ValueError:
            return obj
    else:
        return obj
    
metric_config = json.load(open(CONFIG_PATH, 'rt'))
metric_config = convert_str_to_float(metric_config)

def process_timeseries(time_series, attribute_pool, max_anomaly_ratio=0.35):
    """
    Process the time series and attribute pool to generate a sample with labels.
    Parameters:
    time_series (ndarray): The time series data.   
    attribute_pool (dict): The attribute pool containing anomalies and their types.
    Returns:
    dict: A sample containing the time series (ndarray), 
                              labels (ndarray), 
                              and attribute types (dict).
    """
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
            # print(f"Warning: Anomaly {anomaly} without required fields.")
            return False

    n = len(time_series)
    labels_ts = np.zeros(n, dtype=int)

    # Assign labels to positions
    anomaly_dict = {}
    for j, anomaly in enumerate(valid_anomalies):
        if 'position_start' in anomaly:
            start = anomaly['position_start']
            end = anomaly['position_end']
        else:
            start = anomaly['start']
            end = anomaly['end']
        anomaly_type = anomaly['type']
        anomaly_dict[f'{j}_{anomaly_type}'] = (start, end)

        # Validate positions
        if start < 0 or end >= n or start > end:
            # print(f"Warning: Invalid positions for anomaly={j}, start={start}, end={end}, n={n}")
            return False

        # Check for overlaps before assignment
        positions = np.arange(start, end)
        if np.any(np.array(labels_ts)[positions] != 0):
            overlap_positions = positions[labels_ts[positions] != 0]
            # print(f"Warning: Overlapping anomalies at positions {overlap_positions}")
            return False
        labels_ts[positions] = 1

    # Check if the ratio of anomalies is within the limit
    anomaly_ratio = np.sum(labels_ts) / n
    if anomaly_ratio > max_anomaly_ratio:
        # print(f"Warning: Anomaly ratio {anomaly_ratio} exceeds the limit of {max_anomaly_ratio}.")
        return False
    
    attribute_type['anomalies'] = anomaly_dict
    sample = {
                'time_series': time_series,
                'labels': labels_ts,
                'attribute_pool': attribute_type
                }
    # print("Processing finished.")
    return sample

def get_num_edges(n_nodes):
    """
    Get reasonable number of edges for a given number of nodes in a DAG.
    Parameters:
    n_nodes (int): Number of nodes in the graph.
    Returns:
    int: A reasonable number of edges for the DAG.
    """

    if n_nodes <= 1:
        raise ValueError("The number of nodes must be more than 1.")
    elif n_nodes == 2:
        return 1
    else:
        edges = n_nodes
    
        if 4 <= n_nodes <= 6:
            num_edges = random.randint(edges - 1, edges + 1)
        else:
            num_edges = random.randint(int(0.8 * edges), int(1.2 * edges))
    
    return num_edges


def ts_lag(time_series, lag=0):
    """
    Apply lag and transformation to the time series.
    Parameters:
    time_series (ndarray): The original time series.
    lag (int): The lag value to apply.
    Returns:
    ndarray: The lagged and transformed time series.
    """
    if lag < 0:
        raise ValueError("Lag must be non-negative.")
    elif lag == 0:
        return time_series
    elif lag >= len(time_series):
        raise ValueError("Lag is greater than or equal to the length of the time series.")
    
    fun = random.choice([
        lambda x: x,
        # lambda x: x ** 2
    ])
    transformed_series = fun(time_series)
    return np.concatenate(([transformed_series[0]] * lag, transformed_series[:-lag]))


def extend_labels(labels, lag=0):
    """
    Expand the labels of a time series by applying a lag.
    Parameters:
    labels (ndarray): The original labels of the time series.
    lag (int): The lag value to apply.
    Returns:
    ndarray: The expanded labels with the lag applied.
    """
    if lag < 0:
        raise ValueError("Lag must be non-negative.")
    elif lag == 0:
        return labels
    elif lag >= len(labels):
        raise ValueError("Lag is greater than or equal to the length of the labels.")
    
    extended_label = np.zeros_like(labels, dtype=int)
    
    padded_label = np.concatenate(([0], labels, [0]))
    diff = np.diff(padded_label)
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]

    if len(starts) == 0:
        return extended_label

    for i in range(len(starts)):
        start = starts[i]
        original_end = ends[i]
        extended_end = min(original_end + lag, len(labels))
        
        if i + 1 < len(starts) and extended_end > starts[i+1]:
            print(f"Warning: [{start}, {original_end}) and [{starts[i+1]}, {ends[i+1]}) overlap after extension.")
        
        extended_label[start:extended_end] = 1
        
    return extended_label
    

def activate(time_series, normal_time_seies):
    """
    Activate the time series by applying a activation function, and then standardize it.
    Parameters:
    time_series (ndarray): The original time series.
    normal_time_seies (ndarray): The normal time series.
    Returns:
    ndarray: The activated time series.
    """
    time_series = np.asarray(time_series, dtype=float)
    normal_time_seies = np.asarray(normal_time_seies, dtype=float)
    
    probs = np.array([0.9, 0.028, 0.012, 0.012, 0.012, 0.012, 0.012, 0.012])
    funcs = {
        'Identity' : lambda t: t,
        'Sign'     : np.sign,
        'ReLU'     : lambda t: np.maximum(0, t),
        'LeakyReLU': lambda t: np.where(t > 0, t, 0.01*t),
        'ELU'      : lambda t: np.where(t > 0, t, np.expm1(t)),
        'GELU'     : lambda t: 0.5 * t * (1 + np.tanh(np.sqrt(2/np.pi) * (t + 0.044715 * t**3))),
        'Sigmoid'  : lambda t: 1 / (1 + np.exp(-t)),
        'Tanh'     : np.tanh
    }
    names = list(funcs.keys())
    if not np.isclose(probs.sum(), 1.0) or len(probs) != len(names):
        raise ValueError("Probabilities must sum to 1 and match the number of functions.")
    idx = np.random.choice(len(names), p=probs)
    act_time_series = funcs[names[idx]](time_series)
    act_normal_time_series = funcs[names[idx]](normal_time_seies)
    mean = np.mean(act_time_series)
    act_time_series -= mean
    act_normal_time_series -= mean
    scale_factor = 1.0
    if np.any(np.abs(act_time_series) >= 3.0):
        scale_factor = np.max(np.abs(act_time_series)) / 3.0
        act_time_series /= scale_factor
        act_normal_time_series /= scale_factor
    
    return act_time_series, act_normal_time_series


def generate_random_dag(n_nodes, n_edges):
    """
    Generate a random directed acyclic graph (DAG) with a specified number of nodes and edges.
    Parameters:
    n_nodes (int): Number of nodes in the graph.
    n_edges (int): Number of edges in the graph.   
    Returns:
    networkx.DiGraph: A random DAG.
    """
    if n_nodes <= 1:
        raise ValueError("The number of nodes must be more than 1.")
    
    max_edges = n_nodes * (n_nodes - 1) // 2
    if n_edges > max_edges:
        raise ValueError(f"The number of edges cannot exceed {max_edges} for {n_nodes} nodes.")

    while True:
        G = nx.DiGraph()
        nodes = list(range(n_nodes))
        G.add_nodes_from(nodes)

        possible_edges = []
        for i in range(n_nodes):
            for j in range(i + 1, n_nodes):
                possible_edges.append((i, j))
        
        edges_to_add = random.sample(possible_edges, n_edges)
        G.add_edges_from(edges_to_add)
        if nx.is_directed_acyclic_graph(G):
            break
    
    return G



import random

def generate_random_attributes(attribute_config):
    """
    Randomly generate attributes based on the provided configuration with probabilities.

    Parameters:
    attribute_config (dict): Dictionary containing attribute categories and their options with probabilities

    Returns:
    dict: Dictionary with randomly selected attributes for each category
    """
    selected_attributes = {}

    for category, options in attribute_config.items():
        if not options:
            continue

        # Get option names and their probabilities
        option_names = list(options.keys())
        probabilities = list(options.values())

        # Normalize probabilities to ensure they sum to 1
        total_prob = sum(probabilities)
        if total_prob == 0:
            # If all probabilities are 0, select randomly
            selected_option = random.choice(option_names)
        else:
            # Normalize probabilities
            normalized_probs = [p / total_prob for p in probabilities]
            # Select based on probabilities
            selected_option = random.choices(option_names, weights=normalized_probs, k=1)[0]

        # selected_attributes[category] = {selected_option: attribute_config[category][selected_option]}

    return selected_attributes

# Example usage with the provided configuration
attribute_config = {
    "seasonal": {
        "no periodic fluctuation": 0.1,  # no seasonal anomalies
        # "sin periodic fluctuation": 0.3,
        # "square periodic fluctuation": 0.05,
        # "triangle periodic fluctuation": 0.05,
        # "wavelet periodic fluctuation": 0.3,
    },
    "trend": {
        # "decrease": 0.2,
        # "increase": 0.2,
        "keep steady": 0.2,
        # "multiple": 0.3,
        # "arima": 0.2
    },
    "frequency": {
        "high frequency": 0.5,
        "low frequency": 0.5
    },
    "noise": {
        # "low noise": 0.25,
        # "moderate noise": 0.25,
        # "high noise": 0.25,
        "almost no noise": 0.25,
    }
}

# # Test the function
# print("Random Attribute Generation Function")
# print("=" * 40)

# # Generate multiple examples
# for i in range(5):
#     random_attrs = generate_random_attributes(attribute_config)
#     print(f"Example {i+1}: {random_attrs}")



def generate_univariate_timeseries(seq_len=512, local_anomaly=None, seasonal_anomalies=None, is_multi=False):
    """
    Generate a univariate time series based on the given parameters.
    Parameters:
    seq_len (int): Length of the time series.
    num_local_char (int, optional): Number of local anomalies to include.
    num_seasonal_anomalies (int, optional): Number of seasonal anomalies to include.
    Returns:
    tuple: A tuple containing the normal time series (ndarray), 
                              the time series with anomalies (ndarray), 
                              the labels (ndarray), 
                              and the attribute pool (dict).
    """
    sample = random.choice(list(metric_config))
    metric = random.choice(sample['metrics'])
    # metric = "Synthetic_Metric_83"

    type_wave = None
    if seasonal_anomalies:
        type_wave = seasonal_anomalies[0]
    
    # Determine number of seasonal anomalies based on parameters
    num_seasonal_anomalies = 1 if seasonal_anomalies else 0
    #     while True:
    #         random_type_wave = 
    #         # if type_wave not in metri

    while True:
        if seasonal_anomalies:

            attribute_pool = generate_controlled_attributes(metric_to_controlled_attributes(metric), None) 
            while type_wave not in attribute_pool['seasonal']["type"]:
                metric = random.choice(sample['metrics'])
                type_wave = seasonal_anomalies[0]
                attribute_pool = generate_controlled_attributes(metric_to_controlled_attributes(metric), None)
            #Remove the attribute
            attribute_pool.pop('seasonal_anomalies', None)
            attribute_pool['seasonal_anomalies'] = [{seasonal_anomalies[0]: {seasonal_anomalies[1]: 5}}]
            normal_timeseries, timeseries, attribute_pool = generate_time_series(attribute_pool, seq_len, 1, contrast=False, is_multi=is_multi, is_seasonal_anomaly=True)
             
        if local_anomaly:
            # while attribute_pool['seasonal']['type'] != "no periodic fluctuation":
            #     metric = random.choice(sample['metrics'])
            #     attribute_pool = generate_controlled_attributes(metric_to_controlled_attributes(metric), None)
            attribute_pool = generate_random_attributes_uncommented() 
            #Remove the attribute
            attribute_pool.pop('local', None)
            attribute_pool['local'] = [{'type':local_anomaly, 'position_start': None, 'amplitude': random.uniform(5.0, 10.0)}]
            normal_timeseries, timeseries, attribute_pool = generate_time_series(attribute_pool, seq_len, num_seasonal_anomalies, contrast=False, is_multi=is_multi, is_local_anomaly=True)

        uni_ts = process_timeseries(timeseries, attribute_pool)
        if uni_ts:
            break
    mean = np.mean(timeseries)
    scaled_normal_timeseries = normal_timeseries - mean
    scaled_timeseries = timeseries - mean
    scale_factor = 1.0
    if np.any(np.abs(scaled_timeseries) >= 3.0):
        scale_factor = np.max(np.abs(scaled_timeseries)) / 3.0
        scaled_timeseries /= scale_factor
        scaled_normal_timeseries /= scale_factor
    # scaled_timeseries = scaled_timeseries.tolist()
    # scaled_normal_timeseries = scaled_normal_timeseries.tolist()
    labels = uni_ts['labels']
    attribute = uni_ts['attribute_pool']

    return scaled_normal_timeseries, scaled_timeseries, labels, attribute


def generate_multivariate_timeseries(seq_len=512, num_nodes=None, activate_fun=False):
    """
    Generate a multivariate time series based on the given parameters.
    Parameters:
    seq_len (int): Length of the time series.
    Returns:
    tuple: A tuple containing the normal time series (ndarray (seq_len, num_features)), 
                              the time series with anomalies (ndarray (seq_len, num_features)), 
                              the labels (ndarray),
                              whether the anomalies are endogenously generated (bool),
                              the list of attribute pool (list of dicts), 
                              and the DAG (networkx.DiGraph).
    """
    # Generate a random DAG with a random number of nodes and reasonable number of edges
    if num_nodes is None:
        num_nodes = random.randint(2, 50)
    num_edges = get_num_edges(num_nodes)
    while True:
        dag = generate_random_dag(num_nodes, num_edges)
        if nx.dag_longest_path_length(dag) <= 3:
            break
    all_parents = []
    for node in sorted(dag.nodes()):
        parents = list(dag.predecessors(node))
        all_parents.append(parents)
    
    attribute_pool_list = []
    endogenetic = random.choice([True, False])
    anomaly_index = random.randint(0, num_nodes - 1)
    anomaly_timeseries = np.zeros(seq_len)
    labels = np.zeros(seq_len, dtype=int)
    all_timeseries = np.zeros((seq_len, num_nodes))
    all_normal_timeseries = np.zeros((seq_len, num_nodes))
    for i in range(num_nodes):
        if i == anomaly_index:
            # num_local_char = random.randint(0, 1)
            # num_seasonal_anomalies = 1 - num_local_char
            num_local_char = 1
            num_seasonal_anomalies = 0
            while True:
                normal_timeseries_i, timeseries_i, labels_i, attribute_i = generate_univariate_timeseries(seq_len, num_local_char, num_seasonal_anomalies, is_multi=True)
                if len(attribute_i['anomalies']) > 0:
                    labels = labels | labels_i
                    anomaly_timeseries = timeseries_i
                    all_normal_timeseries[:, i] = normal_timeseries_i
                    if endogenetic:
                        all_timeseries[:, i] = timeseries_i
                    else:
                        all_timeseries[:, i] = normal_timeseries_i
                    break       
        else:
            num_local_char = 0
            num_seasonal_anomalies = 0
            normal_timeseries_i, timeseries_i, _, attribute_i = generate_univariate_timeseries(seq_len, num_local_char, num_seasonal_anomalies, is_multi=True)
            all_normal_timeseries[:, i] = normal_timeseries_i
            all_timeseries[:, i] = timeseries_i
        attribute_pool_list.append(attribute_i)

        if len(all_parents[i]) == 0:
            if activate_fun and i != anomaly_index:
                all_timeseries[:, i], all_normal_timeseries[:, i] = activate(all_timeseries[:, i], all_normal_timeseries[:, i])
            continue
        else:
            lag = np.random.randint(0, min(8, int(seq_len / 10)), size=len(all_parents[i]))
            parent_timeseries = []  # (num_parents, seq_len)
            parent_normal_timeseries = []  # (num_parents, seq_len)
            for idx, parent in enumerate(all_parents[i]):
                if parent == anomaly_index and endogenetic:
                    labels = extend_labels(labels, lag[idx])
                parent_timeseries.append(ts_lag(all_timeseries[:, parent], lag[idx]))
                parent_normal_timeseries.append(ts_lag(all_normal_timeseries[:, parent], lag[idx]))
        
            a = random.uniform(-0.8, 0.8)
            b = np.random.uniform(-2, 2, size=len(parent_timeseries))
            c = random.uniform(-3, 3)
            y_0 = np.zeros(seq_len)
            y_0_normal = np.zeros(seq_len)
            for t in range(1, seq_len):
                y_0[t] = a * y_0[t - 1] + np.sum(b * np.array(parent_timeseries)[:, t]) + c
                y_0_normal[t] = a * y_0_normal[t - 1] + np.sum(b * np.array(parent_normal_timeseries)[:, t]) + c
            mean = np.mean(y_0)
            y_0 = y_0 - mean
            y_0_normal = y_0_normal - mean
            if np.any(np.abs(y_0) >= 3.0):
                scale_factor = np.max(np.abs(y_0)) / 3.0
                y_0 /= scale_factor
                y_0_normal /= scale_factor
            
            alpha = random.uniform(0.2, 0.6)
            y = alpha * y_0 + (1 - alpha) * all_timeseries[:, i]
            y_normal = alpha * y_0_normal + (1 - alpha) * all_normal_timeseries[:, i]
            if anomaly_index == i and not endogenetic:
                anomaly_timeseries = alpha * y_0 + (1 - alpha) * anomaly_timeseries
            
            if activate_fun and i != anomaly_index:
                y, y_normal = activate(y, y_normal)
            all_timeseries[:, i] = y
            all_normal_timeseries[:, i] = y_normal
    
    if not endogenetic:
        all_timeseries[:, anomaly_index] = anomaly_timeseries
    
    return all_normal_timeseries, all_timeseries, labels, 'Endogenetic' if endogenetic else 'Exogenetic', attribute_pool_list, dag

def generate_control_univariate_timeseries(seq_len=512, num_local_char=None, num_seasonal_anomalies=None, is_multi=False):
    """
    Generate a univariate time series based on the given parameters.
    Parameters:
    seq_len (int): Length of the time series.
    num_local_char (int, optional): Number of local anomalies to include.
    num_seasonal_anomalies (int, optional): Number of seasonal anomalies to include.
    Returns:
    tuple: A tuple containing the normal time series (ndarray), 
                              the time series with anomalies (ndarray), 
                              the labels (ndarray), 
                              and the attribute pool (dict).
    """
    sample = random.choice(list(metric_config))
    metric = random.choice(sample['metrics'])
    # metric = "Synthetic_Metric_78"

    if num_local_char is None:
        change_positions = None
    else:
        change_positions = [(None, None) for _ in range(num_local_char)]
    while True:
        attribute_pool = generate_controlled_attributes(metric_to_controlled_attributes(metric), change_positions)
        # if 'seasonal_anomalies' in attribute_pool and num_seasonal_anomalies is not None:
        
        normal_timeseries, timeseries, attribute_pool = generate_time_series(attribute_pool, seq_len, num_seasonal_anomalies, contrast=False, is_multi=is_multi)
        # else: continue
        uni_ts = process_timeseries(timeseries, attribute_pool)
        if uni_ts:
            break
    mean = np.mean(timeseries)
    scaled_normal_timeseries = normal_timeseries - mean
    scaled_timeseries = timeseries - mean
    scale_factor = 1.0
    if np.any(np.abs(scaled_timeseries) >= 3.0):
        scale_factor = np.max(np.abs(scaled_timeseries)) / 3.0
        scaled_timeseries /= scale_factor
        scaled_normal_timeseries /= scale_factor
    # scaled_timeseries = scaled_timeseries.tolist()
    # scaled_normal_timeseries = scaled_normal_timeseries.tolist()
    labels = uni_ts['labels']
    attribute = uni_ts['attribute_pool']

    return scaled_normal_timeseries, scaled_timeseries, labels, attribute


def generate_random_attributes_uncommented():
    """
    Randomly generate attributes based on the uncommented configuration options with their numeric probabilities.

    Returns:
    dict: Dictionary with randomly selected attributes for each category using only uncommented options
    """
    # Configuration with only uncommented options and their original probability values
    uncommented_config = {
        "seasonal": {
            # not randomly yet
            # "no periodic fluctuation": 0.1,  # no seasonal anmalies
            "sin periodic fluctuation": 0.3,
            "square periodic fluctuation": 0.05,
            "triangle periodic fluctuation": 0.05,
            "wavelet periodic fluctuation": 0.3,
        },
        "trend": {
            "decrease": 0.2,
            "increase": 0.2,
            "keep steady": 0.2,
            "multiple": 0.3,
            # "arima": 0.2
        },
        "frequency": {
            # decided by seasonal[period], randomness comes from period, else no periodicity,
            "high frequency": 0.1,
            "low frequency": 0.1
        },
        "noise": {
            "low noise": 0.25,
            "moderate noise": 0.25,
            "high noise": 0.25,
            "almost no noise": 0.25,
        }
    }

    selected_attributes = {}

    for category, options in uncommented_config.items():
        if not options:
            continue

        # Get option names and their probabilities
        option_names = list(options.keys())
        probabilities = list(options.values())

        # Normalize probabilities to ensure they sum to 1 (though they should already be normalized)
        total_prob = sum(probabilities)
        if total_prob == 0:
            # If all probabilities are 0, select randomly
            selected_option = random.choice(option_names)
        else:
            # Normalize probabilities
            normalized_probs = [p / total_prob for p in probabilities]
            # Select based on probabilities
            selected_option = random.choices(option_names, weights=normalized_probs, k=1)[0]

        # Initialize the category dictionary
        selected_attributes[category] = {}
        selected_attributes[category]['type'] = selected_option

    return selected_attributes


# Test the uncommented attributes function
if __name__ == "__main__":
    print("Testing generate_random_attributes_uncommented function")
    print("=" * 55)
    
    # Generate multiple examples
    for i in range(10):
        random_attrs = generate_random_attributes_uncommented()
        print(f"Example {i+1}: {random_attrs}")
    
    print("\nTesting original generate_multivariate_timeseries function")
    print("=" * 55)
    normal_ts, abnormal_ts, labels, isendo, attri, dag = generate_multivariate_timeseries(1000)
    



