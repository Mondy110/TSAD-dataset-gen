import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import textwrap

from chatts.ts_multi_generator import generate_multivariate_timeseries


def vis_multi_timeseries(normal_ts, abnormal_ts, labels, isendo, attribute_pool_list, dag):
    seq_len, num_features = normal_ts.shape
    time_axis = np.arange(seq_len)
    
    fig, axes = plt.subplots(num_features, 1, figsize=(15, 4 + 4 * num_features), sharex=True)
    if num_features == 1:
        axes = [axes]

    for i in range(num_features):
        ax = axes[i]
        y_min = min(np.min(normal_ts[:, i]), np.min(abnormal_ts[:, i]))
        y_max = max(np.max(normal_ts[:, i]), np.max(abnormal_ts[:, i]))
        y_margin = (y_max - y_min) * 0.1
        y_bottom = y_min - y_margin
        y_top = y_max + y_margin
        
        anomaly_mask = labels.astype(bool)
        if np.any(anomaly_mask):
            ax.fill_between(time_axis, y_bottom, y_top, 
                          where=anomaly_mask, 
                          alpha=0.2, 
                          color='red', 
                          label='Anomaly Region',
                          interpolate=True)
        
        ax.plot(time_axis, abnormal_ts[:, i], 'r-', alpha=0.8, linewidth=1.5, label='Abnormal Series')
        ax.plot(time_axis, normal_ts[:, i], 'g-', alpha=0.7, linewidth=1, label='Normal Series')
        ax.set_ylim(y_bottom, y_top)
        ax.set_ylabel(f'Feature {i}', fontsize=14)
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper right', fontsize=14)
        ax.set_title(f'Multivariate Time Series - Feature {i}', fontsize=16)

    anomalies = []
    for idx, item in enumerate(attribute_pool_list):
        for k,v in item['anomalies'].items():
            anomalies.append((f"feature_{idx}_{k[2:]}", v))
    anomalies_str = ', '.join([f"{k}: {v}" for k, v in anomalies])
    wrap_width = 100
    wrapped_anomalies = textwrap.fill(f"Anomalies: {anomalies_str}", width=wrap_width)
    wrapped_edges = textwrap.fill(f"Edges: {str(dag.edges())}", width=wrap_width)
    title = f"Multivariate Time Series Visualization\n{isendo}_{wrapped_anomalies}\n{wrapped_edges}"    
    axes[-1].set_xlabel('Time', fontsize=14)

    plt.tight_layout()
    plt.subplots_adjust(top=0.85)
    fig.suptitle(title, fontsize=22, y=0.95)
    plt.savefig('data_generate/vis/vis_multi_ts.png', dpi=300, bbox_inches='tight')



normal_ts, abnormal_ts, labels, isendo, attri, dag = generate_multivariate_timeseries(1000, 4, activate_fun=True)
print("Normal Timeseries Shape:", normal_ts.shape)
print("Abnormal Timeseries Shape:", abnormal_ts.shape)
print("Labels Shape:", labels.shape)
print("Is Endogenous:", isendo)
print("Attributes:", attri)
print("DAG Nodes:", dag.nodes())
print("DAG Edges:", dag.edges())
print("DAG Adjacency Matrix:\n", nx.to_numpy_array(dag))
vis_multi_timeseries(normal_ts, abnormal_ts, labels, isendo, attri, dag)




