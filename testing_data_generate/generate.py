from chatts.generate_dataset_update import generate_dataset
import os
import pickle

num_batch = 700000
multi_activate = True
output_dir = '/home2/lijinbo/Projects/dataset/ChatTS/single_samples_normal_100_10000'
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

feature_num_list = [24, 32, 40, 48, 56]

for idx in range(1):
    print(f"Generating {idx} univariate dataset")
    dataset = generate_dataset(num_samples=num_batch, seq_len=None, anomaly_sample_ratio=0, is_multi=False)
    output_path = os.path.join(output_dir, f'dataset_{idx}_1.pkl')
    with open(output_path, 'wb') as f:
        pickle.dump(dataset, f)

# for idx, num_features in enumerate(feature_num_list):
#     print(f"Generating multivariate dataset with {num_features} features")
#     dataset = generate_dataset(num_samples=num_batch, seq_len=None, anomaly_sample_ratio=1, is_multi=True, num_features=num_features, multi_activate=multi_activate)
#     output_path = os.path.join(output_dir, f'dataset_{idx + 11}_{num_features}.pkl')
#     with open(output_path, 'wb') as f:
#         pickle.dump(dataset, f)

print("All datasets generated successfully.")