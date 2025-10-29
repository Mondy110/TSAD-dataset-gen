import pickle
import numpy as np
import torch

file_path = 'data_generate/result/processed_dataset_test.pkl'
with open(file_path, 'rb') as f:
    dataset = pickle.load(f)
label = dataset[2]['labels']
label = torch.tensor(label)
# num = np.sum(label != 0)
print(label != 0)