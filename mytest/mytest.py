import numpy as np
import matplotlib.pyplot as plt
import pickle

# 读取/home2/lijinbo/Projects/dataset/ChatTS/single_samples_activate_100_10000/dataset_0_1.pkl
output_path = '/home2/lijinbo/Projects/dataset/ChatTS/single_samples_activate_100_10000/dataset_0_1.pkl'
with open(output_path, 'rb') as f:
    dataset = pickle.load(f)
for sample in dataset:
    print(len(sample['time_series']))
