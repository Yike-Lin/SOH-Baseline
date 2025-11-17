import numpy as np

data = np.load('Attention_charge_results.npz')
print("包含的数组:", data.files)
for key in data.files:
    print(f"{key}: {data[key]}")