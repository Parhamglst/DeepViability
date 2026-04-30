import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

Z_true = np.array([
    [1.000, 1.001, 0.7353, 0.4224],
    [0.9463, 0.9562, 0.8080, 0.4808],
    [0.5964, 0.6226, 0.5895, 0.4424],
    [0.4256, 0.3810, 0.3924, 0.3697]
])

# DeepViability Predicted Viabilities
Z_pred = np.array([
    [1.000, 0.9746592, 0.98344624, 0.7770339],
    [0.90117776, 0.9638665, 0.9178065, 0.6842028],
    [0.679605, 0.7020404, 0.67688835, 0.59058654],
    [0.47787195, 0.5166226, 0.5179229, 0.496445]
])

# Calculate the difference (Predicted - True)
# Positive values mean the model over-predicted, negative means it under-predicted
Z_diff = Z_pred - Z_true

# Set up the matplotlib figure with 3 subplots side-by-side
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Common styling parameters
annot_kws = {"size": 10}
fmt = ".3f" # Format to 3 decimal places

# Custom axis labels
drug1_labels = ['0', '0.3 nM', '3 nM', '30 nM']
drug2_labels = ['0', '1 μM', '10 μM', '100 μM']

# 1. Ground Truth Heatmap
sns.heatmap(Z_true, ax=axes[0], annot=True, fmt=fmt, cmap='viridis', 
            vmin=0, vmax=1.05, annot_kws=annot_kws)
axes[0].set_title('Ground Truth Viabilities', fontsize=14)
axes[0].set_xlabel('Docetaxel', fontsize=12)
axes[0].set_ylabel('5-FU', fontsize=12)
axes[0].set_xticklabels(drug1_labels)
axes[0].set_yticklabels(drug2_labels)

# 2. Predicted Viabilities Heatmap
sns.heatmap(Z_pred, ax=axes[1], annot=True, fmt=fmt, cmap='viridis', 
            vmin=0, vmax=1.05, annot_kws=annot_kws)
axes[1].set_title('DeepViability Predicted', fontsize=14)
axes[1].set_xlabel('Docetaxel', fontsize=12)
axes[1].set_ylabel('5-FU', fontsize=12)
axes[1].set_xticklabels(drug1_labels)
axes[1].set_yticklabels(drug2_labels)

# 3. Difference Heatmap
# Calculate the maximum absolute difference to center the colorbar at 0
max_diff = np.max(np.abs(Z_diff))
sns.heatmap(Z_diff, ax=axes[2], annot=True, fmt=fmt, cmap='vlag', 
            vmin=-max_diff, vmax=max_diff, annot_kws=annot_kws)
axes[2].set_title('Difference (Predicted - True)', fontsize=14)
axes[2].set_xlabel('Docetaxel', fontsize=12)
axes[2].set_ylabel('5-FU', fontsize=12)
axes[2].set_xticklabels(drug1_labels)
axes[2].set_yticklabels(drug2_labels)

# Adjust layout and display
plt.tight_layout()
plt.show()