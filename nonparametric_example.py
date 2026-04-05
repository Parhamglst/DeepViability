import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


docetaxel_doses = np.log10([0.0003, 0.003, 0.03])
fluorouracil_doses = np.log10([1.0, 10.0, 100.0])

# Ground Truth Viabilities
Z_true = np.array([
    [0.9562, 0.8080, 0.4808],
    [0.6226, 0.5895, 0.4424],
    [0.3810, 0.3924, 0.3697]
])

# DeepViability Predicted Viabilities
Z_pred = np.array([
    [0.9459, 0.9003, 0.6743],
    [0.6195, 0.6084, 0.5289],
    [0.4851, 0.4777, 0.4494]
])

X, Y = np.meshgrid(docetaxel_doses, fluorouracil_doses)

fig = plt.figure(figsize=(14, 6))

# Left Plot: Ground Truth
ax1 = fig.add_subplot(121, projection='3d')
surf1 = ax1.plot_surface(X, Y, Z_true, cmap='viridis', edgecolor='k', alpha=0.8)
ax1.set_xlabel('Log10 [Docetaxel]', labelpad=10)
ax1.set_ylabel('Log10 [Fluorouracil]', labelpad=10)
ax1.set_zlabel('Cell Viability', labelpad=10)
ax1.set_title('Ground Truth: Docetaxel + 5-FU on MCF7', pad=15)
ax1.set_zlim(0, 1)
ax1.view_init(elev=25, azim=-45)

# Right Plot: DeepViability Predictions
ax2 = fig.add_subplot(122, projection='3d')
surf2 = ax2.plot_surface(X, Y, Z_pred, cmap='plasma', edgecolor='k', alpha=0.8)
ax2.set_xlabel('Log10 [Docetaxel]', labelpad=10)
ax2.set_ylabel('Log10 [Fluorouracil]', labelpad=10)
ax2.set_zlabel('Predicted Viability', labelpad=10)
ax2.set_title('DeepViability Predictions', pad=15)
ax2.set_zlim(0, 1)
ax2.view_init(elev=25, azim=-45)

plt.tight_layout()
plt.savefig('Case_Study_Surface_Comparison.png', dpi=300, bbox_inches='tight')
plt.show()