import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource


docetaxel_log_doses = np.array([-4.5228, -3.5228, -2.5228, -1.5228]) # Starts 1 step below log10(0.0003)
fluorouracil_log_doses = np.array([-1.0, 0.0, 1.0, 2.0])             # Starts 1 step below log10(1.0)

# Labels for the ticks (representing the raw doses in µM)
docetaxel_labels = ['0', '0.0003', '0.003', '0.03']
fluorouracil_labels = ['0','1', '10', '100']

# Ground Truth Viabilities
Z_true = np.array([
    [1.000, 1.001, 0.7353, 0.4224],
    [0.9463, 0.9562, 0.8080, 0.4808],
    [0.5964, 0.6226, 0.5895, 0.4424],
    [0.4256, 0.3810, 0.3924, 0.3697]
])

# DeepViability Predicted Viabilities
Z_pred = np.array([
    [0.99, 0.9746592, 0.98344624, 0.7770339],
    [0.90117776, 0.9638665, 0.9178065, 0.6842028],
    [0.679605, 0.7020404, 0.67688835, 0.59058654],
    [0.47787195, 0.5166226, 0.5179229, 0.496445]
])

X, Y = np.meshgrid(docetaxel_log_doses, fluorouracil_log_doses)

fig = plt.figure(figsize=(15, 7))

# Create a light source to add 3D depth and shadows
ls = LightSource(azdeg=315, altdeg=45)

def stylize_axes(ax, title):
    ax.set_title(title, pad=15, fontsize=14, fontweight='bold')
    ax.set_xlabel('[Docetaxel] (µM)', labelpad=10, fontsize=11)
    ax.set_ylabel('[5-FU] (µM)', labelpad=10, fontsize=11)
    ax.set_zlabel('Cell Viability', labelpad=10, fontsize=11)
    
    # Lock the Z-axis to sensible limits
    ax.set_zlim(0, 1.1)
    
    # Apply custom, readable tick labels
    ax.set_xticks(docetaxel_log_doses)
    ax.set_xticklabels(docetaxel_labels)
    ax.set_yticks(fluorouracil_log_doses)
    ax.set_yticklabels(fluorouracil_labels)

    # Make background panes transparent for a modern, clean look
    ax.xaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    ax.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    ax.zaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    
    # Lighten the grid lines
    ax.xaxis._axinfo["grid"].update({"color": "lightgrey", "linewidth": 0.5})
    ax.yaxis._axinfo["grid"].update({"color": "lightgrey", "linewidth": 0.5})
    ax.zaxis._axinfo["grid"].update({"color": "lightgrey", "linewidth": 0.5})

    ax.view_init(elev=28, azim=-45)

# Left Plot: Ground Truth
ax1 = fig.add_subplot(121, projection='3d')
surf1 = ax1.plot_surface(X, Y, Z_true, 
                         cmap='viridis', 
                         edgecolor='white', linewidth=0.5, 
                         alpha=0.9, antialiased=True,
                         vmin=0, vmax=1.1)
stylize_axes(ax1, 'Ground Truth: Docetaxel + 5-FU on MCF7')

# Right Plot: DeepViability Predictions
ax2 = fig.add_subplot(122, projection='3d')
# Using the SAME colormap and vmin/vmax ensures colors mean the same thing on both charts
surf2 = ax2.plot_surface(X, Y, Z_pred, 
                         cmap='viridis', 
                         edgecolor='white', linewidth=0.5, 
                         alpha=0.9, antialiased=True,
                         vmin=0, vmax=1.1)
stylize_axes(ax2, 'DeepViability Predictions')

# Add a shared colorbar to the right side
cbar = fig.colorbar(surf1, ax=[ax1, ax2], shrink=0.5, aspect=15, pad=0.05)
cbar.set_label('Viability', rotation=270, labelpad=15, fontsize=11)

plt.savefig('Case_Study_Surface_Comparison_Beautified.png', dpi=300, bbox_inches='tight')
plt.show()