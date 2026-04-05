import re
import matplotlib.pyplot as plt
import sys
from Summarize_viability_logs import MEAN_STDS

def parse_slurm_log(filepath):
    """
    Parses the slurm log file to extract validation losses.
    Returns a dictionary structure:
    data[run_id] = [loss_epoch_1, loss_epoch_2, ...]
    """
    data = {}
    
    # State variables
    current_outer_fold = "Unknown"
    current_param_config = "Default"
    current_inner_fold = "Unknown"
    
    # Regex patterns based on your file structure
    outer_fold_pattern = re.compile(r"Outer Fold (\d+)")
    hyper_param_pattern = re.compile(r"Hyper parameters (\d+):")
    best_param_pattern = re.compile(r"Best parameters:")
    inner_fold_pattern = re.compile(r"Inner Fold (\d+)")
    val_loss_values_pattern = re.compile(r"Val Loss:\s*\[([^\]]+)\]")
    
    current_run_key = None
    
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            
            # Detect Context
            outer_match = outer_fold_pattern.search(line)
            if outer_match:
                current_outer_fold = outer_match.group(1)
                continue

            param_match = hyper_param_pattern.search(line)
            if param_match:
                current_param_config = f"Param_{param_match.group(1)}"
                continue

            # Handle the "Best parameters" block
            # This block starts a training run immediately without an "Inner Fold" header
            if best_param_pattern.search(line):
                current_param_config = "Best_Params_Retrain"
                current_run_key = f"Outer {current_outer_fold} | {current_param_config}"
                data[current_run_key] = []
                continue

            inner_match = inner_fold_pattern.search(line)
            if inner_match:
                current_inner_fold = inner_match.group(1)
                current_run_key = f"Outer {current_outer_fold} | {current_param_config} | Inner {current_inner_fold}"
                data[current_run_key] = []
                continue
            
            val_values_match = val_loss_values_pattern.search(line)
            if val_values_match and current_run_key:
                val_values = [
                    float(value)
                    for value in re.split(r"[\s,]+", val_values_match.group(1).strip())
                    if value
                ]
                data[current_run_key].append(val_values)
                continue

    return data

def plot_losses(data):
    """
    Plots the extracted loss curves.
    """
    plt.figure(figsize=(12, 8))
    
    # improved visual aesthetics
    plt.style.use('seaborn-v0_8-darkgrid')
    
    # Cycle through linestyles to make distinguishing easier
    linestyles = ['-', '--', '-.', ':']
    
    for i, (label, losses) in enumerate(data.items()):
        if not losses:
            continue
        losses = [ [val * MEAN_STDS[0][1]**2 for val in epoch_losses] for epoch_losses in losses]  # Scale losses
        num_components = len(losses[0])
        for component_idx in range(num_components):
            epochs = range(1, len(losses) + 1)
            component_values = [
                epoch_losses[component_idx]
                for epoch_losses in losses
                if component_idx < len(epoch_losses)
            ]
            component_label = f"{label} | {"mono" if component_idx == 0 else "combo"}"
            if "Best_Params" in label:
                plt.plot(
                    epochs,
                    component_values,
                    label=component_label,
                    linewidth=2.5,
                    linestyle='-',
                    alpha=1.0
                )
            else:
                style = linestyles[(i + component_idx) % len(linestyles)]
                plt.plot(
                    epochs,
                    component_values,
                    label=component_label,
                    linewidth=1,
                    linestyle=style,
                    alpha=0.6
                )

    plt.xlabel('Epochs', fontsize=12)
    plt.ylabel('Weighted Validation Loss', fontsize=12)
    plt.title('Validation Loss Curves (Nested Cross-Validation)', fontsize=14)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize='small')
    plt.tight_layout()
    
    # Save the plot
    output_filename = 'validation_loss_curve.png'
    plt.savefig(output_filename, dpi=300)
    print(f"Plot saved to {output_filename}")
    plt.show()

if __name__ == "__main__":
    # Ensure the file exists
    log_filename = 'slurm-25439964.out'
    
    try:
        losses_data = parse_slurm_log(log_filename)
        if not losses_data:
            print("No data found. Please check if the log file format matches the regex.")
        else:
            print(f"Found {len(losses_data)} unique training runs.")
            plot_losses(losses_data)
            
    except FileNotFoundError:
        print(f"Error: The file '{log_filename}' was not found in the directory.")