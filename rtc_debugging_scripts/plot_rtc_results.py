import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Load results
results_path = Path("logs/rtc_tuning_results/results_summary.json")
with open(results_path) as f:
    results = json.load(f)

# Extract data for plotting
horizons = []
weights = []
schedules = []
mse_values = []

for result in results:
    params = result['params']
    metrics = result['metrics']

    horizons.append(params['prefix_attention_horizon'])
    weights.append(params['max_guidance_weight'])
    schedules.append(params['prefix_attention_schedule'])
    mse_values.append(metrics['mse_weighted'])

# Convert to numpy arrays
horizons = np.array(horizons)
weights = np.array(weights)
mse_values = np.array(mse_values)

# Create figure with multiple subplots
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# Plot 1: MSE vs Horizon (grouped by weight)
ax = axes[0, 0]
unique_weights = sorted(set(weights))
for weight in unique_weights:
    mask = (weights == weight) & (np.array(schedules) == 'exp')
    if mask.any():
        ax.plot(horizons[mask], mse_values[mask], 'o-', label=f'w={weight}, exp', alpha=0.7)

for weight in unique_weights:
    mask = (weights == weight) & (np.array(schedules) == 'linear')
    if mask.any():
        ax.plot(horizons[mask], mse_values[mask], 's--', label=f'w={weight}, linear', alpha=0.7)

ax.set_xlabel('Prefix Attention Horizon')
ax.set_ylabel('Weighted MSE')
ax.set_title('MSE vs Prefix Attention Horizon')
ax.legend(fontsize=8, ncol=2)
ax.grid(True, alpha=0.3)

# Plot 2: MSE vs Guidance Weight (grouped by horizon)
ax = axes[0, 1]
unique_horizons = sorted(set(horizons))
colors = plt.cm.viridis(np.linspace(0, 1, len(unique_horizons)))

for i, horizon in enumerate(unique_horizons):
    mask_exp = (horizons == horizon) & (np.array(schedules) == 'exp')
    mask_linear = (horizons == horizon) & (np.array(schedules) == 'linear')

    if mask_exp.any():
        ax.plot(weights[mask_exp], mse_values[mask_exp], 'o-',
                color=colors[i], label=f'h={horizon}, exp', alpha=0.7)
    if mask_linear.any():
        ax.plot(weights[mask_linear], mse_values[mask_linear], 's--',
                color=colors[i], label=f'h={horizon}, linear', alpha=0.7)

ax.set_xlabel('Max Guidance Weight')
ax.set_ylabel('Weighted MSE')
ax.set_title('MSE vs Max Guidance Weight')
ax.legend(fontsize=7, ncol=2)
ax.grid(True, alpha=0.3)

# Plot 3: Heatmap for exp schedule
ax = axes[1, 0]
mask_exp = np.array(schedules) == 'exp'
horizons_exp = horizons[mask_exp]
weights_exp = weights[mask_exp]
mse_exp = mse_values[mask_exp]

# Create grid
unique_h = sorted(set(horizons_exp))
unique_w = sorted(set(weights_exp))
grid = np.zeros((len(unique_w), len(unique_h)))

for i, w in enumerate(unique_w):
    for j, h in enumerate(unique_h):
        mask = (horizons_exp == h) & (weights_exp == w)
        if mask.any():
            grid[i, j] = mse_exp[mask][0]

im = ax.imshow(grid, aspect='auto', cmap='viridis', origin='lower')
ax.set_xticks(range(len(unique_h)))
ax.set_yticks(range(len(unique_w)))
ax.set_xticklabels(unique_h)
ax.set_yticklabels(unique_w)
ax.set_xlabel('Prefix Attention Horizon')
ax.set_ylabel('Max Guidance Weight')
ax.set_title('MSE Heatmap (Exponential Schedule)')
plt.colorbar(im, ax=ax, label='Weighted MSE')

# Add values to heatmap
for i in range(len(unique_w)):
    for j in range(len(unique_h)):
        text = ax.text(j, i, f'{grid[i, j]:.3f}',
                      ha="center", va="center", color="white", fontsize=8)

# Plot 4: Heatmap for linear schedule
ax = axes[1, 1]
mask_linear = np.array(schedules) == 'linear'
horizons_linear = horizons[mask_linear]
weights_linear = weights[mask_linear]
mse_linear = mse_values[mask_linear]

# Create grid
grid = np.zeros((len(unique_w), len(unique_h)))

for i, w in enumerate(unique_w):
    for j, h in enumerate(unique_h):
        mask = (horizons_linear == h) & (weights_linear == w)
        if mask.any():
            grid[i, j] = mse_linear[mask][0]

im = ax.imshow(grid, aspect='auto', cmap='viridis', origin='lower')
ax.set_xticks(range(len(unique_h)))
ax.set_yticks(range(len(unique_w)))
ax.set_xticklabels(unique_h)
ax.set_yticklabels(unique_w)
ax.set_xlabel('Prefix Attention Horizon')
ax.set_ylabel('Max Guidance Weight')
ax.set_title('MSE Heatmap (Linear Schedule)')
plt.colorbar(im, ax=ax, label='Weighted MSE')

# Add values to heatmap
for i in range(len(unique_w)):
    for j in range(len(unique_h)):
        text = ax.text(j, i, f'{grid[i, j]:.3f}',
                      ha="center", va="center", color="white", fontsize=8)

plt.tight_layout()
plt.savefig('logs/rtc_tuning_results/grid_search_results.png', dpi=150, bbox_inches='tight')
print(f"Saved plot to logs/rtc_tuning_results/grid_search_results.png")

# Find and print best configuration
best_idx = np.argmin(mse_values)
best_result = results[best_idx]
print(f"\nBest configuration (lowest MSE):")
print(f"  Horizon: {best_result['params']['prefix_attention_horizon']}")
print(f"  Weight: {best_result['params']['max_guidance_weight']}")
print(f"  Schedule: {best_result['params']['prefix_attention_schedule']}")
print(f"  MSE (weighted): {best_result['metrics']['mse_weighted']:.6f}")
print(f"  MSE (x,y,z): {best_result['metrics']['mse_x']:.6f}, {best_result['metrics']['mse_y']:.6f}, {best_result['metrics']['mse_z']:.6f}")
print(f"  MSE (gripper): {best_result['metrics']['mse_gripper']:.6f}")
