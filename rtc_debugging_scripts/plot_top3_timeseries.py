#!/usr/bin/env python3
"""
Plot time series overlays for top 3 RTC configurations.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import json
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

from policy_nodes.plot_policy_comparison import load_parquet_files, prepare_observation
from openpi_client import websocket_client_policy
from policy_nodes.common import resolve_policy_host

# Configuration
POLICY_HOST = "moraband"
POLICY_PORT = 8000
DATA_DIR = "/home/javier/Downloads/poop/gate_nav"
TASK_PROMPT = "grab the stuffed animal and put it in the blue bucket"

# Server parameters (fixed)
HORIZON = 50
SERVER_EXECUTE_HORIZON = 8
SERVER_INFERENCE_DELAY = 8
PREFETCH_MARGIN = 8
NUM_DENOISE_STEPS = 5

# Load results to get top 3 configs
with open('logs/rtc_tuning_results/results_summary.json', 'r') as f:
    results = json.load(f)

sorted_results = sorted(results, key=lambda x: x['metrics']['mse_weighted'])
top3_configs = sorted_results[:3]

print("=" * 80)
print("Generating Time Series Overlays for Top 3 Configurations")
print("=" * 80)
print()

for rank, config in enumerate(top3_configs, 1):
    params = config['params']
    print(f"Config {rank}:")
    print(f"  prefix_attention_horizon: {params['prefix_attention_horizon']}")
    print(f"  max_guidance_weight: {params['max_guidance_weight']}")
    print(f"  prefix_attention_schedule: {params['prefix_attention_schedule']}")
    print(f"  MSE (weighted): {config['metrics']['mse_weighted']:.6f}")
    print()

# Load training data
print("Loading training data...")
episodes = load_parquet_files(DATA_DIR)
episode = episodes[0]  # Use first episode
num_steps = min(100, len(episode))
print(f"Using {num_steps} timesteps from episode 1")
print()

# Connect to server
print(f"Connecting to policy server at {POLICY_HOST}:{POLICY_PORT}...")
host = resolve_policy_host(POLICY_HOST)
client = websocket_client_policy.WebsocketClientPolicy(host=host, port=POLICY_PORT)
print("✓ Connected!\n")

# Simulate RTC for each config
config_results = []

for rank, config in enumerate(top3_configs, 1):
    params = config['params']

    print(f"[{rank}/3] Simulating config {rank}...")

    # Initial inference
    obs = prepare_observation(episode.iloc[0], TASK_PROMPT)
    prev_actions = np.zeros((HORIZON, 7), dtype=np.float32)

    payload = dict(obs)
    payload.update({
        "mode": "realtime",
        "horizon": HORIZON,
        "prev_action_chunk": prev_actions.tolist(),
        "inference_delay": SERVER_INFERENCE_DELAY,
        "prefix_attention_horizon": params['prefix_attention_horizon'],
        "prefix_attention_schedule": params['prefix_attention_schedule'],
        "max_guidance_weight": params['max_guidance_weight'],
        "num_steps": NUM_DENOISE_STEPS,
    })

    result = client.infer(payload)
    current_chunk = np.array(result.get('actions', []), dtype=np.float32)

    # Execute RTC simulation
    chunk_index = 0
    prefetched_chunk = None
    executed_actions = []

    for step_idx in tqdm(range(num_steps), desc=f"  Config {rank}"):
        if step_idx >= len(episode):
            break

        row = episode.iloc[step_idx]
        obs = prepare_observation(row, TASK_PROMPT)

        # Prefetch logic
        steps_until_swap = SERVER_EXECUTE_HORIZON - chunk_index
        should_prefetch = (
            prefetched_chunk is None
            and steps_until_swap <= PREFETCH_MARGIN
            and steps_until_swap > 0
        )

        if should_prefetch:
            prev_actions = current_chunk[chunk_index:, :].copy()
            if prev_actions.shape[0] < HORIZON:
                pad_length = HORIZON - prev_actions.shape[0]
                prev_actions = np.concatenate([
                    prev_actions,
                    np.zeros((pad_length, 7), dtype=np.float32)
                ], axis=0)

            payload = dict(obs)
            payload.update({
                "mode": "realtime",
                "horizon": HORIZON,
                "prev_action_chunk": prev_actions.tolist(),
                "inference_delay": SERVER_INFERENCE_DELAY,
                "prefix_attention_horizon": params['prefix_attention_horizon'],
                "prefix_attention_schedule": params['prefix_attention_schedule'],
                "max_guidance_weight": params['max_guidance_weight'],
                "num_steps": NUM_DENOISE_STEPS,
            })

            result = client.infer(payload)
            prefetched_chunk = np.array(result.get('actions', []), dtype=np.float32)

        # Swap logic
        should_swap = (
            prefetched_chunk is not None
            and chunk_index >= SERVER_EXECUTE_HORIZON
        )

        if should_swap:
            new_chunk = prefetched_chunk[SERVER_EXECUTE_HORIZON:, :]
            if new_chunk.shape[0] < HORIZON:
                pad = np.zeros((HORIZON - new_chunk.shape[0], 7), dtype=np.float32)
                new_chunk = np.concatenate([new_chunk, pad], axis=0)
            current_chunk = new_chunk
            chunk_index = 0
            prefetched_chunk = None

        # Execute action
        action = current_chunk[chunk_index, :].copy()
        chunk_index += 1
        executed_actions.append(action)

    executed_actions = np.array(executed_actions)
    config_results.append({
        'rank': rank,
        'params': params,
        'actions': executed_actions,
        'mse': config['metrics']['mse_weighted']
    })
    print(f"  ✓ Executed {len(executed_actions)} actions\n")

# Get expected actions
expected_actions = np.array([episode.iloc[i]['actions'] for i in range(num_steps)])

# Create time series plots
print("Creating time series overlay plots...")

dim_names = ['X', 'Y', 'Z', 'Yaw', 'Dim4', 'Dim5', 'Gripper']
colors = ['#2E86AB', '#A23B72', '#F18F01']  # Blue, Purple, Orange
config_labels = [
    f"Config 1 (MSE={config_results[0]['mse']:.3f})",
    f"Config 2 (MSE={config_results[1]['mse']:.3f})",
    f"Config 3 (MSE={config_results[2]['mse']:.3f})",
]

# Plot 1: All dimensions overlaid
fig, axes = plt.subplots(4, 2, figsize=(16, 12))
fig.suptitle('RTC Top 3 Configs - Action Trajectories vs Ground Truth', fontsize=16, fontweight='bold')
axes = axes.flatten()

for dim_idx in range(7):
    ax = axes[dim_idx]

    # Plot expected (ground truth)
    ax.plot(expected_actions[:, dim_idx], 'k-', linewidth=2, label='Ground Truth', alpha=0.7)

    # Plot each config
    for config_idx, config in enumerate(config_results):
        ax.plot(config['actions'][:, dim_idx],
                color=colors[config_idx],
                linewidth=1.5,
                alpha=0.7,
                label=config_labels[config_idx])

    ax.set_title(f'{dim_names[dim_idx]} Dimension', fontweight='bold')
    ax.set_xlabel('Timestep')
    ax.set_ylabel('Action Value')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc='best')

# Remove empty subplot
axes[7].axis('off')

plt.tight_layout()
plt.savefig('logs/rtc_tuning_results/top3_timeseries_overlay.png', dpi=150, bbox_inches='tight')
print(f"✓ Saved: logs/rtc_tuning_results/top3_timeseries_overlay.png")

# Plot 2: Error over time for each config
fig, axes = plt.subplots(2, 2, figsize=(16, 10))
fig.suptitle('RTC Top 3 Configs - Tracking Error Over Time', fontsize=16, fontweight='bold')

# Compute errors
dims_to_plot = [(0, 1), (2, 3), (6,), None]  # (x,y), (z,yaw), (gripper), (combined)
dim_labels = ['X & Y Position', 'Z Position & Yaw', 'Gripper', 'Combined MSE (x,y,z,yaw,gripper)']

for plot_idx, (ax, dims, label) in enumerate(zip(axes.flatten(), dims_to_plot, dim_labels)):
    if dims is None:
        # Combined MSE over time
        for config_idx, config in enumerate(config_results):
            # Use same weighted dims as metric computation
            mask = np.array([True, True, True, True, False, False, True])
            errors = (config['actions'][:, mask] - expected_actions[:, mask]) ** 2
            rolling_mse = np.mean(errors, axis=1)
            # Smooth with moving average
            window = 5
            smoothed = np.convolve(rolling_mse, np.ones(window)/window, mode='valid')
            ax.plot(range(len(smoothed)), smoothed,
                   color=colors[config_idx],
                   linewidth=2,
                   label=config_labels[config_idx])
        ax.set_ylabel('MSE')
    else:
        # Individual dimensions
        for config_idx, config in enumerate(config_results):
            for dim_idx in dims:
                errors = (config['actions'][:, dim_idx] - expected_actions[:, dim_idx]) ** 2
                # Smooth with moving average
                window = 5
                smoothed = np.convolve(errors, np.ones(window)/window, mode='valid')
                linestyle = '-' if dim_idx == dims[0] else '--'
                ax.plot(range(len(smoothed)), smoothed,
                       color=colors[config_idx],
                       linestyle=linestyle,
                       linewidth=2,
                       alpha=0.7,
                       label=f"{config_labels[config_idx]} - {dim_names[dim_idx]}")
        ax.set_ylabel('Squared Error')

    ax.set_title(label, fontweight='bold')
    ax.set_xlabel('Timestep')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc='best')

plt.tight_layout()
plt.savefig('logs/rtc_tuning_results/top3_error_timeseries.png', dpi=150, bbox_inches='tight')
print(f"✓ Saved: logs/rtc_tuning_results/top3_error_timeseries.png")

# Plot 3: Direct comparison - Config 1 vs Config 2 vs Config 3
fig, axes = plt.subplots(3, 1, figsize=(16, 10))
fig.suptitle('RTC Configs Direct Comparison - Selected Dimensions', fontsize=16, fontweight='bold')

comparison_dims = [
    ([0, 1], 'X & Y Position'),
    ([2, 6], 'Z Position & Gripper'),
    ([3], 'Yaw Orientation')
]

for ax, (dims, title) in zip(axes, comparison_dims):
    # Plot ground truth
    for dim_idx in dims:
        ax.plot(expected_actions[:, dim_idx], 'k-',
               linewidth=2.5,
               label=f'Ground Truth - {dim_names[dim_idx]}',
               alpha=0.8)

    # Plot each config with offset for visibility
    offset = 0
    for config_idx, config in enumerate(config_results):
        for dim_idx in dims:
            linestyle = ['-', '--', '-.'][config_idx]
            ax.plot(config['actions'][:, dim_idx],
                   color=colors[config_idx],
                   linestyle=linestyle,
                   linewidth=1.8,
                   alpha=0.7,
                   label=f"{config_labels[config_idx]} - {dim_names[dim_idx]}")

    ax.set_title(title, fontweight='bold', fontsize=12)
    ax.set_xlabel('Timestep')
    ax.set_ylabel('Action Value')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9, loc='best', ncol=2)

plt.tight_layout()
plt.savefig('logs/rtc_tuning_results/top3_direct_comparison.png', dpi=150, bbox_inches='tight')
print(f"✓ Saved: logs/rtc_tuning_results/top3_direct_comparison.png")

print()
print("=" * 80)
print("TIME SERIES ANALYSIS COMPLETE")
print("=" * 80)
print()
print("Generated plots:")
print("  • top3_timeseries_overlay.png - All dimensions overlaid")
print("  • top3_error_timeseries.png - Tracking error over time")
print("  • top3_direct_comparison.png - Direct comparison of key dimensions")
print()
print("Key observations:")

# Compute some statistics
for config_idx, config in enumerate(config_results, 1):
    errors = config['actions'] - expected_actions
    max_errors = np.max(np.abs(errors), axis=0)
    print(f"\nConfig {config_idx}:")
    print(f"  Max absolute errors: x={max_errors[0]:.4f}, y={max_errors[1]:.4f}, "
          f"z={max_errors[2]:.4f}, gripper={max_errors[6]:.4f}")

print("\n" + "=" * 80)
