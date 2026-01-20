#!/usr/bin/env python3
"""
Plot time series overlays for top 3 RTC configurations + open loop baseline.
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
RTC_POLICY_HOST = "moraband"  # RTC (closed loop) policy
OPENLOOP_POLICY_HOST = "manaan"  # Open loop policy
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
print("Generating Time Series with Open Loop Baseline")
print("=" * 80)
print()

print("Top 3 RTC Configs:")
for rank, config in enumerate(top3_configs, 1):
    params = config['params']
    print(f"  Config {rank}:")
    print(f"    prefix_attention_horizon: {params['prefix_attention_horizon']}")
    print(f"    max_guidance_weight: {params['max_guidance_weight']}")
    print(f"    prefix_attention_schedule: {params['prefix_attention_schedule']}")
    print(f"    MSE (weighted): {config['metrics']['mse_weighted']:.6f}")
print()

# Load training data
print("Loading training data...")
episodes = load_parquet_files(DATA_DIR)
episode = episodes[0]  # Use first episode
num_steps = min(100, len(episode))
print(f"Using {num_steps} timesteps from episode 1")
print()

# Connect to RTC server (moraband)
print(f"Connecting to RTC policy server at {RTC_POLICY_HOST}:{POLICY_PORT}...")
rtc_host = resolve_policy_host(RTC_POLICY_HOST)
rtc_client = websocket_client_policy.WebsocketClientPolicy(host=rtc_host, port=POLICY_PORT)
print("✓ Connected to RTC server!\n")

# Connect to Open Loop server (manaan)
print(f"Connecting to Open Loop policy server at {OPENLOOP_POLICY_HOST}:{POLICY_PORT}...")
openloop_host = resolve_policy_host(OPENLOOP_POLICY_HOST)
openloop_client = websocket_client_policy.WebsocketClientPolicy(host=openloop_host, port=POLICY_PORT)
print("✓ Connected to Open Loop server!\n")

# First, get open loop baseline
print("Simulating Open Loop policy (baseline)...")
openloop_actions = []

for step_idx in tqdm(range(num_steps), desc="  Open Loop"):
    if step_idx >= len(episode):
        break

    row = episode.iloc[step_idx]
    obs = prepare_observation(row, TASK_PROMPT)

    payload = dict(obs)
    payload.update({
        "mode": "act",  # Standard open loop mode
        "horizon": HORIZON,
    })

    result = openloop_client.infer(payload)
    actions = np.array(result.get('actions', []), dtype=np.float32)

    # Take first action from the chunk
    openloop_actions.append(actions[0, :])

openloop_actions = np.array(openloop_actions)
print(f"  ✓ Executed {len(openloop_actions)} open loop actions\n")

# Compute open loop MSE
expected_actions = np.array([episode.iloc[i]['actions'] for i in range(num_steps)])
mask = np.array([True, True, True, True, False, False, True])
openloop_errors = (openloop_actions[:, mask] - expected_actions[:, mask]) ** 2
openloop_mse = np.nanmean(openloop_errors)
print(f"Open Loop MSE (weighted): {openloop_mse:.6f}\n")

# Simulate RTC for each config
config_results = []

for rank, config in enumerate(top3_configs, 1):
    params = config['params']

    print(f"[{rank}/3] Simulating RTC config {rank}...")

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

    result = rtc_client.infer(payload)
    current_chunk = np.array(result.get('actions', []), dtype=np.float32)

    # Execute RTC simulation
    chunk_index = 0
    prefetched_chunk = None
    executed_actions = []

    for step_idx in tqdm(range(num_steps), desc=f"  RTC Config {rank}"):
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

            result = rtc_client.infer(payload)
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

# Create time series plots
print("Creating time series overlay plots with open loop baseline...")

dim_names = ['X', 'Y', 'Z', 'Yaw', 'Dim4', 'Dim5', 'Gripper']
colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D']  # Blue, Purple, Orange, Red
config_labels = [
    f"RTC #1 (MSE={config_results[0]['mse']:.3f})",
    f"RTC #2 (MSE={config_results[1]['mse']:.3f})",
    f"RTC #3 (MSE={config_results[2]['mse']:.3f})",
    f"Open Loop (MSE={openloop_mse:.3f})"
]

# Plot 1: All dimensions overlaid
fig, axes = plt.subplots(4, 2, figsize=(18, 12))
fig.suptitle('RTC vs Open Loop - Action Trajectories vs Ground Truth', fontsize=16, fontweight='bold')
axes = axes.flatten()

for dim_idx in range(7):
    ax = axes[dim_idx]

    # Plot expected (ground truth)
    ax.plot(expected_actions[:, dim_idx], 'k-', linewidth=2.5, label='Ground Truth', alpha=0.8, zorder=10)

    # Plot open loop baseline
    ax.plot(openloop_actions[:, dim_idx],
            color=colors[3],
            linewidth=2,
            alpha=0.6,
            linestyle=':',
            label=config_labels[3],
            zorder=5)

    # Plot each RTC config
    for config_idx, config in enumerate(config_results):
        ax.plot(config['actions'][:, dim_idx],
                color=colors[config_idx],
                linewidth=1.5,
                alpha=0.7,
                label=config_labels[config_idx],
                zorder=6 + config_idx)

    ax.set_title(f'{dim_names[dim_idx]} Dimension', fontweight='bold')
    ax.set_xlabel('Timestep')
    ax.set_ylabel('Action Value')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, loc='best')

# Remove empty subplot
axes[7].axis('off')

plt.tight_layout()
plt.savefig('logs/rtc_tuning_results/rtc_vs_openloop_overlay.png', dpi=150, bbox_inches='tight')
print(f"✓ Saved: logs/rtc_tuning_results/rtc_vs_openloop_overlay.png")

# Plot 2: MSE comparison over time
fig, axes = plt.subplots(2, 2, figsize=(16, 10))
fig.suptitle('RTC vs Open Loop - Tracking Error Over Time', fontsize=16, fontweight='bold')

dims_to_plot = [(0, 1), (2, 3), (6,), None]
dim_labels = ['X & Y Position', 'Z Position & Yaw', 'Gripper', 'Combined MSE (weighted)']

for plot_idx, (ax, dims, label) in enumerate(zip(axes.flatten(), dims_to_plot, dim_labels)):
    if dims is None:
        # Combined MSE over time
        # Open loop
        mask = np.array([True, True, True, True, False, False, True])
        errors = (openloop_actions[:, mask] - expected_actions[:, mask]) ** 2
        rolling_mse = np.mean(errors, axis=1)
        window = 5
        smoothed = np.convolve(rolling_mse, np.ones(window)/window, mode='valid')
        ax.plot(range(len(smoothed)), smoothed,
               color=colors[3],
               linewidth=2.5,
               linestyle=':',
               label=config_labels[3],
               zorder=5)

        # RTC configs
        for config_idx, config in enumerate(config_results):
            errors = (config['actions'][:, mask] - expected_actions[:, mask]) ** 2
            rolling_mse = np.mean(errors, axis=1)
            smoothed = np.convolve(rolling_mse, np.ones(window)/window, mode='valid')
            ax.plot(range(len(smoothed)), smoothed,
                   color=colors[config_idx],
                   linewidth=2,
                   label=config_labels[config_idx],
                   zorder=6 + config_idx)
        ax.set_ylabel('MSE')
    else:
        # Individual dimensions
        # Open loop
        for dim_idx in dims:
            errors = (openloop_actions[:, dim_idx] - expected_actions[:, dim_idx]) ** 2
            window = 5
            smoothed = np.convolve(errors, np.ones(window)/window, mode='valid')
            linestyle = ':' if dim_idx == dims[0] else '-.'
            ax.plot(range(len(smoothed)), smoothed,
                   color=colors[3],
                   linestyle=linestyle,
                   linewidth=2,
                   alpha=0.6,
                   label=f"{config_labels[3]} - {dim_names[dim_idx]}",
                   zorder=5)

        # RTC configs
        for config_idx, config in enumerate(config_results):
            for dim_idx in dims:
                errors = (config['actions'][:, dim_idx] - expected_actions[:, dim_idx]) ** 2
                window = 5
                smoothed = np.convolve(errors, np.ones(window)/window, mode='valid')
                linestyle = '-' if dim_idx == dims[0] else '--'
                ax.plot(range(len(smoothed)), smoothed,
                       color=colors[config_idx],
                       linestyle=linestyle,
                       linewidth=1.8,
                       alpha=0.7,
                       label=f"{config_labels[config_idx]} - {dim_names[dim_idx]}",
                       zorder=6 + config_idx)
        ax.set_ylabel('Squared Error')

    ax.set_title(label, fontweight='bold')
    ax.set_xlabel('Timestep')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, loc='best')

plt.tight_layout()
plt.savefig('logs/rtc_tuning_results/rtc_vs_openloop_errors.png', dpi=150, bbox_inches='tight')
print(f"✓ Saved: logs/rtc_tuning_results/rtc_vs_openloop_errors.png")

# Plot 3: MSE Improvement Bar Chart
fig, ax = plt.subplots(figsize=(12, 6))
fig.suptitle('RTC vs Open Loop - MSE Comparison', fontsize=16, fontweight='bold')

mse_values = [config['mse'] for config in config_results] + [openloop_mse]
labels = ['RTC #1\n(Best)', 'RTC #2', 'RTC #3', 'Open Loop\n(Baseline)']
bar_colors = colors

bars = ax.bar(labels, mse_values, color=bar_colors, alpha=0.7, edgecolor='black', linewidth=1.5)

# Add value labels on bars
for bar, mse in zip(bars, mse_values):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{mse:.3f}',
            ha='center', va='bottom', fontweight='bold', fontsize=11)

# Add improvement percentages
baseline_mse = openloop_mse
for i, (bar, mse) in enumerate(zip(bars[:-1], mse_values[:-1])):
    improvement = ((baseline_mse - mse) / baseline_mse) * 100
    ax.text(bar.get_x() + bar.get_width()/2., mse/2,
            f'{improvement:.1f}%\nbetter',
            ha='center', va='center', fontweight='bold', fontsize=10,
            color='white',
            bbox=dict(boxstyle='round', facecolor='green', alpha=0.8))

ax.set_ylabel('MSE (Weighted)', fontweight='bold', fontsize=12)
ax.set_xlabel('Configuration', fontweight='bold', fontsize=12)
ax.grid(True, alpha=0.3, axis='y')
ax.set_axisbelow(True)

plt.tight_layout()
plt.savefig('logs/rtc_tuning_results/rtc_vs_openloop_mse_bars.png', dpi=150, bbox_inches='tight')
print(f"✓ Saved: logs/rtc_tuning_results/rtc_vs_openloop_mse_bars.png")

print()
print("=" * 80)
print("RTC vs OPEN LOOP COMPARISON COMPLETE")
print("=" * 80)
print()

# Compute statistics
print("Performance Summary:")
print(f"  Open Loop (Baseline):  MSE = {openloop_mse:.6f}")
print()
for i, config in enumerate(config_results, 1):
    improvement = ((openloop_mse - config['mse']) / openloop_mse) * 100
    print(f"  RTC Config {i}:         MSE = {config['mse']:.6f}  ({improvement:+.1f}% vs baseline)")
print()

best_config = config_results[0]
best_improvement = ((openloop_mse - best_config['mse']) / openloop_mse) * 100
print(f"Best RTC config achieves {best_improvement:.1f}% lower MSE than open loop!")

print()
print("Generated plots:")
print("  • rtc_vs_openloop_overlay.png - All dimensions with open loop baseline")
print("  • rtc_vs_openloop_errors.png - Error comparison over time")
print("  • rtc_vs_openloop_mse_bars.png - MSE bar chart comparison")
print()
print("=" * 80)
