#!/usr/bin/env python3
"""
Fixed RTC simulation following the reference implementation pattern.
Evaluates on full episodes and properly blends chunks.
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
RTC_POLICY_HOST = "moraband"
OPENLOOP_POLICY_HOST = "manaan"
POLICY_PORT = 8000
DATA_DIR = "/home/javier/Downloads/poop/gate_nav"
TASK_PROMPT = "grab the stuffed animal and put it in the blue bucket"

# Server parameters
HORIZON = 50
SERVER_EXECUTE_HORIZON = 8
SERVER_INFERENCE_DELAY = 8
NUM_DENOISE_STEPS = 5

# Load results to get best config
with open('logs/rtc_tuning_results/results_summary.json', 'r') as f:
    results = json.load(f)

sorted_results = sorted(results, key=lambda x: x['metrics']['mse_weighted'])
best_config = sorted_results[0]

print("=" * 80)
print("RTC FIXED IMPLEMENTATION - Full Episode Evaluation")
print("=" * 80)
print()

print("Best RTC Config:")
params = best_config['params']
print(f"  prefix_attention_horizon: {params['prefix_attention_horizon']}")
print(f"  max_guidance_weight: {params['max_guidance_weight']}")
print(f"  prefix_attention_schedule: {params['prefix_attention_schedule']}")
print(f"  Grid search MSE: {best_config['metrics']['mse_weighted']:.6f}")
print()

# Load training data
print("Loading training data...")
episodes = load_parquet_files(DATA_DIR)
episode = episodes[0]
num_steps = len(episode)
print(f"Using full episode: {num_steps} timesteps")
print()

# Connect to servers
print(f"Connecting to RTC policy server at {RTC_POLICY_HOST}:{POLICY_PORT}...")
rtc_host = resolve_policy_host(RTC_POLICY_HOST)
rtc_client = websocket_client_policy.WebsocketClientPolicy(host=rtc_host, port=POLICY_PORT)
print("✓ Connected to RTC server!\n")

print(f"Connecting to Open Loop policy server at {OPENLOOP_POLICY_HOST}:{POLICY_PORT}...")
openloop_host = resolve_policy_host(OPENLOOP_POLICY_HOST)
openloop_client = websocket_client_policy.WebsocketClientPolicy(host=openloop_host, port=POLICY_PORT)
print("✓ Connected to Open Loop server!\n")

# Simulate Open Loop
print("Simulating Open Loop policy...")
openloop_actions = []

for step_idx in tqdm(range(num_steps), desc="  Open Loop"):
    row = episode.iloc[step_idx]
    obs = prepare_observation(row, TASK_PROMPT)

    payload = dict(obs)
    payload.update({"mode": "act", "horizon": HORIZON})

    result = openloop_client.infer(payload)
    actions = np.array(result.get('actions', []), dtype=np.float32)
    openloop_actions.append(actions[0, :])

openloop_actions = np.array(openloop_actions)
print(f"  ✓ Executed {len(openloop_actions)} actions\n")

# Simulate RTC with FIXED implementation following reference
print("Simulating RTC policy (FIXED implementation)...")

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
action_chunk = np.array(result.get('actions', []), dtype=np.float32)

rtc_actions = []
inference_count = 1
swap_count = 0

# Track when inferences happen for visualization
inference_steps = [0]

# RTC execution loop following reference implementation pattern
chunk_index = 0  # How many steps we've executed from current chunk
prefetched_chunk = None

for step_idx in tqdm(range(num_steps), desc="  RTC"):
    row = episode.iloc[step_idx]
    obs = prepare_observation(row, TASK_PROMPT)

    # Prefetch logic: When inference_delay == execute_horizon, prefetch at the start of each cycle
    # Calculate how many steps until we need to swap
    steps_until_swap = SERVER_EXECUTE_HORIZON - chunk_index
    should_prefetch = (
        prefetched_chunk is None
        and steps_until_swap <= SERVER_INFERENCE_DELAY
        and steps_until_swap > 0
    )

    if should_prefetch:
        # Generate next chunk conditioned on remaining actions from current position
        # This is the key: condition on action_chunk[chunk_index:], not action_chunk[execute_horizon:]
        prev_actions = action_chunk[chunk_index:, :].copy()

        # Pad if necessary (should already be padded to HORIZON, but check anyway)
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

        prefetched_chunk = np.array(rtc_client.infer(payload).get('actions', []), dtype=np.float32)
        inference_count += 1
        inference_steps.append(step_idx)

    # Swap logic: Check if we've completed an execute cycle and have a prefetched chunk ready
    should_swap = (
        prefetched_chunk is not None
        and chunk_index >= SERVER_EXECUTE_HORIZON
    )

    if should_swap:
        # Following reference implementation and grid search:
        # Prefetched chunk was conditioned on action_chunk[chunk_index=0:], meaning all 50 actions
        # We've now executed the first 8 actions (indices 0-7)
        # Trim those executed actions from prefetched chunk for continuity
        action_chunk = prefetched_chunk[SERVER_EXECUTE_HORIZON:, :].copy()

        # Pad back to horizon
        if action_chunk.shape[0] < HORIZON:
            pad = np.zeros((HORIZON - action_chunk.shape[0], 7), dtype=np.float32)
            action_chunk = np.concatenate([action_chunk, pad], axis=0)

        prefetched_chunk = None
        chunk_index = 0
        swap_count += 1

    # Execute current action from the chunk
    action = action_chunk[chunk_index, :].copy()
    rtc_actions.append(action)

    chunk_index += 1

rtc_actions = np.array(rtc_actions)
print(f"  ✓ Executed {len(rtc_actions)} actions")
print(f"  ✓ Inferences: {inference_count}, Swaps: {swap_count}\n")

# Compute metrics
expected_actions = np.array([episode.iloc[i]['actions'] for i in range(num_steps)])
mask = np.array([True, True, True, True, False, False, True])

openloop_errors = (openloop_actions[:, mask] - expected_actions[:, mask]) ** 2
openloop_mse = np.nanmean(openloop_errors)

rtc_errors = (rtc_actions[:, mask] - expected_actions[:, mask]) ** 2
rtc_mse = np.nanmean(rtc_errors)

print("=" * 80)
print("RESULTS")
print("=" * 80)
print(f"Open Loop MSE:  {openloop_mse:.6f}")
print(f"RTC MSE (fixed): {rtc_mse:.6f}")
improvement = ((openloop_mse - rtc_mse) / openloop_mse) * 100 if openloop_mse > rtc_mse else ((rtc_mse - openloop_mse) / openloop_mse) * -100
print(f"Difference: {improvement:+.1f}% ({'better' if improvement > 0 else 'worse'} than open loop)")
print()

# Create comparison plot
print("Creating comparison plot...")

dim_names = ['X', 'Y', 'Z', 'Yaw', 'Dim4', 'Dim5', 'Gripper']
fig, axes = plt.subplots(4, 2, figsize=(20, 14))
fig.suptitle('RTC (Fixed) vs Open Loop - Full Episode Comparison', fontsize=16, fontweight='bold')
axes = axes.flatten()

for dim_idx in range(7):
    ax = axes[dim_idx]

    # Plot expected (ground truth)
    ax.plot(expected_actions[:, dim_idx], 'k-', linewidth=2, label='Ground Truth', alpha=0.7, zorder=10)

    # Plot open loop
    ax.plot(openloop_actions[:, dim_idx], 'b-', linewidth=1.5, alpha=0.6, label=f'Open Loop (MSE={openloop_mse:.6f})', zorder=6)

    # Plot RTC
    ax.plot(rtc_actions[:, dim_idx], 'r-', linewidth=1.5, alpha=0.6, label=f'RTC Fixed (MSE={rtc_mse:.6f})', zorder=7)

    # Mark inference points
    for inf_step in inference_steps:
        if inf_step < len(expected_actions):
            ax.axvline(x=inf_step, color='orange', linestyle=':', alpha=0.3, linewidth=1)

    ax.set_title(f'{dim_names[dim_idx]} Dimension', fontweight='bold')
    ax.set_xlabel('Timestep')
    ax.set_ylabel('Action Value')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc='best')

# Remove empty subplot
axes[7].axis('off')

# Add text box with inference timing info
textstr = f'Inference points marked with orange dotted lines\nTotal inferences: {inference_count}\nSwaps: {swap_count}'
axes[7].text(0.5, 0.5, textstr, transform=axes[7].transAxes, fontsize=12,
             verticalalignment='center', horizontalalignment='center',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.tight_layout()
plt.savefig('logs/rtc_tuning_results/rtc_fixed_full_episode.png', dpi=150, bbox_inches='tight')
print(f"✓ Saved: logs/rtc_tuning_results/rtc_fixed_full_episode.png")

# Error plot
fig, ax = plt.subplots(figsize=(16, 6))
fig.suptitle('Tracking Error Comparison - Full Episode', fontsize=16, fontweight='bold')

# Combined MSE over time
window = 5

openloop_err = np.mean(openloop_errors, axis=1)
smoothed_ol = np.convolve(openloop_err, np.ones(window)/window, mode='valid')

rtc_err = np.mean(rtc_errors, axis=1)
smoothed_rtc = np.convolve(rtc_err, np.ones(window)/window, mode='valid')

ax.plot(range(len(smoothed_ol)), smoothed_ol, 'b-', linewidth=2, label=f'Open Loop (Avg MSE={openloop_mse:.6f})', alpha=0.7)
ax.plot(range(len(smoothed_rtc)), smoothed_rtc, 'r-', linewidth=2, label=f'RTC Fixed (Avg MSE={rtc_mse:.6f})', alpha=0.7)

# Mark inference points
for inf_step in inference_steps:
    if inf_step < len(smoothed_rtc):
        ax.axvline(x=inf_step, color='orange', linestyle=':', alpha=0.3, linewidth=1, label='Inference' if inf_step == inference_steps[0] else '')

ax.set_xlabel('Timestep', fontweight='bold')
ax.set_ylabel('MSE (5-step moving average)', fontweight='bold')
ax.legend(fontsize=10, loc='best')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('logs/rtc_tuning_results/rtc_fixed_error_comparison.png', dpi=150, bbox_inches='tight')
print(f"✓ Saved: logs/rtc_tuning_results/rtc_fixed_error_comparison.png")

print()
print("=" * 80)
print("ANALYSIS COMPLETE")
print("=" * 80)
print()
print("Check the plots to see if the inference peaks are resolved!")
print("If RTC still shows peaks, the issue may be in the server-side implementation.")
print()
