#!/usr/bin/env python3
"""
Sweep prefix_attention_horizon values to study effect on RTC smoothness.
"""

import sys
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

sys.path.insert(0, "/home/javier/Documents/DroneVLA2.0")

from openpi_client import websocket_client_policy
from policy_nodes.common import resolve_policy_host
from policy_nodes.plot_policy_comparison import load_parquet_files, prepare_observation

TASK_PROMPT = "grab the stuffed animal and put it in the blue bucket"

# Base config - parameters from the paper
# Action horizon = 50, min execution horizon = 25
BASE_CONFIG = {
    'prefix_attention_schedule': 'linear',
    'max_guidance_weight': 1.0,
    'horizon': 50,  # Action horizon from paper
    'server_inference_delay': 8,
    'server_execute_horizon': 25,  # Min execution horizon from paper
    'prefix_attention_horizon': 25,  # Full overlap guidance
}

# Sweep mode: 'pah' for prefix attention horizon, 'delay' for inference delay
SWEEP_MODE = 'delay'

# Prefix attention horizon values to sweep
PAH_VALUES = [0, 5, 10, 15, 20, 25]

# Inference delay values to sweep (simulating different online latencies)
# In real execution: delay = timesteps between sending request and receiving response
DELAY_VALUES = [0, 4, 8, 12, 16, 20]


def run_rtc_episode(episode_df, client, params, max_steps=100, simulate_online_delay=False):
    """Run RTC on episode with given parameters.

    If simulate_online_delay=True, simulates real-time execution where:
    - After requesting new chunk, continue executing old chunk for `inference_delay` steps
    - Then switch to new chunk, starting from index `inference_delay` (stale actions skipped)
    """
    executed = []
    expected = []
    chunk_boundaries = []

    horizon = params['horizon']
    exec_horizon = params['server_execute_horizon']
    inference_delay = params['server_inference_delay']
    pah = params.get('prefix_attention_horizon', 25)
    schedule = params['prefix_attention_schedule']
    weight = params['max_guidance_weight']

    current_chunk = None
    chunk_index = 0
    prev_action_chunk = None

    # For online simulation: pending chunk waiting to be used
    pending_chunk = None
    pending_countdown = 0

    n_steps = min(len(episode_df), max_steps)

    desc = f"delay={inference_delay}" if simulate_online_delay else f"PAH={pah}"

    for step_idx in tqdm(range(n_steps), desc=desc, leave=False):
        row = episode_df.iloc[step_idx]

        if simulate_online_delay:
            # Online simulation: handle pending chunk countdown
            if pending_countdown > 0:
                pending_countdown -= 1
                if pending_countdown == 0:
                    # Pending chunk is now ready
                    current_chunk = pending_chunk
                    prev_action_chunk = current_chunk.copy()
                    # Start from inference_delay (skip stale actions)
                    chunk_index = inference_delay
                    chunk_boundaries.append(step_idx)
                    pending_chunk = None

            # Check if we need to request a new chunk
            # Request when we have `inference_delay` actions left in current chunk
            actions_remaining = exec_horizon - chunk_index if current_chunk is not None else 0
            need_request = (current_chunk is None or
                          (actions_remaining <= inference_delay and pending_chunk is None))

            if need_request and pending_chunk is None:
                obs = prepare_observation(row, TASK_PROMPT)
                payload = dict(obs)
                payload.update({
                    "mode": "realtime",
                    "horizon": horizon,
                    "inference_delay": inference_delay,
                    "num_steps": 5,
                    "prefix_attention_horizon": pah,
                    "prefix_attention_schedule": schedule,
                    "max_guidance_weight": weight,
                })

                if prev_action_chunk is not None:
                    remaining_actions = prev_action_chunk[chunk_index:].tolist()
                    payload["prev_action_chunk"] = remaining_actions

                result = client.infer(payload)
                new_chunk = np.array(result.get('actions', []), dtype=np.float32)

                if current_chunk is None:
                    # First chunk - use immediately
                    current_chunk = new_chunk
                    prev_action_chunk = current_chunk.copy()
                    chunk_index = inference_delay  # Skip stale actions
                    chunk_boundaries.append(step_idx)
                else:
                    # Queue as pending
                    pending_chunk = new_chunk
                    pending_countdown = inference_delay
        else:
            # Original behavior (no online delay simulation)
            need_new_chunk = (current_chunk is None or chunk_index >= exec_horizon)

            if need_new_chunk:
                obs = prepare_observation(row, TASK_PROMPT)
                payload = dict(obs)
                payload.update({
                    "mode": "realtime",
                    "horizon": horizon,
                    "inference_delay": inference_delay,
                    "num_steps": 5,
                    "prefix_attention_horizon": pah,
                    "prefix_attention_schedule": schedule,
                    "max_guidance_weight": weight,
                })

                if prev_action_chunk is not None:
                    remaining_actions = prev_action_chunk[chunk_index:].tolist()
                    payload["prev_action_chunk"] = remaining_actions

                result = client.infer(payload)
                current_chunk = np.array(result.get('actions', []), dtype=np.float32)

                prev_action_chunk = current_chunk.copy()
                chunk_index = 0
                chunk_boundaries.append(step_idx)

        # Execute action from current chunk
        if current_chunk is not None and chunk_index < len(current_chunk):
            action = current_chunk[chunk_index, :].copy()
            chunk_index += 1
        else:
            # Fallback: repeat last action if we run out
            action = executed[-1] if executed else np.zeros(7)

        executed.append(action)
        expected.append(row['actions'])

    return np.array(executed), np.array(expected), chunk_boundaries


def compute_weighted_mse(exec_arr, exp_arr):
    """Compute weighted MSE for x, y, z, yaw, gripper dimensions."""
    weights = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0])
    mask = weights > 0
    return np.mean((exec_arr[:, mask] - exp_arr[:, mask]) ** 2)


def main():
    # Load one episode
    data_dir = "/home/javier/Downloads/poop/penguin_new"
    episodes = load_parquet_files(data_dir)

    if len(episodes) == 0:
        print("ERROR: No episodes found!")
        sys.exit(1)

    episode_df = episodes[0]
    print(f"Episode length: {len(episode_df)} steps")

    # Connect to RTC server
    print("\nConnecting to RTC server (moraband)...")
    rtc_host = resolve_policy_host("moraband")
    rtc_client = websocket_client_policy.WebsocketClientPolicy(host=rtc_host, port=8000)

    max_steps = min(100, len(episode_df))

    results = {}

    if SWEEP_MODE == 'delay':
        # Sweep inference delay (simulating online execution)
        print(f"\nSweeping inference_delay: {DELAY_VALUES}")
        print(f"Base config: horizon={BASE_CONFIG['horizon']}, exec_h={BASE_CONFIG['server_execute_horizon']}, "
              f"pah={BASE_CONFIG['prefix_attention_horizon']}")
        print("Simulating online execution with varying latency...")

        sweep_values = DELAY_VALUES
        sweep_key = 'server_inference_delay'
        simulate_online = True
    else:
        # Sweep PAH
        print(f"\nSweeping prefix_attention_horizon: {PAH_VALUES}")
        print(f"Base config: exec_h={BASE_CONFIG['server_execute_horizon']}, "
              f"schedule={BASE_CONFIG['prefix_attention_schedule']}, "
              f"weight={BASE_CONFIG['max_guidance_weight']}")

        sweep_values = PAH_VALUES
        sweep_key = 'prefix_attention_horizon'
        simulate_online = False

    for val in sweep_values:
        params = BASE_CONFIG.copy()
        params[sweep_key] = val

        label = f"delay={val}" if SWEEP_MODE == 'delay' else f"PAH={val}"
        print(f"\nRunning {label}...")

        exec_arr, exp_arr, boundaries = run_rtc_episode(
            episode_df, rtc_client, params, max_steps=max_steps,
            simulate_online_delay=simulate_online
        )
        mse = compute_weighted_mse(exec_arr, exp_arr)

        results[val] = {
            'exec': exec_arr,
            'exp': exp_arr,
            'boundaries': boundaries,
            'mse': mse,
        }
        print(f"  MSE: {mse:.6f}, chunk_swaps: {len(boundaries)-1}")

    # Create comparison plot
    print("\nCreating comparison plot...")

    action_labels = ['X', 'Y', 'Z', 'Yaw', 'Dim4', 'Dim5', 'Gripper']
    dims_to_plot = [0, 1, 2, 3, 6]  # X, Y, Z, Yaw, Gripper

    colors = plt.cm.viridis(np.linspace(0, 1, len(sweep_values)))

    fig, axes = plt.subplots(len(dims_to_plot), 1, figsize=(14, 3*len(dims_to_plot)))
    steps = np.arange(max_steps)

    for ax_idx, dim in enumerate(dims_to_plot):
        ax = axes[ax_idx]

        # Ground truth (thick black)
        ground_truth = results[sweep_values[0]]['exp'][:, dim]
        ax.plot(steps, ground_truth, 'k-', linewidth=3, label='Ground Truth', alpha=0.9)

        # Plot each configuration
        for i, val in enumerate(sweep_values):
            data = results[val]
            label = f'delay={val}' if SWEEP_MODE == 'delay' else f'PAH={val}'
            ax.plot(steps, data['exec'][:, dim],
                   color=colors[i], linewidth=1.5,
                   label=f'{label} (MSE={data["mse"]:.4f})',
                   alpha=0.8)

        ax.set_xlabel('Step')
        ax.set_ylabel(action_labels[dim])
        sweep_title = 'Inference Delay' if SWEEP_MODE == 'delay' else 'Prefix Attention Horizon'
        ax.set_title(f'{action_labels[dim]} - {sweep_title} Sweep')
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3)

    # Add summary subplot
    fig_summary, ax_summary = plt.subplots(figsize=(10, 6))

    mse_values = [results[val]['mse'] for val in sweep_values]
    bars = ax_summary.bar(range(len(sweep_values)), mse_values, color=colors)
    ax_summary.set_xticks(range(len(sweep_values)))
    if SWEEP_MODE == 'delay':
        ax_summary.set_xticklabels([f'd={v}' for v in sweep_values])
        ax_summary.set_title('Effect of Inference Delay on MSE (Online Simulation)\n'
                            f'(horizon={BASE_CONFIG["horizon"]}, exec_h={BASE_CONFIG["server_execute_horizon"]}, '
                            f'pah={BASE_CONFIG["prefix_attention_horizon"]})')
    else:
        ax_summary.set_xticklabels([f'PAH={v}' for v in sweep_values])
        ax_summary.set_title('Effect of Prefix Attention Horizon on MSE\n'
                            f'(exec_h={BASE_CONFIG["server_execute_horizon"]}, '
                            f'schedule={BASE_CONFIG["prefix_attention_schedule"]}, '
                            f'weight={BASE_CONFIG["max_guidance_weight"]})')
    ax_summary.set_ylabel('Weighted MSE')
    ax_summary.grid(True, alpha=0.3, axis='y')

    # Add value labels on bars
    for bar, mse in zip(bars, mse_values):
        ax_summary.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.0005,
                       f'{mse:.4f}', ha='center', va='bottom', fontsize=10)

    plt.tight_layout()

    # Save plots
    suffix = 'delay' if SWEEP_MODE == 'delay' else 'pah'
    fig.savefig(f'logs/rtc_tuning_results/{suffix}_sweep_trajectories.png', dpi=150, bbox_inches='tight')
    print(f"Saved: logs/rtc_tuning_results/{suffix}_sweep_trajectories.png")

    fig_summary.savefig(f'logs/rtc_tuning_results/{suffix}_sweep_mse.png', dpi=150, bbox_inches='tight')
    print(f"Saved: logs/rtc_tuning_results/{suffix}_sweep_mse.png")

    plt.close('all')

    # Print summary
    print("\n" + "=" * 50)
    sweep_name = "INFERENCE DELAY" if SWEEP_MODE == 'delay' else "PAH"
    print(f"{sweep_name} SWEEP SUMMARY")
    print("=" * 50)
    for val in sweep_values:
        data = results[val]
        label = f"delay={val:2d}" if SWEEP_MODE == 'delay' else f"PAH={val:2d}"
        print(f"{label}: MSE={data['mse']:.6f}, chunks={len(data['boundaries'])}")

    best_val = min(results.keys(), key=lambda v: results[v]['mse'])
    best_label = f"delay={best_val}" if SWEEP_MODE == 'delay' else f"PAH={best_val}"
    print(f"\nBest {best_label} with MSE={results[best_val]['mse']:.6f}")
    print("\nDone!")


if __name__ == "__main__":
    main()
