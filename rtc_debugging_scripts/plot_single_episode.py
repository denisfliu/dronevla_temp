#!/usr/bin/env python3
"""
Plot action trajectories for a single episode from a parquet file.
"""

import sys
from pathlib import Path
import glob
import random

# Add the repository root to Python path
repo_root = Path(__file__).parent.resolve()
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Import from tune_rtc_parameters
from policy_nodes.tune_rtc_parameters import (
    RTCSimulator,
    compute_metrics,
)

# Import websocket client
from openpi_client import websocket_client_policy
from policy_nodes.common import resolve_policy_host

# Import prepare_observation
from policy_nodes.plot_policy_comparison import prepare_observation


def plot_trajectory_comparison(executed_actions, expected_actions, output_path, config_name, openloop_actions=None):
    """Plot action trajectories over time."""
    action_labels = ['X', 'Y', 'Z', 'Yaw', 'Dim 4', 'Dim 5', 'Gripper']

    # Plot full episode
    n_steps = len(executed_actions)
    timesteps = np.arange(n_steps)

    # Create figure with subplots for each action dimension
    fig, axes = plt.subplots(4, 2, figsize=(16, 14))
    axes = axes.flatten()

    for dim in range(7):
        ax = axes[dim]

        # Plot ground truth and RTC trajectories
        ax.plot(timesteps, expected_actions[:, dim], 'b-', linewidth=1.5, alpha=0.7, label='Ground Truth')
        ax.plot(timesteps, executed_actions[:, dim], 'r--', linewidth=1.5, alpha=0.7, label='RTC')

        # Plot open-loop if provided
        if openloop_actions is not None:
            ax.plot(timesteps, openloop_actions[:, dim], 'g:', linewidth=1.5, alpha=0.7, label='Open-Loop')

        # Compute error for this dimension (RTC vs GT)
        mse_rtc = np.mean((executed_actions[:, dim] - expected_actions[:, dim]) ** 2)
        mae_rtc = np.mean(np.abs(executed_actions[:, dim] - expected_actions[:, dim]))

        title = f'{action_labels[dim]} - RTC MSE: {mse_rtc:.6f}'
        if openloop_actions is not None:
            mse_ol = np.mean((openloop_actions[:, dim] - expected_actions[:, dim]) ** 2)
            title += f', OL MSE: {mse_ol:.6f}'

        ax.set_xlabel('Timestep', fontsize=11)
        ax.set_ylabel(f'{action_labels[dim]} Action', fontsize=11)
        ax.set_title(title, fontsize=9)
        ax.legend(loc='best', fontsize=8)
        ax.grid(True, alpha=0.3)

    # Remove extra subplot
    axes[-1].remove()

    plt.suptitle(f'Action Trajectories: RTC vs Open-Loop vs Ground Truth\n{config_name}\n({n_steps} timesteps)',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✓ Trajectory plot saved to: {output_path}")
    plt.close(fig)


def plot_first_chunk_comparison(executed_actions, expected_actions, output_path, config_name, openloop_actions=None, chunk_size=50):
    """Plot just the first chunk to see initial divergence."""
    action_labels = ['X', 'Y', 'Z', 'Yaw', 'Dim 4', 'Dim 5', 'Gripper']

    # Plot only first chunk_size timesteps
    n_steps = min(len(executed_actions), chunk_size)
    timesteps = np.arange(n_steps)

    # Create figure with subplots for each action dimension
    fig, axes = plt.subplots(4, 2, figsize=(16, 14))
    axes = axes.flatten()

    for dim in range(7):
        ax = axes[dim]

        # Plot ground truth and RTC trajectories
        ax.plot(timesteps, expected_actions[:n_steps, dim], 'b-', linewidth=2, alpha=0.8, label='Ground Truth', marker='o', markersize=3)
        ax.plot(timesteps, executed_actions[:n_steps, dim], 'r--', linewidth=2, alpha=0.8, label='RTC', marker='s', markersize=3)

        # Plot open-loop if provided
        if openloop_actions is not None:
            ax.plot(timesteps, openloop_actions[:n_steps, dim], 'g:', linewidth=2, alpha=0.8, label='Open-Loop', marker='^', markersize=3)

        ax.set_xlabel('Timestep', fontsize=11)
        ax.set_ylabel(f'{action_labels[dim]} Action', fontsize=11)
        ax.set_title(f'{action_labels[dim]}', fontsize=10)
        ax.legend(loc='best', fontsize=9)
        ax.grid(True, alpha=0.3)

    # Remove extra subplot
    axes[-1].remove()

    plt.suptitle(f'First Chunk Comparison: RTC vs Open-Loop vs Ground Truth\n{config_name}\n(First {n_steps} timesteps)',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✓ First chunk plot saved to: {output_path}")
    plt.close(fig)


def main():
    # Find a random parquet file
    data_dir = "/home/javier/Downloads/poop/penguin_new"
    parquet_files = sorted(glob.glob(f"{data_dir}/*.parquet"))

    if not parquet_files:
        print(f"ERROR: No parquet files found in {data_dir}")
        sys.exit(1)

    # Pick a random file (use fixed seed for reproducibility)
    random.seed(42)
    parquet_file = random.choice(parquet_files)
    print("=" * 80)
    print(f"Loading single episode from: {parquet_file}")
    print("=" * 80)

    # Load the parquet file directly
    episode_df = pd.read_parquet(parquet_file)
    print(f"Episode shape: {episode_df.shape}")
    print(f"Columns: {episode_df.columns.tolist()}")
    print(f"\nFirst few rows:")
    print(episode_df.head())

    # Check actions
    if 'actions' in episode_df.columns:
        first_action = episode_df['actions'].iloc[0]
        print(f"\nFirst action shape: {np.array(first_action).shape}")
        print(f"First action: {first_action}")
        print(f"\nLast action: {episode_df['actions'].iloc[-1]}")

        # Check gripper values
        all_actions = np.array(episode_df['actions'].tolist())
        print(f"\nAll actions shape: {all_actions.shape}")
        print(f"Gripper column (dim 6) min/max: {all_actions[:, 6].min():.3f} / {all_actions[:, 6].max():.3f}")
        print(f"Gripper unique values: {np.unique(all_actions[:, 6])}")

    # Testing with correct execute_horizon and prefix window
    params = {
        'server_inference_delay': 8,
        'server_execute_horizon': 25,  # Execute 25 of 50 actions before swapping
        'horizon': 50,
        'prefix_attention_horizon': 5,  # First 5 actions of new chunk constrained by guidance
        'prefix_attention_schedule': 'linear',
        'max_guidance_weight': 1.0,
        'num_denoise_steps': 5,
        'prefetch_margin': 5  # Start prefetch 5 steps before swap
    }

    print("\n" + "=" * 80)
    print("Running RTC on this episode...")
    print("=" * 80)

    # Connect to policy server
    policy_host = resolve_policy_host("moraband")
    client = websocket_client_policy.WebsocketClientPolicy(
        host=policy_host,
        port=8000
    )
    print("✓ Connected to policy server!")

    # Create simulator
    simulator = RTCSimulator(
        client=client,
        task_prompt="grab the stuffed animal and put it in the blue bucket",
        **params
    )

    # Execute the episode with RTC
    executed_actions, expected_actions = simulator.execute_episode(episode_df, max_steps=None)

    print(f"\nRTC Executed: {len(executed_actions)} steps")
    print(f"Expected: {len(expected_actions)} steps")
    print(f"\nExpected gripper min/max: {expected_actions[:, 6].min():.3f} / {expected_actions[:, 6].max():.3f}")
    print(f"RTC gripper min/max: {executed_actions[:, 6].min():.3f} / {executed_actions[:, 6].max():.3f}")

    # Run open-loop on manaan (open-loop server)
    print("\n" + "=" * 80)
    print("Running pure open-loop on manaan (open-loop server)...")
    print("=" * 80)

    # Connect to manaan for open-loop
    openloop_host = resolve_policy_host("manaan")
    openloop_client = websocket_client_policy.WebsocketClientPolicy(
        host=openloop_host,
        port=8000
    )
    print(f"✓ Connected to {openloop_host}:8000")

    openloop_actions_list = []
    task_prompt = "grab the stuffed animal and put it in the blue bucket"

    for step_idx in range(len(episode_df)):
        row = episode_df.iloc[step_idx]
        obs = prepare_observation(row, task_prompt)

        # Build simple payload (no RTC, no guidance)
        # DO NOT send prev_action_chunk - let server use base_policy
        payload = dict(obs)
        payload.update({
            "mode": "realtime",
            "horizon": 50,
            # prev_action_chunk omitted - triggers base_policy on server
            "inference_delay": 1,
            "num_steps": 5,
        })

        # Infer and use ONLY the first action
        result = openloop_client.infer(payload)
        actions = np.array(result.get('actions', []), dtype=np.float32)
        openloop_actions_list.append(actions[0])

    openloop_actions = np.array(openloop_actions_list)
    print(f"Open-loop executed: {len(openloop_actions)} steps")
    print(f"Open-loop gripper min/max: {openloop_actions[:, 6].min():.3f} / {openloop_actions[:, 6].max():.3f}")

    # Create trajectory plots
    config_name = (f"RTC vs Open-Loop: exec_h={params['server_execute_horizon']}, "
                  f"pah={params['prefix_attention_horizon']}, w={params['max_guidance_weight']}\n"
                  f"File: {Path(parquet_file).name}")

    output_path = f"logs/rtc_tuning_results/action_trajectories_comparison.png"
    plot_trajectory_comparison(
        executed_actions,
        expected_actions,
        output_path,
        config_name,
        openloop_actions=openloop_actions
    )

    # Also create first chunk comparison plot
    first_chunk_path = f"logs/rtc_tuning_results/action_trajectories_first_chunk.png"
    plot_first_chunk_comparison(
        executed_actions,
        expected_actions,
        first_chunk_path,
        config_name,
        openloop_actions=openloop_actions,
        chunk_size=50
    )

    # Compute metrics for both
    metrics_rtc = compute_metrics(executed_actions, expected_actions)
    metrics_ol = compute_metrics(openloop_actions, expected_actions)

    print("\n" + "=" * 80)
    print("Trajectory plot created!")
    print(f"Saved to: {output_path}")
    print("=" * 80)
    print(f"\nRTC Metrics:")
    print(f"  MSE (weighted): {metrics_rtc['mse_weighted']:.6f}")
    print(f"  MSE (x,y,z): {metrics_rtc['mse_x']:.6f}, {metrics_rtc['mse_y']:.6f}, {metrics_rtc['mse_z']:.6f}")
    print(f"  MSE (gripper): {metrics_rtc['mse_gripper']:.6f}")
    print(f"\nOpen-Loop Metrics:")
    print(f"  MSE (weighted): {metrics_ol['mse_weighted']:.6f}")
    print(f"  MSE (x,y,z): {metrics_ol['mse_x']:.6f}, {metrics_ol['mse_y']:.6f}, {metrics_ol['mse_z']:.6f}")
    print(f"  MSE (gripper): {metrics_ol['mse_gripper']:.6f}")
    print(f"\nImprovement (RTC vs Open-Loop):")
    improvement = ((metrics_ol['mse_weighted'] - metrics_rtc['mse_weighted']) / metrics_ol['mse_weighted']) * 100
    print(f"  Weighted MSE: {improvement:.1f}% {'better' if improvement > 0 else 'worse'}")


if __name__ == "__main__":
    main()
