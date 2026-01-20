#!/usr/bin/env python3
"""
Plot action trajectories over time comparing RTC executed actions vs ground truth.
Shows timestep on x-axis and action magnitude on y-axis.
"""

import json
import sys
from pathlib import Path

# Add the repository root to Python path
repo_root = Path(__file__).parent.resolve()
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import numpy as np
import matplotlib.pyplot as plt

# Import from tune_rtc_parameters
from policy_nodes.tune_rtc_parameters import (
    RTCSimulator,
    compute_metrics,
    run_parameter_configuration,
)

# Import helper functions from plot_policy_comparison
from policy_nodes.plot_policy_comparison import load_parquet_files

# Import websocket client
from openpi_client import websocket_client_policy
from policy_nodes.common import resolve_policy_host


def plot_trajectory_comparison(executed_actions, expected_actions, output_path, config_name):
    """
    Plot action trajectories over time.

    Args:
        executed_actions: RTC executed actions (N, 7)
        expected_actions: Ground truth actions (N, 7)
        output_path: Where to save the plot
        config_name: Configuration description
    """
    action_labels = ['X', 'Y', 'Z', 'Yaw', 'Dim 4', 'Dim 5', 'Gripper']

    # Plot full episode
    n_steps = len(executed_actions)
    executed = executed_actions
    expected = expected_actions
    timesteps = np.arange(n_steps)

    # Create figure with subplots for each action dimension
    fig, axes = plt.subplots(4, 2, figsize=(16, 14))
    axes = axes.flatten()

    for dim in range(7):
        ax = axes[dim]

        # Plot ground truth and RTC trajectories
        ax.plot(timesteps, expected[:, dim], 'b-', linewidth=1.5, alpha=0.7, label='Ground Truth')
        ax.plot(timesteps, executed[:, dim], 'r--', linewidth=1.5, alpha=0.7, label='RTC Executed')

        # Compute error for this dimension
        error = np.abs(executed[:, dim] - expected[:, dim])
        mse = np.mean((executed[:, dim] - expected[:, dim]) ** 2)
        mae = np.mean(error)

        ax.set_xlabel('Timestep', fontsize=11)
        ax.set_ylabel(f'{action_labels[dim]} Action', fontsize=11)
        ax.set_title(f'{action_labels[dim]} - MSE: {mse:.6f}, MAE: {mae:.6f}', fontsize=10)
        ax.legend(loc='best', fontsize=9)
        ax.grid(True, alpha=0.3)

    # Remove extra subplot
    axes[-1].remove()

    plt.suptitle(f'Action Trajectories: RTC vs Ground Truth\n{config_name}\n({n_steps} timesteps)',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✓ Trajectory plot saved to: {output_path}")
    plt.close(fig)


def main():
    # Load grid search results to find best config
    results_path = Path("logs/rtc_tuning_results/results_summary.json")
    with open(results_path) as f:
        results = json.load(f)

    # Find best configuration (lowest MSE)
    best_idx = min(range(len(results)), key=lambda i: results[i]['metrics']['mse_weighted'])
    best_config = results[best_idx]

    print("=" * 80)
    print("Generating action trajectory plots for best configuration")
    print("=" * 80)
    print(f"Configuration #{best_idx + 1}:")
    print(f"  Horizon: {best_config['params']['prefix_attention_horizon']}")
    print(f"  Weight: {best_config['params']['max_guidance_weight']}")
    print(f"  Schedule: {best_config['params']['prefix_attention_schedule']}")
    print(f"  MSE (weighted): {best_config['metrics']['mse_weighted']:.6f}")
    print()

    # Extract parameters
    params = best_config['params']

    # Load training data
    data_dir = "/home/javier/Downloads/poop/gate_nav"
    print(f"Loading training data from: {data_dir}")
    training_data = load_parquet_files(data_dir)
    print(f"Loaded {len(training_data)} episodes")
    print()

    # Connect to policy server
    print("Connecting to policy server...")
    policy_host = resolve_policy_host("moraband")
    client = websocket_client_policy.WebsocketClientPolicy(
        host=policy_host,
        port=8000
    )
    print("✓ Connected to policy server!")

    # Run on a SINGLE episode for trajectory visualization
    print("Running on single episode for trajectory visualization...")

    # Create simulator
    simulator = RTCSimulator(
        client=client,
        task_prompt="grab the stuffed animal and put it in the blue bucket",
        **params
    )

    # Execute just the first episode
    episode_df = training_data[0]
    print(f"Episode length: {len(episode_df)} timesteps")

    executed_actions, expected_actions = simulator.execute_episode(episode_df, max_steps=None)

    print(f"Executed: {len(executed_actions)} steps")
    print(f"Expected: {len(expected_actions)} steps")

    # Create trajectory plots
    config_name = (f"Best Config (#{best_idx + 1}): pah={params['prefix_attention_horizon']}, "
                  f"w={params['max_guidance_weight']}, "
                  f"sched={params['prefix_attention_schedule']}\n"
                  f"Single Episode")

    output_path = "logs/rtc_tuning_results/action_trajectories.png"
    plot_trajectory_comparison(
        executed_actions,
        expected_actions,
        output_path,
        config_name
    )

    # Compute metrics for the single episode
    metrics = compute_metrics(executed_actions, expected_actions)

    print("\n" + "=" * 80)
    print("Trajectory plots created successfully!")
    print(f"Saved to: {output_path}")
    print("=" * 80)
    print(f"\nMetrics for single episode:")
    print(f"  MSE (weighted): {metrics['mse_weighted']:.6f}")
    print(f"  MSE (x,y,z): {metrics['mse_x']:.6f}, {metrics['mse_y']:.6f}, {metrics['mse_z']:.6f}")
    print(f"  MSE (gripper): {metrics['mse_gripper']:.6f}")


if __name__ == "__main__":
    main()
