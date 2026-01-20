#!/usr/bin/env python3
"""
Generate detailed comparison plots for the best RTC configuration.
Re-runs the best configuration from the grid search to get detailed action trajectories.
"""

import json
import sys
from pathlib import Path

# Add the repository root to Python path
repo_root = Path(__file__).parent.resolve()
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import numpy as np

# Import from tune_rtc_parameters
from policy_nodes.tune_rtc_parameters import (
    RTCSimulator,
    compute_metrics,
    create_detailed_plot,
    run_parameter_configuration,
)

# Import helper functions from plot_policy_comparison
from policy_nodes.plot_policy_comparison import load_parquet_files

# Import websocket client
from openpi_client import websocket_client_policy
from policy_nodes.common import resolve_policy_host


def main():
    # Load grid search results to find best config
    results_path = Path("logs/rtc_tuning_results/results_summary.json")
    with open(results_path) as f:
        results = json.load(f)

    # Find best configuration (lowest MSE)
    best_idx = min(range(len(results)), key=lambda i: results[i]['metrics']['mse_weighted'])
    best_config = results[best_idx]

    print("=" * 80)
    print("Re-running best configuration to generate detailed plots")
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

    # Run the best configuration using the existing function
    print("Running best configuration...")
    result = run_parameter_configuration(
        episodes=training_data,
        client=client,
        task_prompt="grab the stuffed animal and put it in the blue bucket",
        params=params,
        max_episodes=5,
        max_steps_per_episode=100
    )

    # Create detailed plot
    config_name = (f"Best Config (#{best_idx + 1}): pah={params['prefix_attention_horizon']}, "
                  f"w={params['max_guidance_weight']}, "
                  f"sched={params['prefix_attention_schedule']}")

    output_path = "logs/rtc_tuning_results/best_config_detailed.png"
    create_detailed_plot(result, output_path, config_name)

    print("\n" + "=" * 80)
    print("Detailed plot created successfully!")
    print(f"Saved to: {output_path}")
    print("=" * 80)
    print(f"\nMetrics:")
    print(f"  MSE (weighted): {result['metrics']['mse_weighted']:.6f}")
    print(f"  MSE (x,y,z): {result['metrics']['mse_x']:.6f}, {result['metrics']['mse_y']:.6f}, {result['metrics']['mse_z']:.6f}")
    print(f"  MSE (gripper): {result['metrics']['mse_gripper']:.6f}")
    print(f"  Avg inference time: {result['metrics']['avg_inference_time']:.3f}s")


if __name__ == "__main__":
    main()
