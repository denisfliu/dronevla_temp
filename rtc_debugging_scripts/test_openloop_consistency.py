#!/usr/bin/env python3
"""
Test if open-loop produces consistent results across multiple runs.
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

from openpi_client import websocket_client_policy
from policy_nodes.common import resolve_policy_host
from policy_nodes.tune_rtc_parameters import RTCSimulator
from policy_nodes.plot_policy_comparison import prepare_observation

def main():
    # Load a single episode
    data_dir = "/home/javier/Downloads/poop/penguin_new"
    parquet_file = "/home/javier/Downloads/poop/penguin_new/episode_000042.parquet"
    episode_df = pd.read_parquet(parquet_file)

    print("=" * 80)
    print("Testing open-loop consistency across runs")
    print("=" * 80)

    # Connect to policy server
    policy_host = resolve_policy_host("moraband")
    client = websocket_client_policy.WebsocketClientPolicy(
        host=policy_host,
        port=8000
    )
    print(f"✓ Connected to {policy_host}:8000")

    # Run open-loop twice
    runs = []
    for run_idx in range(2):
        print(f"\n--- Run {run_idx + 1} ---")

        simulator = RTCSimulator(
            client=client,
            task_prompt="grab the stuffed animal and put it in the blue bucket",
            server_inference_delay=1,
            server_execute_horizon=1,
            horizon=50,
            prefix_attention_horizon=0,
            prefix_attention_schedule='linear',
            max_guidance_weight=0.0,
            num_denoise_steps=5,
            prefetch_margin=1
        )

        actions, _ = simulator.execute_episode(episode_df, max_steps=50)
        runs.append(actions)
        print(f"Executed {len(actions)} steps")
        print(f"First 3 actions:\n{actions[:3]}")

    # Compare runs
    actions1 = runs[0]
    actions2 = runs[1]

    if np.allclose(actions1, actions2, rtol=1e-6, atol=1e-6):
        print("\n✓ CONSISTENT: Both runs produced identical actions")
    else:
        print("\n✗ INCONSISTENT: Actions are different!")
        diff = np.abs(actions1 - actions2)
        print(f"  Max difference: {diff.max():.6f}")
        print(f"  Mean difference: {diff.mean():.6f}")

        print("\nFirst 5 timesteps comparison:")
        for i in range(min(5, len(actions1))):
            print(f"  Timestep {i}:")
            print(f"    Run 1: {actions1[i]}")
            print(f"    Run 2: {actions2[i]}")
            if not np.allclose(actions1[i], actions2[i]):
                print(f"    Diff:  {actions1[i] - actions2[i]}")

if __name__ == "__main__":
    main()
