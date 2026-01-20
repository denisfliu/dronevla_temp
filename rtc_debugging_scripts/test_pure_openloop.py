#!/usr/bin/env python3
"""
Pure open-loop test: At each timestep, take observation -> infer -> use first action only.
"""

import sys
from pathlib import Path

# Add the repository root to Python path
repo_root = Path(__file__).parent.resolve()
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from openpi_client import websocket_client_policy
from policy_nodes.common import resolve_policy_host
from policy_nodes.plot_policy_comparison import prepare_observation

def main():
    # Load episode
    parquet_file = "/home/javier/Downloads/poop/penguin_new/episode_000042.parquet"
    episode_df = pd.read_parquet(parquet_file)

    print("=" * 80)
    print("Pure Open-Loop Test")
    print("=" * 80)
    print(f"Episode: {parquet_file}")
    print(f"Episode length: {len(episode_df)} timesteps")

    # Connect to manaan (open-loop server)
    policy_host = resolve_policy_host("manaan")
    client = websocket_client_policy.WebsocketClientPolicy(
        host=policy_host,
        port=8000
    )
    print(f"✓ Connected to {policy_host}:8000")

    task_prompt = "grab the stuffed animal and put it in the blue bucket"

    executed_actions = []
    expected_actions = []

    print("\nRunning open-loop inference...")
    for step_idx in range(len(episode_df)):
        row = episode_df.iloc[step_idx]

        # Prepare observation
        obs = prepare_observation(row, task_prompt)

        # Build simple payload (no RTC, no guidance)
        payload = dict(obs)
        payload.update({
            "mode": "realtime",
            "horizon": 50,
            "prev_action_chunk": np.zeros((50, 7), dtype=np.float32).tolist(),
            "inference_delay": 1,
            "prefix_attention_horizon": 0,
            "prefix_attention_schedule": "linear",
            "max_guidance_weight": 0.0,
            "num_steps": 5,
        })

        # Infer
        result = client.infer(payload)
        actions = np.array(result.get('actions', []), dtype=np.float32)

        # Use ONLY the first action
        action = actions[0]

        # Get expected action from dataset
        expected_action = row['actions']

        # Store
        executed_actions.append(action)
        expected_actions.append(expected_action)

        if step_idx < 3:
            print(f"  Step {step_idx}: action = {action}")

    executed_actions = np.array(executed_actions)
    expected_actions = np.array(expected_actions)

    print(f"\n✓ Executed {len(executed_actions)} steps")
    print(f"Gripper range: [{executed_actions[:, 6].min():.3f}, {executed_actions[:, 6].max():.3f}]")

    # Compute MSE
    mse_per_dim = np.mean((executed_actions - expected_actions) ** 2, axis=0)
    mse_weighted = np.mean(mse_per_dim[[0, 1, 2, 3, 6]])  # x, y, z, yaw, gripper

    print(f"\nMSE (weighted): {mse_weighted:.6f}")
    print(f"MSE per dim: x={mse_per_dim[0]:.6f}, y={mse_per_dim[1]:.6f}, z={mse_per_dim[2]:.6f}, "
          f"yaw={mse_per_dim[3]:.6f}, gripper={mse_per_dim[6]:.6f}")

    # Plot
    action_labels = ['X', 'Y', 'Z', 'Yaw', 'Dim 4', 'Dim 5', 'Gripper']
    fig, axes = plt.subplots(4, 2, figsize=(16, 14))
    axes = axes.flatten()

    timesteps = np.arange(len(executed_actions))

    for dim in range(7):
        ax = axes[dim]
        ax.plot(timesteps, expected_actions[:, dim], 'b-', linewidth=2, alpha=0.8,
                label='Ground Truth', marker='o', markersize=2)
        ax.plot(timesteps, executed_actions[:, dim], 'g--', linewidth=2, alpha=0.8,
                label='Open-Loop', marker='s', markersize=2)

        ax.set_xlabel('Timestep', fontsize=12)
        ax.set_ylabel(f'{action_labels[dim]} Action', fontsize=12)
        ax.set_title(f'{action_labels[dim]} - MSE: {mse_per_dim[dim]:.6f}', fontsize=10)
        ax.legend()
        ax.grid(True, alpha=0.3)

    axes[-1].remove()

    plt.suptitle(f'Pure Open-Loop: Use First Action Only\nFile: episode_000042.parquet',
                 fontsize=16, fontweight='bold')
    plt.tight_layout()

    output_path = "logs/rtc_tuning_results/pure_openloop.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ Plot saved to: {output_path}")
    plt.close(fig)

if __name__ == "__main__":
    main()
