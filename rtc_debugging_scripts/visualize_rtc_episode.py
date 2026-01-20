#!/usr/bin/env python3
"""
Visualize RTC execution on a single episode.
Compares RTC executed actions vs ground truth and MPC baseline.

This implements the kinetix blending logic from eval_flow.py:
- Each cycle executes exactly execute_horizon actions
- Blended from: OLD[0:delay] + NEW[delay:exec_h]
- After cycle: shift NEW by exec_h, use as OLD for next cycle
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path('.').resolve()))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm

from openpi_client import websocket_client_policy
from policy_nodes.common import resolve_policy_host
from policy_nodes.plot_policy_comparison import load_parquet_files, prepare_observation

# Paper parameters:
# - action_horizon = 50
# - min_execution_horizon = 25
# - overlap (prefix_attention_horizon) = 25
#
# Kinetix blending logic (eval_flow.py lines 119-136):
# - action_chunk_to_execute = OLD[0:delay] + NEW[delay:exec_h]
# - After execution: NEW = NEW[exec_h:] + zeros (shift by exec_h)

PAPER_RTC_PARAMS = {
    'horizon': 50,                      # Action horizon from paper
    'execute_horizon': 25,              # Min execution horizon from paper
    'prefix_attention_horizon': 25,     # Overlap size from paper
    'prefix_attention_schedule': 'linear',
    'max_guidance_weight': 5.0,
    'inference_delay': 8,               # Simulated inference delay in steps
}

# Additional configurations for testing
RTC_CONFIGS = {
    'paper': PAPER_RTC_PARAMS,
    'paper_exp': {
        **PAPER_RTC_PARAMS,
        'prefix_attention_schedule': 'exp',
    },
}

TASK_PROMPT = "grab the stuffed animal and put it in the blue bucket"


def run_mpc_episode(episode_df, client, max_steps=100):
    """Run MPC (query every step, take first action) on episode - UPPER BOUND."""
    executed = []
    expected = []

    n_steps = min(len(episode_df), max_steps)

    for step_idx in tqdm(range(n_steps), desc="MPC", leave=False):
        row = episode_df.iloc[step_idx]
        obs = prepare_observation(row, TASK_PROMPT)

        payload = dict(obs)
        payload.update({
            "mode": "realtime",
            "horizon": 25,
            "inference_delay": 1,
            "num_steps": 5,
        })

        result = client.infer(payload)
        actions = np.array(result.get('actions', []), dtype=np.float32)

        # Take first action (MPC style)
        action = actions[0, :].copy()
        executed.append(action)
        expected.append(row['actions'])

    return np.array(executed), np.array(expected)


def run_pure_openloop_episode(episode_df, client, chunk_size=50, max_steps=100):
    """Run true open-loop: query every chunk_size steps, execute full chunk."""
    executed = []
    expected = []
    chunk_boundaries = []

    current_chunk = None
    chunk_index = 0

    n_steps = min(len(episode_df), max_steps)

    for step_idx in tqdm(range(n_steps), desc="OpenLoop", leave=False):
        row = episode_df.iloc[step_idx]

        # Query for new chunk when needed
        if current_chunk is None or chunk_index >= chunk_size:
            obs = prepare_observation(row, TASK_PROMPT)
            payload = dict(obs)
            payload.update({
                "mode": "realtime",
                "horizon": chunk_size,
                "inference_delay": 1,
                "num_steps": 5,
            })
            result = client.infer(payload)
            current_chunk = np.array(result.get('actions', []), dtype=np.float32)
            chunk_index = 0
            chunk_boundaries.append(step_idx)

        # Execute action from current chunk
        action = current_chunk[chunk_index, :].copy()
        chunk_index += 1

        executed.append(action)
        expected.append(row['actions'])

    return np.array(executed), np.array(expected), chunk_boundaries


def run_rtc_episode(episode_df, client, params, max_steps=100):
    """Run RTC on episode with kinetix blending logic.

    Kinetix blending (eval_flow.py lines 119-136):
    - Each cycle executes exactly execute_horizon actions
    - Blended from: OLD[0:delay] + NEW[delay:exec_h]
    - After cycle: shift NEW by exec_h, use as OLD for next cycle

    For offline simulation:
    - We simulate inference delay by using observation from `delay` steps earlier
    - This mimics real-time execution where inference takes time
    """
    horizon = params['horizon']
    exec_horizon = params['execute_horizon']
    pah = params['prefix_attention_horizon']
    schedule = params['prefix_attention_schedule']
    weight = params['max_guidance_weight']
    inference_delay = params['inference_delay']

    executed = []
    expected = []
    cycle_boundaries = []  # Track where cycles end
    action_sources = []    # Track OLD vs NEW for each action

    # State
    old_chunk = None       # The "OLD" chunk (previously shifted NEW)
    new_chunk = None       # The "NEW" chunk from current inference
    cycle_index = 0        # Position within current cycle (0 to exec_horizon-1)

    n_steps = min(len(episode_df), max_steps)

    for step_idx in tqdm(range(n_steps), desc="RTC", leave=False):
        row = episode_df.iloc[step_idx]

        # Generate initial chunk if needed
        if old_chunk is None:
            obs = prepare_observation(row, TASK_PROMPT)
            payload = dict(obs)
            payload.update({
                "mode": "realtime",
                "horizon": horizon,
                "inference_delay": inference_delay,
                "num_steps": 5,
            })
            result = client.infer(payload)
            old_chunk = np.array(result.get('actions', []), dtype=np.float32)
            cycle_index = 0
            cycle_boundaries.append(step_idx)

        # Trigger inference for NEW chunk at start of cycle
        # In real-time, this would happen while executing OLD[0:delay]
        if new_chunk is None and cycle_index == 0:
            # Use observation from current step (simulating request at cycle start)
            obs = prepare_observation(row, TASK_PROMPT)

            # prev_action_chunk = OLD chunk for guidance
            prev_actions = old_chunk.copy()

            payload = dict(obs)
            payload.update({
                "mode": "realtime",
                "horizon": horizon,
                "prev_action_chunk": prev_actions.tolist(),
                "inference_delay": inference_delay,
                "prefix_attention_horizon": pah,
                "prefix_attention_schedule": schedule,
                "max_guidance_weight": weight,
                "num_steps": 5,
            })
            result = client.infer(payload)
            new_chunk = np.array(result.get('actions', []), dtype=np.float32)

        # Kinetix blending: determine which action to use
        # - cycle_index < delay: use OLD[cycle_index]
        # - cycle_index >= delay: use NEW[cycle_index]
        if cycle_index < inference_delay:
            # Phase 1: Execute from OLD while "inference runs"
            action = old_chunk[cycle_index, :].copy()
            action_sources.append('OLD')
        else:
            # Phase 2: Execute from NEW (inference "completed")
            if new_chunk is not None:
                action = new_chunk[cycle_index, :].copy()
                action_sources.append('NEW')
            else:
                # Fallback: continue with OLD if NEW not ready
                action = old_chunk[cycle_index, :].copy()
                action_sources.append('OLD(fallback)')

        executed.append(action)
        expected.append(row['actions'])

        cycle_index += 1

        # End of cycle: shift and prepare for next cycle
        if cycle_index >= exec_horizon:
            if new_chunk is not None:
                # Kinetix shift: OLD = NEW[exec_h:] + zeros
                shifted = new_chunk[exec_horizon:, :]
                if shifted.shape[0] < horizon:
                    pad = np.zeros((horizon - shifted.shape[0], shifted.shape[1]), dtype=shifted.dtype)
                    shifted = np.concatenate([shifted, pad], axis=0)
                old_chunk = shifted
                new_chunk = None
            # else: keep old_chunk, will regenerate NEW next cycle

            cycle_index = 0
            cycle_boundaries.append(step_idx + 1)

    return np.array(executed), np.array(expected), cycle_boundaries, action_sources


def plot_episode_comparison(rtc_exec, rtc_exp, mpc_exec, mpc_exp, openloop_exec, openloop_exp,
                            rtc_boundaries, openloop_boundaries, rtc_params, output_path):
    """Plot RTC vs Pure Open-Loop vs MPC (upper bound) vs Ground Truth."""
    action_labels = ['X', 'Y', 'Z', 'Yaw', 'Dim4', 'Dim5', 'Gripper']

    fig, axes = plt.subplots(4, 2, figsize=(18, 16))
    axes = axes.flatten()

    steps = np.arange(len(rtc_exec))

    for dim in range(7):
        ax = axes[dim]

        # Ground truth
        ax.plot(steps, rtc_exp[:, dim], 'k-', linewidth=2.5, label='Ground Truth', alpha=0.9)

        # Pure Open-Loop (the actual baseline)
        ax.plot(steps, openloop_exec[:, dim], 'g-', linewidth=1.5, label='OpenLoop-50', alpha=0.8)

        # RTC
        ax.plot(steps, rtc_exec[:, dim], 'r-', linewidth=1.5, label='RTC', alpha=0.8)

        # MPC (upper bound) - dashed
        ax.plot(steps, mpc_exec[:, dim], 'b--', linewidth=1.0, label='MPC (upper)', alpha=0.5)

        # RTC cycle boundaries (red dotted)
        for boundary in rtc_boundaries[1:]:  # Skip first
            if boundary < len(steps):
                ax.axvline(x=boundary, color='red', linestyle=':', alpha=0.3, linewidth=0.5)

        # Open-loop boundaries (green dotted)
        for boundary in openloop_boundaries[1:]:  # Skip first
            if boundary < len(steps):
                ax.axvline(x=boundary, color='green', linestyle=':', alpha=0.5, linewidth=1)

        # Compute errors
        rtc_mse = np.mean((rtc_exec[:, dim] - rtc_exp[:, dim]) ** 2)
        openloop_mse = np.mean((openloop_exec[:, dim] - openloop_exp[:, dim]) ** 2)
        mpc_mse = np.mean((mpc_exec[:, dim] - mpc_exp[:, dim]) ** 2)

        ax.set_xlabel('Step')
        ax.set_ylabel(action_labels[dim])
        ax.set_title(f'{action_labels[dim]} - OL:{openloop_mse:.5f} RTC:{rtc_mse:.5f} MPC:{mpc_mse:.5f}')
        ax.legend(loc='upper right', fontsize=7)
        ax.grid(True, alpha=0.3)

    # Use last subplot for summary
    ax = axes[7]
    ax.axis('off')

    # Weighted MSE (x, y, z, yaw, gripper)
    weights = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0])
    mask = weights > 0
    rtc_mse_weighted = np.mean((rtc_exec[:, mask] - rtc_exp[:, mask]) ** 2)
    openloop_mse_weighted = np.mean((openloop_exec[:, mask] - openloop_exp[:, mask]) ** 2)
    mpc_mse_weighted = np.mean((mpc_exec[:, mask] - mpc_exp[:, mask]) ** 2)

    rtc_vs_openloop = ((openloop_mse_weighted - rtc_mse_weighted) / openloop_mse_weighted * 100)

    # Count cycles (exec_horizon actions each)
    n_cycles = len(rtc_boundaries) - 1

    summary_text = f"""
SUMMARY (Kinetix Blending)
===========================
Episode steps: {len(rtc_exec)}
RTC cycles: {n_cycles} (exec_h={rtc_params['execute_horizon']} each)
OpenLoop chunks: {len(openloop_boundaries) - 1}

RTC Parameters (Paper):
  horizon: {rtc_params['horizon']}
  execute_horizon: {rtc_params['execute_horizon']}
  inference_delay: {rtc_params['inference_delay']}
  pah: {rtc_params['prefix_attention_horizon']}
  schedule: {rtc_params['prefix_attention_schedule']}
  weight: {rtc_params['max_guidance_weight']}

Blending: OLD[0:{rtc_params['inference_delay']}] + NEW[{rtc_params['inference_delay']}:{rtc_params['execute_horizon']}]

Weighted MSE (x,y,z,yaw,gripper):
  MPC (upper):   {mpc_mse_weighted:.6f}
  OpenLoop-50:   {openloop_mse_weighted:.6f}
  RTC:           {rtc_mse_weighted:.6f}

RTC vs OpenLoop: {rtc_vs_openloop:+.1f}%
(+ = RTC better, - = RTC worse)

Green lines = OpenLoop boundaries
Red lines = RTC cycle boundaries
"""
    ax.text(0.05, 0.5, summary_text, transform=ax.transAxes, fontsize=10,
            verticalalignment='center', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.5))

    plt.suptitle('RTC (Kinetix Blending) vs Open-Loop vs MPC - Single Episode', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()


def compute_weighted_mse(exec_arr, exp_arr):
    """Compute weighted MSE for x, y, z, yaw, gripper dimensions."""
    weights = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0])
    mask = weights > 0
    return np.mean((exec_arr[:, mask] - exp_arr[:, mask]) ** 2)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_steps", type=int, default=None, help="Max steps per episode (None = full episode)")
    parser.add_argument("--num_episodes", type=int, default=3, help="Number of episodes to run")
    parser.add_argument("--rtc_server", type=str, default="moraband", help="RTC server hostname")
    parser.add_argument("--openloop_server", type=str, default="manaan", help="Open-loop server hostname")
    args = parser.parse_args()

    # Load episodes
    data_dir = "/home/javier/Downloads/poop/penguin_new"
    episodes = load_parquet_files(data_dir)

    if len(episodes) == 0:
        print("ERROR: No episodes found!")
        sys.exit(1)

    num_episodes = min(args.num_episodes, len(episodes))
    print(f"Found {len(episodes)} episodes, will run {num_episodes}")

    # Connect to servers
    print(f"\nConnecting to RTC server ({args.rtc_server})...")
    rtc_host = resolve_policy_host(args.rtc_server)
    rtc_client = websocket_client_policy.WebsocketClientPolicy(host=rtc_host, port=8000)

    print(f"Connecting to Open-Loop server ({args.openloop_server})...")
    openloop_host = resolve_policy_host(args.openloop_server)
    openloop_client = websocket_client_policy.WebsocketClientPolicy(host=openloop_host, port=8000)

    # Run each episode
    for ep_idx in range(num_episodes):
        print(f"\n{'='*60}")
        print(f"EPISODE {ep_idx + 1}/{num_episodes}")
        print(f"{'='*60}")

        episode_df = episodes[ep_idx]
        print(f"Episode length: {len(episode_df)} steps")

        # Use full episode if max_steps not specified
        max_steps = args.max_steps if args.max_steps else len(episode_df)

        # Run MPC baseline (upper bound - query every step)
        print(f"\nRunning MPC upper bound ({max_steps} steps)...")
        mpc_exec, mpc_exp = run_mpc_episode(episode_df, openloop_client, max_steps=max_steps)
        mpc_mse = compute_weighted_mse(mpc_exec, mpc_exp)

        # Run Pure Open-Loop baseline (query every 50 steps, execute full chunk)
        print(f"\nRunning Pure Open-Loop baseline ({max_steps} steps, chunk_size=50)...")
        openloop_exec, openloop_exp, openloop_boundaries = run_pure_openloop_episode(
            episode_df, openloop_client, chunk_size=50, max_steps=max_steps
        )
        openloop_mse = compute_weighted_mse(openloop_exec, openloop_exp)

        # Test all RTC configurations
        print("\n" + "=" * 60)
        print("TESTING RTC CONFIGURATIONS (Kinetix Blending)")
        print("=" * 60)

        results = {}
        for config_name, params in RTC_CONFIGS.items():
            print(f"\nRunning RTC config '{config_name}'...")
            print(f"  horizon={params['horizon']}, exec_h={params['execute_horizon']}, "
                  f"delay={params['inference_delay']}, pah={params['prefix_attention_horizon']}, "
                  f"schedule={params['prefix_attention_schedule']}, weight={params['max_guidance_weight']}")
            print(f"  Blending: OLD[0:{params['inference_delay']}] + NEW[{params['inference_delay']}:{params['execute_horizon']}]")

            rtc_exec, rtc_exp, rtc_boundaries, action_sources = run_rtc_episode(
                episode_df, rtc_client, params, max_steps=max_steps
            )
            rtc_mse = compute_weighted_mse(rtc_exec, rtc_exp)
            improvement = ((openloop_mse - rtc_mse) / openloop_mse * 100)

            # Count action sources
            n_old = sum(1 for s in action_sources if s == 'OLD')
            n_new = sum(1 for s in action_sources if s == 'NEW')

            results[config_name] = {
                'params': params,
                'mse': rtc_mse,
                'improvement': improvement,
                'exec': rtc_exec,
                'exp': rtc_exp,
                'boundaries': rtc_boundaries,
                'action_sources': action_sources,
            }
            print(f"  MSE: {rtc_mse:.6f}, vs OpenLoop: {improvement:+.1f}%")
            print(f"  Actions: {n_old} OLD, {n_new} NEW, {len(rtc_boundaries)-1} cycles")

        # Print summary
        print("\n" + "=" * 60)
        print(f"RESULTS SUMMARY - EPISODE {ep_idx + 1}")
        print("=" * 60)
        print(f"MPC (upper bound):  {mpc_mse:.6f}")
        print(f"Pure OpenLoop-50:   {openloop_mse:.6f}")
        print()

        sorted_results = sorted(results.items(), key=lambda x: x[1]['mse'])
        for config_name, data in sorted_results:
            print(f"{config_name:20s}: {data['mse']:.6f} ({data['improvement']:+.1f}% vs OpenLoop)")

        # Use best config for visualization
        best_config_name = sorted_results[0][0]
        best_data = results[best_config_name]
        print(f"\nBest config: {best_config_name}")

        # Create visualization with best config
        print("\nCreating visualization with best config...")
        output_path = f"logs/rtc_tuning_results/episode_{ep_idx + 1}_comparison.png"

        plot_episode_comparison(
            best_data['exec'], best_data['exp'], mpc_exec, mpc_exp, openloop_exec, openloop_exp,
            best_data['boundaries'], openloop_boundaries, best_data['params'], output_path
        )

    print("\nDone with all episodes!")


if __name__ == "__main__":
    main()
