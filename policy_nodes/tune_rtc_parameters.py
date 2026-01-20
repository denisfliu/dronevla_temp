#!/usr/bin/env python3
"""
Grid search for RTC parameters using training data as ground truth.

This script simulates RTC execution on training episodes and measures MSE
between executed actions and ground truth actions for different parameter combinations.

IMPORTANT: Server-side vs Client-side parameters
-----------------------------------------------
The policy server has FIXED parameters (set at server startup):
  - inference_delay: Fixed at server (e.g., 8)
  - execute_horizon: Fixed at server (e.g., 8)
  - method: Fixed at server (e.g., "realtime")

The client can tune these RTC guidance parameters:
  - prefix_attention_horizon: How many steps to guide toward previous chunk
  - prefix_attention_schedule: Weight schedule ("exp", "linear", "ones", "zeros")
  - max_guidance_weight: Maximum guidance strength
  - num_denoise_steps: Number of denoising steps (if not fixed by server)

Client-only execution parameters (not sent to server):
  - horizon: Total action chunk size (must match server's action_horizon)
  - prefetch_margin: When to start prefetching next chunk
  - min_exec_before_prefetch: Minimum steps before allowing prefetch
"""

import sys
from pathlib import Path

# Add the repository root to Python path
repo_root = Path(__file__).parent.parent.resolve()
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import glob
from tqdm import tqdm
import argparse
import json
from itertools import product
from typing import Dict, List, Tuple
import time

from openpi_client import websocket_client_policy, image_tools
from policy_nodes.common import resolve_policy_host

# Import helper functions from plot_policy_comparison
from policy_nodes.plot_policy_comparison import (
    load_parquet_files,
    decode_image_from_parquet,
    prepare_observation,
)

# Task definition
TASKS = {
    "penguin_grasp_blue": "grab the stuffed animal and put it in the blue bucket",
}


class RTCSimulator:
    """
    Simulates RTC execution on a trajectory, calling the server for each inference.

    This closely mimics policy_node_rtc2.py behavior but operates on saved episodes
    instead of live robot data.
    """

    def __init__(
        self,
        client,
        task_prompt: str,
        # Server-side parameters (must match server configuration)
        server_inference_delay: int = 8,
        server_execute_horizon: int = 8,
        # Tunable RTC guidance parameters (sent to server)
        prefix_attention_horizon: int = 35,
        prefix_attention_schedule: str = "exp",
        max_guidance_weight: float = 5.0,
        num_denoise_steps: int = 5,
        # Client-side execution parameters
        horizon: int = 50,
        prefetch_margin: int = 8,
        debug: bool = False,
    ):
        self.client = client
        self.task_prompt = task_prompt

        # Server parameters
        self.server_inference_delay = server_inference_delay
        self.server_execute_horizon = server_execute_horizon

        # RTC guidance parameters
        self.horizon = horizon
        self.prefix_attention_horizon = prefix_attention_horizon
        self.prefix_attention_schedule = prefix_attention_schedule
        self.max_guidance_weight = max_guidance_weight
        self.num_denoise_steps = num_denoise_steps

        # Client execution control
        self.prefetch_margin = prefetch_margin
        self.debug = debug

        # State
        self._current_chunk = None
        self._chunk_index = 0
        self._prefetched_chunk = None
        self._chunk_start_index = 0  # Track where we started executing from in current chunk

        # Stats
        self.inference_times = []
        self.chunk_swaps = 0

    def _build_rtc_payload(self, obs: dict, prev_action_chunk: np.ndarray) -> dict:
        """Build RTC-specific payload for policy server."""
        original_length = prev_action_chunk.shape[0]

        # Pad prev_action_chunk to horizon length
        if prev_action_chunk.shape[0] < self.horizon:
            pad_length = self.horizon - prev_action_chunk.shape[0]
            prev_action_chunk = np.concatenate([
                prev_action_chunk,
                np.zeros((pad_length, prev_action_chunk.shape[1]), dtype=prev_action_chunk.dtype)
            ], axis=0)

        payload = dict(obs)
        payload.update({
            "mode": "realtime",
            "horizon": self.horizon,
            "prev_action_chunk": prev_action_chunk.tolist(),
            "inference_delay": self.server_inference_delay,  # Server parameter
            "prefix_attention_horizon": self.prefix_attention_horizon,  # Tunable
            "prefix_attention_schedule": self.prefix_attention_schedule,  # Tunable
            "max_guidance_weight": self.max_guidance_weight,  # Tunable
            "num_steps": self.num_denoise_steps,  # Tunable
        })

        return payload

    def _get_initial_chunk(self, obs: dict) -> np.ndarray:
        """Generate initial action chunk using base_policy (no RTC guidance)."""
        # For initial chunk, DO NOT send prev_action_chunk at all (or send None)
        # This triggers the server to use base_policy with no guidance

        # Use open-loop parameters for first chunk (deterministic)
        initial_payload = dict(obs)
        initial_payload.update({
            "mode": "realtime",
            "horizon": self.horizon,
            # DO NOT include prev_action_chunk - let it be None on server side
            "inference_delay": self.server_inference_delay,
            "num_steps": self.num_denoise_steps,
        })

        t0 = time.time()
        result = self.client.infer(initial_payload)
        dt = time.time() - t0
        self.inference_times.append(dt)

        actions = np.array(result.get('actions', []), dtype=np.float32)

        if actions.ndim == 1:
            actions = actions.reshape(1, -1)

        # Ensure we have horizon steps
        if actions.shape[0] < self.horizon:
            pad = np.zeros((self.horizon - actions.shape[0], actions.shape[1]), dtype=actions.dtype)
            actions = np.concatenate([actions, pad], axis=0)

        return actions

    def _prefetch_chunk(self, obs: dict) -> np.ndarray:
        """Prefetch next action chunk using RTC guidance."""
        # Copy remaining actions from current chunk
        # These are the actions we PLANNED but will NOT execute (because we swap before reaching them)
        # We execute from chunk_start_index to chunk_start_index + server_execute_horizon
        # So the guidance should be the remaining portion: [chunk_start_index + server_execute_horizon:]
        prev_actions = self._current_chunk[self._chunk_start_index + self.server_execute_horizon:, :].copy()

        # Build RTC payload
        payload = self._build_rtc_payload(obs, prev_actions)

        t0 = time.time()
        result = self.client.infer(payload)
        dt = time.time() - t0
        self.inference_times.append(dt)

        actions = np.array(result.get('actions', []), dtype=np.float32)

        if actions.ndim == 1:
            actions = actions.reshape(1, -1)

        # Ensure we have horizon steps
        if actions.shape[0] < self.horizon:
            pad = np.zeros((self.horizon - actions.shape[0], actions.shape[1]), dtype=actions.dtype)
            actions = np.concatenate([actions, pad], axis=0)

        return actions

    def _should_prefetch(self) -> bool:
        """Check if we should prefetch next chunk.

        Prefetch early enough so it's ready when we hit execute_horizon.
        Prefetch when we're getting close to the swap point.
        """
        # Count how many actions we've executed from current chunk
        actions_executed = self._chunk_index - self._chunk_start_index
        steps_until_swap = self.server_execute_horizon - actions_executed
        return (
            self._prefetched_chunk is None
            and steps_until_swap <= self.prefetch_margin
            and steps_until_swap > 0
        )

    def _should_swap(self) -> bool:
        """Check if we should swap to prefetched chunk.

        Following eval_flow.py logic: swap when we've executed execute_horizon steps.
        """
        # Count how many actions we've executed from current chunk
        actions_executed = self._chunk_index - self._chunk_start_index
        return (
            self._prefetched_chunk is not None
            and actions_executed >= self.server_execute_horizon
        )

    def _swap_chunks(self):
        """Swap to prefetched chunk, starting from after the constrained prefix."""
        # Don't trim! Keep the full chunk and just start executing from after the prefix
        # This ensures we never introduce zero-padding that corrupts future guidance
        if self.debug:
            print(f"  [SWAP] Swapping to prefetched chunk, setting chunk_index={self.prefix_attention_horizon}, chunk_start_index={self.prefix_attention_horizon}")
        self._current_chunk = self._prefetched_chunk
        self._chunk_index = self.prefix_attention_horizon  # Start executing after the constrained prefix
        self._chunk_start_index = self.prefix_attention_horizon  # Track where we started for swap timing
        self._prefetched_chunk = None
        self.chunk_swaps += 1

    def execute_episode(self, episode_df: pd.DataFrame, max_steps: int = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Execute RTC on an episode and return executed vs expected actions.

        Args:
            episode_df: DataFrame with episode data
            max_steps: Maximum number of steps to execute (None = all)

        Returns:
            executed_actions: Actions executed by RTC (N, 7)
            expected_actions: Ground truth actions from training data (N, 7)
        """
        # Reset state
        self._current_chunk = None
        self._chunk_index = 0
        self._chunk_start_index = 0
        self._prefetched_chunk = None
        self.inference_times = []
        self.chunk_swaps = 0

        executed_actions = []
        expected_actions = []

        # Limit steps if requested
        n_steps = min(len(episode_df), max_steps) if max_steps else len(episode_df)

        for step_idx in range(n_steps):
            row = episode_df.iloc[step_idx]

            # Prepare observation
            obs = prepare_observation(row, self.task_prompt)

            # Initialize chunk if needed
            if self._current_chunk is None:
                if self.debug:
                    print(f"[Step {step_idx}] Calling infer() for INITIAL chunk with observation {step_idx}")
                self._current_chunk = self._get_initial_chunk(obs)
                self._chunk_index = 0
                self._chunk_start_index = 0

            # Check if we should prefetch
            if self._should_prefetch():
                actions_executed = self._chunk_index - self._chunk_start_index
                if self.debug:
                    print(f"[Step {step_idx}] Calling infer() for PREFETCH with observation {step_idx}")
                    print(f"  actions_executed={actions_executed}, chunk_start_index={self._chunk_start_index}, chunk_index={self._chunk_index}")
                    print(f"  Sending guidance from actions[{self._chunk_start_index + self.server_execute_horizon}:] of current chunk")
                self._prefetched_chunk = self._prefetch_chunk(obs)

            # Check if we should swap chunks
            actions_executed = self._chunk_index - self._chunk_start_index
            if actions_executed >= self.server_execute_horizon:
                if self._prefetched_chunk is not None:
                    # Swap to prefetched chunk
                    self._swap_chunks()
                else:
                    # No prefetch available - regenerate immediately with current observation
                    self._current_chunk = self._get_initial_chunk(obs)
                    self._chunk_index = 0
                    self._chunk_start_index = 0

            # Check if we need to refetch (reached end of chunk without prefetch)
            if self._chunk_index >= self.horizon:
                if self._prefetched_chunk is not None:
                    # Swap to prefetched chunk
                    self._swap_chunks()
                else:
                    # Emergency: generate new chunk immediately
                    self._current_chunk = self._get_initial_chunk(obs)
                    self._chunk_index = 0
                    self._chunk_start_index = 0

            # Execute current action from chunk
            action = self._current_chunk[self._chunk_index, :].copy()
            self._chunk_index += 1

            # Get expected action from training data
            expected_action = row['actions']

            # Store results
            executed_actions.append(action)
            expected_actions.append(expected_action)

        result_exec = np.array(executed_actions)
        result_exp = np.array(expected_actions)

        if len(result_exec) == 0:
            print(f"\nDEBUG: execute_episode returning empty! n_steps={n_steps}, executed_actions list length={len(executed_actions)}")

        return result_exec, result_exp


class MPCOpenLoopSimulator:
    """
    MPC-style Open-Loop simulator: query policy at every step, take first action.

    This queries the open-loop policy server (manaan) at each timestep,
    gets a full action chunk, but only executes the first action before
    re-querying with the new observation. This is the MPC baseline.
    """

    def __init__(
        self,
        client,
        task_prompt: str,
        horizon: int = 50,
        num_denoise_steps: int = 5,
        debug: bool = False,
    ):
        self.client = client
        self.task_prompt = task_prompt
        self.horizon = horizon
        self.num_denoise_steps = num_denoise_steps
        self.debug = debug

        # Stats
        self.inference_times = []
        self.total_queries = 0

    def _get_action(self, obs: dict) -> np.ndarray:
        """Query policy and return the first action."""
        payload = dict(obs)
        payload.update({
            "mode": "realtime",
            "horizon": self.horizon,
            "inference_delay": 1,  # Minimal delay for open-loop
            "num_steps": self.num_denoise_steps,
            # NO prev_action_chunk - pure open-loop
        })

        t0 = time.time()
        result = self.client.infer(payload)
        dt = time.time() - t0
        self.inference_times.append(dt)
        self.total_queries += 1

        actions = np.array(result.get('actions', []), dtype=np.float32)

        if actions.ndim == 1:
            actions = actions.reshape(1, -1)

        # Return only the first action (MPC style)
        return actions[0, :].copy()

    def execute_episode(self, episode_df: pd.DataFrame, max_steps: int = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Execute MPC open-loop policy on an episode.

        At each step: query policy -> take first action -> repeat

        Args:
            episode_df: DataFrame with episode data
            max_steps: Maximum number of steps to execute (None = all)

        Returns:
            executed_actions: Actions executed by MPC (N, 7)
            expected_actions: Ground truth actions from training data (N, 7)
        """
        # Reset state
        self.inference_times = []
        self.total_queries = 0

        executed_actions = []
        expected_actions = []

        # Limit steps if requested
        n_steps = min(len(episode_df), max_steps) if max_steps else len(episode_df)

        for step_idx in range(n_steps):
            row = episode_df.iloc[step_idx]

            # Prepare observation
            obs = prepare_observation(row, self.task_prompt)

            # Query policy and get first action (MPC style)
            if self.debug and step_idx % 10 == 0:
                print(f"[Step {step_idx}] MPC query")
            action = self._get_action(obs)

            # Get expected action from training data
            expected_action = row['actions']

            # Store results
            executed_actions.append(action)
            expected_actions.append(expected_action)

        return np.array(executed_actions), np.array(expected_actions)


def compute_metrics(executed_actions: np.ndarray, expected_actions: np.ndarray) -> Dict[str, float]:
    """Compute MSE and MAE metrics for each action dimension."""
    metrics = {}

    # Overall MSE and MAE (use nanmean to handle NaN values in unused dims)
    mse_all = np.nanmean((executed_actions - expected_actions) ** 2)
    mae_all = np.nanmean(np.abs(executed_actions - expected_actions))
    metrics['mse_all'] = float(mse_all)
    metrics['mae_all'] = float(mae_all)

    # Per-dimension metrics
    dim_names = ['x', 'y', 'z', 'yaw', 'dim4', 'dim5', 'gripper']
    for i, dim_name in enumerate(dim_names):
        mse = np.nanmean((executed_actions[:, i] - expected_actions[:, i]) ** 2)
        mae = np.nanmean(np.abs(executed_actions[:, i] - expected_actions[:, i]))
        metrics[f'mse_{dim_name}'] = float(mse)
        metrics[f'mae_{dim_name}'] = float(mae)

    # Weighted MSE (focus on x, y, z, yaw, gripper)
    # Only compute over non-zero weighted dimensions to avoid NaN propagation
    weights = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0])  # Ignore dim4, dim5
    mask = weights > 0
    weighted_dims_errors = (executed_actions[:, mask] - expected_actions[:, mask]) ** 2
    mse_weighted = np.nanmean(weighted_dims_errors)
    metrics['mse_weighted'] = float(mse_weighted)

    return metrics


def run_mpc_baseline(
    episodes: List[pd.DataFrame],
    client,
    task_prompt: str,
    horizon: int = 50,
    num_denoise_steps: int = 5,
    max_episodes: int = None,
    max_steps_per_episode: int = 100,
) -> Dict:
    """Run MPC open-loop baseline on episodes."""
    simulator = MPCOpenLoopSimulator(
        client=client,
        task_prompt=task_prompt,
        horizon=horizon,
        num_denoise_steps=num_denoise_steps,
    )

    all_executed = []
    all_expected = []

    episodes_to_run = episodes[:max_episodes] if max_episodes else episodes

    for episode_idx, episode_df in enumerate(tqdm(episodes_to_run, desc="MPC Episodes", leave=False)):
        try:
            executed, expected = simulator.execute_episode(episode_df, max_steps=max_steps_per_episode)
            if len(executed) > 0 and len(expected) > 0:
                all_executed.append(executed)
                all_expected.append(expected)
        except Exception as e:
            print(f"\nError executing MPC episode {episode_idx}: {e}")
            continue

    if len(all_executed) == 0:
        return {
            'metrics': {'mse_weighted': float('nan'), 'n_samples': 0},
            'executed_actions': np.array([]),
            'expected_actions': np.array([]),
        }

    all_executed = np.concatenate(all_executed, axis=0)
    all_expected = np.concatenate(all_expected, axis=0)

    metrics = compute_metrics(all_executed, all_expected)
    metrics['avg_inference_time'] = float(np.mean(simulator.inference_times)) if simulator.inference_times else 0.0
    metrics['total_queries'] = simulator.total_queries
    metrics['n_samples'] = len(all_executed)

    return {
        'metrics': metrics,
        'executed_actions': all_executed,
        'expected_actions': all_expected,
    }


def run_parameter_configuration(
    episodes: List[pd.DataFrame],
    client,
    task_prompt: str,
    params: Dict,
    max_episodes: int = None,
    max_steps_per_episode: int = 100,
) -> Dict:
    """Run RTC simulation for a single parameter configuration."""
    simulator = RTCSimulator(
        client=client,
        task_prompt=task_prompt,
        **params
    )

    all_executed = []
    all_expected = []

    episodes_to_run = episodes[:max_episodes] if max_episodes else episodes

    for episode_idx, episode_df in enumerate(tqdm(episodes_to_run, desc="Episodes", leave=False)):
        try:
            executed, expected = simulator.execute_episode(episode_df, max_steps=max_steps_per_episode)
            if len(executed) > 0 and len(expected) > 0:
                all_executed.append(executed)
                all_expected.append(expected)
            else:
                print(f"\nWarning: Episode {episode_idx} returned empty arrays")
        except Exception as e:
            print(f"\nError executing episode {episode_idx}: {e}")
            import traceback
            traceback.print_exc()
            continue

    # Concatenate all episodes
    print(f"\nDEBUG: Before concatenation - all_executed list has {len(all_executed)} items, all_expected list has {len(all_expected)} items")
    if len(all_executed) > 0:
        print(f"DEBUG: First item in all_executed has shape {all_executed[0].shape}")

    if len(all_executed) == 0 or len(all_expected) == 0:
        print(f"\nError: No valid episodes executed! all_executed={len(all_executed)}, all_expected={len(all_expected)}")
        # Return dummy results
        return {
            'params': params,
            'metrics': {'mse_weighted': float('nan'), 'n_samples': 0},
            'executed_actions': np.array([]),
            'expected_actions': np.array([]),
        }

    all_executed = np.concatenate(all_executed, axis=0)
    all_expected = np.concatenate(all_expected, axis=0)

    # Compute metrics
    metrics = compute_metrics(all_executed, all_expected)

    # Add stats
    metrics['avg_inference_time'] = float(np.mean(simulator.inference_times)) if simulator.inference_times else 0.0
    metrics['chunk_swaps'] = simulator.chunk_swaps
    metrics['n_samples'] = len(all_executed)

    return {
        'params': params,
        'metrics': metrics,
        'executed_actions': all_executed,
        'expected_actions': all_expected,
    }


def create_comparison_plot(results: List[Dict], output_path: str, mpc_baseline: Dict = None):
    """Create a plot comparing different parameter configurations with MPC baseline."""
    # Extract key metrics
    configs = []
    mse_weighted = []
    mse_xyz = []
    mse_gripper = []

    for result in results:
        params = result['params']
        metrics = result['metrics']

        # Create config label
        label = (f"pah={params['prefix_attention_horizon']}, "
                f"w={params['max_guidance_weight']:.1f}, "
                f"sched={params['prefix_attention_schedule'][:3]}")

        configs.append(label)
        mse_weighted.append(metrics['mse_weighted'])

        # Compute MSE for xyz
        mse_xyz_val = (metrics['mse_x'] + metrics['mse_y'] + metrics['mse_z']) / 3
        mse_xyz.append(mse_xyz_val)

        mse_gripper.append(metrics['mse_gripper'])

    # Get MPC baseline values
    mpc_mse_weighted = None
    mpc_mse_xyz = None
    mpc_mse_gripper = None
    if mpc_baseline is not None:
        mpc_metrics = mpc_baseline['metrics']
        mpc_mse_weighted = mpc_metrics.get('mse_weighted')
        if 'mse_x' in mpc_metrics and 'mse_y' in mpc_metrics and 'mse_z' in mpc_metrics:
            mpc_mse_xyz = (mpc_metrics['mse_x'] + mpc_metrics['mse_y'] + mpc_metrics['mse_z']) / 3
        mpc_mse_gripper = mpc_metrics.get('mse_gripper')

    # Create bar plot
    fig, axes = plt.subplots(3, 1, figsize=(14, 12))
    x = np.arange(len(configs))
    width = 0.6

    # Weighted MSE
    bars_weighted = axes[0].bar(x, mse_weighted, width, color='steelblue', label='RTC')
    if mpc_mse_weighted is not None:
        axes[0].axhline(y=mpc_mse_weighted, color='red', linestyle='--', linewidth=2, label=f'MPC Baseline ({mpc_mse_weighted:.6f})')
        # Color bars below baseline green, above red
        for i, bar in enumerate(bars_weighted):
            if mse_weighted[i] < mpc_mse_weighted:
                bar.set_color('green')
    axes[0].set_ylabel('MSE (Weighted)', fontsize=12)
    axes[0].set_title('Weighted MSE (X, Y, Z, Yaw, Gripper) - Green = Better than MPC', fontsize=14, fontweight='bold')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(configs, rotation=45, ha='right', fontsize=8)
    axes[0].grid(True, alpha=0.3, axis='y')
    axes[0].legend()

    # XYZ MSE
    bars_xyz = axes[1].bar(x, mse_xyz, width, color='steelblue', label='RTC')
    if mpc_mse_xyz is not None:
        axes[1].axhline(y=mpc_mse_xyz, color='red', linestyle='--', linewidth=2, label=f'MPC Baseline ({mpc_mse_xyz:.6f})')
        for i, bar in enumerate(bars_xyz):
            if mse_xyz[i] < mpc_mse_xyz:
                bar.set_color('green')
    axes[1].set_ylabel('MSE (XYZ)', fontsize=12)
    axes[1].set_title('Average MSE for X, Y, Z', fontsize=14, fontweight='bold')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(configs, rotation=45, ha='right', fontsize=8)
    axes[1].grid(True, alpha=0.3, axis='y')
    axes[1].legend()

    # Gripper MSE
    bars_gripper = axes[2].bar(x, mse_gripper, width, color='steelblue', label='RTC')
    if mpc_mse_gripper is not None:
        axes[2].axhline(y=mpc_mse_gripper, color='red', linestyle='--', linewidth=2, label=f'MPC Baseline ({mpc_mse_gripper:.6f})')
        for i, bar in enumerate(bars_gripper):
            if mse_gripper[i] < mpc_mse_gripper:
                bar.set_color('green')
    axes[2].set_ylabel('MSE (Gripper)', fontsize=12)
    axes[2].set_title('Gripper MSE', fontsize=14, fontweight='bold')
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(configs, rotation=45, ha='right', fontsize=8)
    axes[2].grid(True, alpha=0.3, axis='y')
    axes[2].legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Comparison plot saved to: {output_path}")
    plt.close(fig)


def create_detailed_plot(result: Dict, output_path: str, config_name: str):
    """Create detailed scatter plots for a single configuration."""
    executed = result['executed_actions']
    expected = result['expected_actions']
    metrics = result['metrics']

    action_labels = ['X', 'Y', 'Z', 'Yaw', 'Dim 4', 'Dim 5', 'Gripper']

    fig, axes = plt.subplots(4, 2, figsize=(16, 16))
    axes = axes.flatten()

    for dim in range(7):
        ax = axes[dim]

        exec_dim = executed[:, dim]
        exp_dim = expected[:, dim]

        # Scatter plot
        ax.scatter(exp_dim, exec_dim, alpha=0.5, s=10)

        # Diagonal line (perfect prediction)
        min_val = min(exp_dim.min(), exec_dim.min())
        max_val = max(exp_dim.max(), exec_dim.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect')

        # Get metrics
        dim_key = action_labels[dim].lower().replace(" ", "")
        mse = metrics[f'mse_{dim_key}']
        mae = metrics[f'mae_{dim_key}']

        ax.set_xlabel(f'Expected {action_labels[dim]}', fontsize=12)
        ax.set_ylabel(f'Executed {action_labels[dim]}', fontsize=12)
        ax.set_title(f'{action_labels[dim]} - MSE: {mse:.6f}, MAE: {mae:.6f}', fontsize=10)
        ax.legend()
        ax.grid(True, alpha=0.3)

    axes[-1].remove()

    plt.suptitle(f'RTC Executed vs Expected Actions\n{config_name}', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Detailed plot saved to: {output_path}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Grid search for RTC parameters using training data",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="/home/javier/Downloads/poop/gate_nav",
        help="Directory containing parquet training data files"
    )
    parser.add_argument(
        "--policy-host",
        type=str,
        default="moraband",
        help='Policy server hostname'
    )
    parser.add_argument(
        "--policy-port",
        type=int,
        default=8000,
        help="Policy server port"
    )
    parser.add_argument(
        "--task",
        type=str,
        default="penguin_grasp_blue",
        choices=list(TASKS.keys()),
        help="Task name"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="logs/rtc_tuning_results",
        help="Directory to save results"
    )
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=5,
        help="Maximum episodes to test per configuration"
    )
    parser.add_argument(
        "--max-steps-per-episode",
        type=int,
        default=100,
        help="Maximum steps per episode"
    )
    # Server-fixed parameters (must match server configuration)
    parser.add_argument(
        "--server-inference-delay",
        type=int,
        default=8,
        help="Server's inference_delay (FIXED at server, must match)"
    )
    parser.add_argument(
        "--server-execute-horizon",
        type=int,
        default=8,
        help="Server's execute_horizon (FIXED at server, must match)"
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=25,
        help="Action chunk horizon (must match server's action_horizon)"
    )
    parser.add_argument(
        "--openloop-host",
        type=str,
        default="manaan",
        help="Open-loop policy server hostname for MPC baseline"
    )
    parser.add_argument(
        "--openloop-port",
        type=int,
        default=8000,
        help="Open-loop policy server port"
    )

    args = parser.parse_args()

    # Create output directory
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("RTC Parameter Tuning - Grid Search")
    print("=" * 80)
    print(f"Data directory: {args.data_dir}")
    print(f"Policy server: {args.policy_host}:{args.policy_port}")
    print(f"Task: {args.task}")
    print(f"Output directory: {output_path.resolve()}")
    print(f"\nServer configuration (FIXED):")
    print(f"  inference_delay: {args.server_inference_delay}")
    print(f"  execute_horizon: {args.server_execute_horizon}")
    print(f"  horizon: {args.horizon}")
    print("\nTuning RTC guidance parameters...")
    print("=" * 80)

    # Load episodes
    print("\nLoading training data...")
    episodes = load_parquet_files(args.data_dir)

    if len(episodes) == 0:
        print("ERROR: No episodes loaded!")
        sys.exit(1)

    print(f"Loaded {len(episodes)} episodes")

    # Connect to RTC policy server (moraband)
    print(f"\nConnecting to RTC policy server ({args.policy_host})...")
    policy_host = resolve_policy_host(args.policy_host)
    try:
        rtc_client = websocket_client_policy.WebsocketClientPolicy(
            host=policy_host,
            port=args.policy_port
        )
        print(f"✓ Connected to RTC server: {policy_host}:{args.policy_port}")
    except Exception as e:
        print(f"ERROR: Could not connect to RTC policy server: {e}")
        sys.exit(1)

    # Connect to Open-Loop policy server (manaan) for MPC baseline
    print(f"\nConnecting to Open-Loop policy server ({args.openloop_host})...")
    openloop_host = resolve_policy_host(args.openloop_host)
    try:
        openloop_client = websocket_client_policy.WebsocketClientPolicy(
            host=openloop_host,
            port=args.openloop_port
        )
        print(f"✓ Connected to Open-Loop server: {openloop_host}:{args.openloop_port}")
    except Exception as e:
        print(f"ERROR: Could not connect to Open-Loop policy server: {e}")
        sys.exit(1)

    # Define parameter grid for TUNABLE parameters only
    # Server parameters are fixed and passed as constants
    #
    # Analysis from previous run:
    # - MPC baseline: mse_weighted = 0.00209
    # - Best RTC (pah=8, linear, w=3.0): mse_weighted = 0.00883 (4.2x worse)
    # - pah=8 was optimal, higher pah hurt gripper prediction badly
    # - Lower guidance weights (3.0) worked best - try even lower
    # - Linear schedule outperformed exp at optimal pah
    #
    param_grid = {
        # Server-fixed (passed as constants to simulator)
        'server_inference_delay': [args.server_inference_delay],
        'server_execute_horizon': [args.server_execute_horizon],
        'horizon': [args.horizon],

        # Tunable RTC guidance parameters (sent to server)
        # Focus on pah around 8 with finer resolution + try lower values
        'prefix_attention_horizon': [4, 6, 7, 8, 9],
        # Linear was best, also try zeros (no guidance after prefix)
        'prefix_attention_schedule': ['linear', 'zeros'],
        # Try much lower guidance weights - 3.0 was best, go lower
        'max_guidance_weight': [0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
        'num_denoise_steps': [5],  # Keep fixed for now

        # Client execution control
        'prefetch_margin': [4],  # Reduced from 8 to ensure observation changes before prefetch
    }

    # Generate all combinations
    keys = param_grid.keys()
    values = param_grid.values()
    param_combinations = [dict(zip(keys, v)) for v in product(*values)]

    print(f"\n✓ Generated {len(param_combinations)} parameter combinations")

    task_prompt = TASKS[args.task]

    # Run MPC baseline first
    print("\n" + "=" * 80)
    print("Running MPC Baseline (query every step, take first action)...")
    print("=" * 80)

    mpc_result = run_mpc_baseline(
        episodes=episodes,
        client=openloop_client,
        task_prompt=task_prompt,
        horizon=args.horizon,
        num_denoise_steps=5,
        max_episodes=args.max_episodes,
        max_steps_per_episode=args.max_steps_per_episode,
    )

    mpc_metrics = mpc_result['metrics']
    print(f"\nMPC Baseline Results:")
    print(f"  MSE (weighted): {mpc_metrics['mse_weighted']:.6f}")
    print(f"  MSE (x,y,z): {mpc_metrics.get('mse_x', float('nan')):.6f}, {mpc_metrics.get('mse_y', float('nan')):.6f}, {mpc_metrics.get('mse_z', float('nan')):.6f}")
    print(f"  MSE (gripper): {mpc_metrics.get('mse_gripper', float('nan')):.6f}")
    print(f"  Total queries: {mpc_metrics['total_queries']}")
    print(f"  Avg inference time: {mpc_metrics['avg_inference_time']:.3f}s")

    # Run RTC grid search
    print("\n" + "=" * 80)
    print("Running RTC Grid Search...")
    print("=" * 80)

    results = []

    for i, params in enumerate(param_combinations):
        print(f"\n[{i+1}/{len(param_combinations)}] Testing configuration:")
        print(f"  prefix_attention_horizon: {params['prefix_attention_horizon']}")
        print(f"  max_guidance_weight: {params['max_guidance_weight']}")
        print(f"  prefix_attention_schedule: {params['prefix_attention_schedule']}")

        try:
            result = run_parameter_configuration(
                episodes=episodes,
                client=rtc_client,
                task_prompt=task_prompt,
                params=params,
                max_episodes=args.max_episodes,
                max_steps_per_episode=args.max_steps_per_episode,
            )
            results.append(result)

            # Print key metrics
            metrics = result['metrics']
            print(f"  ✓ MSE (weighted): {metrics['mse_weighted']:.6f}")
            print(f"  ✓ MSE (x,y,z): {metrics['mse_x']:.6f}, {metrics['mse_y']:.6f}, {metrics['mse_z']:.6f}")
            print(f"  ✓ MSE (gripper): {metrics['mse_gripper']:.6f}")
            print(f"  ✓ Avg inference time: {metrics['avg_inference_time']:.3f}s")

        except Exception as e:
            print(f"  ✗ Error: {e}")
            import traceback
            traceback.print_exc()
            continue

    if len(results) == 0:
        print("\nERROR: No valid results!")
        sys.exit(1)

    # Save results
    print("\n" + "=" * 80)
    print("Saving results...")
    print("=" * 80)

    # Save JSON summary (includes MPC baseline)
    summary = {
        'mpc_baseline': {
            'params': {
                'method': 'MPC',
                'horizon': args.horizon,
                'description': 'Query every step, take first action',
            },
            'metrics': mpc_metrics,
        },
        'rtc_configs': []
    }
    for result in results:
        summary['rtc_configs'].append({
            'params': result['params'],
            'metrics': result['metrics'],
        })

    json_path = output_path / "results_summary.json"
    with open(json_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"✓ Results summary saved to: {json_path}")

    # Create comparison plot (with MPC baseline)
    comparison_plot_path = output_path / "parameter_comparison.png"
    create_comparison_plot(results, str(comparison_plot_path), mpc_baseline=mpc_result)

    # Create detailed plots for top 3 configurations
    sorted_results = sorted(results, key=lambda r: r['metrics']['mse_weighted'])

    print("\n" + "=" * 80)
    print("MPC BASELINE vs RTC COMPARISON")
    print("=" * 80)

    print(f"\nMPC Baseline (query every step, take first action):")
    print(f"  MSE (weighted): {mpc_metrics['mse_weighted']:.6f}")

    print("\n" + "=" * 80)
    print("Top 5 RTC configurations by weighted MSE:")
    print("=" * 80)

    configs_better_than_mpc = 0
    for i, result in enumerate(sorted_results[:5]):
        params = result['params']
        metrics = result['metrics']

        # Compare to MPC baseline
        improvement = ((mpc_metrics['mse_weighted'] - metrics['mse_weighted']) / mpc_metrics['mse_weighted']) * 100
        better_than_mpc = metrics['mse_weighted'] < mpc_metrics['mse_weighted']
        if better_than_mpc:
            configs_better_than_mpc += 1

        status = "BETTER than MPC" if better_than_mpc else "WORSE than MPC"
        print(f"\n{i+1}. MSE (weighted): {metrics['mse_weighted']:.6f} [{status}, {improvement:+.1f}%]")
        print(f"   Parameters:")
        print(f"     prefix_attention_horizon: {params['prefix_attention_horizon']}")
        print(f"     max_guidance_weight: {params['max_guidance_weight']}")
        print(f"     prefix_attention_schedule: {params['prefix_attention_schedule']}")
        print(f"   Metrics:")
        print(f"     MSE (x,y,z): {metrics['mse_x']:.6f}, {metrics['mse_y']:.6f}, {metrics['mse_z']:.6f}")
        print(f"     MSE (yaw): {metrics['mse_yaw']:.6f}")
        print(f"     MSE (gripper): {metrics['mse_gripper']:.6f}")
        print(f"     Avg inference time: {metrics['avg_inference_time']:.3f}s")

        # Create detailed plot
        if i < 3:
            config_name = (f"Config {i+1}: pah={params['prefix_attention_horizon']}, "
                         f"w={params['max_guidance_weight']}, "
                         f"sched={params['prefix_attention_schedule']}")
            detailed_plot_path = output_path / f"detailed_config_{i+1}.png"
            create_detailed_plot(result, str(detailed_plot_path), config_name)

    # Overall summary
    total_better = sum(1 for r in results if r['metrics']['mse_weighted'] < mpc_metrics['mse_weighted'])
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"MPC Baseline MSE (weighted): {mpc_metrics['mse_weighted']:.6f}")
    print(f"Best RTC MSE (weighted):     {sorted_results[0]['metrics']['mse_weighted']:.6f}")
    print(f"\nRTC configs better than MPC: {total_better}/{len(results)}")
    if total_better > 0:
        best_improvement = ((mpc_metrics['mse_weighted'] - sorted_results[0]['metrics']['mse_weighted']) / mpc_metrics['mse_weighted']) * 100
        print(f"Best improvement over MPC:   {best_improvement:+.1f}%")
    print(f"\nResults saved to: {output_path.resolve()}")
    print("=" * 80)


if __name__ == "__main__":
    main()
