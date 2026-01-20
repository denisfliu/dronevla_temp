#!/usr/bin/env python3
"""
Script to compare expected (training data) vs predicted (policy) actions.
Loads parquet files, feeds states to the policy server, and plots the comparison.
"""

import sys
from pathlib import Path

# Add the repository root to Python path so we can import openpi_client
repo_root = Path(__file__).parent.parent.resolve()
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import numpy as np
import pandas as pd
import matplotlib
# Use non-interactive backend by default for reliable plot saving
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import glob
from tqdm import tqdm
import argparse
import cv2

# Import policy client
from openpi_client import websocket_client_policy, image_tools

# Import hostname resolver
try:
    from policy_nodes.common import resolve_policy_host
except Exception:
    def resolve_policy_host(host: str) -> str:
        return host  # Fallback if import fails

# Task definition (from common.py)
TASKS = {
    "penguin_grasp_blue": "grab the stuffed animal and put it in the blue bucket",
    "chip_grasp": "grab the chip bag and put it in the blue bucket",
}

def load_parquet_files(data_dir: str):
    """Load all parquet files from the specified directory."""
    parquet_files = glob.glob(f"{data_dir}/**/*.parquet", recursive=True)
    print(f"Found {len(parquet_files)} parquet files")
    
    episodes = []
    for pq_file in sorted(parquet_files):
        try:
            df = pd.read_parquet(pq_file)
            episodes.append(df)
        except Exception as e:
            print(f"Warning: Could not load {pq_file}: {e}")
    
    return episodes

def decode_image_from_parquet(image_dict):
    """Decode image from parquet dictionary format.
    
    Args:
        image_dict: Dictionary with 'bytes' and 'path' keys
        
    Returns:
        numpy array of decoded image in BGR format
    """
    if isinstance(image_dict, dict) and 'bytes' in image_dict:
        img_bytes = image_dict['bytes']
        if img_bytes is not None:
            img_array = np.frombuffer(img_bytes, dtype=np.uint8)
            img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
            return img
    # If already a numpy array, return as-is
    elif isinstance(image_dict, np.ndarray):
        return image_dict
    
    raise ValueError(f"Could not decode image from type {type(image_dict)}")

def prepare_observation(row, task_prompt: str):
    """Prepare observation dictionary from a parquet row."""
    # State is already in the correct format
    state = row['state']
    
    # Decode images from parquet format (they're stored as compressed bytes)
    front_image = decode_image_from_parquet(row['image'])
    wrist_image = decode_image_from_parquet(row['wrist_image'])
    third_pov = decode_image_from_parquet(row['3pov_1'])
    
    # Resize and convert images using image_tools
    front_resized = image_tools.convert_to_uint8(
        image_tools.resize_with_pad(front_image, 256, 256)
    )
    wrist_resized = image_tools.convert_to_uint8(
        image_tools.resize_with_pad(wrist_image, 256, 256)
    )
    
    # Third person view - resize to 256x256
    if third_pov.shape[:2] != (256, 256):
        third_pov_resized = cv2.resize(third_pov, (256, 256))
    else:
        third_pov_resized = third_pov
    
    obs_dict = {
        "observation/state": state.astype(np.float32),
        "observation/image": front_resized,
        "observation/wrist_image": wrist_resized,
        "observation/3pov_1": third_pov_resized,
        "prompt": task_prompt
    }
    
    return obs_dict

def collect_predictions(episodes, client, task_prompt: str, max_samples: int = None, sample_strategy: str = 'sequential'):
    """
    Collect predictions from the policy for all timesteps in episodes.

    Args:
        episodes: List of DataFrames with parquet data
        client: Policy client instance
        task_prompt: Task description string
        max_samples: Maximum number of samples to process (None = all)
        sample_strategy: 'sequential' (default), 'random', or 'stratified'

    Returns:
        expected_actions: Array of expected actions from training data
        predicted_actions: Array of predicted actions from policy
        states: Array of states used for predictions
    """
    expected_actions = []
    predicted_actions = []
    states = []

    # Calculate total samples and create index list
    total_samples = sum(len(ep) for ep in episodes)

    # Build list of (episode_idx, row_idx) tuples
    sample_indices = []
    for episode_idx, episode_df in enumerate(episodes):
        for row_idx in range(len(episode_df)):
            sample_indices.append((episode_idx, row_idx))

    # Apply sampling strategy
    if max_samples is not None and max_samples < len(sample_indices):
        if sample_strategy == 'random':
            # Randomly select starting points, then take sequential samples
            import random
            random.seed(42)  # For reproducibility

            # Calculate how many sequences we can fit
            # If we have episodes of varying lengths, we need to be careful
            sample_indices = []
            remaining_samples = max_samples

            # Shuffle episodes to randomize which ones we sample from
            episode_order = list(range(len(episodes)))
            random.shuffle(episode_order)

            for episode_idx in episode_order:
                if remaining_samples <= 0:
                    break

                episode_df = episodes[episode_idx]
                episode_len = len(episode_df)

                # Decide how many samples to take from this episode
                samples_from_episode = min(remaining_samples, episode_len)

                # Random starting point in episode (ensure we can take consecutive samples)
                max_start = max(0, episode_len - samples_from_episode)
                start_idx = random.randint(0, max_start) if max_start > 0 else 0

                # Take consecutive samples starting from random point
                for i in range(samples_from_episode):
                    sample_indices.append((episode_idx, start_idx + i))

                remaining_samples -= samples_from_episode

            print(f"Random sequential sampling: {len(sample_indices)} consecutive samples from random episode segments")
        elif sample_strategy == 'stratified':
            # Sample evenly from each episode, maintaining sequential ordering
            samples_per_episode = max_samples // len(episodes)
            remainder = max_samples % len(episodes)
            sample_indices = []
            for episode_idx, episode_df in enumerate(episodes):
                ep_samples = samples_per_episode + (1 if episode_idx < remainder else 0)
                ep_samples = min(ep_samples, len(episode_df))
                # Take consecutive samples from evenly spaced starting points
                step = len(episode_df) / ep_samples if ep_samples > 0 else 0
                for i in range(ep_samples):
                    start_idx = int(i * step)
                    sample_indices.append((episode_idx, start_idx))
            print(f"Stratified sampling: {len(sample_indices)} samples evenly spaced across {len(episodes)} episodes")
        else:  # sequential
            sample_indices = sample_indices[:max_samples]
            print(f"Sequential sampling: {max_samples} samples from {total_samples} total")
    else:
        print(f"Processing all {total_samples} samples...")

    # Process samples
    with tqdm(total=len(sample_indices)) as pbar:
        for episode_idx, row_idx in sample_indices:
            try:
                episode_df = episodes[episode_idx]
                row = episode_df.iloc[row_idx]

                # Prepare observation
                obs_dict = prepare_observation(row, task_prompt)

                # Get policy prediction
                result = client.infer(obs_dict)
                predicted_action = result["actions"][0]  # First action in horizon

                # Get expected action from training data
                expected_action = row['actions']

                # Get state
                state = row['state']

                # Store results
                expected_actions.append(expected_action)
                predicted_actions.append(predicted_action)
                states.append(state)

                pbar.update(1)

            except Exception as e:
                print(f"\nWarning: Error processing episode {episode_idx}, row {row_idx}: {e}")
                continue
    
    expected_actions = np.array(expected_actions)
    predicted_actions = np.array(predicted_actions)
    states = np.array(states)
    
    print(f"\nCollected {len(expected_actions)} samples")
    print(f"Expected actions shape: {expected_actions.shape}")
    print(f"Predicted actions shape: {predicted_actions.shape}")
    print(f"States shape: {states.shape}")
    
    return expected_actions, predicted_actions, states

def plot_comparison(expected_actions, predicted_actions, save_path: str = None, show_interactive: bool = False):
    """
    Create subplots comparing expected vs predicted actions for each dimension.
    
    Args:
        expected_actions: Array of shape (N, 7) with expected actions
        predicted_actions: Array of shape (N, 7) with predicted actions
        save_path: Optional path to save the figure
        show_interactive: Whether to display plot interactively (default: False)
    """
    action_dims = 7
    action_labels = ['X', 'Y', 'Z', 'Yaw', 'Dim 4', 'Dim 5', 'Gripper']
    
    # Create figure with subplots
    fig, axes = plt.subplots(4, 2, figsize=(16, 16))
    axes = axes.flatten()
    
    for dim in range(action_dims):
        ax = axes[dim]
        
        # Get data for this dimension
        expected = expected_actions[:, dim]
        predicted = predicted_actions[:, dim]
        
        # Scatter plot
        ax.scatter(expected, predicted, alpha=0.5, s=10)
        
        # Add diagonal line (perfect prediction)
        min_val = min(expected.min(), predicted.min())
        max_val = max(expected.max(), predicted.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect prediction')
        
        # Calculate metrics
        mse = np.mean((expected - predicted) ** 2)
        mae = np.mean(np.abs(expected - predicted))
        correlation = np.corrcoef(expected, predicted)[0, 1]
        
        # Set labels and title
        ax.set_xlabel(f'Expected {action_labels[dim]}', fontsize=12)
        ax.set_ylabel(f'Predicted {action_labels[dim]}', fontsize=12)
        ax.set_title(f'{action_labels[dim]} - MSE: {mse:.4f}, MAE: {mae:.4f}, Corr: {correlation:.3f}', fontsize=10)
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # Remove the last subplot (we have 7 dimensions, 8 subplots)
    axes[-1].remove()
    
    plt.suptitle('Expected vs Predicted Actions', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Scatter plot saved to: {save_path}")
    
    if show_interactive:
        plt.show()
    else:
        plt.close(fig)

def plot_time_series(expected_actions, predicted_actions, max_timesteps: int = 500, save_path: str = None, show_interactive: bool = False):
    """
    Create time-series plots showing expected vs predicted over time.
    
    Args:
        expected_actions: Array of shape (N, 7) with expected actions
        predicted_actions: Array of shape (N, 7) with predicted actions
        max_timesteps: Maximum number of timesteps to plot
        save_path: Optional path to save the figure
        show_interactive: Whether to display plot interactively (default: False)
    """
    action_dims = 7
    action_labels = ['X', 'Y', 'Z', 'Yaw', 'Dim 4', 'Dim 5', 'Gripper']
    
    # Limit number of samples for clarity
    n_samples = min(len(expected_actions), max_timesteps)
    timesteps = np.arange(n_samples)
    
    # Create figure with subplots
    fig, axes = plt.subplots(4, 2, figsize=(16, 16))
    axes = axes.flatten()
    
    for dim in range(action_dims):
        ax = axes[dim]
        
        # Get data for this dimension
        expected = expected_actions[:n_samples, dim]
        predicted = predicted_actions[:n_samples, dim]
        
        # Plot time series
        ax.plot(timesteps, expected, label='Expected', alpha=0.7, linewidth=1.5)
        ax.plot(timesteps, predicted, label='Predicted', alpha=0.7, linewidth=1.5)
        
        # Calculate metrics
        mse = np.mean((expected - predicted) ** 2)
        mae = np.mean(np.abs(expected - predicted))
        
        # Set labels and title
        ax.set_xlabel('Timestep', fontsize=12)
        ax.set_ylabel(f'{action_labels[dim]}', fontsize=12)
        ax.set_title(f'{action_labels[dim]} - MSE: {mse:.4f}, MAE: {mae:.4f}', fontsize=10)
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # Remove the last subplot
    axes[-1].remove()
    
    plt.suptitle('Expected vs Predicted Actions Over Time', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Time series plot saved to: {save_path}")
    
    if show_interactive:
        plt.show()
    else:
        plt.close(fig)

def plot_state_vs_action(states, predicted_actions, save_path: str = None, show_interactive: bool = False):
    """
    Create subplots comparing state values to predicted actions for each dimension.
    
    This shows how the policy's predictions relate to the current state.
    For example: how does current X position relate to predicted X action?
    
    Args:
        states: Array of shape (N, 7) with state observations
        predicted_actions: Array of shape (N, 7) with predicted actions
        save_path: Optional path to save the figure
        show_interactive: Whether to display plot interactively (default: False)
    """
    action_dims = 7
    dimension_labels = ['X', 'Y', 'Z', 'Yaw', 'Dim 4', 'Dim 5', 'Gripper']
    
    # Create figure with subplots
    fig, axes = plt.subplots(4, 2, figsize=(16, 16))
    axes = axes.flatten()
    
    for dim in range(action_dims):
        ax = axes[dim]
        
        # Get data for this dimension
        state_dim = states[:, dim]
        action_dim = predicted_actions[:, dim]
        
        # Scatter plot: state value vs predicted action
        ax.scatter(state_dim, action_dim, alpha=0.5, s=10, c='purple')
        
        # Calculate metrics (with error handling for zero variance)
        try:
            # Check for zero variance
            if np.std(state_dim) < 1e-10 or np.std(action_dim) < 1e-10:
                correlation = 0.0
                correlation_str = "N/A (zero variance)"
            else:
                correlation = np.corrcoef(state_dim, action_dim)[0, 1]
                if np.isnan(correlation):
                    correlation_str = "N/A"
                else:
                    correlation_str = f"{correlation:.3f}"
        except Exception:
            correlation_str = "N/A"
        
        # Linear fit to show trend (with error handling)
        fit_label = None
        try:
            if len(state_dim) > 1 and np.std(state_dim) > 1e-10:
                # Remove any NaN or Inf values
                valid_mask = np.isfinite(state_dim) & np.isfinite(action_dim)
                if np.sum(valid_mask) > 1:
                    state_valid = state_dim[valid_mask]
                    action_valid = action_dim[valid_mask]
                    
                    z = np.polyfit(state_valid, action_valid, 1)
                    p = np.poly1d(z)
                    state_sorted = np.sort(state_valid)
                    ax.plot(state_sorted, p(state_sorted), "r--", linewidth=2, 
                           label=f'Linear fit (slope={z[0]:.3f})')
                    fit_label = True
        except Exception as e:
            # If polyfit fails, just skip the linear fit
            pass
        
        # Set labels and title
        ax.set_xlabel(f'State {dimension_labels[dim]}', fontsize=12)
        ax.set_ylabel(f'Predicted Action {dimension_labels[dim]}', fontsize=12)
        ax.set_title(f'{dimension_labels[dim]} - Correlation: {correlation_str}', fontsize=10)
        if fit_label:
            ax.legend()
        ax.grid(True, alpha=0.3)
    
    # Remove the last subplot (we have 7 dimensions, 8 subplots)
    axes[-1].remove()
    
    plt.suptitle('State vs Predicted Action (Policy Behavior)', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ State vs Action plot saved to: {save_path}")
    
    if show_interactive:
        plt.show()
    else:
        plt.close(fig)

def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description="Compare expected vs predicted actions from policy server",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="/home/javier/Downloads/poop/penguin_new",
        help="Directory containing parquet training data files"
    )
    parser.add_argument(
        "--policy-host",
        type=str,
        default="moraband",
        help='Policy server hostname (shorthand: "moraband" or "manaan", or full hostname)'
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
        help="Task name for prompt"
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=200,
        help="Maximum number of samples to process (0 or negative for all)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="logs",
        help="Directory to save output plots"
    )
    parser.add_argument(
        "--max-timesteps-plot",
        type=int,
        default=500,
        help="Maximum timesteps to show in time series plot"
    )
    parser.add_argument(
        "--show-plots",
        action="store_true",
        default=False,
        help="Display plots interactively (default: just save to files)"
    )
    parser.add_argument(
        "--sample-strategy",
        type=str,
        choices=["sequential", "random", "stratified"],
        default="stratified",
        help="Sample selection strategy: sequential (first N), random (random N), or stratified (evenly across episodes)"
    )

    args = parser.parse_args()
    
    # Configuration
    DATA_DIR = args.data_dir
    POLICY_HOST = resolve_policy_host(args.policy_host)
    POLICY_PORT = args.policy_port
    TASK_PROMPT = TASKS[args.task]
    MAX_SAMPLES = args.max_samples if args.max_samples > 0 else None
    OUTPUT_DIR = args.output_dir

    # Ensure output directory exists
    output_path = Path(OUTPUT_DIR)
    output_path.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Policy Prediction Comparison Script")
    print("=" * 60)
    print(f"Data directory: {DATA_DIR}")
    print(f"Policy server: {POLICY_HOST}:{POLICY_PORT}")
    print(f"Task prompt: {TASK_PROMPT}")
    print(f"Max samples: {MAX_SAMPLES if MAX_SAMPLES else 'All'}")
    print(f"Output directory: {output_path.resolve()}")
    print("=" * 60)
    
    # Load episodes
    print("\nLoading parquet files...")
    episodes = load_parquet_files(DATA_DIR)
    
    if len(episodes) == 0:
        print("ERROR: No episodes loaded!")
        sys.exit(1)
    
    print(f"Loaded {len(episodes)} episodes")
    
    # Connect to policy server
    print(f"\nConnecting to policy server at {POLICY_HOST}:{POLICY_PORT}...")
    try:
        client = websocket_client_policy.WebsocketClientPolicy(
            host=POLICY_HOST,
            port=POLICY_PORT
        )
        print("Successfully connected to policy server!")
    except Exception as e:
        print(f"ERROR: Could not connect to policy server: {e}")
        sys.exit(1)
    
    # Collect predictions
    print("\nCollecting predictions from policy...")
    expected_actions, predicted_actions, states = collect_predictions(
        episodes, client, TASK_PROMPT, max_samples=MAX_SAMPLES, sample_strategy=args.sample_strategy
    )
    
    if len(expected_actions) == 0:
        print("ERROR: No predictions collected!")
        sys.exit(1)
    
    # Generate plots
    print("\n" + "=" * 60)
    print("Generating plots...")
    print("=" * 60)
    
    scatter_path = f"{OUTPUT_DIR}/policy_comparison_scatter.png"
    plot_comparison(
        expected_actions, predicted_actions,
        save_path=scatter_path,
        show_interactive=args.show_plots
    )
    
    timeseries_path = f"{OUTPUT_DIR}/policy_comparison_timeseries.png"
    plot_time_series(
        expected_actions, predicted_actions,
        max_timesteps=args.max_timesteps_plot,
        save_path=timeseries_path,
        show_interactive=args.show_plots
    )
    
    state_action_path = f"{OUTPUT_DIR}/policy_state_vs_action.png"
    plot_state_vs_action(
        states, predicted_actions,
        save_path=state_action_path,
        show_interactive=args.show_plots
    )
    
    print("\n" + "=" * 60)
    print("Analysis complete!")
    print("=" * 60)

if __name__ == "__main__":
    main()

