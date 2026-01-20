#!/usr/bin/env python3
"""
Visualize RTC trajectory from action logs.

Shows the executed trajectory with kinetix blending patterns:
- OLD actions (during inference) in blue
- NEW actions (after inference) in red
- Cycle boundaries marked

Usage:
    python plot_rtc_trajectory.py logs/rtc2_*.jsonl
    python plot_rtc_trajectory.py logs/rtc2_*.jsonl --output trajectory.png
"""

import sys
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path


def load_rtc_log(log_file):
    """Load RTC action log from JSONL file."""
    actions = []
    inferences = []

    with open(log_file, 'r') as f:
        for line in f:
            entry = json.loads(line)
            if entry.get('event') == 'inference':
                inferences.append(entry)
            elif 'action' in entry:
                actions.append(entry)

    return actions, inferences


def plot_rtc_trajectory(log_file, output_file=None):
    """Plot RTC trajectory with blending visualization."""
    actions, inferences = load_rtc_log(log_file)

    if len(actions) == 0:
        print(f"ERROR: No actions found in {log_file}")
        return

    print(f"Loaded {len(actions)} actions, {len(inferences)} inferences from {log_file}")

    # Extract data
    timestamps = np.array([a['timestamp'] for a in actions])
    action_counts = np.array([a['action_count'] for a in actions])

    # Positions
    current_poses = np.array([a['current_pose'] for a in actions])
    target_poses = np.array([a['target_pose'] for a in actions])
    raw_actions = np.array([a['action'] for a in actions])

    # Extract logged total_delta if available (accumulated within each cycle)
    total_deltas = np.array([a.get('total_delta', [0, 0, 0, 0])[:3] for a in actions])

    # RTC-specific data
    chunk_indices = np.array([a.get('chunk_idx', 0) for a in actions])
    action_sources = [a.get('action_source', 'unknown') for a in actions]
    cycle_counts = np.array([a.get('cycle_count', 0) for a in actions])
    inference_delays = np.array([a.get('inference_delay', 8) for a in actions])

    # Count sources
    n_old = sum(1 for s in action_sources if s == 'OLD')
    n_new = sum(1 for s in action_sources if s == 'NEW')
    n_fallback = sum(1 for s in action_sources if 'fallback' in s.lower())

    # Find cycle boundaries
    cycle_boundaries = []
    for i in range(1, len(cycle_counts)):
        if cycle_counts[i] != cycle_counts[i-1]:
            cycle_boundaries.append(i)

    # Compute reconstructed trajectory: initial_pose + cumsum(deltas)
    initial_pose = current_poses[0, :3].copy()
    cumsum_deltas = np.cumsum(raw_actions[:, :3], axis=0)
    reconstructed_traj = initial_pose + cumsum_deltas

    # Print comparison stats
    traj_error = target_poses[:, :3] - reconstructed_traj
    print(f"\n=== CUMULATIVE DELTA vs TARGET POSE COMPARISON ===")
    print(f"Initial pose: [{initial_pose[0]:.4f}, {initial_pose[1]:.4f}, {initial_pose[2]:.4f}]")
    print(f"Total summed deltas: [{cumsum_deltas[-1, 0]:.4f}, {cumsum_deltas[-1, 1]:.4f}, {cumsum_deltas[-1, 2]:.4f}]")
    print(f"Final reconstructed: [{reconstructed_traj[-1, 0]:.4f}, {reconstructed_traj[-1, 1]:.4f}, {reconstructed_traj[-1, 2]:.4f}]")
    print(f"Final target pose:   [{target_poses[-1, 0]:.4f}, {target_poses[-1, 1]:.4f}, {target_poses[-1, 2]:.4f}]")
    print(f"Final error (target - reconstructed): [{traj_error[-1, 0]:.4f}, {traj_error[-1, 1]:.4f}, {traj_error[-1, 2]:.4f}]")
    print(f"Mean |error|: X={np.mean(np.abs(traj_error[:, 0])):.6f}, Y={np.mean(np.abs(traj_error[:, 1])):.6f}, Z={np.mean(np.abs(traj_error[:, 2])):.6f}")
    print(f"Max |error|:  X={np.max(np.abs(traj_error[:, 0])):.6f}, Y={np.max(np.abs(traj_error[:, 1])):.6f}, Z={np.max(np.abs(traj_error[:, 2])):.6f}")

    # Create figure
    fig = plt.figure(figsize=(18, 18))

    # --- Row 1: Raw actions by source ---
    ax1 = fig.add_subplot(4, 3, 1)
    colors = ['blue' if s == 'OLD' else 'red' if s == 'NEW' else 'orange' for s in action_sources]
    for i in range(len(action_counts) - 1):
        ax1.plot(action_counts[i:i+2], raw_actions[i:i+2, 0], color=colors[i], linewidth=1.5)
    ax1.scatter(action_counts, raw_actions[:, 0], c=colors, s=10, zorder=5)
    for b in cycle_boundaries:
        ax1.axvline(x=action_counts[b], color='gray', linestyle='--', alpha=0.5, linewidth=1)
    ax1.set_xlabel('Action #')
    ax1.set_ylabel('Delta X')
    ax1.set_title('Raw Action X (Blue=OLD, Red=NEW)')
    ax1.grid(True, alpha=0.3)

    ax2 = fig.add_subplot(4, 3, 2)
    for i in range(len(action_counts) - 1):
        ax2.plot(action_counts[i:i+2], raw_actions[i:i+2, 1], color=colors[i], linewidth=1.5)
    ax2.scatter(action_counts, raw_actions[:, 1], c=colors, s=10, zorder=5)
    for b in cycle_boundaries:
        ax2.axvline(x=action_counts[b], color='gray', linestyle='--', alpha=0.5, linewidth=1)
    ax2.set_xlabel('Action #')
    ax2.set_ylabel('Delta Y')
    ax2.set_title('Raw Action Y')
    ax2.grid(True, alpha=0.3)

    ax3 = fig.add_subplot(4, 3, 3)
    for i in range(len(action_counts) - 1):
        ax3.plot(action_counts[i:i+2], raw_actions[i:i+2, 2], color=colors[i], linewidth=1.5)
    ax3.scatter(action_counts, raw_actions[:, 2], c=colors, s=10, zorder=5)
    for b in cycle_boundaries:
        ax3.axvline(x=action_counts[b], color='gray', linestyle='--', alpha=0.5, linewidth=1)
    ax3.set_xlabel('Action #')
    ax3.set_ylabel('Delta Z')
    ax3.set_title('Raw Action Z')
    ax3.grid(True, alpha=0.3)

    # --- Row 2: Target positions ---
    ax4 = fig.add_subplot(4, 3, 4)
    ax4.plot(action_counts, target_poses[:, 0], 'b-', label='Target X', linewidth=1.5)
    ax4.plot(action_counts, current_poses[:, 0], 'b--', label='Current X', alpha=0.5)
    for b in cycle_boundaries:
        ax4.axvline(x=action_counts[b], color='gray', linestyle='--', alpha=0.5, linewidth=1)
    ax4.set_xlabel('Action #')
    ax4.set_ylabel('X Position (m)')
    ax4.set_title('X Position (Target vs Current)')
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    ax5 = fig.add_subplot(4, 3, 5)
    ax5.plot(action_counts, target_poses[:, 1], 'g-', label='Target Y', linewidth=1.5)
    ax5.plot(action_counts, current_poses[:, 1], 'g--', label='Current Y', alpha=0.5)
    for b in cycle_boundaries:
        ax5.axvline(x=action_counts[b], color='gray', linestyle='--', alpha=0.5, linewidth=1)
    ax5.set_xlabel('Action #')
    ax5.set_ylabel('Y Position (m)')
    ax5.set_title('Y Position')
    ax5.legend()
    ax5.grid(True, alpha=0.3)

    ax6 = fig.add_subplot(4, 3, 6)
    ax6.plot(action_counts, target_poses[:, 2], 'r-', label='Target Z', linewidth=1.5)
    ax6.plot(action_counts, current_poses[:, 2], 'r--', label='Current Z', alpha=0.5)
    for b in cycle_boundaries:
        ax6.axvline(x=action_counts[b], color='gray', linestyle='--', alpha=0.5, linewidth=1)
    ax6.set_xlabel('Action #')
    ax6.set_ylabel('Z Position (m)')
    ax6.set_title('Z Position')
    ax6.legend()
    ax6.grid(True, alpha=0.3)

    # --- Row 3: Cycle index, 3D trajectory, Summary ---
    ax7 = fig.add_subplot(4, 3, 7)
    ax7.plot(action_counts, chunk_indices, 'k-', linewidth=1.5, label='Cycle Index')
    ax7.axhline(y=inference_delays[0], color='orange', linestyle='--', label=f'Delay={inference_delays[0]}')
    for b in cycle_boundaries:
        ax7.axvline(x=action_counts[b], color='gray', linestyle='--', alpha=0.5, linewidth=1)
    ax7.set_xlabel('Action #')
    ax7.set_ylabel('Index within Cycle')
    ax7.set_title('Cycle Index (Blending Pattern)')
    ax7.legend()
    ax7.grid(True, alpha=0.3)

    # 3D trajectory
    ax8 = fig.add_subplot(4, 3, 8, projection='3d')
    # Color by source
    for i in range(len(target_poses) - 1):
        ax8.plot(target_poses[i:i+2, 0], target_poses[i:i+2, 1], target_poses[i:i+2, 2],
                 color=colors[i], linewidth=1.5)
    ax8.scatter(target_poses[0, 0], target_poses[0, 1], target_poses[0, 2],
                c='green', s=100, marker='o', label='Start')
    ax8.scatter(target_poses[-1, 0], target_poses[-1, 1], target_poses[-1, 2],
                c='red', s=100, marker='x', label='End')
    ax8.set_xlabel('X (m)')
    ax8.set_ylabel('Y (m)')
    ax8.set_zlabel('Z (m)')
    ax8.set_title('3D Trajectory (Blue=OLD, Red=NEW)')
    ax8.legend()

    # Summary
    ax9 = fig.add_subplot(4, 3, 9)
    ax9.axis('off')

    # Compute stats
    tracking_error = np.linalg.norm(target_poses[:, :3] - current_poses[:, :3], axis=1)
    action_magnitude = np.linalg.norm(raw_actions[:, :3], axis=1)

    summary = f"""
    RTC TRAJECTORY SUMMARY
    ======================

    Log: {Path(log_file).name}
    Total Actions: {len(actions)}
    Duration: {timestamps[-1]:.1f}s
    Cycles: {len(cycle_boundaries) + 1}

    Kinetix Blending:
      OLD actions: {n_old} ({100*n_old/len(actions):.1f}%)
      NEW actions: {n_new} ({100*n_new/len(actions):.1f}%)
      Fallback: {n_fallback}
      Inference delay: {inference_delays[0]} steps

    Action Stats:
      Mean magnitude: {np.mean(action_magnitude):.4f} m
      Max magnitude: {np.max(action_magnitude):.4f} m

    Tracking Error:
      Mean: {np.mean(tracking_error):.4f} m
      Max: {np.max(tracking_error):.4f} m

    Position Range:
      X: [{np.min(target_poses[:, 0]):.2f}, {np.max(target_poses[:, 0]):.2f}] m
      Y: [{np.min(target_poses[:, 1]):.2f}, {np.max(target_poses[:, 1]):.2f}] m
      Z: [{np.min(target_poses[:, 2]):.2f}, {np.max(target_poses[:, 2]):.2f}] m

    Gray lines = Cycle boundaries
    """
    ax9.text(0.05, 0.95, summary, transform=ax9.transAxes, fontsize=9,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.5))

    # --- Row 4: Cumulative deltas vs Target poses comparison ---
    ax10 = fig.add_subplot(4, 3, 10)
    ax10.plot(action_counts, target_poses[:, 0], 'b-', label='Target X', linewidth=2)
    ax10.plot(action_counts, reconstructed_traj[:, 0], 'r--', label='Cumsum X', linewidth=1.5)
    for b in cycle_boundaries:
        ax10.axvline(x=action_counts[b], color='gray', linestyle='--', alpha=0.5, linewidth=1)
    ax10.set_xlabel('Action #')
    ax10.set_ylabel('X Position (m)')
    ax10.set_title('X: Target vs Cumsum(deltas)')
    ax10.legend()
    ax10.grid(True, alpha=0.3)

    ax11 = fig.add_subplot(4, 3, 11)
    ax11.plot(action_counts, target_poses[:, 1], 'g-', label='Target Y', linewidth=2)
    ax11.plot(action_counts, reconstructed_traj[:, 1], 'r--', label='Cumsum Y', linewidth=1.5)
    for b in cycle_boundaries:
        ax11.axvline(x=action_counts[b], color='gray', linestyle='--', alpha=0.5, linewidth=1)
    ax11.set_xlabel('Action #')
    ax11.set_ylabel('Y Position (m)')
    ax11.set_title('Y: Target vs Cumsum(deltas)')
    ax11.legend()
    ax11.grid(True, alpha=0.3)

    ax12 = fig.add_subplot(4, 3, 12)
    ax12.plot(action_counts, target_poses[:, 2], 'm-', label='Target Z', linewidth=2)
    ax12.plot(action_counts, reconstructed_traj[:, 2], 'r--', label='Cumsum Z', linewidth=1.5)
    for b in cycle_boundaries:
        ax12.axvline(x=action_counts[b], color='gray', linestyle='--', alpha=0.5, linewidth=1)
    ax12.set_xlabel('Action #')
    ax12.set_ylabel('Z Position (m)')
    ax12.set_title('Z: Target vs Cumsum(deltas)')
    ax12.legend()
    ax12.grid(True, alpha=0.3)

    plt.suptitle(f'RTC Trajectory: {Path(log_file).name}', fontsize=14, fontweight='bold')
    plt.tight_layout()

    # Save
    if output_file is None:
        output_file = Path(log_file).stem + '_trajectory.png'

    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"Saved: {output_file}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Visualize RTC trajectory from action logs')
    parser.add_argument('log_file', type=str, help='Path to JSONL log file')
    parser.add_argument('--output', '-o', type=str, default=None, help='Output image file')
    args = parser.parse_args()

    plot_rtc_trajectory(args.log_file, args.output)


if __name__ == '__main__':
    main()
