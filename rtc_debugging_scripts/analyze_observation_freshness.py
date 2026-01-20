#!/usr/bin/env python3
"""
Analyze observation freshness logs from policy_node_rtc2.py.

This script loads the observation debug log JSON file and generates
visualizations to help diagnose stale observation issues.

Usage:
    python analyze_observation_freshness.py obs_debug_log_YYYYMMDD_HHMMSS.json

Features:
- Observation age distribution over time
- Timeline showing when observations arrive vs inference
- Freshness flag analysis
- Correlation between stale observations and pose values
- Summary statistics
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_debug_log(filepath: str) -> list:
    """Load observation debug log from JSON file."""
    with open(filepath, 'r') as f:
        return json.load(f)


def analyze_observation_ages(records: list) -> dict:
    """Compute statistics on observation ages."""
    obs_types = ['pose', 'gripper', 'front', 'down', 'third']

    stats = {}
    for obs_type in obs_types:
        key = f'{obs_type}_age_ms'
        ages = [r[key] for r in records if r.get(key, -1) >= 0]
        if ages:
            stats[obs_type] = {
                'mean': np.mean(ages),
                'std': np.std(ages),
                'min': np.min(ages),
                'max': np.max(ages),
                'median': np.median(ages),
                'p95': np.percentile(ages, 95),
                'p99': np.percentile(ages, 99),
                'count': len(ages),
            }
        else:
            stats[obs_type] = None

    # Overall max age stats
    max_ages = [r['max_obs_age_ms'] for r in records if r.get('max_obs_age_ms', -1) >= 0]
    if max_ages:
        stats['max_overall'] = {
            'mean': np.mean(max_ages),
            'std': np.std(max_ages),
            'min': np.min(max_ages),
            'max': np.max(max_ages),
            'median': np.median(max_ages),
            'p95': np.percentile(max_ages, 95),
            'p99': np.percentile(max_ages, 99),
        }

    return stats


def analyze_freshness_flags(records: list) -> dict:
    """Analyze freshness flag patterns."""
    obs_types = ['pose', 'gripper', 'front', 'down', 'third']

    stats = {}
    for obs_type in obs_types:
        key = f'{obs_type}_fresh'
        fresh_flags = [r.get(key, False) for r in records]
        stats[obs_type] = {
            'total': len(fresh_flags),
            'fresh_count': sum(fresh_flags),
            'stale_count': len(fresh_flags) - sum(fresh_flags),
            'fresh_pct': 100 * sum(fresh_flags) / len(fresh_flags) if fresh_flags else 0,
        }

    # All fresh analysis
    all_fresh = [r.get('all_fresh', False) for r in records]
    stats['all_fresh'] = {
        'total': len(all_fresh),
        'count': sum(all_fresh),
        'pct': 100 * sum(all_fresh) / len(all_fresh) if all_fresh else 0,
    }

    return stats


def plot_observation_ages_timeline(records: list, output_path: str = None):
    """Plot observation ages over inference count."""
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

    inference_counts = [r['inference_count'] for r in records]

    # Plot 1: Individual observation ages
    ax1 = axes[0]
    obs_types = ['pose', 'front', 'down', 'third']
    colors = ['blue', 'green', 'orange', 'purple']

    for obs_type, color in zip(obs_types, colors):
        key = f'{obs_type}_age_ms'
        ages = [r.get(key, np.nan) for r in records]
        ax1.plot(inference_counts, ages, label=obs_type, color=color, alpha=0.7, linewidth=1)

    ax1.axhline(y=100, color='red', linestyle='--', alpha=0.5, label='100ms threshold')
    ax1.set_ylabel('Observation Age (ms)')
    ax1.set_title('Observation Ages at Inference Time')
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(bottom=0)

    # Plot 2: Max observation age
    ax2 = axes[1]
    max_ages = [r.get('max_obs_age_ms', np.nan) for r in records]
    ax2.fill_between(inference_counts, 0, max_ages, alpha=0.3, color='red')
    ax2.plot(inference_counts, max_ages, color='red', linewidth=1.5, label='Max obs age')
    ax2.axhline(y=100, color='darkred', linestyle='--', alpha=0.7, label='100ms threshold')
    ax2.set_ylabel('Max Observation Age (ms)')
    ax2.set_title('Maximum Observation Age (Staleness) Over Time')
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(bottom=0)

    # Highlight stale regions
    stale_mask = np.array(max_ages) > 100
    for i, is_stale in enumerate(stale_mask):
        if is_stale and i < len(inference_counts):
            ax2.axvspan(inference_counts[i] - 0.5, inference_counts[i] + 0.5,
                       color='red', alpha=0.2)

    # Plot 3: Freshness flags
    ax3 = axes[2]
    all_fresh = [1 if r.get('all_fresh', False) else 0 for r in records]
    ax3.bar(inference_counts, all_fresh, color='green', alpha=0.7, label='All observations fresh')
    not_fresh = [0 if r.get('all_fresh', True) else 1 for r in records]
    ax3.bar(inference_counts, not_fresh, color='red', alpha=0.7, label='Some observations stale')
    ax3.set_ylabel('Freshness')
    ax3.set_xlabel('Inference Count')
    ax3.set_title('Observation Freshness Flags')
    ax3.legend(loc='upper right')
    ax3.set_ylim(0, 1.2)
    ax3.set_yticks([0, 1])
    ax3.set_yticklabels(['Stale', 'Fresh'])

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved timeline plot to: {output_path}")
    else:
        plt.show()

    plt.close()


def plot_age_distribution(records: list, output_path: str = None):
    """Plot distribution of observation ages."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    obs_types = ['pose', 'front', 'down', 'third']

    for ax, obs_type in zip(axes.flatten(), obs_types):
        key = f'{obs_type}_age_ms'
        ages = [r.get(key, np.nan) for r in records if r.get(key, -1) >= 0]

        if ages:
            ax.hist(ages, bins=50, color='steelblue', edgecolor='black', alpha=0.7)
            ax.axvline(x=np.mean(ages), color='red', linestyle='-', linewidth=2,
                      label=f'Mean: {np.mean(ages):.1f}ms')
            ax.axvline(x=np.median(ages), color='orange', linestyle='--', linewidth=2,
                      label=f'Median: {np.median(ages):.1f}ms')
            ax.axvline(x=100, color='darkred', linestyle=':', linewidth=2,
                      label='100ms threshold')

            # Show percentage above threshold
            pct_stale = 100 * sum(1 for a in ages if a > 100) / len(ages)
            ax.text(0.95, 0.95, f'{pct_stale:.1f}% > 100ms',
                   transform=ax.transAxes, ha='right', va='top',
                   fontsize=10, color='darkred')

            ax.set_xlabel('Age (ms)')
            ax.set_ylabel('Count')
            ax.set_title(f'{obs_type.capitalize()} Observation Age Distribution')
            ax.legend(loc='upper right', fontsize=8)
            ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved distribution plot to: {output_path}")
    else:
        plt.show()

    plt.close()


def plot_pose_vs_staleness(records: list, output_path: str = None):
    """Plot pose trajectory colored by staleness."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    x_vals = [r.get('x') for r in records if r.get('x') is not None]
    y_vals = [r.get('y') for r in records if r.get('y') is not None]
    z_vals = [r.get('z') for r in records if r.get('z') is not None]
    max_ages = [r.get('max_obs_age_ms', 0) for r in records if r.get('x') is not None]

    if not x_vals:
        print("No pose data found in records")
        return

    # XY trajectory colored by staleness
    ax1 = axes[0, 0]
    scatter = ax1.scatter(x_vals, y_vals, c=max_ages, cmap='RdYlGn_r',
                         s=30, alpha=0.7, vmin=0, vmax=200)
    ax1.plot(x_vals, y_vals, 'k-', alpha=0.2, linewidth=0.5)
    ax1.scatter([x_vals[0]], [y_vals[0]], c='blue', s=100, marker='o', label='Start', zorder=5)
    ax1.scatter([x_vals[-1]], [y_vals[-1]], c='red', s=100, marker='x', label='End', zorder=5)
    ax1.set_xlabel('X (m)')
    ax1.set_ylabel('Y (m)')
    ax1.set_title('XY Trajectory (colored by obs staleness)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_aspect('equal')
    plt.colorbar(scatter, ax=ax1, label='Max Obs Age (ms)')

    # XZ trajectory
    ax2 = axes[0, 1]
    scatter2 = ax2.scatter(x_vals, z_vals, c=max_ages, cmap='RdYlGn_r',
                          s=30, alpha=0.7, vmin=0, vmax=200)
    ax2.plot(x_vals, z_vals, 'k-', alpha=0.2, linewidth=0.5)
    ax2.set_xlabel('X (m)')
    ax2.set_ylabel('Z (m)')
    ax2.set_title('XZ Trajectory (colored by obs staleness)')
    ax2.grid(True, alpha=0.3)
    plt.colorbar(scatter2, ax=ax2, label='Max Obs Age (ms)')

    # Staleness over time with position markers
    ax3 = axes[1, 0]
    inference_counts = list(range(len(max_ages)))
    ax3.plot(inference_counts, max_ages, 'b-', linewidth=1, alpha=0.7)
    ax3.fill_between(inference_counts, 0, max_ages, alpha=0.3)
    ax3.axhline(y=100, color='red', linestyle='--', label='100ms threshold')
    ax3.set_xlabel('Inference Count')
    ax3.set_ylabel('Max Obs Age (ms)')
    ax3.set_title('Staleness Over Time')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # Position over time
    ax4 = axes[1, 1]
    ax4.plot(inference_counts, x_vals, label='X', alpha=0.7)
    ax4.plot(inference_counts, y_vals, label='Y', alpha=0.7)
    ax4.plot(inference_counts, z_vals, label='Z', alpha=0.7)
    ax4.set_xlabel('Inference Count')
    ax4.set_ylabel('Position (m)')
    ax4.set_title('Position Over Time')
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved pose vs staleness plot to: {output_path}")
    else:
        plt.show()

    plt.close()


def plot_l2_distances(records: list, output_path: str = None):
    """Plot L2 distances between consecutive observations."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    inference_counts = [r['inference_count'] for r in records]

    # Get L2 distances (skip first which is -1)
    front_l2 = [r.get('front_l2', -1) for r in records]
    down_l2 = [r.get('down_l2', -1) for r in records]
    third_l2 = [r.get('third_l2', -1) for r in records]
    pose_l2 = [r.get('pose_l2', -1) for r in records]

    # Plot 1: All image L2 distances
    ax1 = axes[0, 0]
    valid_front = [(i, v) for i, v in zip(inference_counts, front_l2) if v >= 0]
    valid_down = [(i, v) for i, v in zip(inference_counts, down_l2) if v >= 0]
    valid_third = [(i, v) for i, v in zip(inference_counts, third_l2) if v >= 0]

    if valid_front:
        ax1.plot([x[0] for x in valid_front], [x[1] for x in valid_front],
                'b-o', label='Front', alpha=0.7, markersize=4)
    if valid_down:
        ax1.plot([x[0] for x in valid_down], [x[1] for x in valid_down],
                'g-s', label='Down', alpha=0.7, markersize=4)
    if valid_third:
        ax1.plot([x[0] for x in valid_third], [x[1] for x in valid_third],
                'r-^', label='Third', alpha=0.7, markersize=4)

    ax1.set_xlabel('Inference Count')
    ax1.set_ylabel('L2 Distance')
    ax1.set_title('Image L2 Distance Between Consecutive Inferences')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(bottom=0)

    # Plot 2: Front image L2 with zero threshold highlight
    ax2 = axes[0, 1]
    if valid_front:
        values = [x[1] for x in valid_front]
        ax2.bar([x[0] for x in valid_front], values, color='steelblue', alpha=0.7)
        ax2.axhline(y=1000, color='red', linestyle='--', alpha=0.5, label='Low change threshold')

        # Highlight potentially identical frames (very low L2)
        low_threshold = 1000  # Adjust based on image size
        low_change = sum(1 for v in values if v < low_threshold)
        ax2.text(0.95, 0.95, f'{low_change}/{len(values)} frames with L2 < {low_threshold}',
                transform=ax2.transAxes, ha='right', va='top', fontsize=10)

    ax2.set_xlabel('Inference Count')
    ax2.set_ylabel('L2 Distance')
    ax2.set_title('Front Image L2 Distance')
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(bottom=0)

    # Plot 3: Pose L2 distance
    ax3 = axes[1, 0]
    valid_pose = [(i, v) for i, v in zip(inference_counts, pose_l2) if v >= 0]
    if valid_pose:
        ax3.bar([x[0] for x in valid_pose], [x[1] for x in valid_pose],
               color='purple', alpha=0.7)
    ax3.set_xlabel('Inference Count')
    ax3.set_ylabel('Pose L2 Distance (m)')
    ax3.set_title('Pose Change Between Consecutive Inferences')
    ax3.grid(True, alpha=0.3)
    ax3.set_ylim(bottom=0)

    # Plot 4: L2 distance distribution
    ax4 = axes[1, 1]
    all_l2 = [v for v in front_l2 if v >= 0]
    if all_l2:
        ax4.hist(all_l2, bins=30, color='steelblue', edgecolor='black', alpha=0.7)
        ax4.axvline(x=np.mean(all_l2), color='red', linestyle='-', linewidth=2,
                   label=f'Mean: {np.mean(all_l2):.1f}')
        ax4.axvline(x=np.median(all_l2), color='orange', linestyle='--', linewidth=2,
                   label=f'Median: {np.median(all_l2):.1f}')
    ax4.set_xlabel('L2 Distance')
    ax4.set_ylabel('Count')
    ax4.set_title('Front Image L2 Distance Distribution')
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved L2 distance plot to: {output_path}")
    else:
        plt.show()

    plt.close()


def print_summary(records: list, age_stats: dict, freshness_stats: dict):
    """Print summary statistics to console."""
    print("\n" + "=" * 60)
    print("OBSERVATION FRESHNESS ANALYSIS SUMMARY")
    print("=" * 60)

    print(f"\nTotal inference calls analyzed: {len(records)}")

    # Inference type breakdown
    initial_count = sum(1 for r in records if r.get('inference_type') == 'initial')
    prefetch_count = sum(1 for r in records if r.get('inference_type') == 'prefetch')
    print(f"  Initial inferences: {initial_count}")
    print(f"  Prefetch inferences: {prefetch_count}")

    print("\n" + "-" * 40)
    print("OBSERVATION AGE STATISTICS (ms)")
    print("-" * 40)

    for obs_type in ['pose', 'front', 'down', 'third', 'max_overall']:
        if age_stats.get(obs_type):
            s = age_stats[obs_type]
            print(f"\n{obs_type.upper()}:")
            print(f"  Mean: {s['mean']:.1f}ms  Std: {s['std']:.1f}ms")
            print(f"  Min: {s['min']:.1f}ms  Max: {s['max']:.1f}ms")
            print(f"  Median: {s['median']:.1f}ms  P95: {s['p95']:.1f}ms  P99: {s['p99']:.1f}ms")

    print("\n" + "-" * 40)
    print("FRESHNESS FLAG ANALYSIS")
    print("-" * 40)

    for obs_type in ['pose', 'front', 'down', 'third']:
        s = freshness_stats.get(obs_type, {})
        if s:
            print(f"\n{obs_type.upper()}:")
            print(f"  Fresh: {s['fresh_count']}/{s['total']} ({s['fresh_pct']:.1f}%)")
            print(f"  Stale: {s['stale_count']}/{s['total']} ({100-s['fresh_pct']:.1f}%)")

    all_fresh = freshness_stats.get('all_fresh', {})
    if all_fresh:
        print(f"\nALL OBSERVATIONS FRESH:")
        print(f"  {all_fresh['count']}/{all_fresh['total']} inferences ({all_fresh['pct']:.1f}%)")

    # Staleness threshold analysis
    max_ages = [r.get('max_obs_age_ms', 0) for r in records]
    thresholds = [50, 100, 200, 500]
    print("\n" + "-" * 40)
    print("STALENESS THRESHOLD ANALYSIS")
    print("-" * 40)
    for thresh in thresholds:
        count = sum(1 for a in max_ages if a > thresh)
        pct = 100 * count / len(max_ages) if max_ages else 0
        print(f"  Inferences with max_age > {thresh}ms: {count} ({pct:.1f}%)")

    # L2 distance analysis
    print("\n" + "-" * 40)
    print("L2 DISTANCE ANALYSIS (between consecutive inferences)")
    print("-" * 40)

    for obs_type in ['front', 'down', 'third', 'pose']:
        key = f'{obs_type}_l2'
        l2_vals = [r.get(key, -1) for r in records if r.get(key, -1) >= 0]
        if l2_vals:
            print(f"\n{obs_type.upper()}:")
            print(f"  Mean: {np.mean(l2_vals):.1f}  Std: {np.std(l2_vals):.1f}")
            print(f"  Min: {np.min(l2_vals):.1f}  Max: {np.max(l2_vals):.1f}")
            print(f"  Median: {np.median(l2_vals):.1f}")

            # Check for potentially identical frames (very low L2 for images)
            if obs_type != 'pose':
                low_threshold = 1000
                low_count = sum(1 for v in l2_vals if v < low_threshold)
                if low_count > 0:
                    print(f"  WARNING: {low_count}/{len(l2_vals)} frames with L2 < {low_threshold} (potentially identical)")

    print("\n" + "=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description='Analyze observation freshness logs from policy_node_rtc2.py'
    )
    parser.add_argument('logfile', type=str, help='Path to observation debug log JSON file')
    parser.add_argument('--output-dir', '-o', type=str, default=None,
                       help='Directory to save plots (default: same as log file)')
    parser.add_argument('--no-plots', action='store_true',
                       help='Skip generating plots, only print summary')

    args = parser.parse_args()

    # Load data
    logfile = Path(args.logfile)
    if not logfile.exists():
        print(f"Error: Log file not found: {logfile}")
        sys.exit(1)

    print(f"Loading observation debug log: {logfile}")
    records = load_debug_log(str(logfile))
    print(f"Loaded {len(records)} records")

    if len(records) == 0:
        print("No records found in log file")
        sys.exit(1)

    # Analyze data
    age_stats = analyze_observation_ages(records)
    freshness_stats = analyze_freshness_flags(records)

    # Print summary
    print_summary(records, age_stats, freshness_stats)

    # Generate plots
    if not args.no_plots:
        output_dir = Path(args.output_dir) if args.output_dir else logfile.parent
        output_dir.mkdir(parents=True, exist_ok=True)

        base_name = logfile.stem

        print("\nGenerating plots...")
        plot_observation_ages_timeline(
            records,
            str(output_dir / f"{base_name}_timeline.png")
        )
        plot_age_distribution(
            records,
            str(output_dir / f"{base_name}_distribution.png")
        )
        plot_pose_vs_staleness(
            records,
            str(output_dir / f"{base_name}_pose_staleness.png")
        )
        plot_l2_distances(
            records,
            str(output_dir / f"{base_name}_l2_distances.png")
        )

        print(f"\nAll plots saved to: {output_dir}")


if __name__ == '__main__':
    main()
