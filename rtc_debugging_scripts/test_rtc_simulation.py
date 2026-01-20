#!/usr/bin/env python3
"""
Minimal test script to verify RTC simulation works on a single episode.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import time

from policy_nodes.plot_policy_comparison import load_parquet_files, prepare_observation
from openpi_client import websocket_client_policy
from policy_nodes.common import resolve_policy_host

# Configuration
POLICY_HOST = "moraband"
POLICY_PORT = 8000
DATA_DIR = "/home/javier/Downloads/poop/gate_nav"
TASK_PROMPT = "grab the stuffed animal and put it in the blue bucket"

# RTC parameters
HORIZON = 50
SERVER_EXECUTE_HORIZON = 8
SERVER_INFERENCE_DELAY = 8
PREFIX_ATTENTION_HORIZON = 35
PREFIX_ATTENTION_SCHEDULE = "exp"
MAX_GUIDANCE_WEIGHT = 5.0
NUM_DENOISE_STEPS = 5
PREFETCH_MARGIN = 8

print("=" * 80)
print("RTC Simulation Test")
print("=" * 80)

# Load one episode
print("\n1. Loading training data...")
episodes = load_parquet_files(DATA_DIR)
episode = episodes[0]
print(f"   ✓ Loaded episode with {len(episode)} timesteps")

# Connect to server
print(f"\n2. Connecting to policy server at {POLICY_HOST}:{POLICY_PORT}...")
host = resolve_policy_host(POLICY_HOST)
client = websocket_client_policy.WebsocketClientPolicy(host=host, port=POLICY_PORT)
print("   ✓ Connected!")

# Test single inference
print("\n3. Testing single RTC inference...")
obs = prepare_observation(episode.iloc[0], TASK_PROMPT)
prev_actions = np.zeros((HORIZON, 7), dtype=np.float32)

payload = dict(obs)
payload.update({
    "mode": "realtime",
    "horizon": HORIZON,
    "prev_action_chunk": prev_actions.tolist(),
    "inference_delay": SERVER_INFERENCE_DELAY,
    "prefix_attention_horizon": PREFIX_ATTENTION_HORIZON,
    "prefix_attention_schedule": PREFIX_ATTENTION_SCHEDULE,
    "max_guidance_weight": MAX_GUIDANCE_WEIGHT,
    "num_steps": NUM_DENOISE_STEPS,
})

t0 = time.time()
result = client.infer(payload)
inference_time = time.time() - t0

actions = np.array(result.get('actions', []), dtype=np.float32)
print(f"   ✓ Received actions: shape={actions.shape}, inference_time={inference_time:.3f}s")
print(f"   First action: {actions[0]}")
print(f"   Any NaN? {np.any(np.isnan(actions))}")

# Simulate RTC execution loop
print("\n4. Simulating RTC execution on 30 timesteps...")

current_chunk = actions.copy()
chunk_index = 0
prefetched_chunk = None
executed_actions = []
expected_actions = []
swap_count = 0
inference_count = 1

for step_idx in range(30):
    # Get current observation
    if step_idx >= len(episode):
        print(f"   Reached end of episode at step {step_idx}")
        break

    row = episode.iloc[step_idx]
    obs = prepare_observation(row, TASK_PROMPT)

    # Check if we should prefetch
    steps_until_swap = SERVER_EXECUTE_HORIZON - chunk_index
    should_prefetch = (
        prefetched_chunk is None
        and steps_until_swap <= PREFETCH_MARGIN
        and steps_until_swap > 0
    )

    if should_prefetch:
        print(f"   Step {step_idx}: Prefetching (chunk_index={chunk_index}, steps_until_swap={steps_until_swap})")
        prev_actions = current_chunk[chunk_index:, :].copy()

        # Pad if needed
        if prev_actions.shape[0] < HORIZON:
            pad_length = HORIZON - prev_actions.shape[0]
            prev_actions = np.concatenate([
                prev_actions,
                np.zeros((pad_length, 7), dtype=np.float32)
            ], axis=0)

        payload = dict(obs)
        payload.update({
            "mode": "realtime",
            "horizon": HORIZON,
            "prev_action_chunk": prev_actions.tolist(),
            "inference_delay": SERVER_INFERENCE_DELAY,
            "prefix_attention_horizon": PREFIX_ATTENTION_HORIZON,
            "prefix_attention_schedule": PREFIX_ATTENTION_SCHEDULE,
            "max_guidance_weight": MAX_GUIDANCE_WEIGHT,
            "num_steps": NUM_DENOISE_STEPS,
        })

        result = client.infer(payload)
        prefetched_chunk = np.array(result.get('actions', []), dtype=np.float32)
        inference_count += 1

    # Check if we should swap
    should_swap = (
        prefetched_chunk is not None
        and chunk_index >= SERVER_EXECUTE_HORIZON
    )

    if should_swap:
        print(f"   Step {step_idx}: Swapping chunks (chunk_index={chunk_index})")
        # Trim first execute_horizon actions
        new_chunk = prefetched_chunk[SERVER_EXECUTE_HORIZON:, :]

        # Pad back to horizon
        if new_chunk.shape[0] < HORIZON:
            pad = np.zeros((HORIZON - new_chunk.shape[0], 7), dtype=np.float32)
            new_chunk = np.concatenate([new_chunk, pad], axis=0)

        current_chunk = new_chunk
        chunk_index = 0
        prefetched_chunk = None
        swap_count += 1

    # Execute current action
    if chunk_index >= HORIZON:
        print(f"   Step {step_idx}: ERROR - chunk_index ({chunk_index}) >= HORIZON ({HORIZON})")
        break

    action = current_chunk[chunk_index, :].copy()
    chunk_index += 1

    # Get expected action
    expected_action = row['actions']

    # Store
    executed_actions.append(action)
    expected_actions.append(expected_action)

# Convert to arrays
executed_actions = np.array(executed_actions)
expected_actions = np.array(expected_actions)

print(f"\n5. Results:")
print(f"   Executed {len(executed_actions)} actions")
print(f"   Inference count: {inference_count}")
print(f"   Chunk swaps: {swap_count}")
print(f"   Expected swaps: {30 // SERVER_EXECUTE_HORIZON} = {30 // 8}")

if len(executed_actions) > 0:
    # Compute MSE
    errors = (executed_actions - expected_actions) ** 2

    # Handle NaN in dims 4-5
    mask = np.array([True, True, True, True, False, False, True])
    valid_errors = errors[:, mask]
    mse_weighted = np.nanmean(valid_errors)

    mse_x = np.nanmean(errors[:, 0])
    mse_y = np.nanmean(errors[:, 1])
    mse_z = np.nanmean(errors[:, 2])
    mse_yaw = np.nanmean(errors[:, 3])
    mse_gripper = np.nanmean(errors[:, 6])

    print(f"\n6. Metrics:")
    print(f"   MSE (weighted): {mse_weighted:.6f}")
    print(f"   MSE (x,y,z): {mse_x:.6f}, {mse_y:.6f}, {mse_z:.6f}")
    print(f"   MSE (yaw): {mse_yaw:.6f}")
    print(f"   MSE (gripper): {mse_gripper:.6f}")

    print(f"\n7. Sample comparison:")
    for i in range(min(3, len(executed_actions))):
        print(f"   Step {i}:")
        print(f"     Expected: {expected_actions[i]}")
        print(f"     Executed: {executed_actions[i]}")
        print(f"     Diff:     {executed_actions[i] - expected_actions[i]}")

    print("\n" + "=" * 80)
    print("✓ RTC SIMULATION TEST PASSED!")
    print("=" * 80)
else:
    print("\n" + "=" * 80)
    print("✗ RTC SIMULATION TEST FAILED - NO ACTIONS EXECUTED")
    print("=" * 80)
