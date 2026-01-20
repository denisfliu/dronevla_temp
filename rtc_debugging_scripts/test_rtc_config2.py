#!/usr/bin/env python3
"""
Test config 2 parameters that are showing NaN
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

# RTC parameters - Config 2 (the one that failed)
HORIZON = 50
SERVER_EXECUTE_HORIZON = 8
SERVER_INFERENCE_DELAY = 8
PREFIX_ATTENTION_HORIZON = 30
PREFIX_ATTENTION_SCHEDULE = "exp"
MAX_GUIDANCE_WEIGHT = 5.0  # This is what changed from config 1 (3.0)
NUM_DENOISE_STEPS = 5

print("=" * 80)
print("Testing Config 2 Parameters (the NaN config)")
print("=" * 80)
print(f"prefix_attention_horizon: {PREFIX_ATTENTION_HORIZON}")
print(f"max_guidance_weight: {MAX_GUIDANCE_WEIGHT}")
print(f"schedule: {PREFIX_ATTENTION_SCHEDULE}")
print()

# Load one episode
print("1. Loading training data...")
episodes = load_parquet_files(DATA_DIR)
episode = episodes[0]
print(f"   ✓ Loaded episode with {len(episode)} timesteps")

# Connect to server
print(f"\n2. Connecting to policy server at {POLICY_HOST}:{POLICY_PORT}...")
host = resolve_policy_host(POLICY_HOST)
client = websocket_client_policy.WebsocketClientPolicy(host=host, port=POLICY_PORT)
print("   ✓ Connected!")

# Test single inference
print("\n3. Testing single RTC inference with config 2 parameters...")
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
print(f"   Min/Max values: {np.nanmin(actions):.6f} / {np.nanmax(actions):.6f}")

print("\n" + "=" * 80)
if np.any(np.isnan(actions)):
    print("✗ SERVER IS RETURNING NaN FOR CONFIG 2!")
    print("  This confirms the server has issues with max_guidance_weight=5.0")
else:
    print("✓ Config 2 works fine!")
print("=" * 80)
