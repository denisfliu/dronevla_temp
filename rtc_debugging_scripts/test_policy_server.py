#!/usr/bin/env python3
"""Simple test script to verify policy server is working and what it returns."""

import numpy as np
import argparse
from openpi_client import websocket_client_policy, image_tools

def test_policy_server(host='moraband', port=8000):
    """Test basic policy server connectivity and response."""

    # Resolve hostname
    if host == 'moraband':
        host = 'moraband.stanford.edu'
    elif host == 'manaan':
        host = 'SOE-50TJK74.stanford.edu'

    print(f"Connecting to policy server at {host}:{port}...")

    try:
        client = websocket_client_policy.WebsocketClientPolicy(host=host, port=port)
        print("✓ Connected successfully!")
    except Exception as e:
        print(f"✗ Failed to connect: {e}")
        return

    # Create dummy observation
    print("\nCreating dummy observation...")
    state = np.zeros((7,), dtype=np.float32)
    state[:4] = [0.0, 0.0, 1.0, 0.0]  # x, y, z, yaw
    state[4] = 0.0  # gripper

    # Create dummy images (255x255 RGB)
    dummy_image = np.zeros((255, 255, 3), dtype=np.uint8)

    obs = {
        "observation/state": state,
        "observation/image": dummy_image,
        "observation/wrist_image": dummy_image,
        "observation/3pov_1": dummy_image,
        "prompt": "grab the stuffed animal and put it in the blue bucket",
    }

    print("Observation keys:", list(obs.keys()))
    print(f"State shape: {obs['observation/state'].shape}")
    print(f"Image shape: {obs['observation/image'].shape}")

    # Test 1: Standard inference
    print("\n" + "="*60)
    print("TEST 1: Standard inference (no RTC)")
    print("="*60)
    try:
        result = client.infer(obs)
        print("✓ Inference successful!")
        print(f"Response keys: {list(result.keys())}")

        if 'actions' in result:
            actions = np.array(result['actions'])
            print(f"Actions shape: {actions.shape}")
            print(f"Actions dtype: {actions.dtype}")
            print(f"First action: {actions[0] if len(actions) > 0 else 'EMPTY'}")
            print(f"Action norm: {np.linalg.norm(actions) if len(actions) > 0 else 0.0:.4f}")

            if np.linalg.norm(actions) < 0.001:
                print("⚠ WARNING: Actions are nearly zero!")
        else:
            print("✗ No 'actions' key in response!")

    except Exception as e:
        error_str = str(e)
        print(f"✗ Inference failed: {e}")
        if "prefix_attention_schedule" in error_str or "static_argnames" in error_str:
            print("\n⚠ NOTE: Server appears to be configured for RTC-only mode.")
            print("  This is OK - it means the server expects RTC parameters in all requests.")
            print("  Your policy node should always send RTC parameters (even in open-loop mode).")

    # Test 2: RTC inference (with mode="realtime")
    print("\n" + "="*60)
    print("TEST 2: RTC inference (mode='realtime')")
    print("="*60)

    # Create dummy previous action chunk
    horizon = 50
    action_dim = 7
    prev_action_chunk = np.zeros((horizon, action_dim), dtype=np.float32)

    print(f"RTC config: horizon={horizon}, action_dim={action_dim}")
    print(f"prev_action_chunk shape: {prev_action_chunk.shape}")

    rtc_obs = dict(obs)
    rtc_obs.update({
        "mode": "realtime",
        "horizon": horizon,
        "prev_action_chunk": prev_action_chunk.tolist(),
        "inference_delay": 0,
        "prefix_attention_horizon": 0,
        "prefix_attention_schedule": "exp",
        "max_guidance_weight": 5.0,
        "num_steps": 5,
    })

    print(f"RTC payload keys: {list(rtc_obs.keys())}")

    try:
        result = client.infer(rtc_obs)
        print("✓ RTC inference successful!")
        print(f"Response keys: {list(result.keys())}")

        if 'actions' in result:
            actions = np.array(result['actions'])
            print(f"Actions shape: {actions.shape}")
            print(f"Actions dtype: {actions.dtype}")
            print(f"First action: {actions[0] if len(actions) > 0 else 'EMPTY'}")
            print(f"Action norm: {np.linalg.norm(actions) if len(actions) > 0 else 0.0:.4f}")

            if np.linalg.norm(actions) < 0.001:
                print("⚠ WARNING: Actions are nearly zero!")
        else:
            print("✗ No 'actions' key in response!")

    except Exception as e:
        print(f"✗ RTC inference failed: {e}")
        print("  This might mean the server doesn't support RTC mode.")
        print("  Make sure the server was started with --chunking arguments")

    print("\n" + "="*60)
    print("Test complete!")
    print("="*60)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', type=str, default='moraband', help='Policy server host')
    parser.add_argument('--port', type=int, default=8000, help='Policy server port')
    args = parser.parse_args()

    test_policy_server(args.host, args.port)
