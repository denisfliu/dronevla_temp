#!/usr/bin/env python3
"""
Compare policy outputs between RTC node and open-loop node.
This helps isolate if the issue is in the policy node or the model.
"""

import numpy as np
import argparse
import time
import json
from openpi_client import websocket_client_policy, image_tools
from policy_nodes.common import resolve_policy_host


def create_test_observation(pose=None, gripper=0.0, prompt="grab the stuffed animal and put it in the blue bucket"):
    """Create a test observation with dummy or real data."""
    if pose is None:
        pose = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)  # x, y, z, yaw

    state = np.zeros((7,), dtype=np.float32)
    state[:4] = pose
    state[4] = gripper

    # Create dummy images (255x255 RGB)
    dummy_image = np.zeros((255, 255, 3), dtype=np.uint8)

    obs = {
        "observation/state": state,
        "observation/image": dummy_image,
        "observation/wrist_image": dummy_image,
        "observation/3pov_1": dummy_image,
        "prompt": prompt,
    }

    return obs, state


def test_open_loop_inference(client, obs, num_tests=3):
    """Test standard open-loop inference (like policy_node3.py)."""
    print("\n" + "="*80)
    print("OPEN-LOOP INFERENCE (Standard - like policy_node3.py)")
    print("="*80)
    print("Configuration: Standard inference, no RTC parameters")
    print()

    results = []

    for i in range(num_tests):
        print(f"\n--- Test {i+1}/{num_tests} ---")
        try:
            t0 = time.time()
            result = client.infer(obs)
            dt = time.time() - t0

            actions = np.array(result.get('actions', []), dtype=np.float32)

            print(f"✓ Inference time: {dt*1000:.1f}ms")
            print(f"  Actions shape: {actions.shape}")
            print(f"  Actions dtype: {actions.dtype}")

            if actions.shape[0] > 0:
                print(f"  First 3 actions:")
                for j in range(min(3, actions.shape[0])):
                    print(f"    [{j}]: x={actions[j,0]:+.4f}, y={actions[j,1]:+.4f}, "
                          f"z={actions[j,2]:+.4f}, yaw={actions[j,3]:+.4f}")

                action_norm = np.linalg.norm(actions[:, :4])
                print(f"  Action norm (xyz+yaw): {action_norm:.4f}")

                if action_norm < 0.001:
                    print(f"  ⚠ WARNING: Actions are nearly zero!")

                results.append({
                    'test': i,
                    'time_ms': dt * 1000,
                    'shape': actions.shape,
                    'first_action': actions[0].tolist() if actions.shape[0] > 0 else [],
                    'norm': float(action_norm),
                })
            else:
                print(f"  ✗ ERROR: Empty actions array!")
                results.append({'test': i, 'error': 'empty_actions'})

        except Exception as e:
            print(f"✗ Inference failed: {e}")
            results.append({'test': i, 'error': str(e)})

    return results


def test_rtc_inference(client, obs, horizon=50, execute_horizon=50,
                       prefix_attention_horizon=0, inference_delay=0, num_tests=3):
    """Test RTC inference (like policy_node_rtc2.py in open-loop config)."""
    print("\n" + "="*80)
    print("RTC INFERENCE (mode='realtime' - like policy_node_rtc2.py)")
    print("="*80)
    print(f"Configuration:")
    print(f"  horizon: {horizon}")
    print(f"  execute_horizon: {execute_horizon}")
    print(f"  prefix_attention_horizon: {prefix_attention_horizon}")
    print(f"  inference_delay: {inference_delay}")
    print(f"  (This should behave like open-loop when prefix_attention_horizon=0)")
    print()

    results = []
    current_chunk = None

    for i in range(num_tests):
        print(f"\n--- Test {i+1}/{num_tests} ---")

        # Build RTC payload
        rtc_obs = dict(obs)

        if current_chunk is None:
            # First inference - no previous chunk
            print("  First inference: no previous chunk")
            prev_action_chunk = np.zeros((horizon, 7), dtype=np.float32)
        else:
            # Subsequent inference - use tail of previous chunk
            # Simulate open-loop: we've executed execute_horizon steps
            remaining = current_chunk[execute_horizon:, :]
            print(f"  Using previous chunk tail: {remaining.shape[0]} remaining actions")

            # Pad to horizon
            if remaining.shape[0] < horizon:
                pad = np.zeros((horizon - remaining.shape[0], remaining.shape[1]), dtype=np.float32)
                prev_action_chunk = np.concatenate([remaining, pad], axis=0)
            else:
                prev_action_chunk = remaining[:horizon, :]

        rtc_obs.update({
            "mode": "realtime",
            "horizon": horizon,
            "prev_action_chunk": prev_action_chunk.tolist(),
            "inference_delay": inference_delay,
            "prefix_attention_horizon": prefix_attention_horizon,
            "prefix_attention_schedule": "exp",
            "max_guidance_weight": 5.0,
            "num_steps": 5,
        })

        try:
            t0 = time.time()
            result = client.infer(rtc_obs)
            dt = time.time() - t0

            actions = np.array(result.get('actions', []), dtype=np.float32)
            current_chunk = actions  # Save for next iteration

            print(f"✓ Inference time: {dt*1000:.1f}ms")
            print(f"  Actions shape: {actions.shape}")
            print(f"  Actions dtype: {actions.dtype}")

            if actions.shape[0] > 0:
                print(f"  First 3 actions:")
                for j in range(min(3, actions.shape[0])):
                    print(f"    [{j}]: x={actions[j,0]:+.4f}, y={actions[j,1]:+.4f}, "
                          f"z={actions[j,2]:+.4f}, yaw={actions[j,3]:+.4f}")

                action_norm = np.linalg.norm(actions[:, :4])
                print(f"  Action norm (xyz+yaw): {action_norm:.4f}")

                if action_norm < 0.001:
                    print(f"  ⚠ WARNING: Actions are nearly zero!")

                results.append({
                    'test': i,
                    'time_ms': dt * 1000,
                    'shape': actions.shape,
                    'first_action': actions[0].tolist() if actions.shape[0] > 0 else [],
                    'norm': float(action_norm),
                })
            else:
                print(f"  ✗ ERROR: Empty actions array!")
                results.append({'test': i, 'error': 'empty_actions'})

        except Exception as e:
            print(f"✗ Inference failed: {e}")
            results.append({'test': i, 'error': str(e)})

    return results


def compare_results(open_loop_results, rtc_results):
    """Compare the two sets of results."""
    print("\n" + "="*80)
    print("COMPARISON ANALYSIS")
    print("="*80)

    # Check if both succeeded
    open_loop_success = all('error' not in r for r in open_loop_results)
    rtc_success = all('error' not in r for r in rtc_results)

    print(f"\nOpen-loop inference: {'✓ All succeeded' if open_loop_success else '✗ Some failed'}")
    print(f"RTC inference:       {'✓ All succeeded' if rtc_success else '✗ Some failed'}")

    if not (open_loop_success and rtc_success):
        print("\n⚠ Cannot compare - some inferences failed")
        return

    # Compare action norms
    print("\n--- Action Norms (measure of action magnitude) ---")
    open_loop_norms = [r['norm'] for r in open_loop_results if 'norm' in r]
    rtc_norms = [r['norm'] for r in rtc_results if 'norm' in r]

    print(f"Open-loop: mean={np.mean(open_loop_norms):.4f}, std={np.std(open_loop_norms):.4f}")
    print(f"RTC:       mean={np.mean(rtc_norms):.4f}, std={np.std(rtc_norms):.4f}")

    # Compare first actions
    print("\n--- First Actions (across tests) ---")
    for i in range(len(open_loop_results)):
        if 'first_action' in open_loop_results[i] and 'first_action' in rtc_results[i]:
            ol_action = np.array(open_loop_results[i]['first_action'][:4])
            rtc_action = np.array(rtc_results[i]['first_action'][:4])
            diff = np.linalg.norm(ol_action - rtc_action)
            print(f"\nTest {i+1}:")
            print(f"  Open-loop: {ol_action}")
            print(f"  RTC:       {rtc_action}")
            print(f"  Difference: {diff:.6f}")

            if diff > 0.001:
                print(f"  ⚠ Actions differ significantly!")
            else:
                print(f"  ✓ Actions are nearly identical")

    # Overall assessment
    print("\n" + "="*80)
    print("DIAGNOSIS")
    print("="*80)

    avg_open_loop_norm = np.mean(open_loop_norms)
    avg_rtc_norm = np.mean(rtc_norms)

    if avg_open_loop_norm < 0.001 and avg_rtc_norm < 0.001:
        print("✗ ISSUE: Both methods produce near-zero actions")
        print("  → Problem is likely with the POLICY SERVER")
        print("  → Check that the server is running and policy is loaded correctly")

    elif avg_open_loop_norm > 0.001 and avg_rtc_norm < 0.001:
        print("✗ ISSUE: Open-loop works but RTC produces near-zero actions")
        print("  → Problem is with RTC CONFIGURATION or MODEL IMPLEMENTATION")
        print("  → Check that server supports mode='realtime'")
        print("  → Check RTC parameters (prefix_attention_horizon, etc.)")

    elif avg_open_loop_norm < 0.001 and avg_rtc_norm > 0.001:
        print("⚠ UNEXPECTED: RTC works but open-loop doesn't")
        print("  → This is unusual, double-check configurations")

    else:
        print("✓ Both methods produce non-zero actions")

        # Check if they're similar
        first_action_diffs = []
        for i in range(len(open_loop_results)):
            if 'first_action' in open_loop_results[i] and 'first_action' in rtc_results[i]:
                ol = np.array(open_loop_results[i]['first_action'][:4])
                rtc = np.array(rtc_results[i]['first_action'][:4])
                first_action_diffs.append(np.linalg.norm(ol - rtc))

        avg_diff = np.mean(first_action_diffs) if first_action_diffs else float('inf')

        if avg_diff < 0.01:
            print("✓ Actions are very similar between methods")
            print("  → If robot behavior differs, issue is in POLICY NODE EXECUTION")
            print("  → Check action accumulation, timing, or action interpretation")
        else:
            print(f"⚠ Actions differ (avg diff: {avg_diff:.4f})")
            print("  → With prefix_attention_horizon=0, they should be identical")
            print("  → Issue may be in MODEL IMPLEMENTATION or RTC PARAMETERS")


def main():
    parser = argparse.ArgumentParser(description='Compare open-loop vs RTC policy outputs')
    parser.add_argument('--host', type=str, default='moraband', help='Policy server host')
    parser.add_argument('--port', type=int, default=8000, help='Policy server port')
    parser.add_argument('--horizon', type=int, default=50, help='Action horizon')
    parser.add_argument('--execute_horizon', type=int, default=50, help='Execute horizon (50=open-loop)')
    parser.add_argument('--prefix_attention_horizon', type=int, default=0, help='Prefix attention horizon (0=no guidance)')
    parser.add_argument('--num_tests', type=int, default=3, help='Number of tests per method')
    args = parser.parse_args()

    # Connect to server
    resolved_host = resolve_policy_host(args.host)
    print(f"Connecting to policy server at {resolved_host}:{args.port}...")

    try:
        client = websocket_client_policy.WebsocketClientPolicy(host=resolved_host, port=args.port)
        print("✓ Connected successfully!\n")
    except Exception as e:
        print(f"✗ Failed to connect: {e}")
        return

    # Create test observation
    obs, state = create_test_observation()
    print(f"Test observation:")
    print(f"  State: {state}")
    print(f"  Prompt: {obs['prompt']}")

    # Run tests
    open_loop_results = test_open_loop_inference(client, obs, num_tests=args.num_tests)

    rtc_results = test_rtc_inference(
        client, obs,
        horizon=args.horizon,
        execute_horizon=args.execute_horizon,
        prefix_attention_horizon=args.prefix_attention_horizon,
        inference_delay=0,
        num_tests=args.num_tests
    )

    # Compare
    compare_results(open_loop_results, rtc_results)

    # Save results to file
    output = {
        'config': {
            'host': resolved_host,
            'port': args.port,
            'horizon': args.horizon,
            'execute_horizon': args.execute_horizon,
            'prefix_attention_horizon': args.prefix_attention_horizon,
        },
        'open_loop': open_loop_results,
        'rtc': rtc_results,
    }

    filename = 'policy_comparison_results.json'
    with open(filename, 'w') as f:
        json.dump(output, f, indent=2)

    print(f"\n✓ Results saved to {filename}")


if __name__ == '__main__':
    main()
