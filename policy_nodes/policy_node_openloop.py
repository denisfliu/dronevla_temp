#!/usr/bin/env python3
"""
Simple open-loop policy node.

A minimal policy node that:
1. Waits for all observations
2. Runs inference
3. Executes all actions sequentially
4. Repeats

No threading, no dynamic actions, no noop detection.
Supports multiple policy types (openpi, act, diffusion) via --policy_type.

Usage:
    python run_policy.py openloop --policy_type openpi --task penguin_grasp
    python run_policy.py openloop --policy_type act --policy_host coruscant
"""

import rclpy
import time
import argparse
import numpy as np
import signal
import os

from openpi_client import image_tools

from policy_nodes.common import (
	PolicyNodeBase,
	GripperControlMixin,
	PolicyType,
	DEFAULT_PORTS,
	DEFAULT_HOSTS,
	create_policy_client,
	resolve_policy_host,
	tasks,
)


class OpenLoopPolicyNode(GripperControlMixin, PolicyNodeBase):
	"""Simple open-loop policy node supporting multiple policy types."""

	def __init__(
		self,
		policy_type: str = "openpi",
		task: str = None,
		prompt: str = None,
		resize_hw: int = 256,
		max_actions: int = 50,
		action_delay: float = 0.1,
		grip_threshold: float = 0.1,
		policy_host: str = None,
		policy_port: int = None,
		absolute_actions: bool = False,
		disable_yaw: bool = False,
		debug_gripper: bool = False,
		gripper_open_consensus: int = 5,
	):
		# Resolve policy type
		self.policy_type = PolicyType(policy_type.lower())

		# Use defaults if not specified
		if policy_host is None:
			policy_host = DEFAULT_HOSTS[self.policy_type]
		if policy_port is None:
			policy_port = DEFAULT_PORTS[self.policy_type]

		# Initialize base class (skip default client creation)
		super().__init__(
			node_name='openloop_policy_node',
			resize_hw=resize_hw,
			task=task,
			prompt=prompt,
			grip_threshold=grip_threshold,
			policy_host=policy_host,
			policy_port=policy_port,
			absolute_actions=absolute_actions,
			disable_yaw=disable_yaw,
			debug_gripper=debug_gripper,
			gripper_open_consensus=gripper_open_consensus,
			skip_client=True,
		)

		# Create the appropriate policy client
		resolved_host = resolve_policy_host(policy_host)
		self.client = create_policy_client(
			policy_type=self.policy_type,
			host=resolved_host,
			port=policy_port,
		)

		# Store parameters
		self.max_actions = int(max_actions)
		self.action_delay = float(action_delay)
		self._shutdown_requested = False

		self.get_logger().info(
			f"OpenLoopPolicyNode initialized: policy_type={self.policy_type.value}, "
			f"host={resolved_host}:{policy_port}, max_actions={self.max_actions}"
		)

	def _build_obs(self) -> tuple[dict, np.ndarray]:
		"""Build observation dictionary. Format depends on policy type."""
		state_np = np.zeros((7,), dtype=np.float32)
		state_np[:4] = self._latest_pose
		state_np[4] = self._latest_gripper

		# Resize images
		front_img = image_tools.convert_to_uint8(
			image_tools.resize_with_pad(self._latest_front_image, self.resize_hw, self.resize_hw)
		)
		down_img = image_tools.convert_to_uint8(
			image_tools.resize_with_pad(self._latest_down_image, self.resize_hw, self.resize_hw)
		)
		third_img = self._latest_third_pov

		# Build observation dict based on policy type
		if self.policy_type == PolicyType.ACT:
			obs = {
				"observation.state": state_np,
				"observation.images.image": front_img,
				"observation.images.wrist_image": down_img,
				"observation.images.3pov_1": third_img,
			}
		else:
			# OpenPI / Diffusion format
			obs = {
				"observation/state": state_np,
				"observation/image": front_img,
				"observation/wrist_image": down_img,
				"observation/3pov_1": third_img,
				"prompt": self.prompt_text,
			}

		return obs, state_np

	def _execute_actions(self, actions: np.ndarray, state_np: np.ndarray):
		"""Execute actions sequentially (no threading)."""
		num_actions = min(len(actions), self.max_actions)
		total_del_x, total_del_y, total_del_z, total_del_yaw = 0.0, 0.0, 0.0, 0.0

		for i in range(num_actions):
			if self._shutdown_requested:
				break

			action = actions[i]

			if self.absolute_actions:
				abs_x, abs_y, abs_z, abs_yaw = float(action[0]), float(action[1]), float(action[2]), float(action[3])
				self.publish_movement(state_np, abs_x, abs_y, abs_z, abs_yaw, action,
				                      legacy_actions=False, action_delay=self.action_delay)
			else:
				del_x, del_y, del_z, del_yaw = float(action[0]), float(action[1]), float(action[2]), float(action[3])
				total_del_x += del_x
				total_del_y += del_y
				total_del_z += del_z
				total_del_yaw += del_yaw
				self.publish_movement(state_np, total_del_x, total_del_y, total_del_z, total_del_yaw, action,
				                      legacy_actions=False, action_delay=self.action_delay)

			# Log gripper debug if enabled
			if hasattr(self, 'log_gripper_debug'):
				self.log_gripper_debug(action, self._last_published_gripper)

		self.get_logger().info(
			f"Executed {num_actions} actions | gripper={self._last_published_gripper}"
		)

	def run(self):
		"""Main loop: wait for obs → infer → execute → repeat."""
		self.get_logger().info("Starting open-loop policy execution...")

		while rclpy.ok() and not self._shutdown_requested:
			# Spin to process callbacks
			rclpy.spin_once(self, timeout_sec=0.01)

			# Wait for all observations
			if not self._check_ready():
				continue

			# Check staleness
			if self._check_staleness():
				continue

			# Build observation
			obs, state_np = self._build_obs()

			# Run inference
			t0 = time.time()
			try:
				result = self.client.infer(obs)
				actions = np.array(result.get('actions', []), dtype=np.float32)
			except Exception as e:
				self.get_logger().error(f"Inference error: {e}")
				time.sleep(1.0)
				continue

			dt = time.time() - t0
			self.get_logger().info(f"Inference: {dt*1000:.1f}ms | Actions: {actions.shape}")

			# Execute actions
			self._execute_actions(actions, state_np)

		self.get_logger().info("Open-loop policy stopped.")


def main(args=None):
	parser = argparse.ArgumentParser(description="Simple open-loop policy node")
	parser.add_argument('--policy_type', type=str, default='openpi',
	                    choices=['openpi', 'act', 'diffusion'],
	                    help='Type of policy to use')
	parser.add_argument('--task', type=str, default=None, choices=list(tasks.keys()),
	                    help='Task name')
	parser.add_argument('--prompt', type=str, default=None,
	                    help='Custom prompt (overrides task)')
	parser.add_argument('--resize', type=int, default=256,
	                    help='Image resize dimension')
	parser.add_argument('--max_actions', type=int, default=50,
	                    help='Maximum actions to execute per inference')
	parser.add_argument('--action_delay', type=float, default=0.09,
	                    help='Delay between actions (seconds)')
	parser.add_argument('--grip_threshold', type=float, default=0.05,
	                    help='Gripper toggle threshold')
	parser.add_argument('--policy_host', type=str, default=None,
	                    help='Policy server host (default depends on policy_type)')
	parser.add_argument('--policy_port', type=int, default=None,
	                    help='Policy server port (default depends on policy_type)')
	parser.add_argument('--absolute_actions', action='store_true', default=False,
	                    help='Use absolute actions instead of deltas')
	parser.add_argument('--disable_yaw', action='store_true', default=False,
	                    help='Disable yaw control')
	parser.add_argument('--debug_gripper', action='store_true', default=False,
	                    help='Enable gripper debugging')
	parser.add_argument('--gripper_open_consensus', type=int, default=5,
	                    help='Consecutive open commands needed to open gripper')
	cli_args, _ = parser.parse_known_args()

	rclpy.init(args=args)

	node = OpenLoopPolicyNode(
		policy_type=cli_args.policy_type,
		task=cli_args.task,
		prompt=cli_args.prompt,
		resize_hw=cli_args.resize,
		max_actions=cli_args.max_actions,
		action_delay=cli_args.action_delay,
		grip_threshold=cli_args.grip_threshold,
		policy_host=cli_args.policy_host,
		policy_port=cli_args.policy_port,
		absolute_actions=cli_args.absolute_actions,
		disable_yaw=cli_args.disable_yaw,
		debug_gripper=cli_args.debug_gripper,
		gripper_open_consensus=cli_args.gripper_open_consensus,
	)

	def signal_handler(_sig, _frame):
		print("\nShutdown requested...")
		node._shutdown_requested = True
		if node.debug_gripper:
			node.save_gripper_debug_graph()
		if hasattr(node, 'client'):
			node.client.close()
		try:
			node.destroy_node()
			if rclpy.ok():
				rclpy.shutdown()
		except Exception:
			pass
		os._exit(0)

	signal.signal(signal.SIGINT, signal_handler)

	try:
		node.run()
	finally:
		if hasattr(node, 'client'):
			node.client.close()
		node.destroy_node()
		rclpy.shutdown()


if __name__ == '__main__':
	main()
