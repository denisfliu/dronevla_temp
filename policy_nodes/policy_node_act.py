#!/usr/bin/env python3

import rclpy
import time
import argparse
import numpy as np
import threading
import signal
import os
import socket
import pickle

from std_msgs.msg import Float32, Float32MultiArray
from openpi_client import image_tools

from policy_nodes.common import PolicyNodeBase, GripperControlMixin, tasks, resolve_policy_host


class ACTClient:
	"""Socket-based client for ACT policy server."""

	def __init__(self, host: str, port: int):
		self.host = host
		self.port = port
		self._socket = None

	def _ensure_connected(self):
		"""Ensure socket connection is established."""
		if self._socket is None:
			print(f"[DEBUG] Connecting to ACT server at {self.host}:{self.port}...")
			self._socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
			self._socket.settimeout(10.0)  # 10 second connection timeout
			try:
				self._socket.connect((self.host, self.port))
				self._socket.settimeout(None)  # Remove timeout after connection
				print(f"Connected to ACT server at {self.host}:{self.port}")
			except socket.timeout:
				self._socket = None
				raise ConnectionError(f"Timeout connecting to ACT server at {self.host}:{self.port}")

	def infer(self, observation: dict) -> dict:
		"""Send observation and receive action from server.

		Args:
			observation: Dict with ACT-format keys

		Returns:
			Dict with 'actions' key containing action array
		"""
		self._ensure_connected()

		# Send observation
		data = pickle.dumps(observation)
		self._socket.sendall(len(data).to_bytes(4, byteorder='big'))
		self._socket.sendall(data)

		# Receive action
		action_length = int.from_bytes(self._socket.recv(4), byteorder='big')
		action_data = b""
		while len(action_data) < action_length:
			chunk = self._socket.recv(min(action_length - len(action_data), 4096))
			if not chunk:
				break
			action_data += chunk

		action = pickle.loads(action_data)
		return {'actions': action}

	def close(self):
		"""Close socket connection."""
		if self._socket is not None:
			self._socket.close()
			self._socket = None


class DronePolicyNodeACT(GripperControlMixin, PolicyNodeBase):
	"""Drone policy node for ACT (Action Chunking Transformer) policy."""

	def __init__(
		self,
		rate_hz: float = 10.0,
		task: str = None,
		prompt: str = None,
		grip_threshold: float = 0.1,
		resize_hw: int = 256,
		staleness_threshold_s: float = 0.5,
		action_delay: float = 0.1,
		post_action_sleep: float = 1.0,
		# Dynamic action scaling (noop-based early stop)
		use_dynamic_actions: bool = False,
		max_actions: int = 50,
		# Action format
		legacy_actions: bool = False,
		absolute_actions: bool = False,
		disable_yaw: bool = False,
		# Policy server
		policy_host: str = 'coruscant',
		policy_port: int = 8080,
		# Debugging
		debug_gripper: bool = False,
		gripper_open_consensus: int = 5,
	):
		# Initialize base class with common infrastructure
		# Skip websocket client creation - we use socket-based ACT client instead
		super().__init__(
			node_name='drone_policy_node_act',
			resize_hw=resize_hw,
			task=task,
			prompt=prompt,
			grip_threshold=grip_threshold,
			policy_host=policy_host,
			policy_port=policy_port,
			staleness_threshold_s=staleness_threshold_s,
			enable_staleness_alerts=True,
			absolute_actions=absolute_actions,
			disable_yaw=disable_yaw,
			debug_gripper=debug_gripper,
			gripper_open_consensus=gripper_open_consensus,
			skip_client=True,
		)

		# Override the websocket client with ACT socket client
		resolved_host = resolve_policy_host(policy_host)
		self.client = ACTClient(host=resolved_host, port=policy_port)
		self.get_logger().info(f"ACT policy server: {resolved_host}:{policy_port}")

		# Connect to server immediately (fail fast if server unavailable)
		self.client._ensure_connected()

		# Node-specific parameters
		self.rate_hz = float(rate_hz)
		self.action_delay = float(action_delay)
		self.post_action_sleep = float(post_action_sleep)
		self.legacy_actions = bool(legacy_actions)

		# Dynamic action scaling parameters
		self.use_dynamic_actions = bool(use_dynamic_actions)
		self.max_actions = int(max_actions)

		# Noop detection parameters for early reinference
		self.noop_threshold = 0.01  # 5mm movement = noop
		self.noop_window_size = 10  # Size of rolling window
		self.noop_density_threshold = 0.8  # If 80% of window are noops, reinfer

		# Action execution threading
		self._action_lock = threading.Lock()
		self._is_executing_actions = False
		self._action_thread = None
		self._shutdown_requested = False  # For clean Ctrl+C shutdown

		# Timer for policy execution
		self.timer = self.create_timer(1.0 / self.rate_hz, self._run_policy)

		# Debug: print subscription info
		self.get_logger().info("Subscriptions created for: /vrpn_mocap/fmu/pose, /gripper_state, /hires_front_small_color, /hires_down_small_color, /camera1/image_compressed")

		if self.use_dynamic_actions:
			self.get_logger().info(
				f"DronePolicyNodeACT initialized at {self.rate_hz} Hz "
				f"(DYNAMIC mode: noop early stop enabled, window={self.noop_window_size})"
			)
		else:
			self.get_logger().info(f"DronePolicyNodeACT initialized at {self.rate_hz} Hz")

		if self.debug_gripper:
			self.get_logger().info("Gripper debugging ENABLED - will log and save graphs")

		# Debug: track callback counts
		self._cb_counts = {'pose': 0, 'gripper': 0, 'front': 0, 'down': 0, 'third': 0}

	# ----- Debug callback overrides -----
	def _front_cb(self, msg):
		"""Debug override for front camera callback."""
		self._cb_counts['front'] += 1
		if self._cb_counts['front'] <= 3:
			print(f"[DEBUG] front_cb fired (count={self._cb_counts['front']})")
		super()._front_cb(msg)

	def _down_cb(self, msg):
		"""Debug override for down camera callback."""
		self._cb_counts['down'] += 1
		if self._cb_counts['down'] <= 3:
			print(f"[DEBUG] down_cb fired (count={self._cb_counts['down']})")
		super()._down_cb(msg)

	# ----- Observation Building (Override for ACT format) -----
	def _build_obs(self) -> dict:
		"""Build observation dictionary in ACT format."""
		state_np = np.zeros((7,), dtype=np.float32)
		state_np[:4] = self._latest_pose
		state_np[4] = self._latest_gripper

		# ACT uses different observation key format
		obs = {
			"observation.state": state_np,
			"observation.images.image": image_tools.convert_to_uint8(
				image_tools.resize_with_pad(self._latest_front_image, self.resize_hw, self.resize_hw)
			),
			"observation.images.wrist_image": image_tools.convert_to_uint8(
				image_tools.resize_with_pad(self._latest_down_image, self.resize_hw, self.resize_hw)
			),
			"observation.images.3pov_1": self._latest_third_pov,
		}
		return obs, state_np

	# ----- Action Execution (runs in separate thread) -----
	def _execute_actions_thread(self, actions: np.ndarray, state_np: np.ndarray, num_actions_to_execute: int):
		"""Execute actions in a separate thread with rolling window noop detection."""
		try:
			# Rolling window of recent movements
			movement_window = []
			total_del_x, total_del_y, total_del_z, total_del_yaw = 0.0, 0.0, 0.0, 0.0
			actions_executed = 0
			early_reinfer = False

			for i in range(0, num_actions_to_execute):
				# Check for shutdown request
				if self._shutdown_requested:
					print("Shutdown requested, stopping action execution")
					break

				# Get pose before action
				pose_before = self._latest_pose.copy() if self._latest_pose is not None else None

				# Execute action
				action = actions[i]

				try:
					if self.absolute_actions:
						# For absolute actions: use values directly as positions
						abs_x, abs_y, abs_z, abs_yaw = float(action[0]), float(action[1]), float(action[2]), float(action[3])
						self.publish_movement(state_np, abs_x, abs_y, abs_z, abs_yaw, action,
						                      legacy_actions=False, action_delay=self.action_delay)
					else:
						# For delta actions: accumulate deltas
						del_x, del_y, del_z, del_yaw = float(action[0]), float(action[1]), float(action[2]), float(action[3])
						total_del_x += del_x
						total_del_y += del_y
						total_del_z += del_z
						total_del_yaw += del_yaw
						self.publish_movement(state_np, total_del_x, total_del_y, total_del_z, total_del_yaw, action,
						                      legacy_actions=self.legacy_actions, action_delay=self.action_delay)

					# Log gripper debug data after publishing (so we log the actual published command)
					self.log_gripper_debug(action, self._last_published_gripper)

					actions_executed = i + 1
				except Exception as e:
					# Handle case where node is being destroyed during publish
					if "InvalidHandle" in str(type(e)) or "Destroyable" in str(e):
						print("Node shutting down during action execution")
						break
					else:
						raise

				# Get pose after action (after sleep)
				pose_after = self._latest_pose.copy() if self._latest_pose is not None else None

				# Compute actual movement from pose delta
				if pose_before is not None and pose_after is not None:
					actual_delta = pose_after[:3] - pose_before[:3]  # x, y, z only
					actual_movement = np.linalg.norm(actual_delta)

					# Add to rolling window
					movement_window.append(actual_movement)
					if len(movement_window) > self.noop_window_size:
						movement_window.pop(0)  # Remove oldest

					# Check for noop window (only if window is full and dynamic actions enabled)
					if self.use_dynamic_actions and len(movement_window) >= self.noop_window_size:
						noop_count = sum(1 for m in movement_window if m < self.noop_threshold)
						noop_density = noop_count / len(movement_window)

						if noop_density >= self.noop_density_threshold:
							early_reinfer = True
							self.get_logger().info(
								f"Early reinfer: {noop_count}/{len(movement_window)} noops in window "
								f"at action {actions_executed}/{num_actions_to_execute} "
								f"(window: {[f'{m*1000:.1f}' for m in movement_window]}mm)"
							)
							break

			# Logging (skip if shutting down)
			if not self._shutdown_requested:
				if self.use_dynamic_actions:
					avg_movement = np.mean(movement_window) if movement_window else 0.0
					status = "EARLY_REINFER" if early_reinfer else "COMPLETED"
					self.get_logger().info(
						f"[{status}] Executed: {actions_executed}/{num_actions_to_execute} | "
						f"Avg movement: {avg_movement*1000:.2f}mm | "
						f"Gripper: {self._last_published_gripper}"
					)
				else:
					if self.absolute_actions:
						self.get_logger().info(
							f"Final absolute position: x={abs_x:.3f}, y={abs_y:.3f}, z={abs_z:.3f}, "
							f"yaw={abs_yaw:.3f}, gripper={self._last_published_gripper}"
						)
					else:
						self.get_logger().info(
							f"Applied deltas: x={-total_del_x:.3f}, y={-total_del_y:.3f}, z={-total_del_z:.3f}, "
							f"yaw={-total_del_yaw:.3f}, gripper={self._last_published_gripper}"
						)

			# Sleep after all actions are done (skip if shutting down)
			if not self._shutdown_requested:
				time.sleep(self.post_action_sleep)

		finally:
			# Mark action execution as complete
			with self._action_lock:
				self._is_executing_actions = False
			# Don't log during shutdown
			if not self._shutdown_requested:
				self.get_logger().debug("Action execution thread completed")

	# ----- Policy Execution -----
	def _run_policy(self):
		"""Run policy inference and execute actions (non-blocking)."""
		# Check for shutdown request
		if self._shutdown_requested:
			return

		# Check if actions are currently being executed
		with self._action_lock:
			if self._is_executing_actions:
				self.get_logger().debug("Skipping policy cycle - previous actions still executing")
				return

		# Check if all observations are available
		if not self._check_ready():
			missing = []
			if self._latest_pose is None:
				missing.append('pose')
			if self._latest_gripper is None:
				missing.append('gripper')
			if self._latest_front_image is None:
				missing.append('front_cam')
			if self._latest_down_image is None:
				missing.append('down_cam')
			if self._latest_third_pov is None:
				missing.append('third_pov')
			self.get_logger().info(f"Waiting for observations: {', '.join(missing)}")
			return

		# Check for stale observations - skip if stale
		is_stale = self._check_staleness()
		if is_stale:
			self.get_logger().info("Skipping inference due to stale observations")
			return

		# Build observation
		obs, state_np = self._build_obs()

		# Run inference
		t0 = time.time()
		try:
			result = self.client.infer(obs)
			actions = np.array(result.get('actions', []), dtype=np.float32)
		except Exception as e:
			self.get_logger().error(f"Policy inference error: {e}")
			return
		dt = time.time() - t0

		# Determine number of actions to execute
		num_actions_to_execute = min(self.max_actions, len(actions))
		self.get_logger().info(
			f"Inference: {dt*1000:.1f}ms | Actions shape: {actions.shape} | "
			f"Attempting: {num_actions_to_execute}"
		)

		# Mark that we're starting action execution
		with self._action_lock:
			self._is_executing_actions = True

		# Start action execution in a separate thread (non-blocking)
		self._action_thread = threading.Thread(
			target=self._execute_actions_thread,
			args=(actions, state_np, num_actions_to_execute),
			daemon=True
		)
		self._action_thread.start()
		self.get_logger().debug("Started action execution thread")


def main(args=None):
	parser = argparse.ArgumentParser()
	parser.add_argument('--rate_hz', type=float, default=10.0, help='Policy execution rate in Hz')
	parser.add_argument('--task', type=str, default=None, choices=list(tasks.keys()), help='Task name')
	parser.add_argument('--prompt', type=str, default=None, help='Custom prompt (overrides task)')
	parser.add_argument('--grip_threshold', type=float, default=0.05, help='Gripper toggle threshold')
	parser.add_argument('--resize', type=int, default=256, help='Image resize dimension')
	parser.add_argument('--staleness_threshold', type=float, default=0.5, help='Warn if observation older than this (seconds)')
	parser.add_argument('--action_delay', type=float, default=0.09, help='Delay between individual actions (seconds)')
	parser.add_argument('--post_action_sleep', type=float, default=1.0, help='Sleep after all actions are done (seconds)')
	parser.add_argument('--use_dynamic_actions', action='store_true', help='Enable noop-based early stop')
	parser.add_argument('--max_actions', type=int, default=50, help='Maximum actions to execute per inference')
	parser.add_argument('--legacy_actions', action='store_true', default=False, help='Use legacy action format (inverted deltas, gripper at [4])')
	parser.add_argument('--absolute_actions', action='store_true', default=False, help='Use absolute actions instead of delta actions')
	parser.add_argument('--policy_host', type=str, default='coruscant', help='Policy server host (shorthand: "moraband", "manaan", "coruscant", or full hostname)')
	parser.add_argument('--policy_port', type=int, default=8080, help='Policy server port')
	parser.add_argument('--debug_gripper', action='store_true', default=False, help='Enable gripper debugging (logs and graphs)')
	parser.add_argument('--gripper_open_consensus', type=int, default=5, help='Number of consecutive "open" commands needed to open a closed gripper')
	parser.add_argument('--disable_yaw', action='store_true', default=False, help='Disable yaw control (keep yaw constant)')
	cli_args, _ = parser.parse_known_args()

	rclpy.init(args=args)
	node = DronePolicyNodeACT(
		rate_hz=cli_args.rate_hz,
		task=cli_args.task,
		prompt=cli_args.prompt,
		grip_threshold=cli_args.grip_threshold,
		resize_hw=cli_args.resize,
		staleness_threshold_s=cli_args.staleness_threshold,
		action_delay=cli_args.action_delay,
		post_action_sleep=cli_args.post_action_sleep,
		use_dynamic_actions=cli_args.use_dynamic_actions,
		max_actions=cli_args.max_actions,
		legacy_actions=cli_args.legacy_actions,
		absolute_actions=cli_args.absolute_actions,
		disable_yaw=cli_args.disable_yaw,
		policy_host=cli_args.policy_host,
		policy_port=cli_args.policy_port,
		debug_gripper=cli_args.debug_gripper,
		gripper_open_consensus=cli_args.gripper_open_consensus,
	)

	def signal_handler(_sig, _frame):
		print("\nShutdown requested (Ctrl+C)...")
		node._shutdown_requested = True
		if node.debug_gripper:
			node.save_gripper_debug_graph()
		# Close ACT client connection
		if hasattr(node, 'client') and hasattr(node.client, 'close'):
			node.client.close()
		try:
			node.destroy_node()
			if rclpy.ok():
				rclpy.shutdown()
		except Exception:
			pass
		os._exit(0)

	signal.signal(signal.SIGINT, signal_handler)
	rclpy.spin(node)


if __name__ == '__main__':
	main()
