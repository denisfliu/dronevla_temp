#!/usr/bin/env python3

"""
Real-Time Chunking (RTC) Policy Node for Drone Control.

This implementation follows the RTC approach from the real-time-chunking-kinetix codebase,
adapted for drone control with ROS2. Key features:

1. Two-thread architecture: inference thread + execution thread
2. Action chunking with overlap:
   - Execute `execute_horizon` steps from current chunk
   - Prefetch next chunk when `remaining_steps <= prefetch_margin`
   - Trim executed actions from new chunk to maintain alignment
3. RTC guidance:
   - Send `prev_action_chunk` (remaining actions) to policy server
   - Use `inference_delay` to account for network + compute latency
   - Use `prefix_attention_horizon` to guide new chunk toward previous chunk
4. Reuses common infrastructure from common.py

Reference: real-time-chunking-kinetix/src/eval_flow.py:execute_chunk()
"""

import rclpy
import time
import argparse
import numpy as np
import threading
import sys
import signal
import os
from collections import deque

from std_msgs.msg import Float32, Float32MultiArray
from openpi_client import image_tools

from policy_nodes.common import PolicyNodeBase, GripperControlMixin, tasks, precise_sleep
from policy_nodes.action_logger import ActionLogger


class DronePolicyNodeRTC(GripperControlMixin, PolicyNodeBase):
	"""Real-Time Chunking policy node with overlapping action chunks."""

	def __init__(
		self,
		# Timing parameters
		rate_hz: float = 10.0,
		action_delay: float = 0.1,

		# Task/prompt
		task: str = None,
		prompt: str = None,

		# RTC parameters (from paper: action_horizon=50, min_exec_horizon=25)
		horizon: int = 50,
		execute_horizon: int = 25,  # Paper: min execution horizon = 25
		inference_delay: int = 8,  # Initial estimate, will be updated dynamically
		prefix_attention_horizon: int = 25,  # Paper: overlap size = 25
		prefix_attention_schedule: str = "linear",
		max_guidance_weight: float = 5.0,
		num_denoise_steps: int = 5,

		# Prefetch control
		prefetch_margin: int = 12,  # Start prefetch with enough margin for inference
		min_exec_before_prefetch: int = 15,

		# Action format
		legacy_actions: bool = False,
		absolute_actions: bool = False,
		disable_yaw: bool = False,

		# Gripper
		grip_threshold: float = 0.1,
		gripper_open_consensus: int = 5,

		# Policy server
		policy_host: str = 'moraband',
		policy_port: int = 8000,

		# Observation freshness
		staleness_threshold_s: float = 0.5,
		wait_for_fresh_obs: bool = True,  # Wait for fresh observations before inference
		fresh_obs_timeout_s: float = 0.5,  # Timeout for waiting for fresh observations

		# Image processing
		resize_hw: int = 256,

		# Debugging
		debug_gripper: bool = False,
		verbose: bool = True,
		log_actions: bool = False,
		debug_observations: bool = False,  # Log detailed observation timing at each inference
		save_obs_snapshots: bool = False,  # Save observation images for each inference
	):
		# Initialize base class with common infrastructure
		super().__init__(
			node_name='drone_policy_node_rtc2',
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
		)

		# Node-specific parameters
		self.rate_hz = float(rate_hz)
		self.action_delay = float(action_delay)
		self.legacy_actions = bool(legacy_actions)
		self.verbose = bool(verbose)
		self.log_actions = bool(log_actions)

		# Action logger
		if self.log_actions:
			self.action_logger = ActionLogger(prefix="rtc2")
		else:
			self.action_logger = None

		# Observation debugging
		self.debug_observations = bool(debug_observations)
		self.save_obs_snapshots = bool(save_obs_snapshots)
		self._obs_debug_log = []  # List of observation debug records
		self._obs_snapshot_dir = None
		if self.save_obs_snapshots:
			import datetime
			self._obs_snapshot_dir = f"obs_snapshots_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
			os.makedirs(self._obs_snapshot_dir, exist_ok=True)
			self.get_logger().info(f"Observation snapshots will be saved to: {self._obs_snapshot_dir}")

		# Observation freshness - wait for fresh obs before inference
		self.wait_for_fresh_obs = bool(wait_for_fresh_obs)
		self.fresh_obs_timeout_s = float(fresh_obs_timeout_s)

		# Previous observations for L2 distance tracking
		self._prev_front_image = None
		self._prev_down_image = None
		self._prev_third_image = None
		self._prev_pose = None

		# RTC parameters
		self.horizon = int(horizon)
		self.execute_horizon = int(execute_horizon)
		self.inference_delay = int(inference_delay)
		self.prefix_attention_horizon = int(prefix_attention_horizon)
		self.prefix_attention_schedule = str(prefix_attention_schedule)
		self.max_guidance_weight = float(max_guidance_weight)
		self.num_denoise_steps = int(num_denoise_steps)

		# Prefetch control
		self.prefetch_margin = int(prefetch_margin)
		self.min_exec_before_prefetch = int(min_exec_before_prefetch)

		# Shared state between threads
		self._lock = threading.Lock()
		self._shutdown_requested = False

		# Current action chunk being executed
		self._current_chunk: np.ndarray = None  # [horizon, action_dim]
		self._chunk_index: int = 0  # Current position in chunk

		# Prefetched chunk (ready to swap)
		self._prefetched_chunk: np.ndarray = None
		self._prefetch_in_progress: bool = False

		# Inference-time state for each chunk (pose when inference was taken)
		# Actions are relative to these poses, NOT the current pose
		self._current_chunk_state: np.ndarray = None  # Pose when current/OLD chunk was generated
		self._prefetched_chunk_state: np.ndarray = None  # Pose when prefetched/NEW chunk was generated

		# Reference state for NEW phase (computed at OLD→NEW transition)
		# This is P_old + accumulated_OLD_deltas - where we continue from
		self._new_phase_reference_state: np.ndarray = None

		# Execution state
		self._total_del_x = 0.0
		self._total_del_y = 0.0
		self._total_del_z = 0.0
		self._total_del_yaw = 0.0

		# Statistics
		self._inference_count = 0
		self._chunk_swap_count = 0
		self._action_exec_count = 0

		# Dynamic inference delay tracking
		# Measure actual inference time and use it for next request
		self._last_inference_time_steps = self.inference_delay  # Initial estimate
		self._inference_time_history = deque(maxlen=5)  # Rolling average

		# Start threads
		self._inference_thread = threading.Thread(target=self._inference_loop, daemon=True)
		self._execution_thread = threading.Thread(target=self._execution_loop, daemon=True)
		self._inference_thread.start()
		self._execution_thread.start()

		# Validate prefetch settings
		prefetch_start_idx = self.horizon - self.prefetch_margin
		prefetch_time_available = self.prefetch_margin / self.rate_hz
		if prefetch_time_available < 1.0:
			self.get_logger().warn(
				f"WARNING: Prefetch margin is small ({self.prefetch_margin} steps = {prefetch_time_available:.2f}s). "
				f"If inference takes longer, execution will stall. "
				f"Consider increasing --prefetch_margin (e.g., to {int(self.rate_hz * 2)})"
			)

		self.get_logger().info(
			f"DronePolicyNodeRTC initialized at {self.rate_hz} Hz\n"
			f"  RTC params: horizon={self.horizon}, execute_horizon={self.execute_horizon}, "
			f"inference_delay={self.inference_delay}\n"
			f"  Guidance: prefix_attention_horizon={self.prefix_attention_horizon}, "
			f"schedule={self.prefix_attention_schedule}, max_weight={self.max_guidance_weight}\n"
			f"  Prefetch: margin={self.prefetch_margin} (starts at step {prefetch_start_idx}, "
			f"{prefetch_time_available:.2f}s available), min_exec={self.min_exec_before_prefetch}\n"
			f"  Fresh obs: wait_for_fresh={self.wait_for_fresh_obs}, timeout={self.fresh_obs_timeout_s}s"
		)

	# ----- Observation Building (Override) -----
	def _build_obs(self) -> tuple:
		"""Build observation dictionary from latest observations."""
		state_np = np.zeros((7,), dtype=np.float32)
		state_np[:4] = self._latest_pose
		state_np[4] = self._latest_gripper

		obs = {
			"observation/state": state_np,
			"observation/image": image_tools.convert_to_uint8(
				image_tools.resize_with_pad(self._latest_front_image, self.resize_hw, self.resize_hw)
			),
			"observation/wrist_image": image_tools.convert_to_uint8(
				image_tools.resize_with_pad(self._latest_down_image, self.resize_hw, self.resize_hw)
			),
			"observation/3pov_1": self._latest_third_pov,
			"prompt": self.prompt_text,
		}
		return obs, state_np

	# ----- Observation Freshness Management -----
	def _wait_for_fresh_observations(self, timeout_s: float = 1.0) -> float:
		"""Wait for all observation streams to have fresh data.

		Resets freshness flags, then waits until all streams have new data.
		This ensures we're using the most recent observations for inference.

		Args:
			timeout_s: Maximum time to wait for fresh observations

		Returns:
			Time spent waiting in seconds (0.0 if already fresh)
		"""
		# Reset freshness flags to ensure we get NEW data
		self.reset_freshness()

		t_start = time.monotonic()
		timeout_time = t_start + timeout_s

		while not self._shutdown_requested and time.monotonic() < timeout_time:
			if self._check_all_fresh():
				wait_time = time.monotonic() - t_start
				if self.debug_observations and wait_time > 0.01:
					self.get_logger().info(f"Waited {wait_time*1000:.1f}ms for fresh observations")
				return wait_time
			time.sleep(0.005)  # 5ms poll interval

		# Timeout reached
		wait_time = time.monotonic() - t_start
		self.get_logger().warn(
			f"Timeout waiting for fresh observations after {wait_time*1000:.1f}ms. "
			f"Fresh flags: pose={self._new_pose}, front={self._new_front}, "
			f"down={self._new_down}, third={self._new_third}"
		)
		return wait_time

	# ----- Observation Debugging -----
	def _log_observation_freshness(self, inference_type: str, chunk_index: int = -1) -> dict:
		"""Log detailed observation timing information at inference time.

		Args:
			inference_type: 'initial' or 'prefetch'
			chunk_index: Current chunk index when prefetching

		Returns:
			Dictionary with observation timing details
		"""
		now = time.monotonic()
		wall_time = time.time()

		# Calculate age of each observation stream
		obs_ages = {
			'pose_age_ms': (now - self._t_pose) * 1000 if self._t_pose > 0 else -1,
			'gripper_age_ms': (now - self._t_gripper) * 1000 if self._t_gripper > 0 else -1,
			'front_age_ms': (now - self._t_front) * 1000 if self._t_front > 0 else -1,
			'down_age_ms': (now - self._t_down) * 1000 if self._t_down > 0 else -1,
			'third_age_ms': (now - self._t_third) * 1000 if self._t_third > 0 else -1,
		}

		# Check freshness flags
		freshness = {
			'pose_fresh': self._new_pose,
			'gripper_fresh': self._new_gripper,
			'front_fresh': self._new_front,
			'down_fresh': self._new_down,
			'third_fresh': self._new_third,
		}

		# Current pose values
		pose_vals = {
			'x': float(self._latest_pose[0]) if self._latest_pose is not None else None,
			'y': float(self._latest_pose[1]) if self._latest_pose is not None else None,
			'z': float(self._latest_pose[2]) if self._latest_pose is not None else None,
			'yaw_deg': float(np.rad2deg(self._latest_pose[3])) if self._latest_pose is not None else None,
		}

		# Compute L2 distances from previous observations
		l2_distances = {
			'front_l2': -1.0,
			'down_l2': -1.0,
			'third_l2': -1.0,
			'pose_l2': -1.0,
		}

		# Front image L2
		if self._latest_front_image is not None and self._prev_front_image is not None:
			try:
				curr = self._latest_front_image.astype(np.float32).flatten()
				prev = self._prev_front_image.astype(np.float32).flatten()
				if curr.shape == prev.shape:
					l2_distances['front_l2'] = float(np.linalg.norm(curr - prev))
			except Exception:
				pass

		# Down image L2
		if self._latest_down_image is not None and self._prev_down_image is not None:
			try:
				curr = self._latest_down_image.astype(np.float32).flatten()
				prev = self._prev_down_image.astype(np.float32).flatten()
				if curr.shape == prev.shape:
					l2_distances['down_l2'] = float(np.linalg.norm(curr - prev))
			except Exception:
				pass

		# Third POV image L2
		if self._latest_third_pov is not None and self._prev_third_image is not None:
			try:
				curr = self._latest_third_pov.astype(np.float32).flatten()
				prev = self._prev_third_image.astype(np.float32).flatten()
				if curr.shape == prev.shape:
					l2_distances['third_l2'] = float(np.linalg.norm(curr - prev))
			except Exception:
				pass

		# Pose L2
		if self._latest_pose is not None and self._prev_pose is not None:
			try:
				l2_distances['pose_l2'] = float(np.linalg.norm(self._latest_pose - self._prev_pose))
			except Exception:
				pass

		# Update previous observations for next comparison
		if self._latest_front_image is not None:
			self._prev_front_image = self._latest_front_image.copy()
		if self._latest_down_image is not None:
			self._prev_down_image = self._latest_down_image.copy()
		if self._latest_third_pov is not None:
			self._prev_third_image = self._latest_third_pov.copy()
		if self._latest_pose is not None:
			self._prev_pose = self._latest_pose.copy()

		record = {
			'wall_time': wall_time,
			'monotonic_time': now,
			'inference_type': inference_type,
			'inference_count': self._inference_count,
			'chunk_index': chunk_index,
			'action_exec_count': self._action_exec_count,
			**obs_ages,
			**freshness,
			**pose_vals,
			**l2_distances,
			'max_obs_age_ms': max(v for v in obs_ages.values() if v >= 0),
			'all_fresh': all(freshness.values()),
		}

		# Store in debug log
		self._obs_debug_log.append(record)

		# Print detailed log if debug mode enabled
		if self.debug_observations:
			max_age = record['max_obs_age_ms']
			stale_flag = " [STALE!]" if max_age > 100 else ""
			l2_str = f"front={l2_distances['front_l2']:.1f}, down={l2_distances['down_l2']:.1f}, third={l2_distances['third_l2']:.1f}"
			self.get_logger().info(
				f"=== OBS DEBUG [{inference_type}] inference #{self._inference_count}{stale_flag} ===\n"
				f"  Ages (ms): pose={obs_ages['pose_age_ms']:.1f}, front={obs_ages['front_age_ms']:.1f}, "
				f"down={obs_ages['down_age_ms']:.1f}, third={obs_ages['third_age_ms']:.1f}\n"
				f"  Fresh: pose={freshness['pose_fresh']}, front={freshness['front_fresh']}, "
				f"down={freshness['down_fresh']}, third={freshness['third_fresh']}\n"
				f"  L2 dist: {l2_str}\n"
				f"  Pose: [{pose_vals['x']:.3f}, {pose_vals['y']:.3f}, {pose_vals['z']:.3f}], "
				f"yaw={pose_vals['yaw_deg']:.1f}°\n"
				f"  Max age: {max_age:.1f}ms, All fresh: {record['all_fresh']}"
			)

		return record

	def _save_observation_snapshot(self, obs: dict, inference_id: int, inference_type: str):
		"""Save observation images to disk for debugging.

		Args:
			obs: Observation dictionary with images
			inference_id: Unique ID for this inference
			inference_type: 'initial' or 'prefetch'
		"""
		if not self.save_obs_snapshots or self._obs_snapshot_dir is None:
			return

		try:
			import cv2

			prefix = f"{self._obs_snapshot_dir}/inf{inference_id:04d}_{inference_type}"

			# Save front image
			if 'observation/image' in obs and obs['observation/image'] is not None:
				cv2.imwrite(f"{prefix}_front.png", obs['observation/image'])

			# Save wrist/down image
			if 'observation/wrist_image' in obs and obs['observation/wrist_image'] is not None:
				cv2.imwrite(f"{prefix}_down.png", obs['observation/wrist_image'])

			# Save third POV image
			if 'observation/3pov_1' in obs and obs['observation/3pov_1'] is not None:
				cv2.imwrite(f"{prefix}_third.png", obs['observation/3pov_1'])

			# Save metadata
			import json
			meta = {
				'inference_id': inference_id,
				'inference_type': inference_type,
				'wall_time': time.time(),
				'pose': self._latest_pose.tolist() if self._latest_pose is not None else None,
				'gripper': self._latest_gripper,
				'obs_ages_ms': {
					'pose': (time.monotonic() - self._t_pose) * 1000 if self._t_pose > 0 else -1,
					'front': (time.monotonic() - self._t_front) * 1000 if self._t_front > 0 else -1,
					'down': (time.monotonic() - self._t_down) * 1000 if self._t_down > 0 else -1,
					'third': (time.monotonic() - self._t_third) * 1000 if self._t_third > 0 else -1,
				}
			}
			with open(f"{prefix}_meta.json", 'w') as f:
				json.dump(meta, f, indent=2)

		except Exception as e:
			self.get_logger().warn(f"Failed to save observation snapshot: {e}")

	def save_observation_debug_log(self):
		"""Save the observation debug log to a JSON file."""
		if not self._obs_debug_log:
			return

		try:
			import json
			import datetime
			filename = f"obs_debug_log_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
			with open(filename, 'w') as f:
				json.dump(self._obs_debug_log, f, indent=2)
			self.get_logger().info(f"Saved observation debug log to: {filename}")
			print(f"Observation debug log saved: {filename}")
		except Exception as e:
			self.get_logger().error(f"Failed to save observation debug log: {e}")

	# ----- RTC Payload Construction -----
	def _get_dynamic_inference_delay(self) -> int:
		"""Get inference delay based on measured latency.

		Returns rolling average of recent inference times in steps.
		"""
		if len(self._inference_time_history) == 0:
			return self.inference_delay  # Use initial estimate

		avg_time_s = sum(self._inference_time_history) / len(self._inference_time_history)
		# Convert seconds to steps (at rate_hz)
		delay_steps = int(np.ceil(avg_time_s * self.rate_hz))
		# Clamp to reasonable bounds
		delay_steps = max(1, min(delay_steps, self.execute_horizon - 1))
		return delay_steps

	def _build_rtc_payload(self, obs: dict, prev_action_chunk: np.ndarray) -> dict:
		"""Build RTC-specific payload for policy server.

		Args:
			obs: Observation dictionary
			prev_action_chunk: Remaining actions from previous chunk [remaining_steps, action_dim]

		Returns:
			Dictionary with RTC parameters for server
		"""
		original_length = prev_action_chunk.shape[0]

		# Pad prev_action_chunk to horizon length
		if prev_action_chunk.shape[0] < self.horizon:
			pad_length = self.horizon - prev_action_chunk.shape[0]
			# Pad with zeros (or could pad with last action repeated)
			prev_action_chunk = np.concatenate([
				prev_action_chunk,
				np.zeros((pad_length, prev_action_chunk.shape[1]), dtype=prev_action_chunk.dtype)
			], axis=0)

		# Use dynamic inference delay based on measured latency
		dynamic_delay = self._get_dynamic_inference_delay()

		if self.verbose:
			self.get_logger().info(
				f"RTC payload - prev_action_chunk: original_length={original_length}, "
				f"padded_length={prev_action_chunk.shape[0]}, "
				f"inference_delay={dynamic_delay} (dynamic), "
				f"prefix_attention_horizon={self.prefix_attention_horizon}"
			)

		payload = dict(obs)
		payload.update({
			"mode": "realtime",
			"horizon": self.horizon,
			"prev_action_chunk": prev_action_chunk.tolist(),
			"inference_delay": dynamic_delay,
			"prefix_attention_horizon": self.prefix_attention_horizon,
			"prefix_attention_schedule": self.prefix_attention_schedule,
			"max_guidance_weight": self.max_guidance_weight,
			"num_steps": self.num_denoise_steps,
		})

		return payload

	# ----- Inference Thread -----
	def _inference_loop(self):
		"""Inference thread: generates action chunks using RTC guidance."""
		self.get_logger().info("Inference thread started")

		# Wait for first observations
		while not self._shutdown_requested and not self._check_ready():
			time.sleep(0.01)

		if self._shutdown_requested:
			return

		# Generate initial chunk with RTC parameters (but no previous chunk)
		self.get_logger().info("Generating initial action chunk with RTC parameters...")

		# Wait for fresh observations if enabled
		t_total_start = time.time()
		wait_time = 0.0
		if self.wait_for_fresh_obs:
			wait_time = self._wait_for_fresh_observations(timeout_s=self.fresh_obs_timeout_s)

		obs, state_np = self._build_obs()

		# Log observation freshness BEFORE inference
		self._log_observation_freshness('initial', chunk_index=-1)
		self._save_observation_snapshot(obs, self._inference_count, 'initial')

		self.get_logger().info(
			f"Initial observation - pose: [{state_np[0]:.3f}, {state_np[1]:.3f}, {state_np[2]:.3f}, "
			f"yaw: {np.rad2deg(state_np[3]):.1f}°], gripper: {state_np[4]:.2f}"
		)

		# For initial chunk, use zero previous actions
		initial_prev_actions = np.zeros((self.horizon, 7), dtype=np.float32)
		initial_payload = self._build_rtc_payload(obs, initial_prev_actions)

		try:
			t0 = time.time()
			result = self.client.infer(initial_payload)
			inference_time = time.time() - t0
			total_time = time.time() - t_total_start  # wait_time + inference_time

			# Track TOTAL time (wait + inference) for dynamic delay
			# This ensures the delay accounts for observation latency
			self._inference_time_history.append(total_time)
			self._last_inference_time_steps = int(np.ceil(total_time * self.rate_hz))

			actions = np.array(result.get('actions', []), dtype=np.float32)

			self.get_logger().info(f"Server response keys: {list(result.keys())}")
			self.get_logger().info(
				f"Timing: wait={wait_time*1000:.1f}ms + inference={inference_time*1000:.1f}ms = "
				f"total={total_time*1000:.1f}ms ({self._last_inference_time_steps} steps @ {self.rate_hz}Hz)"
			)

			self.get_logger().info(f"Raw actions from server: shape={actions.shape}, dtype={actions.dtype}")

			if actions.ndim == 1:
				actions = actions.reshape(1, -1)

			# Ensure we have horizon steps
			if actions.shape[0] < self.horizon:
				pad = np.zeros((self.horizon - actions.shape[0], actions.shape[1]), dtype=actions.dtype)
				actions = np.concatenate([actions, pad], axis=0)

			# Log first and last actions
			self.get_logger().info(
				f"Initial chunk - first action: [{actions[0, 0]:.4f}, {actions[0, 1]:.4f}, "
				f"{actions[0, 2]:.4f}, {actions[0, 3]:.4f}], gripper: {actions[0, 4] if actions.shape[1] > 4 else 0.0:.4f}"
			)
			self.get_logger().info(
				f"Initial chunk - last action: [{actions[-1, 0]:.4f}, {actions[-1, 1]:.4f}, "
				f"{actions[-1, 2]:.4f}, {actions[-1, 3]:.4f}], gripper: {actions[-1, 4] if actions.shape[1] > 4 else 0.0:.4f}"
			)

			# Check if actions are all zeros (policy not working)
			action_norm = np.linalg.norm(actions[:, :4])
			if action_norm < 0.001:
				self.get_logger().error(
					"WARNING: Initial chunk actions are nearly zero! Policy may not be generating meaningful actions. "
					"Check that the policy server is running with RTC support."
				)
			else:
				self.get_logger().info(f"Action chunk norm: {action_norm:.4f} (looks good)")

			with self._lock:
				self._current_chunk = actions
				self._current_chunk_state = state_np[:4].copy()  # Store pose at inference time
				self._chunk_index = 0
				self._inference_count += 1

			# Log inference
			if self.action_logger:
				self.action_logger.log_inference(
					obs_summary={'pose': state_np[:4].tolist(), 'gripper': float(state_np[4])},
					actions=actions,
					inference_time_ms=total_time * 1000,
					inference_type='initial',
				)

			self.get_logger().info(
				f"Initial chunk generated: {actions.shape}, total_time={total_time*1000:.1f}ms"
			)

		except Exception as e:
			self.get_logger().error(f"Initial inference failed: {e}")
			return

		# Main inference loop
		while not self._shutdown_requested:
			try:
				# Check if we should prefetch
				# With kinetix blending: trigger prefetch at START of cycle so NEW chunk
				# is ready by the time we reach inference_delay
				with self._lock:
					chunk_index = self._chunk_index
					inference_delay = self._get_dynamic_inference_delay()

					# Trigger prefetch when:
					# 1. No prefetch in progress and no prefetched chunk ready
					# 2. We're early in the cycle (chunk_index < inference_delay)
					#    This gives inference time to complete before we need NEW
					# 3. We've executed at least a few steps (avoid triggering immediately)
					should_prefetch = (
						not self._prefetch_in_progress
						and self._prefetched_chunk is None
						and chunk_index >= 1  # At least 1 step executed
						and chunk_index <= inference_delay  # Still in OLD phase
					)

					if should_prefetch:
						self._prefetch_in_progress = True
						# For kinetix blending, prev_actions = current_chunk (OLD)
						# The server will use this for prefix attention guidance
						prev_actions = self._current_chunk.copy()

				if not should_prefetch:
					time.sleep(0.01)
					continue

				# Check observations are fresh
				if not self._check_ready():
					with self._lock:
						self._prefetch_in_progress = False
					time.sleep(0.01)
					continue

				# Wait for fresh observations if enabled
				t_total_start = time.time()
				wait_time = 0.0
				if self.wait_for_fresh_obs:
					wait_time = self._wait_for_fresh_observations(timeout_s=self.fresh_obs_timeout_s)

				# Build observation and RTC payload
				obs, state_np = self._build_obs()

				# Log observation freshness BEFORE inference
				self._log_observation_freshness('prefetch', chunk_index=chunk_index)
				self._save_observation_snapshot(obs, self._inference_count, 'prefetch')

				payload = self._build_rtc_payload(obs, prev_actions)

				if self.verbose:
					self.get_logger().info(
						f"Starting prefetch - chunk_idx={chunk_index}/{self.execute_horizon}, delay={inference_delay}"
					)
					self.get_logger().info(
						f"Current pose: [{state_np[0]:.3f}, {state_np[1]:.3f}, {state_np[2]:.3f}, "
						f"yaw: {np.rad2deg(state_np[3]):.1f}°], gripper: {state_np[4]:.2f}"
					)
					if prev_actions.shape[0] > 0:
						num_to_log = min(3, prev_actions.shape[0])
						log_msg = "Prev actions tail (first {}): ".format(num_to_log)
						for i in range(num_to_log):
							log_msg += f"[{prev_actions[i, 0]:.4f}, {prev_actions[i, 1]:.4f}, {prev_actions[i, 2]:.4f}]"
							if i < num_to_log - 1:
								log_msg += ", "
						self.get_logger().info(log_msg)
					else:
						self.get_logger().warn("Prev actions is EMPTY (chunk completed, no remaining actions)")

				# Run inference with RTC guidance
				t0 = time.time()
				result = self.client.infer(payload)
				inference_time = time.time() - t0
				total_time = time.time() - t_total_start  # wait_time + inference_time

				# Track TOTAL time (wait + inference) for dynamic delay
				self._inference_time_history.append(total_time)
				self._last_inference_time_steps = int(np.ceil(total_time * self.rate_hz))

				actions = np.array(result.get('actions', []), dtype=np.float32)

				if actions.ndim == 1:
					actions = actions.reshape(1, -1)

				# Ensure we have horizon steps
				if actions.shape[0] < self.horizon:
					pad = np.zeros((self.horizon - actions.shape[0], actions.shape[1]), dtype=actions.dtype)
					actions = np.concatenate([actions, pad], axis=0)

				# Log generated actions
				if self.verbose:
					self.get_logger().info(
						f"Prefetched chunk - first action: [{actions[0, 0]:.4f}, {actions[0, 1]:.4f}, "
						f"{actions[0, 2]:.4f}, {actions[0, 3]:.4f}], gripper: {actions[0, 4] if actions.shape[1] > 4 else 0.0:.4f}"
					)
					self.get_logger().info(
						f"Prefetched chunk - last action: [{actions[-1, 0]:.4f}, {actions[-1, 1]:.4f}, "
						f"{actions[-1, 2]:.4f}, {actions[-1, 3]:.4f}], gripper: {actions[-1, 4] if actions.shape[1] > 4 else 0.0:.4f}"
					)

				# Store prefetched chunk
				with self._lock:
					self._prefetched_chunk = actions
					self._prefetched_chunk_state = state_np[:4].copy()  # Store pose at inference time
					self._prefetch_in_progress = False
					self._inference_count += 1

				# Log inference
				if self.action_logger:
					self.action_logger.log_inference(
						obs_summary={'pose': state_np[:4].tolist(), 'gripper': float(state_np[4])},
						actions=actions,
						inference_time_ms=total_time * 1000,
						inference_type='prefetch',
						chunk_index=int(chunk_index),
					)

				if self.verbose:
					self.get_logger().info(
						f"Prefetched chunk ready: chunk_idx={chunk_index}/{self.execute_horizon}, "
						f"wait={wait_time*1000:.1f}ms + inference={inference_time*1000:.1f}ms = "
						f"total={total_time*1000:.1f}ms ({self._last_inference_time_steps} steps), "
						f"total_inferences={self._inference_count}"
					)

			except Exception as e:
				self.get_logger().error(f"Inference error: {e}")
				with self._lock:
					self._prefetch_in_progress = False
				time.sleep(0.1)

	# ----- Execution Thread -----
	def _execution_loop(self):
		"""Execution thread: executes actions following kinetix blending logic.

		Kinetix blending (eval_flow.py lines 119-136):
		- Each cycle executes exactly execute_horizon actions
		- Blended from: OLD[0:delay] + NEW[delay:exec_h]
		- After cycle: shift NEW by exec_h, use as OLD for next cycle

		This handles the case where:
		- OLD[0:delay] = actions to execute WHILE inference runs
		- NEW[delay:exec_h] = new actions that account for inference delay
		"""
		self.get_logger().info("Execution thread started")

		# Wait for initial chunk
		while not self._shutdown_requested:
			with self._lock:
				if self._current_chunk is not None:
					break
			time.sleep(0.01)

		if self._shutdown_requested:
			return

		self.get_logger().info("Starting action execution (kinetix blending mode)...")

		dt = 1.0 / self.rate_hz
		next_exec_time = time.monotonic() + dt

		# Execution state for blending
		# _current_chunk holds the "OLD" chunk being executed
		# _prefetched_chunk holds the "NEW" chunk when ready
		# _chunk_index tracks position within current execution cycle

		while not self._shutdown_requested:
			try:
				with self._lock:
					chunk_index = self._chunk_index
					inference_delay = self._get_dynamic_inference_delay()

					# Determine which action to execute based on kinetix blending:
					# - chunk_index < delay: use OLD[chunk_index]
					# - chunk_index >= delay: use NEW[chunk_index] (if available)

					if chunk_index < inference_delay:
						# Phase 1: Execute from OLD chunk while inference runs
						if self._current_chunk is None:
							time.sleep(0.01)
							continue
						action = self._current_chunk[chunk_index, :].copy()
						action_source = "OLD"
						inference_state = self._current_chunk_state.copy() if self._current_chunk_state is not None else np.zeros(4)

					else:
						# Phase 2: Execute from NEW chunk (accounting for delay)
						if self._prefetched_chunk is not None:
							# NEW chunk is ready, use it
							action = self._prefetched_chunk[chunk_index, :].copy()
							action_source = "NEW"

							# CRITICAL: At the OLD→NEW transition (chunk_index == delay),
							# continue from where OLD left off as one continuous trajectory.
							# RTC guidance ensures cumsum(OLD[0:delay]) == cumsum(NEW[0:delay]),
							# so we can seamlessly switch reference frames.
							if chunk_index == inference_delay:
								# Calculate end position after OLD phase: P_old + accumulated deltas
								old_inference_state = self._current_chunk_state.copy() if self._current_chunk_state is not None else np.zeros(4)
								end_position = np.array([
									old_inference_state[0] + self._total_del_x,
									old_inference_state[1] + self._total_del_y,
									old_inference_state[2] + self._total_del_z,
									old_inference_state[3] + self._total_del_yaw,
								], dtype=np.float32)

								# Reset accumulation - NEW deltas will be applied fresh from end_position
								self._total_del_x = 0.0
								self._total_del_y = 0.0
								self._total_del_z = 0.0
								self._total_del_yaw = 0.0

								# Use end_position as reference for NEW phase
								# Since RTC guidance makes cumsum(OLD[0:delay]) == cumsum(NEW[0:delay]),
								# end_position is equivalent to P_new + cumsum(NEW[0:delay])
								self._new_phase_reference_state = end_position.copy()
								inference_state = end_position.copy()

								if self.verbose:
									self.get_logger().info(
										f"OLD→NEW transition at idx={chunk_index}: "
										f"continuing from end_pos=[{end_position[0]:.4f}, {end_position[1]:.4f}, "
										f"{end_position[2]:.4f}, {end_position[3]:.4f}], reset total_del to 0"
									)

									# Diagnostic: Compare OLD and NEW chunks in overlap region
									old_chunk = self._current_chunk
									new_chunk = self._prefetched_chunk
									if old_chunk is not None and new_chunk is not None:
										old_cumsum = np.cumsum(old_chunk[:, :3], axis=0)
										new_cumsum = np.cumsum(new_chunk[:, :3], axis=0)
										self.get_logger().info(
											f"RTC Guidance Check - comparing OLD vs NEW cumsum:"
										)
										for check_idx in [0, inference_delay//2, inference_delay-1, inference_delay, inference_delay+5]:
											if check_idx < self.horizon:
												old_pos = old_cumsum[check_idx]
												new_pos = new_cumsum[check_idx]
												diff = np.linalg.norm(old_pos - new_pos)
												match_status = "✓" if diff < 0.1 else "✗" if diff > 0.5 else "~"
												self.get_logger().info(
													f"  idx={check_idx:2d}: OLD=[{old_pos[0]:.3f},{old_pos[1]:.3f},{old_pos[2]:.3f}] "
													f"NEW=[{new_pos[0]:.3f},{new_pos[1]:.3f},{new_pos[2]:.3f}] "
													f"diff={diff:.3f}m {match_status}"
												)
							else:
								# After transition, use the stored reference state
								if self._new_phase_reference_state is not None:
									inference_state = self._new_phase_reference_state.copy()
								else:
									inference_state = self._prefetched_chunk_state.copy() if self._prefetched_chunk_state is not None else np.zeros(4)
						elif self._current_chunk is not None and chunk_index < self.horizon:
							# Fallback: NEW not ready, continue with OLD
							action = self._current_chunk[chunk_index, :].copy()
							action_source = "OLD(fallback)"
							inference_state = self._current_chunk_state.copy() if self._current_chunk_state is not None else np.zeros(4)
							if self.verbose and chunk_index == inference_delay:
								self.get_logger().warn(
									f"Prefetch not ready at delay boundary! "
									f"chunk_idx={chunk_index}, delay={inference_delay}"
								)
						else:
							# No valid action available
							if self._prefetch_in_progress:
								if self.verbose and self._action_exec_count % 10 == 0:
									self.get_logger().warn("Waiting for prefetch to complete...")
							time.sleep(0.01)
							continue

					self._chunk_index += 1

					# Check if we've completed execute_horizon actions (end of cycle)
					if self._chunk_index >= self.execute_horizon:
						# End of cycle - prepare for next cycle (kinetix shift logic)
						if self._prefetched_chunk is not None:
							# Shift NEW chunk by execute_horizon and use as OLD for next cycle
							# next_action_chunk = NEW[exec_h:] + zeros
							old_first = self._current_chunk[0, :4].copy() if self._current_chunk is not None else np.zeros(4)
							shifted_chunk = self._prefetched_chunk[self.execute_horizon:, :]

							# Pad back to horizon length
							if shifted_chunk.shape[0] < self.horizon:
								pad = np.zeros((self.horizon - shifted_chunk.shape[0], shifted_chunk.shape[1]), dtype=shifted_chunk.dtype)
								shifted_chunk = np.concatenate([shifted_chunk, pad], axis=0)

							new_first = shifted_chunk[0, :4].copy()

							# CRITICAL: Compute cycle end position - where we actually are after this cycle
							# This is the reference we've been using + accumulated deltas
							if self._new_phase_reference_state is not None:
								# We were in NEW phase, use NEW phase reference + accumulated deltas
								cycle_end_position = np.array([
									self._new_phase_reference_state[0] + self._total_del_x,
									self._new_phase_reference_state[1] + self._total_del_y,
									self._new_phase_reference_state[2] + self._total_del_z,
									self._new_phase_reference_state[3] + self._total_del_yaw,
								], dtype=np.float32)
							else:
								# Fallback: use OLD reference + accumulated deltas
								old_ref = self._current_chunk_state if self._current_chunk_state is not None else np.zeros(4)
								cycle_end_position = np.array([
									old_ref[0] + self._total_del_x,
									old_ref[1] + self._total_del_y,
									old_ref[2] + self._total_del_z,
									old_ref[3] + self._total_del_yaw,
								], dtype=np.float32)

							self._current_chunk = shifted_chunk
							# Use cycle end position as reference for next cycle, NOT the stale prefetch state
							self._current_chunk_state = cycle_end_position.copy()
							self._chunk_index = 0
							self._prefetched_chunk = None
							self._prefetched_chunk_state = None
							self._chunk_swap_count += 1

							# Reset delta accumulators and phase reference for new cycle
							self._total_del_x = 0.0
							self._total_del_y = 0.0
							self._total_del_z = 0.0
							self._total_del_yaw = 0.0
							self._new_phase_reference_state = None  # Clear for next cycle's transition

							if self.verbose:
								self.get_logger().info(
									f"Cycle #{self._chunk_swap_count} complete: "
									f"executed {self.execute_horizon} actions (delay={inference_delay})"
								)
								self.get_logger().info(
									f"  Cycle end position: [{cycle_end_position[0]:.4f}, {cycle_end_position[1]:.4f}, "
									f"{cycle_end_position[2]:.4f}, {cycle_end_position[3]:.4f}]"
								)
								self.get_logger().info(
									f"  OLD[0]: [{old_first[0]:.4f}, {old_first[1]:.4f}, {old_first[2]:.4f}]"
								)
								self.get_logger().info(
									f"  Shifted NEW[0]: [{new_first[0]:.4f}, {new_first[1]:.4f}, {new_first[2]:.4f}]"
								)
						else:
							# No prefetch ready - either wait or extend into OLD chunk
							if self._chunk_index < self.horizon:
								# Can continue with OLD chunk temporarily
								if self.verbose:
									self.get_logger().warn(
										f"End of cycle but no prefetch ready. "
										f"Extending into OLD chunk (idx={self._chunk_index})"
									)
							else:
								# Truly stuck - wait for prefetch
								if self.verbose:
									self.get_logger().warn("Waiting for prefetch at end of cycle...")
								self._chunk_index = self.execute_horizon  # Stay at boundary
								time.sleep(0.01)
								continue

					# Current state (for gripper and logging)
					current_state_np = np.zeros((7,), dtype=np.float32)
					current_state_np[:4] = self._latest_pose if self._latest_pose is not None else np.zeros(4)
					current_state_np[4] = self._latest_gripper if self._latest_gripper is not None else 0.0

					# For delta actions, use inference-time state for position calculations
					# Actions are waypoints relative to the observation when inference was taken
					state_for_deltas = np.zeros((7,), dtype=np.float32)
					state_for_deltas[:4] = inference_state  # Pose at inference time
					state_for_deltas[4] = current_state_np[4]  # Current gripper for gripper handling

					# Save for logging outside lock
					log_action_source = action_source
					log_chunk_index = chunk_index
					log_inference_delay = inference_delay
					log_inference_state = inference_state.copy()

				# Execute action
				try:
					if self.absolute_actions:
						# For absolute actions: use values directly as positions
						abs_x, abs_y, abs_z, abs_yaw = float(action[0]), float(action[1]), float(action[2]), float(action[3])

						# Calculate error from current pose
						error_xyz = np.linalg.norm([abs_x - current_state_np[0], abs_y - current_state_np[1], abs_z - current_state_np[2]])
						error_yaw = abs(abs_yaw - current_state_np[3])

						if self._action_exec_count < 10 or (self.verbose and self._action_exec_count % 5 == 0):
							self.get_logger().info(
								f"Action #{self._action_exec_count} [{log_action_source}] (ABSOLUTE): "
								f"idx={log_chunk_index}/{self.execute_horizon}, "
								f"target=[{abs_x:.3f}, {abs_y:.3f}, {abs_z:.3f}, yaw: {np.rad2deg(abs_yaw):.1f}°], "
								f"error: xyz={error_xyz:.4f}m"
							)

						self.publish_movement(
							current_state_np, abs_x, abs_y, abs_z, abs_yaw, action,
							legacy_actions=False, action_delay=self.action_delay
						)

						# Log action
						if self.action_logger:
							self.action_logger.log_action(
								action=action,
								current_pose=current_state_np[:4],
								target_pose=np.array([abs_x, abs_y, abs_z, abs_yaw]),
								gripper_cmd=self._last_published_gripper,
								chunk_idx=log_chunk_index,
								inference_count=self._inference_count,
								action_mode='absolute',
								action_source=log_action_source,
								cycle_count=self._chunk_swap_count,
								inference_delay=log_inference_delay,
							)
					else:
						# For delta actions: accumulate deltas
						# These are waypoints relative to inference-time pose (state_for_deltas)
						del_x, del_y, del_z, del_yaw = float(action[0]), float(action[1]), float(action[2]), float(action[3])
						self._total_del_x += del_x
						self._total_del_y += del_y
						self._total_del_z += del_z
						self._total_del_yaw += del_yaw

						# Calculate magnitude of this step
						step_magnitude = np.linalg.norm([del_x, del_y, del_z])

						if self._action_exec_count < 10 or (self.verbose and self._action_exec_count % 5 == 0):
							self.get_logger().info(
								f"Action #{self._action_exec_count} [{log_action_source}] (DELTA): "
								f"idx={log_chunk_index}/{self.execute_horizon}, "
								f"delta=[{del_x:.4f}, {del_y:.4f}, {del_z:.4f}] (mag={step_magnitude:.4f}m), "
								f"inf_state=[{log_inference_state[0]:.3f}, {log_inference_state[1]:.3f}, {log_inference_state[2]:.3f}]"
							)

						# Use inference-time state for position calculation (target = inference_pose + accumulated_deltas)
						self.publish_movement(
							state_for_deltas, self._total_del_x, self._total_del_y, self._total_del_z, self._total_del_yaw, action,
							legacy_actions=self.legacy_actions, action_delay=self.action_delay
						)

						# Log action
						if self.action_logger:
							target_pose = np.array([
								state_for_deltas[0] + self._total_del_x if not self.legacy_actions else state_for_deltas[0] - self._total_del_x,
								state_for_deltas[1] + self._total_del_y if not self.legacy_actions else state_for_deltas[1] - self._total_del_y,
								state_for_deltas[2] + self._total_del_z if not self.legacy_actions else state_for_deltas[2] - self._total_del_z,
								state_for_deltas[3] + self._total_del_yaw if not self.legacy_actions else state_for_deltas[3] - self._total_del_yaw,
							])
							self.action_logger.log_action(
								action=action,
								current_pose=current_state_np[:4],
								target_pose=target_pose,
								gripper_cmd=self._last_published_gripper,
								chunk_idx=log_chunk_index,
								inference_count=self._inference_count,
								action_mode='delta',
								total_delta=[self._total_del_x, self._total_del_y, self._total_del_z, self._total_del_yaw],
								action_source=log_action_source,
								cycle_count=self._chunk_swap_count,
								inference_delay=log_inference_delay,
								inference_state=log_inference_state.tolist(),
							)

					# Log gripper debug data
					self.log_gripper_debug(action, self._last_published_gripper)

					self._action_exec_count += 1

					if self.verbose and self._action_exec_count % 10 == 0:
						self.get_logger().info(
							f"===== Summary: Action #{self._action_exec_count}: "
							f"cycle_idx={log_chunk_index}/{self.execute_horizon}, "
							f"delay={log_inference_delay}, source={log_action_source}, "
							f"gripper={self._last_published_gripper:.1f}, "
							f"prefetch={'ready' if self._prefetched_chunk is not None else 'pending'} ====="
						)

				except Exception as e:
					# Handle case where node is being destroyed during publish
					if "InvalidHandle" in str(type(e)) or "Destroyable" in str(e):
						self.get_logger().info("Node shutting down during action execution")
						break
					else:
						raise

				# Sleep until next execution time
				now = time.monotonic()
				sleep_time = next_exec_time - now

				# When action_delay >= dt, it dominates timing so reset the reference
				# to avoid cumulative "late" warnings
				if self.action_delay >= dt:
					# action_delay already provides the pacing, just update reference
					next_exec_time = now + dt
				elif sleep_time > 0:
					time.sleep(sleep_time)
					next_exec_time += dt
				else:
					if sleep_time < -0.05:  # More than 50ms late
						self.get_logger().warn(f"Execution running {-sleep_time*1000:.1f}ms late")
					next_exec_time += dt

			except Exception as e:
				self.get_logger().error(f"Execution error: {e}")
				time.sleep(0.1)


def main(args=None):
	parser = argparse.ArgumentParser(description='Real-Time Chunking Policy Node for Drone Control')

	# Timing
	parser.add_argument('--rate_hz', type=float, default=10.0, help='Action execution rate in Hz')
	parser.add_argument('--action_delay', type=float, default=0.12, help='Delay after publishing each action')

	# Task/prompt
	parser.add_argument('--task', type=str, default=None, choices=list(tasks.keys()), help='Task name')
	parser.add_argument('--prompt', type=str, default=None, help='Custom prompt (overrides task)')

	# RTC parameters
	parser.add_argument('--horizon', type=int, default=50, help='Action chunk horizon')
	parser.add_argument('--execute_horizon', type=int, default=25, help='Number of actions to execute per chunk (paper: min_exec_horizon=25)')
	parser.add_argument('--inference_delay', type=int, default=8, help='Initial inference delay estimate in steps (updated dynamically)')
	parser.add_argument('--prefix_attention_horizon', type=int, default=25, help='How many steps to guide toward previous chunk (paper: overlap=25)')
	parser.add_argument('--prefix_attention_schedule', type=str, default='linear', choices=['exp', 'linear', 'ones', 'zeros'], help='Prefix attention weight schedule')
	parser.add_argument('--max_guidance_weight', type=float, default=5.0, help='Maximum guidance weight for RTC')
	parser.add_argument('--num_denoise_steps', type=int, default=5, help='Number of denoising steps')

	# Prefetch control
	parser.add_argument('--prefetch_margin', type=int, default=12, help='Start prefetching when this many steps remain')
	parser.add_argument('--min_exec_before_prefetch', type=int, default=15, help='Minimum steps to execute before prefetching')

	# Action format
	parser.add_argument('--legacy_actions', action='store_true', default=False, help='Use legacy action format')
	parser.add_argument('--absolute_actions', action='store_true', default=False, help='Use absolute actions instead of delta')
	parser.add_argument('--disable_yaw', action='store_true', default=False, help='Disable yaw control')

	# Gripper
	parser.add_argument('--grip_threshold', type=float, default=0.05, help='Gripper toggle threshold')
	parser.add_argument('--gripper_open_consensus', type=int, default=5, help='Consecutive open commands needed to open gripper')
	parser.add_argument('--debug_gripper', action='store_true', default=False, help='Enable gripper debugging')

	# Policy server
	parser.add_argument('--policy_host', type=str, default='moraband', help='Policy server host')
	parser.add_argument('--policy_port', type=int, default=8000, help='Policy server port')

	# Observation freshness
	parser.add_argument('--staleness_threshold', type=float, default=0.5, help='Staleness threshold in seconds for inference')
	parser.add_argument('--wait_for_fresh_obs', action='store_true', default=True, help='Wait for fresh observations before inference (recommended)')
	parser.add_argument('--no_wait_for_fresh_obs', action='store_true', default=False, help='Disable waiting for fresh observations')
	parser.add_argument('--fresh_obs_timeout', type=float, default=0.5, help='Timeout in seconds for waiting for fresh observations')

	# Image processing
	parser.add_argument('--resize', type=int, default=255, help='Image resize dimension')

	# Debugging
	parser.add_argument('--verbose', action='store_true', default=True, help='Verbose logging')
	parser.add_argument('--log_actions', action='store_true', default=False, help='Log all actions to file for analysis')
	parser.add_argument('--debug_observations', action='store_true', default=False, help='Log detailed observation timing at each inference')
	parser.add_argument('--save_obs_snapshots', action='store_true', default=False, help='Save observation images for each inference')

	cli_args, _ = parser.parse_known_args()

	rclpy.init(args=args)
	node = DronePolicyNodeRTC(
		rate_hz=cli_args.rate_hz,
		action_delay=cli_args.action_delay,
		task=cli_args.task,
		prompt=cli_args.prompt,
		horizon=cli_args.horizon,
		execute_horizon=cli_args.execute_horizon,
		inference_delay=cli_args.inference_delay,
		prefix_attention_horizon=cli_args.prefix_attention_horizon,
		prefix_attention_schedule=cli_args.prefix_attention_schedule,
		max_guidance_weight=cli_args.max_guidance_weight,
		num_denoise_steps=cli_args.num_denoise_steps,
		prefetch_margin=cli_args.prefetch_margin,
		min_exec_before_prefetch=cli_args.min_exec_before_prefetch,
		legacy_actions=cli_args.legacy_actions,
		absolute_actions=cli_args.absolute_actions,
		disable_yaw=cli_args.disable_yaw,
		grip_threshold=cli_args.grip_threshold,
		gripper_open_consensus=cli_args.gripper_open_consensus,
		debug_gripper=cli_args.debug_gripper,
		policy_host=cli_args.policy_host,
		policy_port=cli_args.policy_port,
		staleness_threshold_s=cli_args.staleness_threshold,
		wait_for_fresh_obs=cli_args.wait_for_fresh_obs and not cli_args.no_wait_for_fresh_obs,
		fresh_obs_timeout_s=cli_args.fresh_obs_timeout,
		resize_hw=cli_args.resize,
		verbose=cli_args.verbose,
		log_actions=cli_args.log_actions,
		debug_observations=cli_args.debug_observations,
		save_obs_snapshots=cli_args.save_obs_snapshots,
	)

	def signal_handler(_sig, _frame):
		print("\nShutdown requested (Ctrl+C)...")
		node._shutdown_requested = True
		if node.debug_gripper:
			node.save_gripper_debug_graph()
		if node.action_logger:
			node.action_logger.close()
		# Save observation debug log
		if node._obs_debug_log:
			node.save_observation_debug_log()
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
