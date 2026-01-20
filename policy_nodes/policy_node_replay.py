#!/usr/bin/env python3

import rclpy
from rclpy.node import Node

import argparse
import time
import numpy as np
import pandas as pd
from typing import Optional

from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Float32MultiArray, Float32
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy


class PolicyNodeReplay(Node):
	"""Replays a recorded trajectory (episode) from a parquet file as setpoints.
	Publishes Float32MultiArray [x, y, z, yaw] to /control at a fixed rate.
	- Supports absolute or delta data
	- Optional alignment of the episode to current pose
	- Optional gripper playback if a column is provided
	"""

	def __init__(
		self,
		#, timing
		rate_hz: float = 10.0,
		hold_end_s: float = 0.5,
		loop: bool = False,
		#, dataset
		dataset_path: str = "",
		episode_id: Optional[int] = None,
		episode_index: Optional[int] = None,
		start_idx: int = 0,
		end_idx: Optional[int] = None,
		data_mode: str = "absolute",  # absolute|delta
		#, columns
		x_col: str = "x",
		y_col: str = "y",
		z_col: str = "z",
		yaw_col: str = "yaw",
		grip_col: Optional[str] = "gripper",
		#, alignment
		align_current_pose: bool = True,
		#, misc
		debug: bool = True,
	):
		super().__init__('policy_node_replay')
		self.get_logger().info("Initializing PolicyNodeReplay.")

		# QoS
		self._qos = QoSProfile(
			depth=10,
			reliability=ReliabilityPolicy.BEST_EFFORT,
			durability=DurabilityPolicy.VOLATILE,
			history=HistoryPolicy.KEEP_LAST,
		)

		# Params
		self.rate_hz = float(rate_hz)
		self.hold_end_s = float(hold_end_s)
		self.loop = bool(loop)
		self.dataset_path = str(dataset_path)
		self.episode_id = episode_id
		self.episode_index = episode_index
		self.start_idx = int(start_idx)
		self.end_idx = int(end_idx) if end_idx is not None else None
		self.data_mode = data_mode.lower()
		self.x_col, self.y_col, self.z_col, self.yaw_col = x_col, y_col, z_col, yaw_col
		self.grip_col = grip_col
		self.align_current_pose = bool(align_current_pose)
		self.debug = bool(debug)

		# State
		self._pose: Optional[np.ndarray] = None  # [x,y,z,yaw]
		self._traj_xyz_yaw: Optional[np.ndarray] = None  # [N,4]
		self._traj_grip: Optional[np.ndarray] = None  # [N,] or None
		self._offset_xyz_yaw: Optional[np.ndarray] = None  # [4]
		self._idx: int = 0
		self._done_hold_until: float = 0.0
		self._last_published_grip: float = 0.0

		# Publishers/Subscribers
		self.cmd_xyz_pub = self.create_publisher(Float32MultiArray, '/control', 10)
		self.cmd_gripper_pub = self.create_publisher(Float32, '/control_gripper', 10)
		self.create_subscription(PoseStamped, '/vrpn_mocap/fmu/pose', self._pose_cb, self._qos)

		# Load data
		self._load_episode()
		if self._traj_xyz_yaw is None or self._traj_xyz_yaw.shape[0] == 0:
			raise RuntimeError("No trajectory data to replay.")

		# Start timer
		self._timer = self.create_timer(1.0 / self.rate_hz, self._tick)

	def _pose_cb(self, msg: PoseStamped):
		pos = msg.pose.position
		quat = msg.pose.orientation
		try:
			from scipy.spatial.transform import Rotation as R
			yaw = R.from_quat([quat.x, quat.y, quat.z, quat.w]).as_euler('xyz')[2]
		except Exception:
			yaw = 0.0
		self._pose = np.array([pos.x, pos.y, pos.z, yaw], dtype=np.float32)

	def _load_episode(self):
		try:
			df = pd.read_parquet(self.dataset_path)
		except Exception as e:
			raise RuntimeError(f"Failed to read parquet: {e}")

	

        # Build trajectory array [N,4]
		x = df["state"].apply(lambda x: x[0])
		y = df["state"].apply(lambda x: x[1])
		z = df["state"].apply(lambda x: x[2])
		yaw = df["state"].apply(lambda x: x[3])
		traj = np.stack([x, y, z, yaw], axis=1)


		if self.data_mode == "delta":
            # Convert deltas to absolute by cumsum from initial (0) and shift by first pose when aligning
			traj[:, :3] = np.cumsum(traj[:, :3], axis=0)
			traj[:, 3] = np.cumsum(traj[:, 3], axis=0)

		self._traj_xyz_yaw = traj

        # Optional gripper
		g = df["state"].apply(lambda x: x[4])
		self._traj_grip = g

		self._idx = 0
		self._offset_xyz_yaw = None
		self._done_hold_until = 0.0
		self._last_published_grip = 0.0

	def _compute_target(self, idx: int) -> np.ndarray:
		base = self._traj_xyz_yaw[idx]
		# if self.align_current_pose and self._pose is not None:
		# 	if self._offset_xyz_yaw is None:
		# 		# Align first sample to current pose
		# 		self._offset_xyz_yaw = self._pose - self._traj_xyz_yaw[0]
		# 	return base + self._offset_xyz_yaw
		return base

	def _maybe_publish_gripper(self, idx: int):
		if self._traj_grip is None:
			return
		val = float(self._traj_grip[idx])
		# Interpret as binary if needed: >0.5 => 1 else 0
		out = 1.0 if val > 0.5 else 0.0
		if out != self._last_published_grip:
			self._last_published_grip = out
			msg = Float32()
			msg.data = out
			self.cmd_gripper_pub.publish(msg)

	def _tick(self):
		try:
			# End-of-trajectory hold and looping
			if self._idx >= self._traj_xyz_yaw.shape[0]:
				if self._done_hold_until == 0.0:
					self._done_hold_until = time.time() + self.hold_end_s
				if time.time() < self._done_hold_until:
					# Hold last target or current pose
					target = self._compute_target(self._traj_xyz_yaw.shape[0] - 1)
					self._publish_target(target)
					return
				# Reset or stop
				if self.loop:
					self._idx = 0
					self._done_hold_until = 0.0
					return
				else:
					return

			# Normal step
			target = self._compute_target(self._idx)
			self._publish_target(target)
			self._maybe_publish_gripper(self._idx)
			self._idx += 1
		except Exception as e:
			self.get_logger().error(f"replay tick error: {e}")

	def _publish_target(self, target: np.ndarray):
		cmd = Float32MultiArray()
		cmd.data = [float(target[0]), float(target[1]), float(target[2]), float(target[3])]
		self.cmd_xyz_pub.publish(cmd)


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument("--dataset_path", type=str, default="/home/javier/Downloads/poop/episode_000040.parquet")
	ap.add_argument("--episode_id", type=int, default=0)
	ap.add_argument("--episode_index", type=int, default=0)
	ap.add_argument("--start_idx", type=int, default=0)
	ap.add_argument("--end_idx", type=int, default=None)
	ap.add_argument("--data_mode", type=str, default="absolute", choices=["absolute", "delta"])
	ap.add_argument("--x_col", type=str, default="x")
	ap.add_argument("--y_col", type=str, default="y")
	ap.add_argument("--z_col", type=str, default="z")
	ap.add_argument("--yaw_col", type=str, default="yaw")
	ap.add_argument("--grip_col", type=str, default="gripper")
	ap.add_argument("--align_current_pose", action="store_true", default=True)
	ap.add_argument("--rate_hz", type=float, default=10.0)
	ap.add_argument("--hold_end_s", type=float, default=0.5)
	ap.add_argument("--loop", action="store_true", default=False)
	ap.add_argument("--debug", action="store_true", default=True)
	args, _ = ap.parse_known_args()

	rclpy.init()
	node = PolicyNodeReplay(
		rate_hz=args.rate_hz,
		hold_end_s=args.hold_end_s,
		loop=args.loop,
		dataset_path=args.dataset_path,
		episode_id=args.episode_id,
		episode_index=args.episode_index,
		start_idx=args.start_idx,
		end_idx=args.end_idx,
		data_mode=args.data_mode,
		x_col=args.x_col,
		y_col=args.y_col,
		z_col=args.z_col,
		yaw_col=args.yaw_col,
		grip_col=args.grip_col,
		align_current_pose=args.align_current_pose,
		debug=args.debug,
	)
	try:
		rclpy.spin(node)
	finally:
		node.destroy_node()
		rclpy.shutdown()


if __name__ == "__main__":
	main()
