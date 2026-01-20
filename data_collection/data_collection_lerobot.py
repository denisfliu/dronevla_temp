#!/usr/bin/env python3
"""
Data collection node that subscribes to compressed image topics, decodes and resizes them to (256,256,3),
synchronizes state information (pose, gripper, pilot velocity setpoints) along with third‐person views,
and finally saves the collected trajectories into a LeRobot dataset.
"""

import threading
import numpy as np
import pygame
import os
import time
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, TwistStamped
from std_msgs.msg import Float32
from sensor_msgs.msg import CompressedImage, Image
from cv_bridge import CvBridge
import cv2
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
from message_filters import ApproximateTimeSynchronizer, Subscriber
import re

# Imports for saving as a LeRobot dataset.
import shutil
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from lerobot.common.constants import HF_LEROBOT_HOME
from datetime import datetime

# Define desired image size
TARGET_SIZE = (256, 256)

class DataSyncDroneNode(Node):
    def __init__(self):
        super().__init__('data_sync_drone_node')
        self.bridge = CvBridge()

        # QoS settings
        qos_profile = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST
        )
        qos_profile_reliable = QoSProfile(depth=30, reliability=ReliabilityPolicy.RELIABLE)

        # Subscribers for state information using message_filters.
        self.pos_sub = Subscriber(self, PoseStamped, '/vrpn_mocap/fmu/pose', qos_profile=qos_profile)
        
        # Subscribers for third-person cameras (compressed images)
        self.third_cam1_sub = Subscriber(self, CompressedImage, '/camera1/image_compressed')

        # Synchronize state and third-person cameras
        self.sync = ApproximateTimeSynchronizer(
            [self.pos_sub, self.third_cam1_sub],
            queue_size=10,
            slop=0.1,
            allow_headerless=False
        )
        self.sync.registerCallback(self.synced_callback)
        self.traj_buffer = []
        
        # Drone cameras (front and wrist) are handled separately.
        self.create_subscription(
            Image,
            '/hires_front_small_color',
            self.drone_front_callback,
            1
        )
        self.create_subscription(
            Image,
            '/hires_down_small_color',
            self.drone_wrist_callback,
            1
        )
        
        # Subscribe to gripper state
        self.create_subscription(Float32, "/gripper_state", self.gripper_callback, 1)
        
        # Subscribe to pilot commanded velocity setpoint
        self.create_subscription(
            TwistStamped,
            '/pilot/cmd_vel_setpoint',
            self.pilot_cmd_vel_callback,
            10
        )

        # Buffers for drone images
        self.front_image_buffer = None
        self.wrist_image_buffer = None
        
        # Buffer for pilot commanded velocity setpoint
        self.pilot_cmd_vel_buffer = np.zeros(4, dtype=np.float32)  # vx, vy, vz, yaw_rate (NEU frame)

        # Data storage for trajectory frames.
        self.frames = []
        self.prev_state = None
        self.gripper_val = 0.0

        # Pygame initialization for keyboard events
        pygame.init()
        self.screen = pygame.display.set_mode((300, 200))
        self.is_recording = False

        self.get_logger().info("DataSyncDroneNode initialized and waiting for data...")

    def gripper_callback(self, msg):
        self.gripper_val = msg.data
    
    def pilot_cmd_vel_callback(self, msg: TwistStamped):
        """Store pilot commanded velocity setpoint (NEU frame, CCW-positive yaw)"""
        self.pilot_cmd_vel_buffer = np.array([
            msg.twist.linear.x,   # vx (North)
            msg.twist.linear.y,   # vy (East)
            msg.twist.linear.z,   # vz (Up)
            msg.twist.angular.z   # yaw_rate (CCW-positive)
        ], dtype=np.float32)
        
    def drone_front_callback(self, msg: Image):
        try:
            img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            self.front_image_buffer = cv2.resize(img, TARGET_SIZE)
        except Exception as e:
            self.get_logger().error(f"Drone front image decode failed: {e}")

    def drone_wrist_callback(self, msg: Image):
        try:
            img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            self.wrist_image_buffer = cv2.resize(img, TARGET_SIZE)
        except Exception as e:
            self.get_logger().error(f"Drone wrist image decode failed: {e}")

    def synced_callback(self, 
                        pos_msg: PoseStamped,
                        third_cam1_msg: CompressedImage):
        # Only record if demo is running.
        if not self.is_recording:
            return

        # Decode third-person camera images.
        try:
            third_person_1 = self.bridge.compressed_imgmsg_to_cv2(third_cam1_msg, desired_encoding='bgr8')
            third_person_1 = cv2.resize(third_person_1, TARGET_SIZE)
        except Exception as e:
            self.get_logger().error(f"Third-person image conversion failed: {e}")
            return

        # Ensure drone camera buffers are available.
        if self.front_image_buffer is None or self.wrist_image_buffer is None:
            self.get_logger().warn("Drone camera buffers not ready; skipping frame.")
            return

        # Compute state from pos_msg.
        pos = pos_msg.pose.position
        orient = pos_msg.pose.orientation
        x_pos, y_pos, z_pos = pos.x, pos.y, pos.z
        
        # Convert orientation quaternion to Euler angles.
        quat = np.array([orient.x, orient.y, orient.z, orient.w])
        try:
            from scipy.spatial.transform import Rotation as R
            roll, pitch, yaw = R.from_quat(quat).as_euler('xyz', degrees=False)
        except Exception as e:
            self.get_logger().error(f"Quaternion conversion failed: {e}")
            return

        # Use gripper value
        gripper = 1.0 if self.gripper_val != 0.0 else 0.0

        # Construct extended state vector:
        # [x, y, z, yaw, gripper, 0, 0]
        # Total: 7 elements (base state only, no velocity state)
        full_state = np.array([x_pos, y_pos, z_pos, yaw, gripper, 0.0, 0.0], dtype=np.float32)

        # Compute action as delta of the state plus the pilot commanded velocity setpoint
        # Action will be: [delta_x, delta_y, delta_z, delta_yaw, delta_gripper, 0, 0, cmd_vx, cmd_vy, cmd_vz, cmd_yaw_rate]
        # Total action dimensions: 7 (deltas) + 4 (pilot cmd_vel) = 11
        if self.prev_state is None:
            state_delta = np.zeros(7, dtype=np.float32)
        else:
            state_delta = self.compute_action_delta(self.prev_state, full_state)
        
        # Concatenate state delta with pilot commanded velocity
        action = np.concatenate([
            state_delta,
            self.pilot_cmd_vel_buffer
        ])
        
        self.prev_state = full_state.copy()

        # Construct frame data.
        frame = {
            "front_image": self.front_image_buffer.copy(),
            "wrist_image": self.wrist_image_buffer.copy(),
            "3pov_1": third_person_1,
            "state": full_state,
            "actions": action,
            "task": "language_instruction"
        }
        self.frames.append(frame)
        self.get_logger().debug(f"Frame recorded, total frames: {len(self.frames)}")

    def angular_difference(self, yaw_current, yaw_prev):
        """
        Compute the minimal difference between two yaw angles (in radians)
        wrapping the difference to the range [-pi, pi].
        """
        delta = yaw_current - yaw_prev
        delta = (delta + np.pi) % (2 * np.pi) - np.pi
        return delta

    def compute_action_delta(self, prev_state, state):
        """
        Compute the delta (difference) between current and previous state vectors,
        taking into account the circular nature of yaw (assumed at index 3).
        """
        state = np.array(state, dtype=np.float32)
        prev_state = np.array(prev_state, dtype=np.float32)

        # Compute the straightforward differences for the first 7 elements.
        delta = state[:7] - prev_state[:7]

        # Correct the yaw difference (index 3) using angular wrapping.
        delta[3] = self.angular_difference(state[3], prev_state[3])
        return delta

    def begin_demo(self):
        self.get_logger().info("Starting demonstration recording.")
        self.is_recording = True
        self.frames = []
        self.prev_state = None

    def end_demo(self):
        self.get_logger().info(f"Ending demonstration recording: {len(self.traj_buffer) + 1}")
        self.is_recording = False
        self.traj_buffer.append(self.frames)

    def save_demo(self):
        self.get_logger().info("Saving demonstration into LeRobot dataset...")

        # Define repository name for the dataset
        base_name = "10_24_penguin_grasp_new"
        parent_path = HF_LEROBOT_HOME / "jatucker"
        existing_dirs = [p.name for p in parent_path.glob(f"{base_name}_*") if p.is_dir()]
        existing_nums = set()
        pattern = re.compile(rf"^{re.escape(base_name)}_(\d+)(?:_.*)?$")
        for name in existing_dirs:
            match = pattern.match(name)
            if match:
                existing_nums.add(int(match.group(1)))
        
        # Find the first available number
        new_num = 0
        while new_num in existing_nums:
            new_num += 1

        REPO_NAME = f"jatucker/{base_name}_{new_num}"
        output_path = HF_LEROBOT_HOME / REPO_NAME
        print(f"Using REPO_NAME: {REPO_NAME}")
            
        # Create LeRobot dataset with pilot commanded velocity in actions
        dataset = LeRobotDataset.create(
            repo_id=REPO_NAME,
            robot_type="panda",
            fps=10,
            features={
                "image": {
                    "dtype": "image",
                    "shape": (256, 256, 3),
                    "names": ["height", "width", "channel"],
                },
                "wrist_image": {
                    "dtype": "image",
                    "shape": (256, 256, 3),
                    "names": ["height", "width", "channel"],
                },
                "3pov_1": {
                    "dtype": "image",
                    "shape": (256, 256, 3),
                    "names": ["height", "width", "channel"],
                },
                "state": {
                    "dtype": "float32",
                    "shape": (7,),  # x, y, z, yaw, gripper, 0, 0
                    "names": ["state"],
                },
                "actions": {
                    "dtype": "float32",
                    "shape": (11,),  # 7 state deltas + 4 pilot cmd_vel (vx, vy, vz, yaw_rate)
                    "names": ["actions"],
                },
            },
            image_writer_threads=10,
            image_writer_processes=5,
        )

        # Add frames to the dataset
        epi_index = 0
        for trajectory in self.traj_buffer:
            for frame in trajectory:
                dataset.add_frame({
                    "image": frame["front_image"],
                    "wrist_image": frame["wrist_image"],
                    "3pov_1": frame["3pov_1"],
                    "state": frame["state"],
                    "actions": frame["actions"],
                    "task": "grab the stuffed animal and put it in the blue bucket"
                })
            dataset.save_episode()
            epi_index += 1
            
        self.get_logger().info(f"Saved demonstration data to LeRobot dataset at {output_path}")
        raise KeyboardInterrupt

def monitor_keys(data_sync_node: DataSyncDroneNode):
    """
    Monitor keyboard events using pygame:
      - Press 'b' to begin recording.
      - Press 'e' to end recording.
      - Press 's' to save the recorded demo.
    """
    print("Press 'b' to begin, 'e' to end, and 's' to save the demonstration.")
    while rclpy.ok():
        for event in pygame.event.get():
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_b:
                    data_sync_node.begin_demo()
                elif event.key == pygame.K_e:
                    data_sync_node.end_demo()
                elif event.key == pygame.K_s:
                    data_sync_node.save_demo()
        time.sleep(0.1)

def main():
    rclpy.init()
    data_sync_node = DataSyncDroneNode()

    # Start ROS spinning in a separate thread.
    def spin_ros():
        rclpy.spin(data_sync_node)
    spin_thread = threading.Thread(target=spin_ros, daemon=True)
    spin_thread.start()

    # Start keyboard monitoring in another thread.
    key_thread = threading.Thread(target=monitor_keys, args=(data_sync_node,), daemon=True)
    key_thread.start()

    try:
        while rclpy.ok():
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        data_sync_node.destroy_node()
        rclpy.shutdown()
        spin_thread.join()
        key_thread.join()

if __name__ == '__main__':
    main()