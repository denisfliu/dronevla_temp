#!/usr/bin/env python3
"""
Data collection node that collects synchronized image-pose pairs and outputs them
in the NeRF/Gaussian Splatting JSON format with camera intrinsics and transform matrices.

Output structure:
- front_images/frame_XXXXX.png
- wrist_images/frame_XXXXX.png
- front_transforms.json (NeRF format)
- wrist_transforms.json (NeRF format)
"""

import threading
import numpy as np
import pygame
import time
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
from message_filters import ApproximateTimeSynchronizer, Subscriber
import json
from pathlib import Path
from datetime import datetime
from scipy.spatial.transform import Rotation as R

# Define desired image size (full resolution - no downscaling)
TARGET_SIZE = (1024, 768)

# Camera intrinsics from calibration (using the better calibration with RMS error 0.357)
CAMERA_INTRINSICS = {
    "w": TARGET_SIZE[0],
    "h": TARGET_SIZE[1],
    "fl_x": 512.56782693,  # Focal length X from camera matrix
    "fl_y": 511.19389777,  # Focal length Y from camera matrix
    "cx": 516.67384973,  # Principal point X
    "cy": 381.78151915,  # Principal point Y
    "k1": -.36636724,  # Radial distortion k1
    "k2": .2348899,  # Radial distortion k2
    "p1": .00188044,  # Tangential distortion p1
    "p2": -.00230792,  # Tangential distortion p2
    "camera_model": "OPENCV",
}

# Using the same intrinsics for both cameras (assumes identical cameras)
# If your front and wrist cameras have different intrinsics, you'll need separate calibrations
FRONT_CAMERA_INTRINSICS = CAMERA_INTRINSICS.copy()
WRIST_CAMERA_INTRINSICS = CAMERA_INTRINSICS.copy()


class SplattingDataCollectionNode(Node):
    def __init__(self):
        super().__init__("splatting_data_collection_node")
        self.bridge = CvBridge()

        # QoS settings
        qos_profile = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
        )

        # Subscribers for synchronized data collection
        self.pos_sub = Subscriber(
            self, PoseStamped, "/vrpn_mocap/fmu/pose", qos_profile=qos_profile
        )
        self.front_cam_sub = Subscriber(
            self, Image, "/hires_front_small_color", qos_profile=qos_profile
        )
        self.wrist_cam_sub = Subscriber(
            self, Image, "/hires_down_small_color", qos_profile=qos_profile
        )

        # Synchronize pose and camera data
        self.sync = ApproximateTimeSynchronizer(
            [self.pos_sub, self.front_cam_sub, self.wrist_cam_sub],
            queue_size=10,
            slop=0.15,
            allow_headerless=False,
        )
        self.sync.registerCallback(self.synced_callback)

        # Data storage
        self.front_frames = []
        self.wrist_frames = []
        self.is_recording = False
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.frame_counter = 0

        # Create output directory structure
        self.output_dir = Path(f"splatting_data_{self.session_id}")
        self.output_dir.mkdir(exist_ok=True)
        self.front_images_dir = self.output_dir / "front_images"
        self.wrist_images_dir = self.output_dir / "wrist_images"
        self.front_images_dir.mkdir(exist_ok=True)
        self.wrist_images_dir.mkdir(exist_ok=True)

        # Pygame initialization for keyboard events
        pygame.init()
        self.screen = pygame.display.set_mode((300, 200))

        self.get_logger().info(
            f"SplattingDataCollectionNode initialized. Output dir: {self.output_dir}"
        )

    def synced_callback(
        self, pos_msg: PoseStamped, front_img_msg: Image, wrist_img_msg: Image
    ):
        """Callback for synchronized pose and image data."""
        if not self.is_recording:
            return

        try:
            # Decode images
            front_img = self.bridge.imgmsg_to_cv2(
                front_img_msg, desired_encoding="bgr8"
            )
            wrist_img = self.bridge.imgmsg_to_cv2(
                wrist_img_msg, desired_encoding="bgr8"
            )

            # Convert BGR to RGB for saving as PNG
            front_img_rgb = cv2.cvtColor(front_img, cv2.COLOR_BGR2RGB)
            wrist_img_rgb = cv2.cvtColor(wrist_img, cv2.COLOR_BGR2RGB)

            # Generate frame filename
            frame_filename = f"frame_{self.frame_counter:05d}.png"

            # Save images
            front_img_path = self.front_images_dir / frame_filename
            wrist_img_path = self.wrist_images_dir / frame_filename

            cv2.imwrite(
                str(front_img_path), cv2.cvtColor(front_img_rgb, cv2.COLOR_RGB2BGR)
            )
            cv2.imwrite(
                str(wrist_img_path), cv2.cvtColor(wrist_img_rgb, cv2.COLOR_RGB2BGR)
            )

            # Extract transform matrix from pose
            transform_matrix = self.pose_to_transform_matrix(pos_msg)

            # Create frame data for front camera
            front_frame_data = {
                "file_path": f"front_images/{frame_filename}",
                "transform_matrix": transform_matrix,
                "colmap_im_id": self.frame_counter,
            }

            # Create frame data for wrist camera (same pose for now - you may want to add offset)
            wrist_frame_data = {
                "file_path": f"wrist_images/{frame_filename}",
                "transform_matrix": transform_matrix,  # You may want to apply camera offset here
                "colmap_im_id": self.frame_counter,
            }

            self.front_frames.append(front_frame_data)
            self.wrist_frames.append(wrist_frame_data)
            self.frame_counter += 1

            if self.frame_counter % 10 == 0:
                self.get_logger().info(f"Collected {self.frame_counter} frame pairs")

        except Exception as e:
            self.get_logger().error(f"Error processing synchronized data: {e}")

    def pose_to_transform_matrix(self, pos_msg: PoseStamped):
        """Convert ROS PoseStamped to 4x4 transform matrix for NeRF format."""
        pos = pos_msg.pose.position
        orient = pos_msg.pose.orientation

        # Position
        position = np.array([pos.x, pos.y, pos.z])

        # Quaternion (x, y, z, w)
        quaternion = np.array([orient.x, orient.y, orient.z, orient.w])

        try:
            # Convert quaternion to rotation matrix
            rotation = R.from_quat(quaternion)
            rotation_matrix = rotation.as_matrix()

            # Create 4x4 transform matrix
            transform_matrix = np.eye(4)
            transform_matrix[:3, :3] = rotation_matrix
            transform_matrix[:3, 3] = position

            return transform_matrix.tolist()

        except Exception as e:
            self.get_logger().error(f"Transform matrix conversion failed: {e}")
            return np.eye(4).tolist()

    def begin_recording(self):
        """Start recording image-pose pairs."""
        self.get_logger().info("Starting NeRF data collection.")
        self.is_recording = True
        self.front_frames = []
        self.wrist_frames = []
        self.frame_counter = 0

    def end_recording(self):
        """Stop recording."""
        self.get_logger().info(
            f"Ending recording. Collected {self.frame_counter} frame pairs."
        )
        self.is_recording = False

    def save_data(self):
        """Save collected data in NeRF JSON format."""
        if not self.front_frames or not self.wrist_frames:
            self.get_logger().warn("No data to save!")
            return

        self.get_logger().info(
            f"Saving {len(self.front_frames)} frames in NeRF format..."
        )

        # Create front camera transforms JSON
        front_transforms = {**FRONT_CAMERA_INTRINSICS, "frames": self.front_frames}

        # Create wrist camera transforms JSON
        wrist_transforms = {**WRIST_CAMERA_INTRINSICS, "frames": self.wrist_frames}

        # Save JSON files
        front_json_path = self.output_dir / "front_transforms.json"
        wrist_json_path = self.output_dir / "wrist_transforms.json"

        with open(front_json_path, "w") as f:
            json.dump(front_transforms, f, indent=4)

        with open(wrist_json_path, "w") as f:
            json.dump(wrist_transforms, f, indent=4)

        # Save summary
        self.save_summary()

        self.get_logger().info(f"NeRF data saved to {self.output_dir}")
        self.get_logger().info(f"Front transforms: {front_json_path}")
        self.get_logger().info(f"Wrist transforms: {wrist_json_path}")

    def save_summary(self):
        """Save summary statistics about the collected data."""
        if not self.front_frames:
            return

        # Extract positions from transform matrices
        positions = []
        for frame in self.front_frames:
            transform = np.array(frame["transform_matrix"])
            position = transform[:3, 3]
            positions.append(position)

        positions = np.array(positions)

        summary = {
            "session_id": self.session_id,
            "total_frames": len(self.front_frames),
            "image_resolution": TARGET_SIZE,
            "position_stats": {
                "mean": positions.mean(axis=0).tolist(),
                "std": positions.std(axis=0).tolist(),
                "min": positions.min(axis=0).tolist(),
                "max": positions.max(axis=0).tolist(),
            },
            "camera_intrinsics": {
                "front": FRONT_CAMERA_INTRINSICS,
                "wrist": WRIST_CAMERA_INTRINSICS,
            },
        }

        summary_path = self.output_dir / "summary.json"
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)

        self.get_logger().info(f"Summary saved to {summary_path}")


def monitor_keys(node: SplattingDataCollectionNode):
    """
    Monitor keyboard events using pygame:
      - Press 'b' to begin recording.
      - Press 'e' to end recording.
      - Press 's' to save the recorded data.
      - Press 'q' to quit.
    """
    print("=== NeRF/Gaussian Splatting Data Collection ===")
    print("Controls:")
    print("  'b' - Begin recording")
    print("  'e' - End recording")
    print("  's' - Save data")
    print("  'q' - Quit")
    print("===============================================")

    while rclpy.ok():
        for event in pygame.event.get():
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_b:
                    node.begin_recording()
                elif event.key == pygame.K_e:
                    node.end_recording()
                elif event.key == pygame.K_s:
                    node.save_data()
                elif event.key == pygame.K_q:
                    return
        time.sleep(0.1)


def main():
    rclpy.init()
    node = SplattingDataCollectionNode()

    # Start ROS spinning in a separate thread
    def spin_ros():
        rclpy.spin(node)

    spin_thread = threading.Thread(target=spin_ros, daemon=True)
    spin_thread.start()

    # Start keyboard monitoring
    key_thread = threading.Thread(target=monitor_keys, args=(node,), daemon=True)
    key_thread.start()

    try:
        while rclpy.ok():
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
        spin_thread.join()
        key_thread.join()


if __name__ == "__main__":
    main()
