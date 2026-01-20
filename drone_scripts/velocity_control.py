#!/usr/bin/env python3
"""
Control node that subscribes to policy velocity commands and sends them to PX4.
This runs on the drone and bridges between policy commands and PX4 offboard control.
"""

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import TwistStamped
from std_msgs.msg import Float32, Bool
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from px4_msgs.msg import OffboardControlMode, TrajectorySetpoint, VehicleCommand, VehicleStatus
import numpy as np
import subprocess
import time


class VelocityControlNode(Node):
    """Node for controlling a vehicle in offboard mode using velocity setpoints."""

    def __init__(self):
        super().__init__('velocity_control_node')

        self.get_logger().info("Velocity Control Node Alive!")

        # Configure QoS profile for PX4
        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        # Publishers to PX4
        self.offboard_control_mode_publisher = self.create_publisher(
            OffboardControlMode, '/fmu/in/offboard_control_mode', qos_profile)
        self.trajectory_setpoint_publisher = self.create_publisher(
            TrajectorySetpoint, '/fmu/in/trajectory_setpoint', qos_profile)
        self.vehicle_command_publisher = self.create_publisher(
            VehicleCommand, '/fmu/in/vehicle_command', qos_profile)

        # Subscribers from policy
        self.create_subscription(
            TwistStamped, '/policy/cmd_vel', self.policy_cmd_vel_callback, 10)
        self.create_subscription(
            Float32, '/policy/gripper', self.policy_gripper_callback, 10)

        # Subscriber for vehicle status and position
        self.vehicle_status_subscriber = self.create_subscription(
            VehicleStatus, '/fmu/out/vehicle_status',
            self.vehicle_status_callback, qos_profile)
        
        # Import VehicleLocalPosition for getting current position
        from px4_msgs.msg import VehicleLocalPosition
        self.vehicle_local_position_subscriber = self.create_subscription(
            VehicleLocalPosition, '/fmu/out/vehicle_local_position',
            self.vehicle_local_position_callback, qos_profile)

        # Subscriber for camera restart signal
        self.camera_restart_subscriber = self.create_subscription(
            Bool, '/camera_restart_request',
            self.camera_restart_callback, 10)

        # State
        self.vehicle_status = VehicleStatus()
        self.vehicle_local_position = None
        self.hover_position = None  # [x, y, z] in NED to maintain when hovering
        self.cmd_vel_neu = np.zeros(4, dtype=np.float32)  # [vx, vy, vz, yaw_rate] in NEU
        self.gripper_cmd = 0.0
        self.last_cmd_time = self.get_clock().now()
        self.hover_mode = False  # Track if we're in hover mode
        
        # Safety timeout (if no commands received for 0.5s, hover at current position)
        self.cmd_timeout_s = 0.5

        # Timer for control loop
        self.timer = self.create_timer(0.01, self.timer_callback)  # 100 Hz

        self.print_freq = 100
        self.print_count = 0

        self.get_logger().info("Waiting for policy commands on /policy/cmd_vel...")

    def vehicle_status_callback(self, msg):
        """Callback for vehicle status."""
        self.vehicle_status = msg

    def vehicle_local_position_callback(self, msg):
        """Callback for vehicle local position."""
        self.vehicle_local_position = msg

    def camera_restart_callback(self, msg):
        """Callback for camera restart request."""
        if msg.data:
            self.get_logger().warn("Received camera restart request - restarting voxl-camera-server...")
            try:
                subprocess.run(['systemctl', 'restart', 'voxl-camera-server'],
                             check=True,
                             timeout=10.0)
                self.get_logger().info("Successfully restarted voxl-camera-server")
            except subprocess.TimeoutExpired:
                self.get_logger().error("Camera restart timed out after 10 seconds")
            except subprocess.CalledProcessError as e:
                self.get_logger().error(f"Failed to restart camera server: {e}")
            except Exception as e:
                self.get_logger().error(f"Unexpected error restarting camera: {e}")

    def policy_cmd_vel_callback(self, msg: TwistStamped):
        """Receive velocity commands from policy (in NEU frame)."""
        self.cmd_vel_neu[0] = msg.twist.linear.x   # vx (North)
        self.cmd_vel_neu[1] = msg.twist.linear.y   # vy (East)
        self.cmd_vel_neu[2] = msg.twist.linear.z   # vz (Up)
        self.cmd_vel_neu[3] = msg.twist.angular.z  # yaw_rate (CCW-positive)
        self.last_cmd_time = self.get_clock().now()
        self.hover_mode = False  # Exit hover mode when new commands arrive

    def policy_gripper_callback(self, msg: Float32):
        """Receive gripper commands from policy."""
        self.gripper_cmd = msg.data

    def timer_callback(self) -> None:
        """Main control loop callback."""
        # Logging
        self.print_count = (self.print_count + 1) % self.print_freq
        if self.print_count % self.print_freq == 0:
            nav_state = "UNKNOWN"
            if self.vehicle_status.nav_state == 14:  # OFFBOARD
                nav_state = "OFFBOARD"
            elif self.vehicle_status.nav_state == 2:  # ALTCTL
                nav_state = "HOVER"
            else:
                nav_state = "MANUAL"
            
            mode_str = " [HOVER]" if self.hover_mode else ""
            self.get_logger().info(
                f'cmd_vel: [{self.cmd_vel_neu[0]:.2f}, {self.cmd_vel_neu[1]:.2f}, '
                f'{self.cmd_vel_neu[2]:.2f}] m/s, yaw_rate: {self.cmd_vel_neu[3]:.2f} rad/s | '
                f'Nav: {nav_state}{mode_str}'
            )
        
        # Always stream offboard control mode
        self.publish_offboard_control_mode()
        
        # Only send commands in offboard mode
        if self.vehicle_status.nav_state == 14:
            # Check for command timeout
            time_since_cmd = (self.get_clock().now() - self.last_cmd_time).nanoseconds / 1e9
            if time_since_cmd > self.cmd_timeout_s:
                if not self.hover_mode:
                    self.get_logger().warn(
                        f"No policy commands for {time_since_cmd:.2f}s - entering hover mode"
                    )
                    self.hover_mode = True
                    # Capture current position for hover
                    if self.vehicle_local_position is not None:
                        self.hover_position = [
                            self.vehicle_local_position.x,
                            self.vehicle_local_position.y,
                            self.vehicle_local_position.z
                        ]
                        self.get_logger().info(
                            f"Hovering at position: [{self.hover_position[0]:.2f}, "
                            f"{self.hover_position[1]:.2f}, {self.hover_position[2]:.2f}]"
                        )
                # Publish position hold
                self.publish_position_hold()
            else:
                # Publish velocity commands
                self.publish_velocity_setpoint(self.cmd_vel_neu)
    
    def publish_offboard_control_mode(self):
        """Publish offboard control mode (position or velocity depending on mode)."""
        msg = OffboardControlMode()
        if self.hover_mode:
            # Use position control for hovering
            # msg.position = True
            msg.position = False
            msg.velocity = True
        else:
            # Use velocity control for following policy
            msg.position = False
            msg.velocity = True
        msg.acceleration = False
        msg.attitude = False
        msg.body_rate = False
        msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        self.offboard_control_mode_publisher.publish(msg)

    def publish_velocity_setpoint(self, vel_neu: np.ndarray):
        """
        Publish velocity setpoint to PX4.
        
        Args:
            vel_neu: [vx, vy, vz, yaw_rate] in NEU frame
        """
        msg = TrajectorySetpoint()
        
        # Convert NEU to NED for PX4
        # NEU: North=x, East=y, Up=z
        # NED: North=x, East=y, Down=z
        msg.velocity[0] = float(vel_neu[0])   # vx: North (same)
        msg.velocity[1] = float(vel_neu[1])   # vy: East (same)
        msg.velocity[2] = -float(vel_neu[2])  # vz: Up -> Down (negate)
        
        # Yaw rate: CCW-positive (NEU) -> CW-positive (NED), so negate
        msg.yawspeed = -float(vel_neu[3])
        
        msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        self.trajectory_setpoint_publisher.publish(msg)

    def publish_position_hold(self):
        """
        Publish position hold command to maintain current position.
        """
        if self.hover_position is None:
            # If we don't have a hover position yet, try to get current position
            if self.vehicle_local_position is not None:
                self.hover_position = [
                    self.vehicle_local_position.x,
                    self.vehicle_local_position.y,
                    self.vehicle_local_position.z
                ]
            else:
                # Can't hover without position - just return
                return
        
        msg = TrajectorySetpoint()
        # Set position to current hover position (already in NED from PX4)
        msg.position[0] = float(self.hover_position[0])
        msg.position[1] = float(self.hover_position[1])
        msg.position[2] = float(self.hover_position[2])
        
        # Set NaN for yaw to maintain current heading
        msg.yaw = float('nan')
        
        msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        self.trajectory_setpoint_publisher.publish(msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    control_node = VelocityControlNode()
    
    try:
        rclpy.spin(control_node)
    except KeyboardInterrupt:
        control_node.get_logger().info("Keyboard interrupt - entering hover mode")
        # Enter hover mode on shutdown
        control_node.hover_mode = True
        if control_node.vehicle_local_position is not None:
            control_node.hover_position = [
                control_node.vehicle_local_position.x,
                control_node.vehicle_local_position.y,
                control_node.vehicle_local_position.z
            ]
        # Publish position hold commands
        for _ in range(20):
            control_node.publish_offboard_control_mode()
            control_node.publish_position_hold()
            time.sleep(0.01)
    finally:
        control_node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print(e)
