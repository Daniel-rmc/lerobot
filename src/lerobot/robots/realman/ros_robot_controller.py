import logging
import time
import threading
import numpy as np
import roslibpy
from typing import Dict, Optional, Any
from lerobot.robots.realman.robot_controller import RobotController, ArmControlMode

class RosRobotController:
    """
    A RobotController implementation that sends commands via ROS (rosbridge)
    but reads state via the original SDK/UDP (using the original RobotController).
    """
    def __init__(self, robot_configs: dict, ros_host: str = 'localhost', ros_port: int = 9090):
        self.logger = logging.getLogger("RosRobotController")
        self.robot_configs = robot_configs
        
        # 1. Initialize the SDK controller for state reading (UDP)
        self.logger.info("Initializing SDK Controller for state reading...")
        self.sdk_controller = RobotController(robot_configs)
        
        # 2. Initialize ROS client for sending commands
        self.logger.info(f"Connecting to ROS Bridge at {ros_host}:{ros_port}...")
        self.client = roslibpy.Ros(host=ros_host, port=ros_port)
        self.client.run(timeout=10)
        
        # 3. Create Publishers
        self.publishers = {}
        self.topics = {
            'left_arm': '/teleoperation/left_cmd',
            'right_arm': '/teleoperation/right_cmd'
        }
        
        for arm_name, topic in self.topics.items():
            # Check if this arm is in our config
            if arm_name in robot_configs:
                pub = roslibpy.Topic(self.client, topic, 'deeptouch_interface/msg/TeleOptCmd')
                pub.advertise()
                self.publishers[arm_name] = pub
                self.logger.info(f"Advertised topic: {topic}")

        self.connected_arms = self.sdk_controller.connected_arms

    def get_all_states(self) -> Dict[str, Optional[Dict]]:
        """Delegate state reading to the SDK controller"""
        return self.sdk_controller.get_all_states()

    def send_command(self, arm_name: str, command: ArmControlMode, data: np.ndarray, gripper_close: bool = False) -> bool:
        """
        Send command via ROS.
        We map the ArmControlMode and data to TeleOptCmd message.
        """
        if arm_name not in self.publishers:
            self.logger.error(f"No publisher for arm: {arm_name}")
            return False

        try:
            # Construct TeleOptCmd message
            msg = {
                "is_follow": True,
                "is_calibrate_start_pose": False,
                "is_absolute_pose": False, # Default to relative? Or Absolute?
                "is_initial_pose": False,
                "hand_pose": {
                    "position": {"x": 0.0, "y": 0.0, "z": 0.0},
                    "orientation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0}
                },
                "gripper_cmd": bool(gripper_close),
                "record_state": "",
                "scale": 1.0
            }

            # Map command to message fields
            if command == ArmControlMode.ABSOLUTE_CART_POSE:
                msg["is_absolute_pose"] = True
                # data is [x, y, z, qx, qy, qz, qw]
                if len(data) == 7:
                    msg["hand_pose"]["position"]["x"] = float(data[0])
                    msg["hand_pose"]["position"]["y"] = float(data[1])
                    msg["hand_pose"]["position"]["z"] = float(data[2])
                    msg["hand_pose"]["orientation"]["x"] = float(data[3])
                    msg["hand_pose"]["orientation"]["y"] = float(data[4])
                    msg["hand_pose"]["orientation"]["z"] = float(data[5])
                    msg["hand_pose"]["orientation"]["w"] = float(data[6])
                else:
                    self.logger.warning(f"ABSOLUTE_CART_POSE expects 7 values, got {len(data)}")
                    return False

            elif command == ArmControlMode.OSC_CARTESIAN_POSE:
                # Usually delta pose, but let's see how we want to handle it.
                # If we are just passing through what we got from Teleop (which was absolute),
                # we should use ABSOLUTE_CART_POSE.
                # If we are sending deltas, we set is_absolute_pose = False
                # But TeleOptCmd message definition suggests it supports both.
                # For now, let's assume we mostly use Absolute Pose for recording replay.
                pass
            
            # Publish
            self.publishers[arm_name].publish(roslibpy.Message(msg))
            return True

        except Exception as e:
            self.logger.error(f"Error sending ROS command to {arm_name}: {e}")
            return False

    def disconnect_all(self):
        self.logger.info("Disconnecting RosRobotController...")
        for pub in self.publishers.values():
            pub.unadvertise()
        self.client.terminate()
        self.sdk_controller.disconnect_all()
