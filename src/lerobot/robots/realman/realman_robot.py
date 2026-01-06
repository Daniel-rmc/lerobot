import logging
import time
import numpy as np
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict

from lerobot.robots.robot import Robot
from lerobot.robots.config import RobotConfig
from lerobot.cameras.utils import make_cameras_from_configs
from lerobot.cameras import CameraConfig

# 尝试导入 RobotController 和 RosRobotController
try:
    from lerobot.robots.realman.robot_controller import RobotController, ArmControlMode
    from .ros_robot_controller import RosRobotController
except ImportError:
    RobotController = None
    RosRobotController = None
    ArmControlMode = None

@dataclass
class RealmanRobotConfig(RobotConfig):
    type: str = "realman_robot"
    
    # 机械臂 IP 配置
    left_ip: str = "192.168.0.18"
    right_ip: str = "192.168.0.19"
    
    # 是否使用 ROS 控制 (True: 发送 ROS 消息, False: 直接 SDK 控制)
    use_ros_control: bool = True
    ros_host: str = "localhost"
    ros_port: int = 9090
    
    # 默认校准路径
    calibration_dir: Path = Path(".cache/calibration/realman_robot")
    
    # 相机配置 (支持通过命令行覆盖)
    cameras: dict[str, CameraConfig] = field(default_factory=dict)

    # 允许的最大相对移动量 (用于安全限制，可选)
    max_relative_target: float | None = None

# 注册配置
RobotConfig.register_subclass("realman_robot", RealmanRobotConfig)


class RealmanRobot(Robot):
    config_class = RealmanRobotConfig
    name = "realman_robot"

    def __init__(self, config: RealmanRobotConfig):
        super().__init__(config)
        self.config = config
        self.logger = logging.getLogger(self.name)

        if RobotController is None:
            raise ImportError("Could not import RobotController. Please check lerobot/robots/realman/robot_controller.py")

        # 构造 RobotController 需要的配置字典
        controller_config = {
            'left_arm': {
                'ip': config.left_ip, 
                'port': 8080, 
                'has_gripper': True,
                'udp': {'target_ip': '192.168.0.10', 'port': 8008}
            },
            'right_arm': {
                'ip': config.right_ip, 
                'port': 8080, 
                'has_gripper': True,
                'udp': {'target_ip': '192.168.0.10', 'port': 8009}
            }
        }

        if config.use_ros_control:
            self.logger.info(f"Initializing RosRobotController (ROS Bridge: {config.ros_host}:{config.ros_port})")
            self._controller = RosRobotController(controller_config, ros_host=config.ros_host, ros_port=config.ros_port)
        else:
            self.logger.info(f"Initializing SDK RobotController (Direct IP Control)")
            self._controller = RobotController(controller_config)

        # 2. 初始化相机 (使用 LeRobot 标准工具)
        self.cameras = make_cameras_from_configs(config.cameras)
        self.logger.info(f"Initialized {len(self.cameras)} cameras: {list(self.cameras.keys())}")

    @property
    def observation_features(self) -> dict:
        features: Dict[str, Any] = {}
        # 1. 机械臂状态特征（全部为标量 float，方便数据集拼成 observation.state 向量）
        for arm in ["left_arm", "right_arm"]:
            # 7 个关节角
            for i in range(7):
                features[f"{arm}_joint_{i}"] = float

            # 末端位姿四元数 [x, y, z, qx, qy, qz, qw]
            for coord in ["x", "y", "z", "qx", "qy", "qz", "qw"]:
                features[f"{arm}_{coord}"] = float

        # 2. 自动添加相机特征：key 用相机短名（如 "cam1"），值为 (H, W, 3)
        for cam_name, cam in self.cameras.items():
            cfg = self.config.cameras[cam_name]
            features[cam_name] = (cfg.height, cfg.width, 3)

        return features

    @property
    def action_features(self) -> dict:
        # 动作空间：8维 (7维位姿 + 1维夹爪)
        # [x, y, z, qx, qy, qz, qw, gripper]
        features = {}
        for arm in ['left_arm', 'right_arm']:
            features[f"action.{arm}_x"] = float
            features[f"action.{arm}_y"] = float
            features[f"action.{arm}_z"] = float
            features[f"action.{arm}_qx"] = float
            features[f"action.{arm}_qy"] = float
            features[f"action.{arm}_qz"] = float
            features[f"action.{arm}_qw"] = float
            features[f"action.{arm}_gripper"] = float
        return features

    @property
    def is_connected(self) -> bool:
        return len(self._controller.connected_arms) > 0

    def connect(self):
        self.logger.info("Connecting to Realman Robot...")
        # Controller 在 init 时已经尝试连接了
        
        # 连接相机
        for name, cam in self.cameras.items():
            if not cam.is_connected:
                self.logger.info(f"Connecting camera: {name}")
                cam.connect()
        
        self.logger.info("Realman Robot Connected.")

    def disconnect(self):
        self.logger.info("Disconnecting Realman Robot...")
        self._controller.disconnect_all()
        for cam in self.cameras.values():
            cam.disconnect()

    def calibrate(self):
        pass

    def configure(self):
        pass
        
    @property
    def is_calibrated(self) -> bool:
        return True

    def get_observation(self) -> dict:
        """获取观测数据：机械臂状态 (含末端位姿) + 相机图像"""
        obs: Dict[str, Any] = {}

        # 1. 获取机械臂状态: 关节角 + 末端 pose_quaternion
        states = self._controller.get_all_states()

        for arm in ["left_arm", "right_arm"]:
            state = states.get(arm)
            if not state:
                continue

            # 关节角 7 维 -> 展开为 7 个标量
            joint_positions = state.get("joint_positions")
            if joint_positions is not None:
                for i in range(7):
                    obs[f"{arm}_joint_{i}"] = float(joint_positions[i])

            # 末端位姿四元数 7 维 [x, y, z, qx, qy, qz, qw] -> 展开为 7 个标量
            pose_quaternion = state.get("pose_quaternion")
            if pose_quaternion is not None and len(pose_quaternion) >= 7:
                obs[f"{arm}_x"] = float(pose_quaternion[0])
                obs[f"{arm}_y"] = float(pose_quaternion[1])
                obs[f"{arm}_z"] = float(pose_quaternion[2])
                obs[f"{arm}_qx"] = float(pose_quaternion[3])
                obs[f"{arm}_qy"] = float(pose_quaternion[4])
                obs[f"{arm}_qz"] = float(pose_quaternion[5])
                obs[f"{arm}_qw"] = float(pose_quaternion[6])

        # 2. 获取相机图像 (使用 async_read 提高稳定性)
        for name, cam in self.cameras.items():
            image = None
            try:
                # 使用 async_read，增加超时时间到1s，确保高负载下能等到帧
                image = cam.async_read(timeout_ms=1000)
            except Exception:
                # 出现超时或错误时，回退到上一帧 (缓存帧)，避免画面全黑或丢失连接
                if hasattr(cam, "latest_frame") and cam.latest_frame is not None:
                    image = cam.latest_frame
            
            if image is None:
                # 如果获取失败且无缓存，返回全黑帧以防止崩溃
                h, w = getattr(cam, "height", 480), getattr(cam, "width", 640)
                image = np.zeros((h, w, 3), dtype=np.uint8)

            # 与 observation_features 中的键名保持一致：使用相机短名
            obs[name] = image
                
        return obs

    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        """
        执行动作。
        action 格式: {'action.left_arm_x': ..., 'action.left_arm_y': ..., ...}
        """
        for arm_name in ["left_arm", "right_arm"]:
            # 检查是否有该臂的动作数据 (使用短键名或长键名)
            # 优先检查 x 分量
            found = False
            raw_action = []
            suffixes = ['x', 'y', 'z', 'qx', 'qy', 'qz', 'qw', 'gripper']
            
            if f"{arm_name}_x" in action:
                found = True
                for suffix in suffixes:
                    raw_action.append(action.get(f"{arm_name}_{suffix}", 0.0))
            elif f"action.{arm_name}_x" in action:
                found = True
                for suffix in suffixes:
                    raw_action.append(action.get(f"action.{arm_name}_{suffix}", 0.0))
            
            if not found:
                continue

            raw_action = np.array(raw_action, dtype=np.float32)
            
            # 安全检查：如果动作全为0 (Teleop未就绪)，则跳过
            if np.allclose(raw_action, 0):
                continue

            # 解析动作
            pose = raw_action[:7]
            gripper_val = raw_action[7]
            gripper_close = (gripper_val > 0.5)
            
            # 调用 Controller 发送指令
            self._controller.send_command(
                arm_name, 
                ArmControlMode.ABSOLUTE_CART_POSE, 
                pose, 
                gripper_close=gripper_close
            )
                
        return action