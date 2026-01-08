import logging
import numpy as np
import roslibpy
import traceback  # 新增：用于打印详细报错
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lerobot.teleoperators.teleoperator import Teleoperator
from lerobot.teleoperators.config import TeleoperatorConfig
from lerobot.teleoperators.utils import TeleopEvents

@dataclass
class RosBridgeTeleopConfig(TeleoperatorConfig):
    type: str = "ros_vr_teleop"
    
    # RosBridge 连接配置
    rosbridge_host: str = "localhost"
    rosbridge_port: int = 9090
    
    # 话题配置
    left_topic: str = "/teleoperation/left_cmd"
    right_topic: str = "/teleoperation/right_cmd"
    
    calibration_dir: Path = Path(".cache/calibration/ros_vr_teleop")

# 注册配置
TeleoperatorConfig.register_subclass("ros_vr_teleop", RosBridgeTeleopConfig)


class RosBridgeTeleop(Teleoperator):
    config_class = RosBridgeTeleopConfig
    name = "ros_vr_teleop"

    def __init__(self, config: RosBridgeTeleopConfig):
        super().__init__(config)
        self.config = config
        self.logger = logging.getLogger(self.name)

        # 1. 初始化 RosBridge Client
        self.client = roslibpy.Ros(host=config.rosbridge_host, port=config.rosbridge_port)
        
        # 2. 缓存最新消息
        self.latest_msgs = {'left': None, 'right': None}
        
        # 3. 初始化控制状态变量 (防止 AttributeError)
        self.ros_record_state = "stop_record"
        self.ros_primary_thumb = 0
        
        # 4. 初始化默认动作 (避免 KeyError)
        self.default_actions = {}
        suffixes = ['x', 'y', 'z', 'qx', 'qy', 'qz', 'qw', 'gripper']
        for arm in ['left', 'right']:
            for suffix in suffixes:
                self.default_actions[f"{arm}_arm_{suffix}"] = 0.0
        
        # 5. 定义 Topics
        self.left_listener = roslibpy.Topic(
            self.client, 
            config.left_topic, 
            'deeptouch_interface/msg/TeleOptCmd'
        )
        self.right_listener = roslibpy.Topic(
            self.client, 
            config.right_topic, 
            'deeptouch_interface/msg/TeleOptCmd'
        )

    @property
    def action_features(self) -> dict:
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
    def feedback_features(self) -> dict:
        return {}

    @property
    def is_connected(self) -> bool:
        return self.client.is_connected

    def connect(self):
        try:
            self.logger.info(f"Connecting to RosBridge at {self.config.rosbridge_host}:{self.config.rosbridge_port}...")
            self.client.run(timeout=10)
            self.logger.info("RosBridge Connected.")

            # 订阅话题
            self.left_listener.subscribe(lambda msg: self._on_msg('left', msg))
            self.right_listener.subscribe(lambda msg: self._on_msg('right', msg))
            
        except Exception as e:
            self.logger.error(f"Failed to connect to RosBridge: {e}")
            raise ConnectionError(f"RosBridge connection failed: {e}")

    def disconnect(self):
        if self.client.is_connected:
            self.left_listener.unsubscribe()
            self.right_listener.unsubscribe()
            self.client.terminate()
            self.logger.info("RosBridge Disconnected.")

    def calibrate(self):
        pass

    def configure(self):
        pass

    @property
    def is_calibrated(self) -> bool:
        return True

    def _on_msg(self, arm_name, msg):
        """ROS 消息回调 (增加错误捕获)"""
        try:
            self.latest_msgs[arm_name] = msg
            
            # 安全地获取并更新控制状态
            # 假设 record_state 和 primary_thumb 包含在消息字典的一级 key 中
            if isinstance(msg, dict):
                if 'record_state' in msg:
                    val = msg.get('record_state')
                    if val is not None:
                        self.ros_record_state = str(val)
                
                if 'primary_thumb' in msg:
                    try:
                        # 确保转换为 int (0 或 1)
                        val = msg.get('primary_thumb')
                        self.ros_primary_thumb = int(float(val)) if val is not None else 0
                    except ValueError:
                        self.logger.warning(f"Invalid primary_thumb value: {msg.get('primary_thumb')}")

        except Exception as e:
            self.logger.error(f"Error inside _on_msg for {arm_name}: {e}")
            traceback.print_exc()

    def get_teleop_events(self) -> dict[str, Any]:
        """Expose intervention / episode-control events for HIL-SERL.

        约定：
        - 任何一侧手柄有有效 hand_pose 输入时，认为处于人工接管状态
          (TeleopEvents.IS_INTERVENTION=True)。
        - ros_record_state == "stop_record" 视为终止当前 episode。
        - primary_thumb 上升沿可以在高层逻辑中用来标记成功或保存 episode，
          这里仅作为 info 透传，不直接改 SUCCESS 标志，保持简单可控。
        """

        is_intervention = False
        try:
            for arm in ("left", "right"):
                msg = self.latest_msgs.get(arm)
                if isinstance(msg, dict) and msg.get("hand_pose") is not None:
                    is_intervention = True
                    break
        except Exception:
            is_intervention = False

        terminate = self.ros_record_state == "stop_record"

        return {
            TeleopEvents.IS_INTERVENTION: is_intervention,
            TeleopEvents.TERMINATE_EPISODE: terminate,
            TeleopEvents.SUCCESS: False,
            TeleopEvents.RERECORD_EPISODE: False,
        }

    def get_action(self) -> dict[str, Any]:
        """获取当前动作"""
        actions = self.default_actions.copy()
        
        # 解析左臂
        if self.latest_msgs['left']:
            parsed = self._parse_msg('left', self.latest_msgs['left'])
            if parsed:
                actions.update(parsed)
            
        # 解析右臂
        if self.latest_msgs['right']:
            parsed = self._parse_msg('right', self.latest_msgs['right'])
            if parsed:
                actions.update(parsed)
            
        return actions

    def _parse_msg(self, arm_name, msg_dict):
        """
        解析 deeptouch_interface/msg/TeleOptCmd 消息
        """
        try:
            # 安全检查
            if not isinstance(msg_dict, dict) or 'hand_pose' not in msg_dict:
                return {}

            pose = msg_dict['hand_pose']
            pos = pose['position']
            ori = pose['orientation']
            
            # 夹爪
            gripper_bool = msg_dict.get('gripper_cmd', False)
            gripper = 1.0 if gripper_bool else 0.0

            # 组装 8维 向量 [x, y, z, qx, qy, qz, qw, gripper]
            action_data = [
                pos['x'], pos['y'], pos['z'],
                ori['x'], ori['y'], ori['z'], ori['w'],
                gripper
            ]
            
            actions = {}
            suffixes = ['x', 'y', 'z', 'qx', 'qy', 'qz', 'qw', 'gripper']
            for i, val in enumerate(action_data):
                actions[f"{arm_name}_arm_{suffixes[i]}"] = float(val)

            return actions

        except KeyError as e:
            # 使用 debug 级别防止刷屏
            # self.logger.debug(f"KeyError parsing ROS message for {arm_name}: {e}")
            return {}
        except Exception as e:
            self.logger.error(f"Error parsing ROS message for {arm_name}: {e}")
            return {}

    def send_feedback(self, feedback: dict[str, Any]) -> None:
        pass