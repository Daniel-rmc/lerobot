import logging
import time
import math
import numpy as np
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict

from lerobot.robots.robot import Robot
from lerobot.robots.config import RobotConfig
from lerobot.cameras.utils import make_cameras_from_configs
from lerobot.cameras import CameraConfig

# 尝试导入 RobotController
try:
    from lerobot.robots.realman.robot_controller import RobotController, ArmControlMode
except ImportError:
    RobotController = None
    ArmControlMode = None

@dataclass
class RealmanRobotConfig(RobotConfig):
    type: str = "realman_robot"
    
    # 机械臂 IP 配置
    left_ip: str = "192.168.0.18"
    right_ip: str = "192.168.0.19"
    
    # 默认校准路径
    calibration_dir: Path = Path(".cache/calibration/realman_robot")
    
    # 相机配置 (支持通过命令行覆盖)
    cameras: dict[str, CameraConfig] = field(default_factory=dict)

    # 当为 True 时，认为外部 ROS 控制节点负责下发运动指令；
    # 本 RealmanRobot 仅用于读取状态 / 相机观测，不主动 send_action。
    # 用于 "use_ros_controller=true" 的录制场景，避免双通路同时控制机械臂。
    use_ros_controller: bool = False

    # 允许的最大相对移动量 (用于安全限制，可选)
    max_relative_target: float | None = None

    # 可选：URDF 路径与工具坐标系名称，主要用于上层
    # HIL‑SERL 的 IK / 可视化等组件；在机器人本身可以不强制使用。
    urdf_path: str | None = None
    tool_frame_id: str | None = None

    # 控制输出：默认保持双臂（旧行为）。可选："left_arm" / "right_arm" / "both"。
    # 也允许用逗号分隔："left_arm,right_arm"。
    controlled_arms: str = "both"

    # 观测 state 模式：默认保持旧行为（双臂 joints+pose）。
    # 当设为 "left_arm" / "right_arm" 时，观测仅包含该臂的
    # {arm}_x..{arm}_qw + {arm}_gripper （用于与 action 8 维对齐的场景）。
    # 额外支持："left_arm_joint" / "right_arm_joint"，仅输出该臂 7 个关节角，适配 state7 模型。
    obs_state: str = "default"

    # 动作模式："pose"（默认，使用末端位姿四元数）或 "delta_euler"（增量欧拉角）
    # 如果设为 "delta_euler"，send_action 将把动作解释为在当前位置基础上的增量
    # [dx, dy, dz, droll, dpitch, dyaw, gripper]
    action_mode: str = "pose"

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

        self.logger.info(f"Initializing SDK RobotController (Direct IP Control)")
        self._controller = RobotController(controller_config)

        # 2. 初始化相机 (使用 LeRobot 标准工具)
        self.cameras = make_cameras_from_configs(config.cameras)
        self.logger.info(f"Initialized {len(self.cameras)} cameras: {list(self.cameras.keys())}")

    def _parse_arms_spec(self, spec: str) -> list[str]:
        spec = (spec or "").strip()
        if spec in ("", "default", "both", "all", "dual"):
            return ["left_arm", "right_arm"]
        if "," in spec:
            parts = [p.strip() for p in spec.split(",") if p.strip()]
            # Keep only known arms
            return [p for p in parts if p in ("left_arm", "right_arm")]
        if spec in ("left_arm", "right_arm"):
            return [spec]
        # Fallback to previous dual-arm behavior
        return ["left_arm", "right_arm"]

    @property
    def _controlled_arms(self) -> list[str]:
        return self._parse_arms_spec(getattr(self.config, "controlled_arms", "both"))

    @property
    def _obs_state_mode(self) -> str:
        return (getattr(self.config, "obs_state", "default") or "default").strip()

    @property
    def observation_features(self) -> dict:
        features: Dict[str, Any] = {}
        # 1. 机械臂状态特征（全部为标量 float，方便数据集拼成 observation.state 向量）
        mode = self._obs_state_mode
        if mode in ("left_arm", "right_arm"):
            arm = mode
            # 末端位姿四元数 [x, y, z, qx, qy, qz, qw]
            for coord in ["x", "y", "z", "qx", "qy", "qz", "qw"]:
                features[f"{arm}_{coord}"] = float
            # # 夹爪（与 action 的 {arm}_gripper 对齐）
            # features[f"{arm}_gripper"] = float
        elif mode in ("left_arm_joint", "right_arm_joint"):
            arm = "left_arm" if mode.startswith("left_arm") else "right_arm"
            for i in range(7):
                features[f"{arm}_joint_{i}"] = float
        else:
            # 旧行为：双臂 joints + pose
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
        mode = (getattr(self.config, "action_mode", "pose") or "pose").strip()

        for arm in self._controlled_arms:
            if mode == "delta_euler":
                # 增量欧拉角：dx, dy, dz, droll, dpitch, dyaw, gripper
                features[f"action.{arm}_x"] = float
                features[f"action.{arm}_y"] = float
                features[f"action.{arm}_z"] = float
                features[f"action.{arm}_roll"] = float
                features[f"action.{arm}_pitch"] = float
                features[f"action.{arm}_yaw"] = float
                features[f"action.{arm}_gripper"] = float
            elif mode == "joint":
                # 按关节目标发送，每个手臂 7 个关节
                for i in range(7):
                    features[f"action.{arm}_joint_{i}"] = float
                # 末尾附加 gripper 状态
                features[f"action.{arm}_gripper"] = float
            else:
                # 默认：末端位姿四元数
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
    
    def _read_normalized_gripper_state(self, arm_name: str) -> float:
        """
        读取并归一化夹爪状态。
        规则: 
        - 原始位置 < 800 -> 返回 0.0 (张开)
        - 原始位置 >= 800 -> 返回 1.0 (闭合) (包含800-1000的过渡区)
        - 读取失败 -> 返回 0.0
        """
        # 1. 获取原始数据 (解包元组)
        ret, gripper_info = self._controller._get_gripper_state(arm_name)
        
        # 2. 检查返回状态
        if ret != 0 or not isinstance(gripper_info, dict):
            # 读取失败或格式错误，默认视为张开
            return 0.0
            
        # 3. 提取位置，默认为0
        raw_pos = gripper_info.get('actpos', 0)
        
        # 4. 应用阈值判断逻辑
        if raw_pos < 800:
            return 0.0
        else:
            # 大于等于 1000 或 处于 800-999 之间均视为闭合
            return 1.0
    
    def _read_gripper_state_from_mode(self, arm_name: str) -> float:
        """
        根据夹爪返回的 mode 字段判断开闭状态。
        
        逻辑依据：
        - 闭合模式: mode in [2, 3, 4, 6] -> 返回 1.0
        - 张开/其他: mode not in [2, 3, 4, 6] -> 返回 0.0
        """
        # 1. 获取原始数据
        # 注意：这里调用的是 controller 的底层函数
        ret, gripper_info = self._controller._get_gripper_state(arm_name)
        
        # 2. 安全检查：如果获取失败或数据格式不对，默认返回 0.0 (张开)
        if ret != 0 or not isinstance(gripper_info, dict):
            return 0.0
            
        # 3. 提取 mode 字段，默认为 0
        mode = gripper_info.get('mode', 0)
        
        # 4. 根据提供的逻辑列表判断状态
        # 2, 3, 4, 6 代表夹爪处于某种闭合/夹取的工作模式
        closed_modes = [2, 3, 4, 6]
        
        if mode in closed_modes:
            return 1.0  # Closed
        else:
            return 0.0  # Open
    
    def get_observation(self) -> dict:
        """获取观测数据：机械臂状态 (含末端位姿) + 相机图像"""
        obs: Dict[str, Any] = {}

        # 1. 获取机械臂状态: 关节角 + 末端 pose_quaternion + 夹爪状态
        states = self._controller.get_all_states()

        mode = self._obs_state_mode
        if mode in ("left_arm", "right_arm"):
            arm = mode
            
            # # --- 使用封装好的函数 --- 如果需要夹爪
            # obs[f"{arm}_gripper"] = self._read_gripper_state_from_mode(arm)
            # # 调试打印
            # print(f"{arm} gripper: {obs[f'{arm}_gripper']}")
            
            state = states.get(arm)
            if state:
                pose_quaternion = state.get("pose_quaternion")
                if pose_quaternion is not None and len(pose_quaternion) >= 7:
                    obs[f"{arm}_x"] = float(pose_quaternion[0])
                    obs[f"{arm}_y"] = float(pose_quaternion[1])
                    obs[f"{arm}_z"] = float(pose_quaternion[2])
                    obs[f"{arm}_qx"] = float(pose_quaternion[3])
                    obs[f"{arm}_qy"] = float(pose_quaternion[4])
                    obs[f"{arm}_qz"] = float(pose_quaternion[5])
                    obs[f"{arm}_qw"] = float(pose_quaternion[6])
                    
        else:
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

        # 2. 获取相机图像 (使用 async_read，提高稳定性；失败时立即抛出异常)
        for name, cam in self.cameras.items():
            try:
                # 使用 async_read，超时时间最大为100ms。
                image = cam.async_read(timeout_ms=100)
            except Exception as e:
                # 不再使用缓存帧或全黑帧兜底，直接失败以便及早暴露问题
                self.logger.error(f"Failed to read image from camera '{name}': {e}")
                raise

            if image is None:
                # 明确禁止返回 None，避免后续默默录制黑图
                raise RuntimeError(f"Camera '{name}' returned None image in get_observation().")

            # 与 observation_features 中的键名保持一致：使用相机短名
            obs[name] = image
                
        return obs

    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        """
        执行动作。
        当前约定：
        - `action` 为字典，包含 16 个标量：
          `left_arm_x ... left_arm_qw, left_arm_gripper, right_arm_x ... right_arm_qw, right_arm_gripper`；
        - 也兼容带前缀形式：`action.left_arm_x` 等；如果短名和长名都存在，优先使用短名。
        """
        # 录制场景：由外部 ROS 控制器负责控制机械臂时，本类不主动下发任何命令，
        # 仅用于 get_observation() / 相机采集，避免与 ROS 控制链路相互干扰。
        if getattr(self.config, "use_ros_controller", False):
            self.logger.debug("RealmanRobot.send_action skipped because use_ros_controller=True")
            return action

        # 准备每条手臂的上次发送时间（用于简单节流）
        if not hasattr(self, "_last_send_times"):
            self._last_send_times = {"left_arm": 0.0, "right_arm": 0.0}
        min_interval = 0.0  # seconds; set >0 to throttle

        def _maybe_send(arm_name: str, pose: np.ndarray, gripper_close: bool):
            # Throttle
            now = time.time()
            if now - self._last_send_times.get(arm_name, 0.0) < min_interval:
                self.logger.debug(f"Throttled send for {arm_name}")
                return

            # Apply max_relative_target clamping if configured
            try:
                if self.config.max_relative_target is not None:
                    states = self._controller.get_all_states()
                    st = states.get(arm_name) or {}
                    cur_pose = st.get("pose_quaternion")
                    if cur_pose is not None and len(cur_pose) >= 7:
                        cur_pos = np.asarray(cur_pose[:3], dtype=np.float32)
                        req_pos = np.asarray(pose[:3], dtype=np.float32)
                        delta = req_pos - cur_pos
                        norm = float(np.linalg.norm(delta))
                        max_rel = float(self.config.max_relative_target)
                        if norm > max_rel and norm > 0:
                            scaled_delta = (delta / norm) * max_rel
                            new_pos = cur_pos + scaled_delta
                            pose = np.array(list(new_pos) + list(pose[3:7]), dtype=np.float32)
                            self.logger.debug(
                                f"Clamped {arm_name} move from {norm:.3f} to {max_rel:.3f} by scaling delta"
                            )
            except Exception as e:
                self.logger.warning(f"Failed to apply max_relative_target for {arm_name}: {e}")

            # Send with exception handling
            try:
                self._controller.send_command(arm_name, ArmControlMode.OSC_CARTESIAN_POSE, pose, gripper_close=gripper_close)
                self._last_send_times[arm_name] = now
                self.logger.debug(f"Sent {arm_name} pose {pose[:3]} gripper={gripper_close}")
            except Exception as e:
                self.logger.error(f"Error sending command to {arm_name}: {e}")

        # 唯一的数据路径：按键名组装每个手臂的 8 维向量
        mode = (getattr(self.config, "action_mode", "pose") or "pose").strip()

        for arm_name in self._controlled_arms:
            raw_vals: list[float] = []
            # 支持 joint / delta_euler / pose 三种 action_mode
            if mode == "joint":
                # 收集 7 个关节目标（短名或长名）
                joint_vals = []
                for i in range(7):
                    short_key = f"{arm_name}_joint_{i}"
                    long_key = f"action.{arm_name}_joint_{i}"
                    if isinstance(action, dict) and short_key in action:
                        v = action[short_key]
                    elif isinstance(action, dict) and long_key in action:
                        v = action[long_key]
                    else:
                        v = 0.0
                    joint_vals.append(float(v))

                if all(np.isclose(joint_vals, 0.0)):
                    continue

                # 读取 gripper 值 (短名或长名)，默认为 0.0
                g_short = f"{arm_name}_gripper"
                g_long = f"action.{arm_name}_gripper"
                if isinstance(action, dict) and g_short in action:
                    g_val = float(action[g_short])
                elif isinstance(action, dict) and g_long in action:
                    g_val = float(action[g_long])
                else:
                    g_val = 0.0

                try:
                    self._controller.send_command(arm_name, ArmControlMode.JOINT_POSITION, np.asarray(joint_vals, dtype=np.float32), gripper_close=(g_val > 0.5))
                except Exception as e:
                    self.logger.error(f"Failed to send joint command to {arm_name}: {e}")

            else:
                if mode == "delta_euler":
                    suffixes = ["x", "y", "z", "roll", "pitch", "yaw", "gripper"]
                else:
                    suffixes = ["x", "y", "z", "qx", "qy", "qz", "qw", "gripper"]

                for suf in suffixes:
                    short_key = f"{arm_name}_{suf}"
                    long_key = f"action.{arm_name}_{suf}"
                    if isinstance(action, dict) and short_key in action:
                        v = action[short_key]
                    elif isinstance(action, dict) and long_key in action:
                        v = action[long_key]
                    else:
                        v = 0.0
                    raw_vals.append(float(v))

                raw_action = np.asarray(raw_vals, dtype=np.float32)

                # 安全检查：全 0 视为 no-op
                if np.allclose(raw_action, 0.0):
                    continue

                gripper_close = bool(raw_action[-1] > 0.5)

                if mode == "delta_euler":
                    # raw_action: [dx, dy, dz, droll, dpitch, dyaw, gripper]
                    try:
                        states = self._controller.get_all_states()
                        st = states.get(arm_name) or {}
                        cur_pose = st.get("pose_quaternion")

                        dx, dy, dz = raw_action[0:3]
                        droll, dpitch, dyaw = raw_action[3:6]

                        if cur_pose is not None and len(cur_pose) >= 7:
                            cur_pos = np.asarray(cur_pose[:3], dtype=np.float32)
                            cur_q = cur_pose[3:7]
                            cur_roll, cur_pitch, cur_yaw = self._quaternion_to_euler(*cur_q)

                            new_pos = cur_pos + np.asarray([dx, dy, dz], dtype=np.float32)
                            new_roll = cur_roll + float(droll)
                            new_pitch = cur_pitch + float(dpitch)
                            new_yaw = cur_yaw + float(dyaw)

                            qx, qy, qz, qw = self._euler_to_quaternion(new_roll, new_pitch, new_yaw)
                            pose = np.array(list(new_pos) + [qx, qy, qz, qw], dtype=np.float32)
                        else:
                            # 无当前位姿：将增量视为绝对值（回退策略）
                            pos = np.asarray(raw_action[0:3], dtype=np.float32)
                            qx, qy, qz, qw = self._euler_to_quaternion(float(droll), float(dpitch), float(dyaw))
                            pose = np.array(list(pos) + [qx, qy, qz, qw], dtype=np.float32)
                    except Exception as e:
                        self.logger.error(f"Failed to compute delta_euler pose for {arm_name}: {e}")
                        continue
                else:
                    # 默认：直接把 quaternion pose 发送出去
                    pose = raw_action[0:7]

                _maybe_send(arm_name, pose, gripper_close)

        return action