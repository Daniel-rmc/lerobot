"""
示例：使用 RealmanRobot + Diffusion 策略做在线推理，并下发到真机。

用法：
  python -m lerobot_robot_realman.examples.run_realman_diffusion \
    --model-dir /path/to/diffusion_model_dir \
    --arm left_arm --device cuda --cam1 /dev/video8 --cam2 /dev/video14 [--cam3 /dev/video24]

说明：
  - 该脚本对策略的采样 API 做兼容处理：优先尝试 `sample_action`，再尝试 `sample`，再退回 `select_action`。
  - 如模型需要额外采样参数（如采样步数或 temperature），可以在命令行后续扩展。
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import cv2
from scipy.spatial.transform import Rotation as R
import yaml
from pathlib import Path as _Path
try:
    import Realman_video.camera_manager as rv_cam_manager
except Exception:
    rv_cam_manager = None

from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot.robots import make_robot_from_config
from lerobot_robot_realman.lerobot_robot_realman import RealmanRobotConfig
from lerobot_robot_realman.lerobot_robot_realman.realman_config import SimpleCameraConfig


def _load_input_features(model_dir: str) -> dict:
    cfg = Path(model_dir) / "config.json"
    if not cfg.exists():
        return {}
    try:
        data = json.loads(cfg.read_text())
        return data.get("input_features", {}) or {}
    except Exception:
        return {}


def _extract_visual_specs_from_input_features(input_features: dict) -> dict[str, tuple[int, int, int]]:
    specs: Dict[str, tuple[int, int, int]] = {}
    for k, v in input_features.items():
        if isinstance(v, dict) and str(v.get("type", "")).upper() == "VISUAL":
            shape = v.get("shape")
            if isinstance(shape, (list, tuple)) and len(shape) == 3:
                C, H, W = int(shape[0]), int(shape[1]), int(shape[2])
                specs[k] = (C, H, W)
    return specs


def _extract_state_dim_from_input_features(input_features: dict, default_dim: int = 8) -> int:
    for k, v in input_features.items():
        if isinstance(v, dict) and str(v.get("type", "")).upper() == "STATE":
            shape = v.get("shape")
            if isinstance(shape, (list, tuple)) and len(shape) >= 1:
                try:
                    return int(shape[0])
                except Exception:
                    pass
    return default_dim


def _bgr_to_model_chw(img_bgr: np.ndarray | None, target_chw: tuple[int, int, int]) -> np.ndarray:
    """
    将 BGR uint8 图像转换为模型期望的 CHW float32 ([0,1])。
    - 保证使用对训练一致的缩放策略：向下采样使用 INTER_AREA，向上采样使用 INTER_LINEAR。
    - 若输入为 None，返回零张量。
    """
    C, H, W = target_chw
    if img_bgr is None:
        return np.zeros((C, H, W), dtype=np.float32)
    in_h, in_w = int(img_bgr.shape[0]), int(img_bgr.shape[1])
        if (in_h, in_w) != (H, W):
            # 使用 CameraManager / data-collection 相同的缩放策略
            interp = cv2.INTER_AREA if (in_h >= H and in_w >= W) else cv2.INTER_LINEAR
            img_bgr = cv2.resize(img_bgr, (W, H), interpolation=interp)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_chw = np.transpose(img_rgb, (2, 0, 1)).astype(np.float32) / 255.0
    return img_chw


def _build_state_axis_angle(robot, arm: str, obs: dict, state_dim: int) -> np.ndarray:
    xyz = np.zeros(3, dtype=np.float32)
    rotvec = np.zeros(3, dtype=np.float32)
    g = -1.0
    try:
        if getattr(robot, "_controller", None) is not None and robot._controller is not None:
            state = robot._controller.robot_arms[arm].rm_get_current_arm_state()
            pose_euler = state[1].get("pose") if isinstance(state, (list, tuple)) and len(state) > 1 else None
            if pose_euler is not None and len(pose_euler) >= 6:
                xyz = np.asarray(pose_euler[:3], dtype=np.float32)
                Rm = R.from_euler("xyz", pose_euler[3:6])
                rotvec = Rm.as_rotvec().astype(np.float32)
            try:
                if robot._controller.robot_configs.get(arm, {}).get("has_gripper", False):
                    _, gdict = robot._controller._get_gripper_state(arm)
                    mode = gdict.get("mode", 0)
                    g = 1.0 if mode in [2, 4, 6] else -1.0
            except Exception:
                g = float(obs.get("gripper", -1.0))
    except Exception:
        pass

    base = np.concatenate([xyz, rotvec, np.array([g, -g], dtype=np.float32)])
    if base.shape[0] < state_dim:
        base = np.pad(base, (0, state_dim - base.shape[0]))
    return base.astype(np.float32)[:state_dim]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--device", default=("cuda" if torch.cuda.is_available() else "cpu"))
    ap.add_argument("--arm", choices=["left_arm", "right_arm"], default="left_arm")
    ap.add_argument("--cam1", default=None, help="第一路 RGB 摄像头 -> cam_1 (left)")
    ap.add_argument("--cam2", default=None, help="第二路 RGB 摄像头 -> cam_2 (right)")
    ap.add_argument("--cam3", default=None, help="第三路 RGB 摄像头 -> cam_3 (topview, optional)")
    ap.add_argument("--num-inference-steps", type=int, default=None, help="推理时的去噪步数，优先使用模型 config 中的设置")
    ap.add_argument("--dry-preproc", action="store_true", help="仅运行预处理与采样（不连接机器人），用于验证输入/输出范围")
    ap.add_argument("--debug-preproc", action="store_true", help="在每次循环打印预/后处理张量的统计信息")
    ap.add_argument("--scale-trans", type=float, default=None, help="覆盖机器人配置的 scale_trans（用于调节平移增量）")
    ap.add_argument("--scale-rot", type=float, default=None, help="覆盖机器人配置的 scale_rot（用于调节旋转增量）")
    ap.add_argument("--scale-joint", type=float, default=None, help="覆盖机器人配置的 scale_joint（用于关节增量）")
    ap.add_argument("--scale-gripper", type=float, default=None, help="覆盖机器人配置的 scale_gripper（用于夹爪）")
    ap.add_argument("--no-send", action="store_true", help="连接相机/控制器但不下发动作，仅打印动作（安全模式）")
    ap.add_argument("--connect-cams-only", action="store_true", help="仅连接摄像头，不连接机器人控制器（适合只获取图像测试）")
    ap.add_argument("--init", dest="do_init", action="store_true")
    ap.add_argument("--no-init", dest="do_init", action="store_false")
    ap.set_defaults(do_init=True)
    ap.add_argument("--use-data-cam", action="store_true", help="Use Realman_video/recording_config.yaml CameraManager to read frames (match data collection)")
    args = ap.parse_args()

    print(f"[cfg] cams: cam1={args.cam1}, cam2={args.cam2}, cam3={args.cam3}")

    # 加载策略
    device = torch.device(args.device)
    policy_class = get_policy_class("diffusion")
    policy = policy_class.from_pretrained(args.model_dir)
    policy.to(device).eval()
    preprocessor, postprocessor = make_pre_post_processors(policy.config, pretrained_path=args.model_dir)
    # Ensure pre/post processors operate on the same device as the model/policy
    try:
        desired_device = str(device)
        for proc in (preprocessor, postprocessor):
            for step in getattr(proc, "steps", []):
                try:
                    if hasattr(step, "device"):
                        step.device = desired_device
                        # re-init step to apply device change if applicable
                        if hasattr(step, "__post_init__"):
                            step.__post_init__()
                except Exception:
                    pass
                try:
                    if hasattr(step, "to"):
                        step.to(device=desired_device)
                except Exception:
                    pass
    except Exception:
        pass
    try:
        print("[policy] loaded:", policy.__class__.__name__)
    except Exception:
        pass

    # 解析视觉键与状态维度
    input_features = _load_input_features(args.model_dir)
    vis_specs = _extract_visual_specs_from_input_features(input_features)
    state_dim = _extract_state_dim_from_input_features(input_features, default_dim=8)
    print(f"[cfg] visual keys: {list(vis_specs.keys())}")
    print(f"[cfg] state dim: {state_dim}")

    # If model config contains num_inference_steps and CLI did not provide, use it
    if args.num_inference_steps is None:
        try:
            cfg_steps = getattr(policy.config, "num_inference_steps", None)
            if cfg_steps is not None:
                args.num_inference_steps = int(cfg_steps)
        except Exception:
            pass
    print(f"[cfg] inference steps: {args.num_inference_steps}")

    # 实例化机器人（不在此处打开本地摄像头，图像将由数据采集 CameraManager 提供）
    cam_cfgs = {}
    robot_cfg = RealmanRobotConfig(
        arm=args.arm,
        cameras=cam_cfgs,
    )
    robot = make_robot_from_config(robot_cfg)
    # 应用可选的运行时覆盖缩放因子（便于在真机上快速调参）
    try:
        if args.scale_trans is not None:
            robot._config.scale_trans = float(args.scale_trans)
        if args.scale_rot is not None:
            robot._config.scale_rot = float(args.scale_rot)
        if args.scale_joint is not None:
            robot._config.scale_joint = float(args.scale_joint)
        if args.scale_gripper is not None:
            robot._config.scale_gripper = float(args.scale_gripper)
    except Exception:
        pass

    # 如果只是做预处理/采样测试，跳过实际设备连接
    if not args.dry_preproc:
        if args.connect_cams_only:
            # 仅连接摄像头，不创建控制器连接（避免下发命令）
            try:
                for cam in getattr(robot, "_cams", {}).values():
                    try:
                        cam.connect()
                    except Exception:
                        pass
                print("[cfg] connected cameras only (no controller)")
            except Exception:
                robot.connect()
        else:
            robot.connect()

    # 初始化（与其他脚本一致的安全调用）
    if args.do_init and getattr(robot, "_controller", None) is not None:
        try:
            ctrl = robot._controller
            ready = False
            try:
                st = ctrl.get_state(args.arm)
                ready = bool(st and isinstance(st, dict) and "joint_positions" in st)
            except Exception:
                pass
            if not ready:
                print(f"[init] 警告：{args.arm} 状态未在超时内就绪，仍尝试初始化。")
            ok = ctrl.initialize_arm_pose(args.arm)
            print(f"[init] initialize_arm_pose({args.arm}) => {ok}")
        except Exception as e:
            print(f"[init] 初始化失败(跳过): {e}")

    # 必须使用 Realman_video 的 CameraManager（与数据采集一致）
    data_cam_manager = None
    if rv_cam_manager is None:
        raise RuntimeError("Realman_video.camera_manager not importable: inference requires data-camera manager to match training frames")
    cfg_path = _Path.cwd() / "Realman_video" / "recording_config.yaml"
    if not cfg_path.exists():
        raise RuntimeError(f"recording_config.yaml not found at {cfg_path}: inference requires data-camera configuration to match training frames")
    try:
        rcfg = yaml.safe_load(cfg_path.read_text()) or {}
        cams = rcfg.get('cameras', {})
        data_cam_manager = rv_cam_manager.CameraManager(cams)
        print("[cfg] data CameraManager started from Realman_video/recording_config.yaml")
    except Exception as e:
        raise RuntimeError(f"failed to start data CameraManager: {e}")

    try:
        if args.dry_preproc:
            # 构造一次假观测用于验证预处理与采样（不依赖相机/硬件）
            obs = {}
            for k, (C, H, W) in vis_specs.items():
                # 保持 BGR uint8 的输入形状 (H,W,3)
                obs_src = np.zeros((H, W, 3), dtype=np.uint8)
                obs[k] = obs_src
            # 填充 robot 观测里常用的 cam_1/2/3 / gripper / joint_* keys，供后续 state 构造使用
            if "cam_1" not in obs:
                obs["cam_1"] = np.zeros((480, 640, 3), dtype=np.uint8)
            if "cam_2" not in obs:
                obs["cam_2"] = np.zeros((480, 640, 3), dtype=np.uint8)
            if "cam_3" not in obs:
                obs["cam_3"] = np.zeros((480, 640, 3), dtype=np.uint8)
            obs["gripper"] = -1.0
            # 直接单次处理并退出
            do_loop = False
        else:
            do_loop = True

        while True:
            if not args.dry_preproc:
                if args.connect_cams_only:
                    # 仅从已连接的摄像头读取帧，避免依赖 controller
                    obs = {}
                    cams = getattr(robot, "_cams", {})
                    for k, cam in cams.items():
                        try:
                            frame = cam.read()
                        except Exception:
                            frame = None
                        if frame is None:
                            h, w, _ = robot.observation_features[k]
                            obs[k] = np.zeros((h, w, 3), dtype=np.uint8)
                        else:
                            obs[k] = frame
                    # 填充必要的非图像键，避免后续 state 构造出错
                    obs.setdefault("gripper", -1.0)
                    for i in range(6):
                        obs.setdefault(f"joint_{i+1}.pos", 0.0)
                else:
                    obs = robot.get_observation()
            # If we have a data_cam_manager prefer frames from it (ensures same pipeline/sizes as data collection)
            # 必然使用 data_cam_manager 提供的帧（与数据采集 pipeline 保持一致）
            latest = data_cam_manager.get_latest_frames()
            # map recording camera names to local cam_1/2/3
            if 'left_camera' in latest:
                obs['cam_1'] = latest['left_camera'].get('color')
            if 'right_camera' in latest:
                obs['cam_2'] = latest['right_camera'].get('color')
            if 'topview_camera' in latest:
                obs['cam_3'] = latest['topview_camera'].get('color')
            batch = {"task": ""}

            # 映射本地 cam_1/2/3 到策略视觉键
            # Training used: observation.images.left_camera / right_camera / topview_camera
            key_to_src = {}
            for k in vis_specs.keys():
                lk = k.lower()
                if "left_camera" in lk and "cam_1" in obs:
                    key_to_src[k] = obs["cam_1"]
                elif "right_camera" in lk and "cam_2" in obs:
                    key_to_src[k] = obs["cam_2"]
                elif ("topview" in lk or "top_camera" in lk or "topview_camera" in lk) and "cam_3" in obs:
                    key_to_src[k] = obs["cam_3"]
                # fallback: if key contains 'camera1' etc
                elif "camera1" in lk and "cam_1" in obs:
                    key_to_src[k] = obs["cam_1"]
                elif "camera2" in lk and "cam_2" in obs:
                    key_to_src[k] = obs["cam_2"]
                elif "camera3" in lk and "cam_3" in obs:
                    key_to_src[k] = obs["cam_3"]

            for k, (C, H, W) in vis_specs.items():
                img_bgr = key_to_src.get(k)
                img_chw = _bgr_to_model_chw(img_bgr, (C, H, W))
                batch[k] = torch.from_numpy(img_chw).unsqueeze(0).to(device)

            state_np = _build_state_axis_angle(robot, args.arm, obs, state_dim=state_dim)
            batch["observation.state"] = torch.from_numpy(state_np).unsqueeze(0).to(device)

            # 推理：针对 diffusion 做兼容采样调用
            with torch.inference_mode():
                # 打印原始输入的统计（若用户请求）
                if args.debug_preproc:
                    for k in vis_specs.keys():
                        arr = batch.get(k)
                        try:
                            a = arr.detach().cpu().numpy()
                            print(f"[debug] raw {k} min={a.min():.4f} max={a.max():.4f} mean={a.mean():.4f} std={a.std():.4f} shape={a.shape}")
                        except Exception:
                            pass

                proc = preprocessor(batch)
                if args.debug_preproc:
                    # proc 可能是一个 transition-like dict，尝试打印 observation 内的张量统计
                    try:
                        obs_proc = proc.get("observation") if isinstance(proc, dict) else None
                        if obs_proc:
                            for k2, v in obs_proc.items():
                                try:
                                    t = v.detach().cpu().numpy()
                                    print(f"[debug] proc obs {k2} min={t.min():.4f} max={t.max():.4f} mean={t.mean():.4f} std={t.std():.4f} shape={t.shape}")
                                except Exception:
                                    pass
                    except Exception:
                        pass
                action = None
                # Prepare sampling kwargs
                sample_kwargs = {}
                if args.num_inference_steps is not None:
                    sample_kwargs["num_inference_steps"] = int(args.num_inference_steps)

                # Try a few common sampling API shapes, tolerating different signatures
                tried = False
                if hasattr(policy, "sample_action"):
                    try:
                        action = policy.sample_action(proc, **sample_kwargs)
                        tried = True
                    except TypeError:
                        action = policy.sample_action(proc)
                        tried = True
                if not tried and hasattr(policy, "sample"):
                    try:
                        action = policy.sample(proc, **sample_kwargs)
                        tried = True
                    except TypeError:
                        action = policy.sample(proc)
                        tried = True
                if not tried and hasattr(policy, "select_action"):
                    try:
                        action = policy.select_action(proc, **sample_kwargs)
                        tried = True
                    except TypeError:
                        action = policy.select_action(proc)
                        tried = True
                if not tried:
                    raise RuntimeError("Policy does not expose a sampling API (sample_action/sample/select_action)")

                if postprocessor is not None:
                    try:
                        action = postprocessor(action)
                    except Exception:
                        pass

                # debug: 打印 postprocessor 之后的动作统计
                if args.debug_preproc:
                    try:
                        a_tmp = action
                        if isinstance(a_tmp, dict) and "action" in a_tmp:
                            a_tmp = a_tmp["action"]
                        if isinstance(a_tmp, torch.Tensor):
                            arr = a_tmp.detach().cpu().numpy()
                        else:
                            arr = np.asarray(a_tmp)
                        print(f"[debug] postproc action raw min={arr.min():.4f} max={arr.max():.4f} mean={arr.mean():.4f} std={arr.std():.4f} shape={arr.shape}")
                    except Exception:
                        pass

            # 下发动作（兼容 7 维输出）
            if isinstance(action, torch.Tensor):
                a_np = action.detach().float().cpu().numpy().reshape(-1)
            else:
                try:
                    a_np = np.asarray(action).reshape(-1)
                except Exception:
                    a_np = np.zeros(7, dtype=np.float32)
            if a_np.shape[0] < 7:
                a_np = np.pad(a_np, (0, 7 - a_np.shape[0]))
            a_np = a_np[:7]
            act_dict = {**{f"a{i}": float(a_np[i]) for i in range(6)}, "grip": float(a_np[6])}

            if args.dry_preproc:
                print(f"[dry-preproc] final action dict: {act_dict}")
                return
            # 如果用户请求不下发动作，则打印动作且不调用底层 send_action
            if args.no_send or args.connect_cams_only:
                print(f"[no-send] final action dict: {act_dict}")
            else:
                try:
                    robot.send_action(act_dict)
                except Exception as e:
                    print(f"[error] send_action failed: {e}")
            time.sleep(0.05)

    except KeyboardInterrupt:
        pass
    finally:
        try:
            if 'data_cam_manager' in locals() and data_cam_manager is not None:
                data_cam_manager.stop_streaming()
        except Exception:
            pass
        robot.disconnect()


if __name__ == "__main__":
    main()
