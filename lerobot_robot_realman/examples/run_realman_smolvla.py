"""
示例：使用 RealmanRobot + SmolVLA 策略做在线推理，并下发到真机。

用法：
    python -m lerobot_robot_realman.examples.run_realman_smolvla \
        --model-dir /path/to/smolvla_model_dir \
        --arm left_arm --action-mode osc_delta --device cuda \
        --cam1 /dev/video12 --cam2 /dev/video18 --cam3 /dev/video4
"""

import argparse
import time
import numpy as np
import torch
import cv2
import logging
from scipy.spatial.transform import Rotation as R
import yaml
from pathlib import Path as _Path
# CameraManager not used here; use direct VideoCapture from device paths instead

from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.robots import make_robot_from_config
from lerobot_robot_realman.lerobot_robot_realman import RealmanRobotConfig
from lerobot_robot_realman.lerobot_robot_realman.realman_config import SimpleCameraConfig


def _extract_visual_specs_from_policy(policy) -> dict:
    """从 policy.config 读取 VISUAL 输入键与 (C,H,W)。"""
    specs = {}
    cfg = getattr(policy, "config", None)
    feats = getattr(cfg, "input_features", None) if cfg is not None else None
    if isinstance(feats, dict):
        for k, v in feats.items():
            vtype = (v.get("type") if isinstance(v, dict) else getattr(v, "type", None))
            shape = (v.get("shape") if isinstance(v, dict) else getattr(v, "shape", None))
            if str(vtype).upper().endswith("VISUAL") and isinstance(shape, (list, tuple)) and len(shape) == 3:
                C, H, W = int(shape[0]), int(shape[1]), int(shape[2])
                specs[k] = (C, H, W)
    return specs


def _bgr_to_model_chw(img_bgr: np.ndarray, target_chw: tuple[int, int, int]) -> np.ndarray:
    """
    将相机 BGR 帧转换为模型期望的 CHW、float32 且在 [0,1] 范围。
    SmolVLA 内部与 PI05 一样，会将 [0,1] 映射至 [-1,1] 并按配置做等比缩放与填边。
    """
    C, H, W = target_chw
    if img_bgr is None:
        return np.zeros((C, H, W), dtype=np.float32)
    in_h, in_w = int(img_bgr.shape[0]), int(img_bgr.shape[1])
    if (in_h, in_w) != (H, W):
        # 使用和 CameraManager 一致的缩放策略: downsample 用 INTER_AREA, upsample 用 INTER_LINEAR
        interp = cv2.INTER_AREA if (in_h >= H and in_w >= W) else cv2.INTER_LINEAR
        img_bgr = cv2.resize(img_bgr, (W, H), interpolation=interp)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_chw = np.transpose(img_rgb, (2, 0, 1)).astype(np.float32) / 255.0
    return img_chw


def _build_state_axis_angle(robot, arm: str, obs: dict, state_dim: int = 8) -> np.ndarray:
    """构造 8 维 observation.state：
    [x, y, z, rx, ry, rz, g, -g]
    - 位姿 xyz + 轴角 (rotvec) 3，共 6 维，取自当前末端绝对位姿
    - g 为夹爪开合的符号量 {-1, 1}，最后两维互为相反数
    """
    # 优先用控制器提供的便捷接口
    try:
        if getattr(robot, "_controller", None) is not None and hasattr(robot._controller, "get_infer_state"):
            s = robot._controller.get_infer_state(arm)
            if isinstance(s, np.ndarray) and s.shape[0] >= 8:
                return s.astype(np.float32)[:state_dim]
    except Exception:
        pass

    # 兜底：直接读底层欧拉位姿并转 rotvec
    xyz = np.zeros(3, dtype=np.float32)
    rotvec = np.zeros(3, dtype=np.float32)
    g = -1.0
    try:
        if getattr(robot, "_controller", None) is not None and robot._controller is not None:
            state = robot._controller.robot_arms[arm].rm_get_current_arm_state()
            pose_euler = state[1]["pose"]  # [x,y,z, rx,ry,rz]
            xyz = np.asarray(pose_euler[:3], dtype=np.float32)
            Rm = R.from_euler("xyz", pose_euler[3:])
            rotvec = Rm.as_rotvec().astype(np.float32)
            # 夹爪：若可读，按模式映射；否则从 obs 或默认 -1
            try:
                if robot._controller.robot_configs.get(arm, {}).get("has_gripper", False):
                    _, gdict = robot._controller._get_gripper_state(arm)
                    mode = gdict.get("mode", 0)
                    g = 1.0 if mode in [2, 4, 6] else -1.0
            except Exception:
                g = float(obs.get("gripper", -1.0))
    except Exception:
        pass

    s = np.concatenate([xyz, rotvec, np.array([g, -g], dtype=np.float32)])
    if s.shape[0] < state_dim:
        s = np.pad(s, (0, state_dim - s.shape[0]))
    return s.astype(np.float32)[:state_dim]


def is_valid_frame(img: np.ndarray, var_thresh: float) -> bool:
    """使用灰度方差判断帧是否为有效图像（用于过滤启动时的单色占位帧）。

    当方差小于阈值时认为帧无效（例如单色或占位帧）。
    """
    if img is None:
        return False
    try:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return float(gray.var()) >= float(var_thresh)
    except Exception:
        return True


# Initialization helpers removed — the script assumes the robot arms are already initialized
# before running. Any initialization logic is expected to be handled externally.


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--device", default=("cuda" if torch.cuda.is_available() else "cpu"))
    ap.add_argument("--arm", choices=["left_arm", "right_arm"], default="left_arm")
    ap.add_argument("--action-mode", choices=["osc_delta", "joint_delta"], default="osc_delta")
    ap.add_argument("--cam1", default="/dev/video12", help="左手RGB摄像头设备路径 (默认 /dev/video12) -> camera1")
    ap.add_argument("--cam2", default="/dev/video18", help="右手RGB摄像头设备路径 (默认 /dev/video18) -> camera2")
    ap.add_argument("--cam3", default=None, help="第三路RGB摄像头 (top/辅助) -> camera3")
    # NOTE: initialization is performed externally; do not include init CLI options here.
    ap.add_argument("--save-frame", action="store_true", help="Capture one frame from each data camera, save to outputs/captured_images and exit")
    ap.add_argument("--dump-frames", action="store_true", help="持续保存推理循环中使用的每一路相机帧到 outputs/captured_images/inference_frames")
    ap.add_argument("--dump-every", type=int, default=1, help="当启用 --dump-frames 时，每隔 N 次推理保存一次帧 (默认 1)")
    ap.add_argument("--no-model", action="store_true", help="跳过加载模型，仅运行相机读取/保存（用于仅抓帧调试）")
    ap.add_argument("--dump-count", type=int, default=2, help="当使用 --no-model 且启用 --dump-frames 时，保存多少次循环的帧后退出（默认 2）")
    ap.add_argument('--warmup', type=int, default=3, help='暖机尝试次数/丢弃帧数（默认 3）')
    ap.add_argument('--var-thresh', type=float, default=5.0, help='灰度方差阈值判断帧是否有效（默认 5.0）')
    ap.add_argument('--dump-batch-images', action='store_true', help='保存构建 batch 时的视觉输入图像到 outputs/captured_images/batch_images')
    ap.add_argument('--batch-dump-every', type=int, default=1, help='当启用 --dump-batch-images 时，每隔 N 次推理保存一次 (默认 1)')
    ap.add_argument('--batch-dump-count', type=int, default=2, help='当启用 --dump-batch-images 时，保存多少次循环后退出（默认 2）')
    args = ap.parse_args()

    print(f"[cfg] 使用相机: cam1={args.cam1} (camera1), cam2={args.cam2} (camera2), cam3={args.cam3} (camera3)")

    # 1) 加载策略与预处理/后处理（对齐训练目录）
    device = torch.device(args.device)
    if not getattr(args, 'no_model', False):
        policy: SmolVLAPolicy = SmolVLAPolicy.from_pretrained(args.model_dir)
        policy.to(device).eval()
        preprocessor, postprocessor = make_pre_post_processors(policy.config, pretrained_path=args.model_dir)
        try:
            action_norm_mode = policy.config.normalization_mapping.get("ACTION")
            state_norm_mode = policy.config.normalization_mapping.get("STATE")
            print(f"[processor] loaded from {args.model_dir} | ACTION norm={action_norm_mode} STATE norm={state_norm_mode}")
        except Exception as e:
            print(f"[processor] normalization mapping print failed: {e}")
    else:
        # no-model mode: provide simple passthroughs so rest of code can run if needed
        policy = None
        preprocessor = lambda x: x
        postprocessor = lambda x: x

    # 2) 提取视觉输入规范：键与 (C,H,W)
    if policy is None:
        vis_specs = {}
        vis_keys = []
        print("[cfg] no-model mode: skipping visual spec extraction")
    else:
        vis_specs = _extract_visual_specs_from_policy(policy)
        vis_keys = list(vis_specs.keys())
        if not vis_keys:
            raise RuntimeError("策略未声明任何视觉输入键，请检查模型配置 input_features 中的 VISUAL 类型条目。")
        print(f"[cfg] 视觉输入键: {vis_keys} -> {vis_specs}")

    # 3) 实例化机器人（不在此处打开本地摄像头），图像由 Realman_video 的 CameraManager 提供
    cam_cfgs = {}
    robot_cfg = RealmanRobotConfig(
        arm=args.arm,
        cameras=cam_cfgs,
        action_mode=args.action_mode,
    )
    robot = make_robot_from_config(robot_cfg)
    robot.connect()

    # Initialization removed: robot is expected to be pre-initialized before running this script.

    # 使用本机 VideoCapture 代替 CameraManager：
    # 1) 可选地读取 recording_config.yaml 获取 process sizes（用于 resize）
    cam_proc_sizes = {}
    cfg_path = _Path.cwd() / "Realman_video" / "recording_config.yaml"
    if cfg_path.exists():
        try:
            rcfg = yaml.safe_load(cfg_path.read_text()) or {}
            cams_cfg = rcfg.get('cameras', {})
            for cam_name, cam_cfg in cams_cfg.items():
                pw = int(cam_cfg.get('process_width', cam_cfg.get('width', cam_cfg.get('capture_width', 0))))
                ph = int(cam_cfg.get('process_height', cam_cfg.get('height', cam_cfg.get('capture_height', 0))))
                if pw > 0 and ph > 0:
                    cam_proc_sizes[cam_name] = (ph, pw)
            print(f"[cfg] loaded process sizes for cameras: {list(cam_proc_sizes.keys())}")
        except Exception:
            cam_proc_sizes = {}

    # 打开本机摄像头
    caps = {}
    for key, dev in (('cam_1', args.cam1), ('cam_2', args.cam2), ('cam_3', args.cam3)):
        if dev:
            cap = cv2.VideoCapture(dev)
            if not cap.isOpened():
                print(f"Warning: cannot open device {dev} for {key}")
                continue
            try:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            except Exception:
                pass
            caps[key] = cap

    # 暖机：尝试多次读取每个设备以等待有效帧（避免首帧为占位色）
    if args.warmup and args.warmup > 0 and len(caps) > 0:
        print(f"Warmup: attempting up to {args.warmup} reads to get valid frames (var_thresh={args.var_thresh})")
        valid_keys = set()
        for attempt in range(args.warmup):
            for key, cap in caps.items():
                try:
                    ret, frame = cap.read()
                except Exception:
                    ret, frame = False, None
                if not ret or frame is None:
                    continue
                if is_valid_frame(frame, args.var_thresh):
                    valid_keys.add(key)
            if valid_keys and len(valid_keys) >= len(caps):
                break
            time.sleep(0.05)
        print(f"Warmup done, valid cameras: {sorted(list(valid_keys))}")

    def _read_and_maybe_resize_from_cap(cap, cfg_name=None):
        try:
            ret, img = cap.read()
        except Exception:
            return None
        if not ret or img is None:
            return None
        proc = cam_proc_sizes.get(cfg_name) if cfg_name is not None else None
        if proc is None:
            return img
        ph, pw = proc
        h, w = int(img.shape[0]), int(img.shape[1])
        if (h, w) == (ph, pw):
            return img
        interp = cv2.INTER_AREA if (h >= ph and w >= pw) else cv2.INTER_LINEAR
        try:
            return cv2.resize(img, (pw, ph), interpolation=interp)
        except Exception:
            return img

    # 如果只需要抓帧（不加载模型），执行轻量循环后退出
    if getattr(args, 'no_model', False):
        saved_iters = 0
        step = 0
        try:
            while saved_iters < int(getattr(args, 'dump_count', 2)):
                obs = {}
                # 读取每个打开的 cap
                for k in ('cam_1', 'cam_2', 'cam_3'):
                    cap = caps.get(k)
                    cfg_name = 'left_camera' if k == 'cam_1' else ('right_camera' if k == 'cam_2' else 'topview_camera')
                    if cap:
                        obs[k] = _read_and_maybe_resize_from_cap(cap, cfg_name)
                    else:
                        obs[k] = None

                if getattr(args, 'dump_frames', False) and (step % max(1, int(getattr(args, 'dump_every', 1)))) == 0:
                    out_dir = _Path.cwd() / "outputs" / "captured_images" / "inference_frames"
                    out_dir.mkdir(parents=True, exist_ok=True)
                    ts = int(time.time() * 1000)
                    saved = []
                    key_map = {'cam_1': 'left', 'cam_2': 'right', 'cam_3': 'top'}
                    for k, lab in key_map.items():
                        img = obs.get(k)
                        if img is None:
                            continue
                        p = out_dir / f"{k}_{lab}_step{step}_{ts}.png"
                        try:
                            cv2.imwrite(str(p), img)
                            saved.append(str(p))
                        except Exception as e:
                            print(f"[dump-frames] failed to write {p}: {e}")
                    if saved:
                        print(f"[dump-frames] saved {len(saved)} image(s): {saved}")
                        saved_iters += 1
                step += 1
                time.sleep(0.05)
        except KeyboardInterrupt:
            pass
        finally:
            try:
                for cap in caps.values():
                    cap.release()
            except Exception:
                pass
            robot.disconnect()
            return

    # loop counters for optional batch image dumping
    step = 0
    _batch_saved_iters = 0
    try:
        while True:
            obs = robot.get_observation()
            # 从各个 cap 读取最新帧并 resize（如果配置中声明了 process size）
            for k in ('cam_1', 'cam_2', 'cam_3'):
                cap = caps.get(k)
                cfg_name = 'left_camera' if k == 'cam_1' else ('right_camera' if k == 'cam_2' else 'topview_camera')
                if cap:
                    obs[k] = _read_and_maybe_resize_from_cap(cap, cfg_name)
                else:
                    obs[k] = None

            # 如果请求保存首帧，保存后安全退出（只保存一次）
            if args.save_frame:
                out_dir = _Path.cwd() / "outputs" / "captured_images"
                out_dir.mkdir(parents=True, exist_ok=True)
                saved = []
                try:
                    import time as _t
                    ts = int(_t.time())
                    if 'cam_1' in obs and obs['cam_1'] is not None:
                        p = out_dir / f"smolvla_cam1_left_{ts}.png"
                        cv2.imwrite(str(p), obs['cam_1'])
                        saved.append(str(p))
                    if 'cam_2' in obs and obs['cam_2'] is not None:
                        p = out_dir / f"smolvla_cam2_right_{ts}.png"
                        cv2.imwrite(str(p), obs['cam_2'])
                        saved.append(str(p))
                    if 'cam_3' in obs and obs['cam_3'] is not None:
                        p = out_dir / f"smolvla_cam3_top_{ts}.png"
                        cv2.imwrite(str(p), obs['cam_3'])
                        saved.append(str(p))
                except Exception as e:
                    print(f"[save-frame] failed to save images: {e}")
                if saved:
                    print("[save-frame] saved:")
                    for s in saved:
                        print(s)
                else:
                    print("[save-frame] no frames available to save")
                break

            # 5) 构造 batch：视觉与状态
            batch = {"task": "Place the cylinder into the circle hole in the first row."}
            # 显式将 camera1/2/3 绑定到 cam_1/2/3，避免顺序错位
            key_to_frame = {}
            if "observation.images.camera1" in vis_specs and "cam_1" in obs:
                key_to_frame["observation.images.camera1"] = obs["cam_1"]
            if "observation.images.camera2" in vis_specs and "cam_2" in obs:
                key_to_frame["observation.images.camera2"] = obs["cam_2"]
            if "observation.images.camera3" in vis_specs and "cam_3" in obs:
                key_to_frame["observation.images.camera3"] = obs["cam_3"]
            # 其他视觉键（如 empty_camera_*）或缺失用 None 占位
            # 收集用于保存的图像（如果启用 --dump-batch-images）
            imgs_for_save = {}
            for k, (C, H, W) in vis_specs.items():
                img_bgr = key_to_frame.get(k)
                img_chw = _bgr_to_model_chw(img_bgr, (C, H, W))
                imgs_for_save[k] = (img_bgr, img_chw)
                batch[k] = torch.from_numpy(img_chw).unsqueeze(0).to(device)

            # 可选：把 batch 中的图像保存为两种形式，便于比对数采时的处理结果
            if getattr(args, 'dump_batch_images', False) and (_batch_saved_iters < int(getattr(args, 'batch_dump_count', 2))) and (step % max(1, int(getattr(args, 'batch_dump_every', 1)))) == 0:
                out_dir = _Path.cwd() / "outputs" / "captured_images" / "batch_images"
                out_dir.mkdir(parents=True, exist_ok=True)
                ts = int(time.time() * 1000)
                saved = []
                for k, (img_bgr, img_chw) in imgs_for_save.items():
                    name_safe = k.replace('.', '_')
                    if img_bgr is not None:
                        p_raw = out_dir / f"step{step}_{ts}_{name_safe}_raw.png"
                        try:
                            cv2.imwrite(str(p_raw), img_bgr)
                            saved.append(str(p_raw))
                        except Exception:
                            pass
                    try:
                        # img_chw 是 RGB CHW 浮点 [0,1]，转回 HWC uint8 并保存（使用 BGR 写入）
                        img_vis = (np.clip(np.transpose(img_chw, (1, 2, 0)), 0.0, 1.0) * 255.0).astype(np.uint8)
                        p_model = out_dir / f"step{step}_{ts}_{name_safe}_model.png"
                        cv2.imwrite(str(p_model), cv2.cvtColor(img_vis, cv2.COLOR_RGB2BGR))
                        saved.append(str(p_model))
                    except Exception:
                        pass
                if saved:
                    print(f"[dump-batch-images] saved {len(saved)} image(s): {saved}")
                    _batch_saved_iters += 1

            state_np = _build_state_axis_angle(robot, args.arm, obs, state_dim=8)
            batch["observation.state"] = torch.from_numpy(state_np).unsqueeze(0).to(device)

            # 6) 推理
            with torch.inference_mode():
                proc = preprocessor(batch)
                action = policy.select_action(proc)
                action = postprocessor(action)

            # 7) 发送动作
            a_np = action.detach().float().cpu().numpy().reshape(-1)
            if a_np.shape[0] < 7:
                a_np = np.pad(a_np, (0, 7 - a_np.shape[0]))
            a_np = a_np[:7]
            act_dict = {**{f"a{i}": float(a_np[i]) for i in range(6)}, "grip": float(a_np[6])}

            xyzr = state_np[:6]
            gg = state_np[6:]
            print(f"[infer] state(xyz+rotvec,g)={[float(x) for x in xyzr]} + {[float(x) for x in gg]} -> action={a_np.tolist()}")

            robot.send_action(act_dict)
            time.sleep(0.05)
            step += 1
    except KeyboardInterrupt:
        pass
    finally:
        try:
            if 'caps' in locals():
                for cap in caps.values():
                    try:
                        cap.release()
                    except Exception:
                        pass
        except Exception:
            pass
        robot.disconnect()


if __name__ == "__main__":
    main()
