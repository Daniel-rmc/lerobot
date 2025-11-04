from __future__ import annotations

import argparse
import time
from typing import Tuple, List, Dict, Any, Optional

import cv2
import numpy as np
import torch
from typing import List

from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.policies.factory import make_pre_post_processors


class _DummyTokenizer:
    """离线占位 Tokenizer：返回全零 input_ids 与 attention_mask。

    用于在无法下载 HF tokenizer（gated/无权限/离线）时保持处理器形状一致，便于联调全链路。
    注意：占位 tokenizer 会影响策略性能，只用于联调。
    """

    def __call__(
        self,
        text: str | List[str],
        *,
        max_length: int = 200,
        truncation: bool = True,
        padding: str = "max_length",
        padding_side: str = "right",
        return_tensors: str = "pt",
        **kwargs,
    ) -> dict:
        if isinstance(text, str):
            texts = [text]
        else:
            texts = text
        b = len(texts)
        input_ids = torch.zeros((b, max_length), dtype=torch.long)
        attention_mask = torch.zeros((b, max_length), dtype=torch.long)
        # 简单地将非空文本的第一个 token 置 1，避免全零掩码
        for i, t in enumerate(texts):
            if isinstance(t, str) and len(t) > 0:
                attention_mask[i, 0] = 1
        return {"input_ids": input_ids, "attention_mask": attention_mask}


# 新增：根据 policy.config 自动解析期望的视觉键与形状
def _get_visual_specs_from_policy(policy) -> Dict[str, Tuple[int, int, int]]:
    """
    返回字典：{feature_key: (C,H,W)} 仅包含 VISUAL 类型。
    """
    specs: Dict[str, Tuple[int, int, int]] = {}
    cfg = getattr(policy, "config", None)
    # 优先使用配置提供的 image_features（键->PolicyFeature 对象）
    feats = None
    if cfg is not None:
        feats = getattr(cfg, "image_features", None)
        if not feats:
            feats = getattr(cfg, "input_features", None)

    def _normalize_shape(shape: Tuple[int, int, int] | List[int]) -> Tuple[int, int, int]:
        # 接受 (C,H,W) 或 (H,W,3)，统一转换为 (C,H,W)
        if isinstance(shape, (list, tuple)) and len(shape) == 3:
            a, b, c = int(shape[0]), int(shape[1]), int(shape[2])
            if c == 3 and a != 3:
                # 形如 (H,W,3)
                return (3, a, b)
            else:
                # 形如 (3,H,W) 或 (C,H,W)
                return (a, b, c)
        # 兜底：返回常见分辨率
        return (3, 224, 224)

    if isinstance(feats, dict):
        for k, v in feats.items():
            # v 可能是 PolicyFeature 或 dict
            shape = None
            ftype = None
            # PolicyFeature 对象
            if hasattr(v, "shape"):
                shape = getattr(v, "shape")
            if hasattr(v, "type"):
                ftype = getattr(v, "type")
            # dict 结构
            if shape is None and isinstance(v, dict):
                shape = v.get("shape")
                ftype = v.get("type")

            # 仅保留视觉特征（或键名包含 image 的）
            is_visual = False
            if ftype is not None:
                # FeatureType.VISUAL 或字符串 'VISUAL'
                is_visual = (str(ftype) == "FeatureType.VISUAL") or (str(ftype).upper().endswith("VISUAL"))
            if (not is_visual) and ("image" in k or "visual" in k or "pixels" in k):
                is_visual = True

            if is_visual and shape is not None:
                specs[k] = _normalize_shape(shape)
    return specs


def _choose_camera_targets(visual_specs: Dict[str, Tuple[int, int, int]]) -> Tuple[List[str], List[str]]:
    """
    选择两个用于相机帧的视觉键（优先 left/right、否则 image/image2），其余（如 empty_camera_0）归为填充类。
    返回: (cam_keys, filler_keys)
    """
    keys = list(visual_specs.keys())
    # 优先匹配左右
    lefts  = [k for k in keys if "left" in k]
    rights = [k for k in keys if "right" in k]
    if lefts and rights:
        cam_keys = [lefts[0], rights[0]]
    else:
        # 次选 image / image2
        img1 = next((k for k in keys if k.endswith(".image")), None)
        img2 = next((k for k in keys if k.endswith(".image2")), None)
        if img1 and img2:
            cam_keys = [img1, img2]
        else:
            # 兜底：取任意两个非 empty 的
            non_empty = [k for k in keys if "empty" not in k]
            if len(non_empty) >= 2:
                cam_keys = non_empty[:2]
            elif len(non_empty) == 1:
                cam_keys = [non_empty[0]]
            else:
                cam_keys = keys[:2]
    filler_keys = [k for k in keys if k not in cam_keys]
    return cam_keys, filler_keys


def _bgr_to_rgb_chw_uint8_resized(img_bgr: np.ndarray, target_hw: Tuple[int, int]) -> np.ndarray:
    """BGR(H,W,3)->RGB(3,H,W) 并按 target_hw=(H,W) 重采样到 uint8。"""
    if img_bgr is None:
        raise ValueError("Empty frame from camera")
    h, w = target_hw
    if (img_bgr.shape[1], img_bgr.shape[0]) != (w, h):
        img_bgr = cv2.resize(img_bgr, (w, h), interpolation=cv2.INTER_LINEAR)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_chw = np.transpose(img_rgb, (2, 0, 1))
    return img_chw.astype(np.uint8)


def build_batch_dynamic(
    frame1: Optional[np.ndarray],
    frame2: Optional[np.ndarray],
    task: str,
    policy,
    state_dim: int = 8,
) -> dict:
    """
    动态读取 policy.config，构造包含正确键名与形状的 batch：
    - 将两路相机帧填到选定的两个视觉键（按期望 HxW 重采样）
    - 其他视觉键（如 empty_camera_0）填 0
    """
    vis_specs = _get_visual_specs_from_policy(policy)  # {key: (C,H,W)}
    if not vis_specs:
        raise RuntimeError("Policy config has no VISUAL input_features; cannot build batch.")
    cam_keys, filler_keys = _choose_camera_targets(vis_specs)

    batch: Dict[str, Any] = {}
    # 相机1（允许缺失时填零）
    if len(cam_keys) >= 1:
        c1, h1, w1 = vis_specs[cam_keys[0]]
        if frame1 is not None:
            img1 = _bgr_to_rgb_chw_uint8_resized(frame1, (h1, w1))
            batch[cam_keys[0]] = torch.from_numpy(img1)
        else:
            batch[cam_keys[0]] = torch.zeros((c1, h1, w1), dtype=torch.uint8)
    # 相机2（允许缺失时填零）
    if len(cam_keys) >= 2:
        c2, h2, w2 = vis_specs[cam_keys[1]]
        if frame2 is not None:
            img2 = _bgr_to_rgb_chw_uint8_resized(frame2, (h2, w2))
            batch[cam_keys[1]] = torch.from_numpy(img2)
        else:
            batch[cam_keys[1]] = torch.zeros((c2, h2, w2), dtype=torch.uint8)
    # 其余视觉键填 0
    for k in filler_keys:
        c, h, w = vis_specs[k]
        batch[k] = torch.zeros((c, h, w), dtype=torch.uint8)

    # 状态与任务
    batch["observation.state"] = torch.zeros((state_dim,), dtype=torch.float32)
    batch["task"] = task

    return batch, cam_keys, filler_keys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="/data/outputs/pi05_checkpoint_liberobase_realmanfintuned/checkpoints/010000/pretrained_model")
    parser.add_argument("--cam1", default="/dev/video2")
    parser.add_argument("--cam2", default="/dev/video4")
    parser.add_argument("--device", default=("cuda" if torch.cuda.is_available() else "cpu"))
    parser.add_argument("--fps", type=float, default=15.0)
    parser.add_argument("--cam-timeout-sec", type=float, default=5.0, help="单路相机最长无成功取帧的重连阈值（秒）")
    parser.add_argument("--single-cam-allow", action="store_true", default=True, help="当一路相机异常时，允许单相机继续并对另一键填零")
    parser.add_argument(
        "--task",
        type=str,
        default="Place the cylinder into the circle hole in the first row.",
    )
    parser.add_argument(
        "--offline-tokenizer",
        action="store_true",
        help="使用本地占位 tokenizer（无需联网）。默认尝试使用 HuggingFace 的 tokenizer。",
    )
    args = parser.parse_args()

    model_dir = args.model_dir

    print(f"Loading PI05 policy from: {model_dir}")
    print(f"Task: {args.task}")
    policy: PI05Policy = PI05Policy.from_pretrained(model_dir, strict=False)
    # move model to requested device
    if args.device == "cuda" and not torch.cuda.is_available():
        print("[WARN] cuda not available, falling back to cpu")
        args.device = "cpu"
    policy = policy.to(args.device)
    policy.eval()

    # 默认尝试 HF tokenizer，失败或 --offline-tokenizer 时回退
    tokenizer_backend = "official"
    try:
        if args.offline_tokenizer:
            raise RuntimeError("offline tokenizer requested")
        preprocessor, postprocessor = make_pre_post_processors(policy_cfg=policy.config, pretrained_path=model_dir)
    except Exception as e:
        print("Tokenizer load failed or offline requested -> using dummy tokenizer. Reason:", e, flush=True)
        pre_overrides = {"tokenizer_processor": {"tokenizer": _DummyTokenizer(), "max_length": 200}}
        preprocessor, postprocessor = make_pre_post_processors(
            policy_cfg=policy.config, pretrained_path=model_dir, preprocessor_overrides=pre_overrides
        )
        tokenizer_backend = "dummy"
    print(f"Tokenizer backend: {tokenizer_backend}")

    # 解析并打印将要使用的视觉键与尺寸
    vis_specs = _get_visual_specs_from_policy(policy)
    cam_keys, filler_keys = _choose_camera_targets(vis_specs)
    def _fmt(k): 
        c,h,w = vis_specs[k]; 
        return f"{k} -> (C,H,W)=({c},{h},{w})"
    print("Visual feature mapping:")
    if len(cam_keys) == 0:
        print("  [ERROR] No visual features found in policy.config. Cannot map cameras.")
        print("  Available input_features keys:", list(getattr(policy.config, "input_features", {}).keys()))
        raise RuntimeError("No VISUAL input_features — check your pretrained model config.")
    elif len(cam_keys) == 1:
        print("  Camera-1 ->", _fmt(cam_keys[0]))
        print("  Camera-2 -> [unused] (no second visual key in config)")
    else:
        print("  Camera-1 ->", _fmt(cam_keys[0]))
        print("  Camera-2 ->", _fmt(cam_keys[1]))
    if filler_keys:
        for k in filler_keys:
            print("  FillZero ->", _fmt(k))

    # 打开并配置相机（降低带宽、减少积帧，缓解 V4L2 超时）
    def _configure_camera(cap: cv2.VideoCapture, dev: str) -> None:
        # 优先 MJPG 以减压 USB 带宽
        try:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        except Exception:
            pass
        # 典型分辨率 640x480，若你的设备有更合适模式，可再调整
        try:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        except Exception:
            pass
        # 期望 FPS（驱动可能忽略）
        try:
            if args.fps > 0:
                cap.set(cv2.CAP_PROP_FPS, args.fps)
        except Exception:
            pass
        # Buffersize=1 避免积帧
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass

    def _open_camera(dev: str) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(dev)
        _configure_camera(cap, dev)
        return cap

    cap1 = _open_camera(args.cam1)
    cap2 = _open_camera(args.cam2)
    if not cap1.isOpened() or not cap2.isOpened():
        raise RuntimeError(f"Cannot open cameras: {args.cam1}, {args.cam2}")

    last_ok1 = time.time()
    last_ok2 = time.time()
    last_frame1: Optional[np.ndarray] = None
    last_frame2: Optional[np.ndarray] = None
    timeout_s = max(0.5, float(args.cam_timeout_sec))

    print("Start inference loop — press Ctrl+C to stop", flush=True)
    interval = 1.0 / max(1e-6, args.fps)
    last_t = 0.0
    try:
        while True:
            now_loop = time.time()
            ret1, f1 = cap1.read()
            if ret1 and f1 is not None:
                last_ok1 = now_loop
                last_frame1 = f1
            else:
                # 若长时间无成功帧，强制重连
                if now_loop - last_ok1 > timeout_s:
                    print(f"[cam-watchdog] Reopen {args.cam1} — no frame for {now_loop-last_ok1:.1f}s")
                    cap1.release(); cap1 = _open_camera(args.cam1)
                    last_ok1 = now_loop

            ret2, f2 = cap2.read()
            if ret2 and f2 is not None:
                last_ok2 = now_loop
                last_frame2 = f2
            else:
                if now_loop - last_ok2 > timeout_s:
                    print(f"[cam-watchdog] Reopen {args.cam2} — no frame for {now_loop-last_ok2:.1f}s")
                    cap2.release(); cap2 = _open_camera(args.cam2)
                    last_ok2 = now_loop

            # 根据可用帧构造 batch：若仅一路可用且允许单相机，则另一键填零
            use_f1 = last_frame1
            use_f2 = last_frame2
            if use_f1 is None and use_f2 is None:
                # 两路都没有有效帧，下一轮再试
                continue
            if (use_f1 is None or use_f2 is None) and not args.single_cam_allow:
                # 需要两路都有效
                continue

            batch_in, used_cam_keys, used_fillers = build_batch_dynamic(use_f1, use_f2, task=args.task, policy=policy, state_dim=8)

            t0 = time.time()
            with torch.inference_mode():
                proc = preprocessor(batch_in)
            t1 = time.time()
            with torch.inference_mode():
                action = policy.select_action(proc)
            t2 = time.time()
            with torch.inference_mode():
                action = postprocessor(action)
            t3 = time.time()
            # 仅首次提示各阶段耗时，便于确认是否卡在模型前向
            if last_t == 0.0:
                print(f"timings: preproc={t1-t0:.3f}s, forward={t2-t1:.3f}s, postproc={t3-t2:.3f}s", flush=True)

            act_np = action.detach().cpu().numpy()
            # flatten sensible view
            if act_np.ndim == 3:
                act_to_show = act_np[0, 0]
            elif act_np.ndim == 2:
                act_to_show = act_np[0]
            else:
                act_to_show = act_np

            now = time.time()
            if now - last_t >= interval:
                print("action:", np.round(act_to_show, 4), flush=True)
                last_t = now

    except KeyboardInterrupt:
        print("Interrupted, exiting")
    finally:
        cap1.release()
        cap2.release()


if __name__ == "__main__":
    main()