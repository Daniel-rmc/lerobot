from __future__ import annotations

import argparse
import time
from typing import Tuple, List

import cv2
import numpy as np
import torch

from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.policies.factory import make_pre_post_processors


def bgr_to_rgb_chw_uint8(img_bgr: np.ndarray, size: Tuple[int, int] = (256, 256)) -> np.ndarray:
    """Convert BGR HxWxC uint8 (OpenCV) to RGB CHW uint8 and resize to size (w,h)."""
    if img_bgr is None:
        raise ValueError("Empty frame from camera")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    if (img_rgb.shape[1], img_rgb.shape[0]) != size:
        img_rgb = cv2.resize(img_rgb, size, interpolation=cv2.INTER_LINEAR)
    img_chw = np.transpose(img_rgb, (2, 0, 1))
    return img_chw.astype(np.uint8)


class _DummyTokenizer:
    """Offline placeholder tokenizer returning zero tensors.

    Used only as a fallback if the real tokenizer cannot be downloaded.
    """

    def __call__(self, text: str | List[str], *, max_length: int = 200, return_tensors: str = "pt", **kwargs):
        if isinstance(text, str):
            texts = [text]
        else:
            texts = text
        b = len(texts)
        input_ids = torch.zeros((b, max_length), dtype=torch.long)
        attention_mask = torch.zeros((b, max_length), dtype=torch.long)
        for i, t in enumerate(texts):
            if isinstance(t, str) and len(t) > 0:
                attention_mask[i, 0] = 1
        return {"input_ids": input_ids, "attention_mask": attention_mask}


def build_batch(frame1: np.ndarray, frame2: np.ndarray, task: str, state_dim: int = 8, resize_to: Tuple[int, int] = (256, 256)) -> dict:
    """Build a batch dict compatible with batch_to_transition (flattened observation keys)."""
    img1 = bgr_to_rgb_chw_uint8(frame1, size=resize_to)
    img2 = bgr_to_rgb_chw_uint8(frame2, size=resize_to)
    state = np.zeros((state_dim,), dtype=np.float32)

    batch = {
        "observation.images.image": torch.from_numpy(img1),
        "observation.images.image2": torch.from_numpy(img2),
        "observation.state": torch.from_numpy(state),
        "task": task,
    }
    return batch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="/data/outputs/pi05_checkpoint_liberobase_realmanfintuned/checkpoints/010000/pretrained_model")
    parser.add_argument("--cam1", default="/dev/video2")
    parser.add_argument("--cam2", default="/dev/video4")
    parser.add_argument("--device", default=("cuda" if torch.cuda.is_available() else "cpu"))
    parser.add_argument("--fps", type=float, default=15.0)
    parser.add_argument("--task", type=str, default="pick_and_place")
    parser.add_argument(
        "--use-hf-tokenizer",
        action="store_true",
        help="若设置，则尝试从 HuggingFace 下载 tokenizer（可能需要有权限的 token）；默认使用本地占位 tokenizer 以避免联网依赖。",
    )
    args = parser.parse_args()

    model_dir = args.model_dir

    print(f"Loading PI05 policy from: {model_dir}")
    policy: PI05Policy = PI05Policy.from_pretrained(model_dir, strict=False)
    # move model to requested device
    if args.device == "cuda" and not torch.cuda.is_available():
        print("[WARN] cuda not available, falling back to cpu")
        args.device = "cpu"
    policy = policy.to(args.device)
    policy.eval()

    # load processors; default inject dummy tokenizer to avoid Hub downloads and gated access
    if args.use_hf_tokenizer:
        preprocessor, postprocessor = make_pre_post_processors(policy_cfg=policy.config, pretrained_path=model_dir)
    else:
        pre_overrides = {"tokenizer_processor": {"tokenizer": _DummyTokenizer(), "max_length": 200}}
        preprocessor, postprocessor = make_pre_post_processors(
            policy_cfg=policy.config, pretrained_path=model_dir, preprocessor_overrides=pre_overrides
        )

    # open cameras
    cap1 = cv2.VideoCapture(args.cam1)
    cap2 = cv2.VideoCapture(args.cam2)
    if not cap1.isOpened() or not cap2.isOpened():
        raise RuntimeError(f"Cannot open cameras: {args.cam1}, {args.cam2}")

    print("Start inference loop — press Ctrl+C to stop", flush=True)
    interval = 1.0 / max(1e-6, args.fps)
    last_t = 0.0
    try:
        while True:
            ret1, f1 = cap1.read()
            ret2, f2 = cap2.read()
            if not (ret1 and ret2):
                continue

            batch_in = build_batch(f1, f2, task=args.task, state_dim=8, resize_to=(256, 256))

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