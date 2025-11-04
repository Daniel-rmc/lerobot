from __future__ import annotations

"""
inspect_pi05_io.py

用途：
- 针对 pi05 系列策略（例如 pi05_libero_fintuned），在不依赖真实相机/仿真环境的前提下，
  根据 policy.config 自动构造一份“模拟观测”(dummy observation)，
  并打印：
  1) 原始 batch（预处理前）的键与形状
  2) 经过 preprocessor 后传入模型的键与形状
  3) 模型输出（select_action）与 postprocessor 后的动作形状与样例值
  4) 配置中的输入/输出要点（视觉键、状态维度、chunk_size、n_action_steps等）

说明：
- 这是一种“仿真”输入（使用零图像/零状态+指定的任务文本），用于确认接口契约。
- 若你希望在真实环境（LIBERO等）中验证，请使用 lerobot/scripts/lerobot_eval.py，
  或在此脚本基础上替换构造的 observation。
"""

import argparse
from typing import Any, Dict, Tuple

import numpy as np
import torch

from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.policies.factory import make_pre_post_processors


def _normalize_shape(shape) -> Tuple[int, int, int]:
    """将 (H,W,3) 或 (3,H,W) 统一为 (C,H,W)。"""
    if isinstance(shape, (list, tuple)) and len(shape) == 3:
        a, b, c = int(shape[0]), int(shape[1]), int(shape[2])
        if c == 3 and a != 3:  # (H,W,3)
            return (3, a, b)
        return (a, b, c)  # (C,H,W)
    return (3, 224, 224)


def _collect_input_specs(policy) -> Dict[str, Tuple[int, ...]]:
    """从 policy.config 收集输入键及其形状。
    返回 {key: shape_tuple}。
    """
    specs: Dict[str, Tuple[int, ...]] = {}
    cfg = getattr(policy, "config", None)
    feats = getattr(cfg, "input_features", None) if cfg else None
    if isinstance(feats, dict):
        for k, v in feats.items():
            shape = None
            ftype = None
            if hasattr(v, "shape"):
                shape = tuple(int(x) for x in getattr(v, "shape"))
            if hasattr(v, "type"):
                ftype = str(getattr(v, "type"))
            if shape is None and isinstance(v, dict):
                shape = v.get("shape")
                ftype = v.get("type")
                if isinstance(shape, (list, tuple)):
                    shape = tuple(int(x) for x in shape)
            if ftype and str(ftype).upper().endswith("VISUAL") and shape is not None:
                c, h, w = _normalize_shape(shape)
                specs[k] = (c, h, w)
            elif k == "observation.state" and shape is not None:
                specs[k] = tuple(int(x) for x in shape)
            elif str(ftype).upper().endswith("ENV") and shape is not None:
                specs[k] = tuple(int(x) for x in shape)
    return specs


def _build_dummy_observation(policy, task: str) -> Dict[str, Any]:
    """根据 config 自动构造一份 observation（与 DataPipeline 对齐的扁平键）。"""
    specs = _collect_input_specs(policy)
    batch: Dict[str, Any] = {}

    # 视觉键 -> uint8 (C,H,W)，使用零图像即可
    for k, shp in specs.items():
        if len(shp) == 3:
            c, h, w = shp
            batch[k] = torch.zeros((c, h, w), dtype=torch.uint8)

    # 机器人状态（若存在）
    st = specs.get("observation.state")
    if st is not None and len(st) == 1:
        batch["observation.state"] = torch.zeros((st[0],), dtype=torch.float32)
    elif "observation.state" not in batch:
        # 若 config 未显式提供，也给一个小的占位（绝大多数 pi05 会有 state）
        batch["observation.state"] = torch.zeros((8,), dtype=torch.float32)

    # 任务文本
    batch["task"] = task
    return batch


def _fmt_tensor(v: torch.Tensor) -> str:
    return f"Tensor(shape={tuple(v.shape)}, dtype={v.dtype})"


def _print_dict_shapes(title: str, d: Dict[str, Any]) -> None:
    print(f"\n== {title} ==")
    for k in sorted(d.keys()):
        v = d[k]
        if isinstance(v, torch.Tensor):
            print(f"{k:40s} : {_fmt_tensor(v)}")
        elif isinstance(v, (np.ndarray,)):
            print(f"{k:40s} : ndarray(shape={v.shape}, dtype={v.dtype})")
        elif isinstance(v, (str,)):
            s = v
            print(f"{k:40s} : str(len={len(s)}) -> '{s[:64] + ('...' if len(s)>64 else '')}'")
        else:
            print(f"{k:40s} : {type(v).__name__}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, help="pi05 模型目录，包含 config.json / model.safetensors")
    ap.add_argument("--device", default=("cuda" if torch.cuda.is_available() else "cpu"))
    ap.add_argument("--task", default="Place the cylinder into the circle hole in the first row.")
    ap.add_argument("--offline-tokenizer", action="store_true", help="需要离线时可显式选择占位 tokenizer")
    args = ap.parse_args()

    print(f"Loading PI05 policy from: {args.model_dir}")
    policy: PI05Policy = PI05Policy.from_pretrained(args.model_dir, strict=False)
    if args.device == "cuda" and not torch.cuda.is_available():
        print("[WARN] cuda not available, falling back to cpu"); args.device = "cpu"
    policy = policy.to(args.device)
    policy.eval()

    # 打印配置中的关键信息
    print("\n== Config summary ==")
    cfg = policy.config
    print("type:", getattr(cfg, "type", "unknown"))
    print("image_resolution:", getattr(cfg, "image_resolution", None))
    print("n_action_steps:", getattr(cfg, "n_action_steps", None))
    print("chunk_size:", getattr(cfg, "chunk_size", None))
    print("tokenizer_max_length:", getattr(cfg, "tokenizer_max_length", None))
    vis_specs = _collect_input_specs(policy)
    if vis_specs:
        print("visual features:")
        for k, shp in vis_specs.items():
            if len(shp) == 3:
                print("  ", k, "->", shp)

    # 构造一份模拟 observation
    obs = _build_dummy_observation(policy, args.task)
    _print_dict_shapes("Raw observation (before preprocessor)", obs)

    # 创建处理器（默认使用官方 tokenizer；离线时回退占位）
    try:
        if args.offline_tokenizer:
            raise RuntimeError("offline tokenizer requested")
        pre, post = make_pre_post_processors(policy_cfg=policy.config, pretrained_path=args.model_dir)
        backend = "official"
    except Exception as e:
        print("Tokenizer load failed or offline requested -> using dummy tokenizer. Reason:", e)
        class _DummyTokenizer:
            def __call__(self, text, *, max_length=200, **kwargs):
                if isinstance(text, str): texts=[text]
                else: texts=list(text)
                b=len(texts)
                return {
                    "input_ids": torch.zeros((b, max_length), dtype=torch.long),
                    "attention_mask": torch.ones((b, max_length), dtype=torch.long),
                }
        pre, post = make_pre_post_processors(
            policy_cfg=policy.config,
            pretrained_path=args.model_dir,
            preprocessor_overrides={"tokenizer_processor": {"tokenizer": _DummyTokenizer(), "max_length": 200}},
        )
        backend = "dummy"
    print("Tokenizer backend:", backend)

    # 预处理 → 前向 → 后处理
    with torch.inference_mode():
        proc = pre(obs)
    _print_dict_shapes("After preprocessor (model inputs)", proc)

    with torch.inference_mode():
        action = policy.select_action(proc)
    if isinstance(action, torch.Tensor):
        print(f"\nraw action from model: shape={tuple(action.shape)}, dtype={action.dtype}")
    else:
        print(f"\nraw action type: {type(action)}")

    with torch.inference_mode():
        action_out = post(action)
    if isinstance(action_out, torch.Tensor):
        print(f"postprocessed action: shape={tuple(action_out.shape)}, dtype={action_out.dtype}")
        # 打印前几个数，避免刷屏
        flat = action_out.detach().cpu().float().view(-1)
        print("action sample:", torch.round(flat[:16]*10000)/10000)
    else:
        print(f"postprocessed action type: {type(action_out)}")


if __name__ == "__main__":
    main()
