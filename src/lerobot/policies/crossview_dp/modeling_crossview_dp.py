import random
from collections import deque
from typing import Dict, Optional

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from lerobot.configs.types import FeatureType
from lerobot.policies.crossview_dp.configuration_crossview_dp import CrossViewDiffusionConfig
from lerobot.policies.diffusion.modeling_diffusion import DiffusionConditionalUnet1d
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.policies.utils import populate_queues
from lerobot.utils.constants import ACTION

# ==========================================
# Part 1: 你的 CrossView 核心组件 (完全保留)
# ==========================================

class CrossAttentionBlock(nn.Module):
    def __init__(self, embed_dim=768, num_heads=8, dropout=0.1):
        super().__init__()
        self.attn_c2t = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.ln_target = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, context_tokens, target_tokens):
        # Query: Target, Key/Value: Context
        # 你的核心思想：用 Target 去 Context 里找信息
        attn_out, _ = self.attn_c2t(query=target_tokens, key=context_tokens, value=context_tokens, need_weights=False)
        return self.ln_target(target_tokens + self.dropout(attn_out))

class CrossViewEncoder(nn.Module):
    """
    这是你 CrossViewMAE 的 Encoder 半壁江山。
    它负责：Masking -> Encoding -> Cross Attention -> Feature Output
    """
    def __init__(self, config: CrossViewDiffusionConfig):
        super().__init__()
        self.config = config
        self.patch_size = config.patch_size
        self.image_size = config.image_size
        
        # 1. Context Encoder (ViT)
        self.context_encoder = timm.create_model("vit_base_patch16_clip_224.openai", pretrained=False, num_classes=0, global_pool='')
        
        # 2. Target Encoder (你的自定义 CNN)
        # 注意：这里保留你的 CNN 结构
        target_out_hw = self.image_size // 32
        self.target_encoder = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 256, 4, 2, 1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.Conv2d(256, 512, 4, 2, 1), nn.BatchNorm2d(512), nn.ReLU(),
            nn.Flatten(),
            nn.Linear(512 * target_out_hw * target_out_hw, config.embed_dim),
            nn.LayerNorm(config.embed_dim)
        )

        # 3. Mask Token
        self.mask_token = nn.Parameter(torch.zeros(1, 3, self.patch_size, self.patch_size))
        nn.init.normal_(self.mask_token, std=0.02)

        # 4. Cross Attention (核心)
        self.cross_attn = CrossAttentionBlock(embed_dim=config.embed_dim, num_heads=config.num_heads, dropout=config.dropout)
        
        # 加载权重逻辑
        if config.pretrained_crossview_path:
            self._load_weights(config.pretrained_crossview_path)

    def _load_weights(self, path):
        print(f"Loading CrossView weights from {path}")
        state_dict = torch.load(path, map_location='cpu')
        # 过滤掉 decoder 的权重，只加载 encoder 和 attention
        if 'model_state_dict' in state_dict:
            state_dict = state_dict['model_state_dict']
        
        # 简单的 key 匹配，允许缺失 decoder
        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        print(f"Weights loaded. Missing (expected decoder keys): {len(missing)}")

    def mask_input(self, x):
        """完全保留你的 Mask 逻辑"""
        if not self.training and self.config.mask_ratio_max == 0:
            return x # 推理时如果不想要 mask 可以跳过
            
        B, C, H, W = x.shape
        nH, nW = H // self.patch_size, W // self.patch_size
        num_patches = nH * nW
        ratio = random.uniform(self.config.mask_ratio_min, self.config.mask_ratio_max)
        num_masked = int(num_patches * ratio)
        
        if num_masked == 0: return x

        masked_img = x.clone()
        for b in range(B):
            indices = torch.randperm(num_patches)[:num_masked]
            for idx in indices:
                row = (idx // nW) * self.patch_size
                col = (idx % nW) * self.patch_size
                masked_img[b, :, row:row+self.patch_size, col:col+self.patch_size] = self.mask_token
        return masked_img

    def forward(self, context_imgs: torch.Tensor, target_img: torch.Tensor):
        """
        Args:
            context_imgs: (B*T, N_ctx, 3, 224, 224) 
            target_img:   (B*T, 3, 224, 224)
        """
        BT, N, C, H, W = context_imgs.shape
        
        # 1. Resize Target/Context if needed
        if target_img.shape[-1] != self.image_size or target_img.shape[-2] != self.image_size:
            target_img = F.interpolate(
                target_img,
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=False,
            )
        if context_imgs.shape[-1] != self.image_size or context_imgs.shape[-2] != self.image_size:
            context_imgs = F.interpolate(
                context_imgs.view(BT * N, C, H, W),
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=False,
            ).view(BT, N, C, self.image_size, self.image_size)

        # 2. Mask Target
        masked_target = self.mask_input(target_img) # (BT, 3, H, W)
        
        # 3. Context Encoding (ViT)
        ctx_flat = context_imgs.view(BT * N, C, self.image_size, self.image_size)
        ctx_tokens_flat = self.context_encoder(ctx_flat) # (BT*N, 197, 768)
        # Reshape to (BT, N*197, 768) -> 这里把所有 Context 的 Token 拼在一起作为 Key/Value
        ctx_tokens = ctx_tokens_flat.view(BT, N * 197, -1) 
        
        # 4. Target Encoding (CNN)
        tgt_embed = self.target_encoder(masked_target) # (BT, 768)
        tgt_tokens = tgt_embed.unsqueeze(1) # (BT, 1, 768) -> Query
        
        # 5. Cross Attention (Integration)
        # 融合后的特征：包含了 Target 的基本信息 + 从 Context 中“借”来的补全信息
        fused_tokens = self.cross_attn(context_tokens=ctx_tokens, target_tokens=tgt_tokens) # (BT, 1, 768)
        
        return fused_tokens.squeeze(1) # (BT, 768)


# ==========================================
# Part 2: 接入 Diffusion Policy
# ==========================================

class CrossViewDiffusionPolicy(PreTrainedPolicy):
    config_class = CrossViewDiffusionConfig
    name = "crossview_dp"

    def __init__(self, config: CrossViewDiffusionConfig, dataset_stats: Optional[Dict] = None):
        super().__init__(config, dataset_stats)

        config.validate_features()
        
        # 1. 实例化你的网络
        self.crossview_encoder = CrossViewEncoder(config)
        
        # 2. 计算条件维度
        # 输出是 embed_dim (768)
        # 加上低维状态 (agent_pos)
        lowdim_feature_dim = sum(
            ft.shape[0]
            for ft in config.input_features.values()
            if ft.type in {FeatureType.STATE, FeatureType.ENV}
        )
        
        # 我们将 CrossView 输出的特征(768) 与 低维特征 拼接
        self.global_cond_dim = (config.embed_dim + lowdim_feature_dim) * config.n_obs_steps

        # 3. Diffusion U-Net
        self.unet = DiffusionConditionalUnet1d(
            config,
            global_cond_dim=self.global_cond_dim,
        )

        # 4. Scheduler
        from diffusers import DDPMScheduler, DDIMScheduler

        scheduler_cls = DDIMScheduler if (config.num_inference_steps or 0) < 50 else DDPMScheduler
        self.scheduler = scheduler_cls(
            num_train_timesteps=config.num_train_timesteps,
            beta_start=config.beta_start,
            beta_end=config.beta_end,
            beta_schedule=config.beta_schedule,
            prediction_type=config.prediction_type,
            clip_sample=config.clip_sample,
        )

        self._queues = None
        self.reset()

    def get_optim_params(self) -> dict:
        return self.parameters()

    def reset(self):
        self._queues = {key: deque(maxlen=self.config.n_obs_steps) for key in self.config.input_features}
        self._queues[ACTION] = deque(maxlen=self.config.n_action_steps)

    def _prepare_features(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        数据流核心：
        Batch -> Split Target/Context -> CrossViewEncoder -> Fused Feature -> Flatten -> Cond
        """
        B = batch[self.config.target_cam_key].shape[0]
        
        # 1. 提取 Target Image
        # (B, T, 3, H, W)
        target_img = batch[self.config.target_cam_key] 
        
        # 2. 提取 Context Images
        ctx_list = []
        for key in self.config.context_cam_keys:
            ctx_list.append(batch[key])
        # Stack -> (B, T, N_ctx, 3, H, W)
        context_imgs = torch.stack(ctx_list, dim=2)
        
        # 3. Flatten Time Dimension for Encoding
        # Encoder 处理的是单帧 (或把 T 当作 Batch 处理)
        B, T, C, H, W = target_img.shape
        _, _, N_ctx, _, _, _ = context_imgs.shape
        
        target_img_flat = target_img.view(B * T, C, H, W)
        context_imgs_flat = context_imgs.view(B * T, N_ctx, C, H, W)
        
        # ===============================================
        # 调用你的创新模块
        # ===============================================
        # output: (B*T, 768)
        visual_features = self.crossview_encoder(context_imgs_flat, target_img_flat)
        
        # 还原时间维度 (B, T, 768)
        visual_features = visual_features.view(B, T, -1)
        
        # 4. 处理低维特征
        lowdim_features = []
        for key in sorted(self.config.input_features.keys()):
            ft = self.config.input_features[key]
            if ft.type in {FeatureType.STATE, FeatureType.ENV}:
                lowdim_features.append(batch[key]) # (B, T, D)
        
        if len(lowdim_features) > 0:
            lowdim_tensor = torch.cat(lowdim_features, dim=-1)
            # 拼接 视觉特征 + 低维特征
            all_features = torch.cat([visual_features, lowdim_tensor], dim=-1)
        else:
            all_features = visual_features

        # 5. Flatten Time for U-Net Conditioning
        # (B, T*D_total)
        global_cond = all_features.view(B, -1)
        
        return global_cond

    def forward(self, batch: Dict[str, torch.Tensor]) -> tuple[torch.Tensor, None]:
        # 1. 提取 CrossView 特征
        global_cond = self._prepare_features(batch)
        
        # 2. Standard Diffusion Training
        actions = batch["action"]
        device = actions.device
        noise = torch.randn_like(actions)
        timesteps = torch.randint(0, self.scheduler.config.num_train_timesteps, (actions.shape[0],), device=device).long()
        
        noisy_actions = self.scheduler.add_noise(actions, noise, timesteps)
        
        pred = self.unet(noisy_actions, global_cond=global_cond, timestep=timesteps)
        
        target = noise if self.config.prediction_type == "epsilon" else actions
        return nn.functional.mse_loss(pred, target), None

    @torch.no_grad()
    def predict_action_chunk(self, batch: Dict[str, torch.Tensor], **kwargs) -> torch.Tensor:
        if self._queues is None:
            self.reset()

        batch = {k: torch.stack(list(self._queues[k]), dim=1) for k in self._queues if k != ACTION}
        global_cond = self._prepare_features(batch)

        B = global_cond.shape[0]
        action_dim = self.config.output_features["action"].shape[0]
        trajectory = torch.randn((B, self.config.n_action_steps, action_dim), device=global_cond.device)

        num_inference_steps = (
            self.config.num_inference_steps
            if self.config.num_inference_steps is not None
            else self.config.num_train_timesteps
        )
        self.scheduler.set_timesteps(num_inference_steps)

        for t in self.scheduler.timesteps:
            timestep = torch.full((B,), t, device=global_cond.device, dtype=torch.long)
            output = self.unet(trajectory, global_cond=global_cond, timestep=timestep)
            trajectory = self.scheduler.step(output, t, trajectory).prev_sample

        return trajectory

    @torch.no_grad()
    def select_action(self, batch: Dict[str, torch.Tensor], **kwargs) -> torch.Tensor:
        if ACTION in batch:
            batch = dict(batch)
            batch.pop(ACTION)

        if self._queues is None:
            self.reset()

        self._queues = populate_queues(self._queues, batch)

        if len(self._queues[ACTION]) == 0:
            actions = self.predict_action_chunk(batch)
            self._queues[ACTION].extend(actions.transpose(0, 1))

        action = self._queues[ACTION].popleft()
        return action