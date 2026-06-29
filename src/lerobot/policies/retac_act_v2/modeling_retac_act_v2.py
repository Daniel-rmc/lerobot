#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""ACT Visuotactile V2 Policy with Modality-Level Fusion

改进要点：
1. 真正的视觉-触觉模态级别融合（α同时作用于两个分支）
2. 添加辅助损失确保α被有效学习
3. 触觉重建任务作为辅助监督
"""

import csv
import math
from collections import deque
from collections.abc import Callable
from itertools import chain
from pathlib import Path

import einops
import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
import torchvision
from torch import Tensor, nn
from torchvision.models._utils import IntermediateLayerGetter
from torchvision.ops.misc import FrozenBatchNorm2d

from lerobot.policies.retac_act_v2.configuration_retac_act_v2 import ReTacACTV2Config
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_IMAGES, OBS_STATE

# Import utility functions from base ACT
from lerobot.policies.act.modeling_act import (
    ACTEncoder,
    ACTEncoderLayer,
    ACTDecoder,
    ACTDecoderLayer,
    ACTSinusoidalPositionEmbedding2d,
    ACTTemporalEnsembler,
    create_sinusoidal_pos_embedding,
)


class TactileEncoder(nn.Module):
    """CNN encoder for tactile images with reconstruction capability."""
    
    def __init__(
        self,
        input_channels: int = 3,
        encoder_dims: list[int] = [32, 64, 128, 256, 512],
        output_dim: int = 512,
        enable_reconstruction: bool = True,
    ):
        super().__init__()
        self.output_dim = output_dim
        self.enable_reconstruction = enable_reconstruction
        
        # Encoder
        layers = []
        in_channels = input_channels
        for out_channels in encoder_dims:
            layers.extend([
                nn.Conv2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            ])
            in_channels = out_channels
        
        self.encoder = nn.Sequential(*layers)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((14, 14))
        
        if encoder_dims[-1] != output_dim:
            self.proj = nn.Conv2d(encoder_dims[-1], output_dim, kernel_size=1)
        else:
            self.proj = nn.Identity()
        
        # Decoder for reconstruction (auxiliary task)
        if self.enable_reconstruction:
            self.decoder = nn.Sequential(
                nn.ConvTranspose2d(output_dim, 256, 4, 2, 1), nn.BatchNorm2d(256), nn.ReLU(),
                nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.ReLU(),
                nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.ReLU(),
                nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.BatchNorm2d(32), nn.ReLU(),
                nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid()
            )
    
    def forward(self, x: Tensor, return_reconstruction: bool = False) -> tuple[Tensor, Tensor | None]:
        """
        Args:
            x: (B, 3, 480, 640) tactile images
            return_reconstruction: Whether to return reconstructed image
        
        Returns:
            features: (B, output_dim, 14, 14) feature map
            reconstruction: (B, 3, 448, 448) reconstructed image or None
        """
        features = self.encoder(x)  # (B, 512, ~15, ~20)
        features = self.adaptive_pool(features)  # (B, 512, 14, 14)
        features = self.proj(features)  # (B, output_dim, 14, 14)
        
        reconstruction = None
        if return_reconstruction and self.enable_reconstruction:
            reconstruction = self.decoder(features)  # (B, 3, 448, 448)
        
        return features, reconstruction


class TrueModalityFusionModule(nn.Module):
    """真正的模态级别融合：α同时调节视觉和触觉的相对重要性
    改进点：
    1. α 直接作用于视觉和触觉tokens的权重
    2. 使用双向交叉注意力（视觉→触觉，触觉→视觉）
    3. 添加对比学习损失确保模态对齐
    """
    
    def __init__(
        self,
        state_dim: int,
        feature_dim: int,
        gate_hidden_dim: int = 128,
        num_heads: int = 8,
        adaptive: bool = True,
        fixed_alpha: float = 0.5,
        use_temperature_scaling: bool = True,
        use_modality_reliability: bool = True,
    ):
        super().__init__()
        self.adaptive = adaptive
        self.fixed_alpha = fixed_alpha
        self.feature_dim = feature_dim
        self.use_temperature_scaling = use_temperature_scaling
        self.use_modality_reliability = use_modality_reliability
        self.quality_stats_dim = 5
        
        if self.adaptive:
            gate_input_dim = state_dim + feature_dim * 2
            if self.use_modality_reliability:
                gate_input_dim += self.quality_stats_dim * 2 + 2

            self.gate_network = nn.Sequential(
                nn.Linear(gate_input_dim, gate_hidden_dim),
                nn.LayerNorm(gate_hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(gate_hidden_dim, gate_hidden_dim),
                nn.LayerNorm(gate_hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(gate_hidden_dim, 1),
            )

            if self.use_modality_reliability:
                reliability_input_dim = feature_dim + self.quality_stats_dim
                self.visual_reliability_head = nn.Sequential(
                    nn.Linear(reliability_input_dim, gate_hidden_dim),
                    nn.LayerNorm(gate_hidden_dim),
                    nn.ReLU(),
                    nn.Linear(gate_hidden_dim, 1),
                )
                self.tactile_reliability_head = nn.Sequential(
                    nn.Linear(reliability_input_dim, gate_hidden_dim),
                    nn.LayerNorm(gate_hidden_dim),
                    nn.ReLU(),
                    nn.Linear(gate_hidden_dim, 1),
                )
            
            if self.use_temperature_scaling:
                self.temperature = nn.Parameter(torch.ones(1))
        
        # 双向交叉注意力
        self.visual_to_tactile_attn = nn.MultiheadAttention(
            embed_dim=feature_dim,
            num_heads=num_heads,
            dropout=0.1,
            batch_first=True,
        )
        
        self.tactile_to_visual_attn = nn.MultiheadAttention(
            embed_dim=feature_dim,
            num_heads=num_heads,
            dropout=0.1,
            batch_first=True,
        )
        
        # Layer norm
        self.ln_visual = nn.LayerNorm(feature_dim)
        self.ln_tactile = nn.LayerNorm(feature_dim)
        self.ln_fused_visual = nn.LayerNorm(feature_dim)
        self.ln_fused_tactile = nn.LayerNorm(feature_dim)
        
        # 用于对比学习的投影头
        self.visual_proj = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 2),
            nn.ReLU(),
            nn.Linear(feature_dim // 2, 128),
        )
        self.tactile_proj = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 2),
            nn.ReLU(),
            nn.Linear(feature_dim // 2, 128),
        )
        
        # 记录
        self.register_buffer("last_alpha", torch.tensor(0.0))
        self.register_buffer("last_visual_reliability", torch.tensor(0.0))
        self.register_buffer("last_tactile_reliability", torch.tensor(0.0))
        self.register_buffer("alpha_history", torch.zeros(100))  # 记录最近100个alpha值
        self.alpha_idx = 0

    @staticmethod
    def _normalized_token_entropy(tokens: Tensor) -> Tensor:
        token_energy = tokens.norm(dim=-1).clamp_min(1e-6)
        token_probs = token_energy / token_energy.sum(dim=1, keepdim=True).clamp_min(1e-6)
        entropy = -(token_probs * token_probs.log()).sum(dim=1, keepdim=True)
        if tokens.shape[1] <= 1:
            return torch.zeros_like(entropy)
        return entropy / math.log(tokens.shape[1])

    def _summarize_token_groups(self, token_groups: list[Tensor]) -> tuple[Tensor, Tensor]:
        pooled_groups = torch.stack([tokens.mean(dim=1) for tokens in token_groups], dim=1)
        pooled_mean = pooled_groups.mean(dim=1)

        if pooled_groups.shape[1] > 1:
            inter_stream_std = pooled_groups.std(dim=1, unbiased=False).mean(dim=-1, keepdim=True)
        else:
            inter_stream_std = torch.zeros(
                (pooled_groups.shape[0], 1), device=pooled_groups.device, dtype=pooled_groups.dtype
            )

        spatial_std = torch.stack(
            [tokens.std(dim=1, unbiased=False).mean(dim=-1, keepdim=True) for tokens in token_groups],
            dim=1,
        ).mean(dim=1)
        energy_mean = torch.stack(
            [tokens.norm(dim=-1).mean(dim=1, keepdim=True) for tokens in token_groups],
            dim=1,
        ).mean(dim=1)
        entropy = torch.stack(
            [self._normalized_token_entropy(tokens) for tokens in token_groups],
            dim=1,
        ).mean(dim=1)
        peak_ratio = torch.stack(
            [
                tokens.norm(dim=-1).amax(dim=1, keepdim=True)
                / tokens.norm(dim=-1).mean(dim=1, keepdim=True).clamp_min(1e-6)
                for tokens in token_groups
            ],
            dim=1,
        ).mean(dim=1)

        quality_stats = torch.cat(
            [spatial_std, inter_stream_std, energy_mean, entropy, peak_ratio],
            dim=-1,
        )
        return pooled_mean, quality_stats
    
    def compute_contrastive_loss(
        self,
        visual_tokens: Tensor,
        tactile_tokens: Tensor,
        temperature: float = 0.07,
    ) -> Tensor:
        """计算视觉-触觉对比学习损失（确保两个模态对齐）"""
        # 平均池化得到全局特征
        visual_global = visual_tokens.mean(dim=1)  # (B, D)
        tactile_global = tactile_tokens.mean(dim=1)  # (B, D)
        
        # 投影到对比学习空间
        visual_proj = F.normalize(self.visual_proj(visual_global), dim=-1)  # (B, 128)
        tactile_proj = F.normalize(self.tactile_proj(tactile_global), dim=-1)  # (B, 128)
        
        # 计算相似度矩阵
        logits = torch.matmul(visual_proj, tactile_proj.t()) / temperature  # (B, B)
        
        # 对角线是正样本，其他是负样本
        labels = torch.arange(logits.shape[0], device=logits.device)
        loss = F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels)
        
        return loss * 0.5
    
    def forward(
        self,
        visual_token_groups: list[Tensor],
        tactile_token_groups: list[Tensor],
        robot_state: Tensor,
        compute_aux_losses: bool = True,
    ) -> tuple[Tensor, Tensor, dict]:
        """
        Args:
            visual_token_groups: visual token groups split by camera, each shaped (B, N_visual_i, D)
            tactile_token_groups: tactile token groups split by sensor, each shaped (B, N_tactile_i, D)
            robot_state: (B, state_dim) 机器人状态
            compute_aux_losses: 是否计算辅助损失
        
        Returns:
            fused_tokens: (B, N_total, D) 融合后的tokens
            alpha: (B, 1) 融合权重
            aux_losses: 辅助损失字典
        """
        visual_tokens = torch.cat(visual_token_groups, dim=1)
        tactile_tokens = torch.cat(tactile_token_groups, dim=1)
        visual_global, visual_quality_stats = self._summarize_token_groups(visual_token_groups)
        tactile_global, tactile_quality_stats = self._summarize_token_groups(tactile_token_groups)

        # 1. 计算自适应权重α
        if self.adaptive:
            if self.use_modality_reliability:
                visual_reliability_logit = self.visual_reliability_head(
                    torch.cat([visual_global, visual_quality_stats], dim=-1)
                )
                tactile_reliability_logit = self.tactile_reliability_head(
                    torch.cat([tactile_global, tactile_quality_stats], dim=-1)
                )
                visual_reliability = torch.sigmoid(visual_reliability_logit)
                tactile_reliability = torch.sigmoid(tactile_reliability_logit)
            else:
                visual_reliability_logit = tactile_reliability_logit = torch.zeros(
                    (robot_state.shape[0], 1),
                    device=robot_state.device,
                    dtype=robot_state.dtype,
                )
                visual_reliability = tactile_reliability = torch.full_like(visual_reliability_logit, 0.5)

            gate_inputs = [robot_state, visual_global, tactile_global]
            if self.use_modality_reliability:
                gate_inputs.extend(
                    [visual_quality_stats, tactile_quality_stats, visual_reliability, tactile_reliability]
                )
            alpha_logit = self.gate_network(torch.cat(gate_inputs, dim=-1))
            alpha_logit = alpha_logit + (tactile_reliability_logit - visual_reliability_logit)
            if self.use_temperature_scaling:
                alpha = torch.sigmoid(alpha_logit / self.temperature.abs().clamp(min=0.1))
            else:
                alpha = torch.sigmoid(alpha_logit)
        else:
            alpha = torch.full(
                (robot_state.shape[0], 1),
                self.fixed_alpha,
                device=robot_state.device,
                dtype=robot_state.dtype,
            )
            visual_reliability = torch.full_like(alpha, 1 - self.fixed_alpha)
            tactile_reliability = torch.full_like(alpha, self.fixed_alpha)
        
        # 记录alpha值用于分析
        self.last_alpha = alpha.mean().detach()
        self.last_visual_reliability = visual_reliability.mean().detach()
        self.last_tactile_reliability = tactile_reliability.mean().detach()
        with torch.no_grad():
            self.alpha_history[self.alpha_idx % 100] = self.last_alpha
            self.alpha_idx += 1
        
        # 2. 双向交叉注意力
        # Visual → Tactile: 触觉query，视觉key/value
        tactile_attended, _ = self.visual_to_tactile_attn(
            query=tactile_tokens,
            key=visual_tokens,
            value=visual_tokens,
            need_weights=False,
        )
        tactile_attended = self.ln_tactile(tactile_attended + tactile_tokens)
        
        # Tactile → Visual: 视觉query，触觉key/value
        visual_attended, _ = self.tactile_to_visual_attn(
            query=visual_tokens,
            key=tactile_tokens,
            value=tactile_tokens,
            need_weights=False,
        )
        visual_attended = self.ln_visual(visual_attended + visual_tokens)
        
        # 3. 真正的模态级别融合
        # α接近0：主要使用视觉（原始+触觉增强的少量）
        # α接近1：主要使用触觉（原始+视觉增强的少量）
        alpha_expanded = alpha.unsqueeze(-1)  # (B, 1, 1)
        
        # 融合后的视觉：主要是原始视觉，少量触觉增强
        fused_visual = (1 - alpha_expanded) * visual_tokens + alpha_expanded * visual_attended
        fused_visual = self.ln_fused_visual(fused_visual)
        
        # 融合后的触觉：主要是原始触觉，少量视觉增强
        fused_tactile = alpha_expanded * tactile_tokens + (1 - alpha_expanded) * tactile_attended
        fused_tactile = self.ln_fused_tactile(fused_tactile)
        
        # 4. 拼接融合后的tokens
        # 关键：现在视觉和触觉都被α动态调节了
        fused_tokens = torch.cat([fused_visual, fused_tactile], dim=1)
        
        # 5. 计算辅助损失
        aux_losses = {}
        aux_losses["visual_reliability"] = visual_reliability.mean().item()
        aux_losses["tactile_reliability"] = tactile_reliability.mean().item()
        aux_losses["reliability_gap"] = (tactile_reliability - visual_reliability).mean().item()
        if compute_aux_losses and self.training:
            # 对比学习损失：确保视觉和触觉对齐
            contrastive_loss = self.compute_contrastive_loss(visual_tokens, tactile_tokens)
            aux_losses["contrastive_loss"] = contrastive_loss.item()
            
            # 改进的Alpha正则化：Sparsity Regularization
            # 鼓励alpha在episode内有波动（空间运动时→0，接触时→1）
            # 方差正则：鼓励batch内的alpha有大范围变化
            alpha_var = torch.var(alpha, unbiased=False)
            aux_losses["alpha_variance"] = alpha_var.item()
            
            # 稀疏性正则：最小化 Bernoulli 熵，鼓励 alpha 接近 0 或 1
            # 当 alpha 在 0.5 附近时熵最大；当 alpha 接近 0/1 时熵最小
            alpha_clamped = torch.clamp(alpha, min=1e-6, max=1-1e-6)
            sparsity_loss = -torch.mean(
                alpha_clamped * torch.log(alpha_clamped)
                + (1 - alpha_clamped) * torch.log(1 - alpha_clamped)
            )
            aux_losses["alpha_sparsity"] = sparsity_loss.item()
        else:
            contrastive_loss = torch.tensor(0.0, device=alpha.device)
            sparsity_loss = torch.tensor(0.0, device=alpha.device)
            alpha_var = torch.tensor(0.0, device=alpha.device)
            
            # 在评估模式下也需要设置标量值，避免 KeyError
            aux_losses["contrastive_loss"] = 0.0
            aux_losses["alpha_variance"] = 0.0
            aux_losses["alpha_sparsity"] = 0.0
        
        aux_losses["contrastive_loss_tensor"] = contrastive_loss
        aux_losses["alpha_sparsity_tensor"] = sparsity_loss
        aux_losses["alpha_var_tensor"] = alpha_var
        
        return fused_tokens, alpha, aux_losses


class ReTacACTV2(nn.Module):
    """ReTac-ACT: Reconstruction-enhanced Tactile Action Chunking Transformer
    
    关键改进：
    1. 真正的模态级别融合
    2. 触觉重建辅助任务
    3. 更强的监督信号
    """
    
    def __init__(self, config: ReTacACTV2Config):
        super().__init__()
        self.config = config
        
        # VAE Encoder
        if self.config.use_vae:
            from lerobot.policies.act.configuration_act import ACTConfig
            act_config = ACTConfig(
                dim_model=config.dim_model,
                n_heads=config.n_heads,
                dim_feedforward=config.dim_feedforward,
                feedforward_activation=config.feedforward_activation,
                n_encoder_layers=config.n_encoder_layers,
                n_decoder_layers=config.n_decoder_layers,
                n_vae_encoder_layers=config.n_vae_encoder_layers,
                pre_norm=config.pre_norm,
                dropout=config.dropout,
            )
            
            self.vae_encoder = ACTEncoder(act_config, is_vae_encoder=True)
            self.vae_encoder_cls_embed = nn.Embedding(1, config.dim_model)
            
            if self.config.robot_state_feature:
                self.vae_encoder_robot_state_input_proj = nn.Linear(
                    self.config.robot_state_feature.shape[0], config.dim_model
                )
            
            self.vae_encoder_action_input_proj = nn.Linear(
                self.config.action_feature.shape[0],
                config.dim_model,
            )
            
            self.vae_encoder_latent_output_proj = nn.Linear(config.dim_model, config.latent_dim * 2)
            
            num_input_token_encoder = 1 + config.chunk_size
            if self.config.robot_state_feature:
                num_input_token_encoder += 1
            self.register_buffer(
                "vae_encoder_pos_enc",
                create_sinusoidal_pos_embedding(num_input_token_encoder, config.dim_model).unsqueeze(0),
            )
        
        # Visual backbone
        backbone_model = getattr(torchvision.models, config.vision_backbone)(
            replace_stride_with_dilation=[False, False, config.replace_final_stride_with_dilation],
            weights=config.pretrained_backbone_weights,
            norm_layer=FrozenBatchNorm2d,
        )
        self.visual_backbone = IntermediateLayerGetter(
            backbone_model, return_layers={"layer4": "feature_map"}
        )
        
        # Tactile encoder with reconstruction
        self.tactile_encoder = TactileEncoder(
            input_channels=3,
            encoder_dims=config.tactile_encoder_dims,
            output_dim=config.tactile_feature_dim,
            enable_reconstruction=True,  # 启用重建任务
        )
        
        # True modality fusion
        if self.config.robot_state_feature:
            state_dim = self.config.robot_state_feature.shape[0]
        else:
            raise ValueError("Robot state is required for adaptive fusion.")
        
        self.fusion_module = TrueModalityFusionModule(
            state_dim=state_dim,
            feature_dim=config.dim_model,
            gate_hidden_dim=config.fusion_gate_hidden_dim,
            num_heads=config.fusion_num_heads,
            adaptive=config.adaptive_fusion,
            fixed_alpha=config.fixed_fusion_alpha,
            use_modality_reliability=config.use_modality_reliability,
        )
        
        # Transformer
        from lerobot.policies.act.configuration_act import ACTConfig
        act_config = ACTConfig(
            dim_model=config.dim_model,
            n_heads=config.n_heads,
            dim_feedforward=config.dim_feedforward,
            feedforward_activation=config.feedforward_activation,
            n_encoder_layers=config.n_encoder_layers,
            n_decoder_layers=config.n_decoder_layers,
            n_vae_encoder_layers=config.n_vae_encoder_layers,
            pre_norm=config.pre_norm,
            dropout=config.dropout,
        )
        
        self.encoder = ACTEncoder(act_config)
        self.decoder = ACTDecoder(act_config)
        
        # Input projections
        if self.config.robot_state_feature:
            self.encoder_robot_state_input_proj = nn.Linear(
                self.config.robot_state_feature.shape[0], config.dim_model
            )
        if self.config.env_state_feature:
            self.encoder_env_state_input_proj = nn.Linear(
                self.config.env_state_feature.shape[0], config.dim_model
            )
        self.encoder_latent_input_proj = nn.Linear(config.latent_dim, config.dim_model)
        
        # Image feature projections
        self.encoder_img_feat_input_proj = nn.Conv2d(
            backbone_model.fc.in_features, config.dim_model, kernel_size=1
        )
        self.encoder_tactile_feat_input_proj = nn.Conv2d(
            config.tactile_feature_dim, config.dim_model, kernel_size=1
        )
        
        # Positional embeddings
        n_1d_tokens = 1
        if self.config.robot_state_feature:
            n_1d_tokens += 1
        if self.config.env_state_feature:
            n_1d_tokens += 1
        self.encoder_1d_feature_pos_embed = nn.Embedding(n_1d_tokens, config.dim_model)
        self.encoder_cam_feat_pos_embed = ACTSinusoidalPositionEmbedding2d(config.dim_model // 2)
        
        # Decoder and action head
        self.decoder_pos_embed = nn.Embedding(config.chunk_size, config.dim_model)
        self.action_head = nn.Linear(config.dim_model, self.config.action_feature.shape[0])
        
        self._reset_parameters()
        
        # 数据一致性检查标志
        self._data_consistency_checked = False
    
    def _reset_parameters(self):
        for p in chain(self.encoder.parameters(), self.decoder.parameters()):
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def _check_data_consistency(self, batch: dict[str, Tensor]):
        """检查数据pipeline的一致性（仅在第一次forward时执行）"""
        if self._data_consistency_checked:
            return
        
        print("\n" + "="*70)
        print("🔍 数据一致性检查 (Data Consistency Check)")
        print("="*70)
        
        # 检查相机数据
        for cam in self.config.visual_cameras:
            if cam in batch:
                img = batch[cam]
                print(f"✓ 视觉相机 {cam}: shape={img.shape}, dtype={img.dtype}, "
                      f"range=[{img.min():.3f}, {img.max():.3f}]")
                assert img.shape[1:] == (3, 480, 640), \
                    f"视觉相机 {cam} 尺寸错误！预期 (3,480,640)，实际 {img.shape[1:]}"
            else:
                raise ValueError(f"❌ 视觉相机 {cam} 未在batch中找到！")
        
        for tactile_cam in self.config.tactile_cameras:
            if tactile_cam in batch:
                tac_img = batch[tactile_cam]
                print(f"✓ 触觉相机 {tactile_cam}: shape={tac_img.shape}, dtype={tac_img.dtype}, "
                      f"range=[{tac_img.min():.3f}, {tac_img.max():.3f}]")
                assert tac_img.shape[1:] == (3, 480, 640), \
                    f"触觉相机尺寸错误！预期 (3,480,640)，实际 {tac_img.shape[1:]}"

                # 检查触觉图像是否与视觉图像不同（避免错误分配）
                for cam in self.config.visual_cameras[:1]:
                    if cam in batch:
                        diff = torch.abs(tac_img - batch[cam]).mean()
                        print(f"  → {tactile_cam} 与 {cam} 的差异: {diff:.3f}")
                        if diff < 0.01:
                            print(f"  ⚠️  警告：{tactile_cam} 与视觉图像几乎相同！请检查数据 pipeline")
            else:
                raise ValueError(f"❌ 触觉相机 {tactile_cam} 未在 batch 中找到！")
        
        # 检查状态数据
        if OBS_STATE in batch:
            state = batch[OBS_STATE]
            print(f"✓ 机器人状态: shape={state.shape}, dtype={state.dtype}, "
                  f"range=[{state.min():.3f}, {state.max():.3f}]")
        
        print("="*70)
        print("✅ 数据一致性检查通过！\n")
        
        self._data_consistency_checked = True
    
    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, tuple[Tensor, Tensor] | tuple[None, None], dict]:
        """Forward pass with auxiliary losses."""
        
        # 数据一致性检查（仅第一次）
        if self.training:
            self._check_data_consistency(batch)
        
        batch_size = batch[OBS_STATE].shape[0] if OBS_STATE in batch else batch[list(batch.keys())[0]].shape[0]
        
        # VAE encoder (same as before)
        if self.config.use_vae and ACTION in batch and self.training:
            cls_embed = einops.repeat(self.vae_encoder_cls_embed.weight, "1 d -> b 1 d", b=batch_size)
            if self.config.robot_state_feature:
                robot_state_embed = self.vae_encoder_robot_state_input_proj(batch[OBS_STATE])
                robot_state_embed = robot_state_embed.unsqueeze(1)
            action_embed = self.vae_encoder_action_input_proj(batch[ACTION])
            
            if self.config.robot_state_feature:
                vae_encoder_input = [cls_embed, robot_state_embed, action_embed]
            else:
                vae_encoder_input = [cls_embed, action_embed]
            vae_encoder_input = torch.cat(vae_encoder_input, axis=1)
            
            pos_embed = self.vae_encoder_pos_enc.clone().detach()
            cls_joint_is_pad = torch.full(
                (batch_size, 2 if self.config.robot_state_feature else 1),
                False,
                device=batch[OBS_STATE].device,
            )
            key_padding_mask = torch.cat([cls_joint_is_pad, batch["action_is_pad"]], axis=1)
            
            cls_token_out = self.vae_encoder(
                vae_encoder_input.permute(1, 0, 2),
                pos_embed=pos_embed.permute(1, 0, 2),
                key_padding_mask=key_padding_mask,
            )[0]
            
            latent_pdf_params = self.vae_encoder_latent_output_proj(cls_token_out)
            mu = latent_pdf_params[:, : self.config.latent_dim]
            log_sigma_x2 = latent_pdf_params[:, self.config.latent_dim :]
            latent_sample = mu + log_sigma_x2.div(2).exp() * torch.randn_like(mu)
        else:
            mu = log_sigma_x2 = None
            latent_sample = torch.zeros(
                [batch_size, self.config.latent_dim],
                dtype=torch.float32,
                device=batch[OBS_STATE].device,
            )
        
        # Process images
        visual_images = [batch[cam] for cam in self.config.visual_cameras if cam in batch]
        tactile_images = [batch[cam] for cam in self.config.tactile_cameras if cam in batch]

        if len(visual_images) != len(self.config.visual_cameras):
            missing_visual = [cam for cam in self.config.visual_cameras if cam not in batch]
            raise ValueError(f"Missing visual cameras in batch: {missing_visual}")
        if len(tactile_images) != len(self.config.tactile_cameras):
            missing_tactile = [cam for cam in self.config.tactile_cameras if cam not in batch]
            raise ValueError(f"Missing tactile cameras in batch: {missing_tactile}")
        
        # Encode visual
        visual_feature_maps = []
        for img in visual_images:
            features = self.visual_backbone(img)["feature_map"]
            visual_feature_maps.append(features)
        
        # Encode tactile with shared encoder / decoder
        tactile_feature_maps = []
        tactile_reconstructions = []
        for tactile_image in tactile_images:
            tactile_feature_map, tactile_reconstruction = self.tactile_encoder(
                tactile_image,
                return_reconstruction=self.training,
            )
            tactile_feature_maps.append(tactile_feature_map)
            tactile_reconstructions.append(tactile_reconstruction)

        # Project feature maps to the transformer space before fusion so that
        # the fused tokens can be consumed directly by the ACT encoder.
        visual_tokens_list = []
        visual_pos_tokens = []
        for feat_map in visual_feature_maps:
            cam_features = self.encoder_img_feat_input_proj(feat_map)
            cam_pos_embed = self.encoder_cam_feat_pos_embed(cam_features).to(dtype=cam_features.dtype)
            visual_tokens_list.append(einops.rearrange(cam_features, "b c h w -> b (h w) c"))
            visual_pos_tokens.extend(list(einops.rearrange(cam_pos_embed, "b c h w -> (h w) b c")))
        visual_tokens = torch.cat(visual_tokens_list, dim=1)

        tactile_tokens_list = []
        tactile_pos_tokens = []
        for tactile_feature_map in tactile_feature_maps:
            tactile_features = self.encoder_tactile_feat_input_proj(tactile_feature_map)
            tactile_pos_embed = self.encoder_cam_feat_pos_embed(tactile_features).to(dtype=tactile_features.dtype)
            tactile_tokens_list.append(einops.rearrange(tactile_features, "b c h w -> b (h w) c"))
            tactile_pos_tokens.extend(list(einops.rearrange(tactile_pos_embed, "b c h w -> (h w) b c")))
        tactile_tokens = torch.cat(tactile_tokens_list, dim=1)
        
        # True modality fusion
        fused_tokens, alpha, aux_losses = self.fusion_module(
            visual_token_groups=visual_tokens_list,
            tactile_token_groups=tactile_tokens_list,
            robot_state=batch[OBS_STATE],
            compute_aux_losses=self.training,
        )
        
        # Transformer encoder input
        encoder_in_tokens = [self.encoder_latent_input_proj(latent_sample)]
        encoder_in_pos_embed = list(self.encoder_1d_feature_pos_embed.weight.unsqueeze(1))
        
        if self.config.robot_state_feature:
            encoder_in_tokens.append(self.encoder_robot_state_input_proj(batch[OBS_STATE]))
        if self.config.env_state_feature:
            encoder_in_tokens.append(self.encoder_env_state_input_proj(batch[OBS_ENV_STATE]))
        
        encoder_in_tokens.extend(list(fused_tokens.transpose(0, 1)))
        encoder_in_pos_embed.extend(visual_pos_tokens)
        encoder_in_pos_embed.extend(tactile_pos_tokens)
        
        # Stack
        encoder_in_tokens = torch.stack(encoder_in_tokens, axis=0)
        encoder_in_pos_embed = torch.stack(encoder_in_pos_embed, axis=0)
        
        # Transformer
        encoder_out = self.encoder(encoder_in_tokens, pos_embed=encoder_in_pos_embed)
        decoder_in = torch.zeros(
            (self.config.chunk_size, batch_size, self.config.dim_model),
            dtype=encoder_in_pos_embed.dtype,
            device=encoder_in_pos_embed.device,
        )
        decoder_out = self.decoder(
            decoder_in,
            encoder_out,
            encoder_pos_embed=encoder_in_pos_embed,
            decoder_pos_embed=self.decoder_pos_embed.weight.unsqueeze(1),
        )
        decoder_out = decoder_out.transpose(0, 1)
        actions = self.action_head(decoder_out)
        
        # Compute tactile reconstruction loss
        if self.training:
            reconstruction_terms = []
            for tactile_image, tactile_reconstruction in zip(tactile_images, tactile_reconstructions):
                if tactile_reconstruction is None:
                    continue
                target_size = tactile_reconstruction.shape[-2:]
                tactile_target = F.interpolate(
                    tactile_image,
                    size=target_size,
                    mode="bilinear",
                    align_corners=False,
                )
                reconstruction_terms.append(F.mse_loss(tactile_reconstruction, tactile_target))

            if reconstruction_terms:
                reconstruction_loss = torch.stack(reconstruction_terms).mean()
            else:
                reconstruction_loss = torch.tensor(0.0, device=actions.device)

            aux_losses["tactile_recon_loss"] = reconstruction_loss.item()
            aux_losses["tactile_recon_loss_tensor"] = reconstruction_loss
        else:
            reconstruction_loss = torch.tensor(0.0, device=actions.device)
            aux_losses["tactile_recon_loss_tensor"] = reconstruction_loss
        
        return actions, (mu, log_sigma_x2), aux_losses


class ReTacACTV2Policy(PreTrainedPolicy):
    """ReTac-ACT Policy with improved fusion."""
    
    config_class = ReTacACTV2Config
    name = "retac_act_v2"
    
    def __init__(self, config: ReTacACTV2Config):
        super().__init__(config)
        config.validate_features()
        self.config = config
        
        self.model = ReTacACTV2(config)
        self._fusion_trace_enabled = False
        self._fusion_trace_rows: list[dict[str, float | int | str]] = []
        self._fusion_trace_output_path: Path | None = None
        self._fusion_trace_auto_flush = False
        self._fusion_trace_episode_idx = 0
        self._fusion_trace_model_call_idx = 0
        self._training_fusion_trace_enabled = False
        self._training_fusion_trace_rows: list[dict[str, float | int | str]] = []
        self._training_fusion_trace_output_path: Path | None = None
        self._training_fusion_trace_auto_flush = False
        self._training_fusion_trace_train_step = 0
        self._training_fusion_trace_epoch_idx = 0
        
        if config.temporal_ensemble_coeff is not None:
            self.temporal_ensembler = ACTTemporalEnsembler(
                config.temporal_ensemble_coeff, config.chunk_size
            )
        
        self.reset()

    def enable_fusion_trace(
        self,
        output_path: str | Path | None = None,
        *,
        auto_flush: bool = False,
        clear_existing: bool = True,
    ) -> None:
        """Enable inference-time fusion trace recording."""
        self._fusion_trace_enabled = True
        self._fusion_trace_auto_flush = auto_flush
        self._fusion_trace_output_path = Path(output_path) if output_path is not None else None
        if clear_existing:
            self.clear_fusion_trace()

    def disable_fusion_trace(self) -> None:
        self._fusion_trace_enabled = False
        self._fusion_trace_auto_flush = False

    def clear_fusion_trace(self) -> None:
        self._fusion_trace_rows.clear()
        self._fusion_trace_episode_idx = 0
        self._fusion_trace_model_call_idx = 0

    def set_fusion_trace_episode(self, episode_idx: int, *, reset_model_call_idx: bool = True) -> None:
        self._fusion_trace_episode_idx = episode_idx
        if reset_model_call_idx:
            self._fusion_trace_model_call_idx = 0

    def get_fusion_trace_rows(self) -> list[dict[str, float | int | str]]:
        return list(self._fusion_trace_rows)

    def export_fusion_trace_csv(self, output_path: str | Path | None = None) -> Path:
        destination = Path(output_path) if output_path is not None else self._fusion_trace_output_path
        if destination is None:
            raise ValueError("No fusion trace output path provided.")

        destination.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "EpisodeIdx",
            "ModelCallIdx",
            "Alpha",
            "FusionAlpha",
            "VisualReliability",
            "TactileReliability",
            "ReliabilityGap",
            "AlphaVariance",
            "Temperature",
        ]
        with destination.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in self._fusion_trace_rows:
                writer.writerow(row)
        return destination

    def enable_training_fusion_trace(
        self,
        output_path: str | Path | None = None,
        *,
        auto_flush: bool = False,
        clear_existing: bool = True,
    ) -> None:
        """Enable training-time fusion trace recording."""
        self._training_fusion_trace_enabled = True
        self._training_fusion_trace_auto_flush = auto_flush
        self._training_fusion_trace_output_path = Path(output_path) if output_path is not None else None
        if clear_existing:
            self.clear_training_fusion_trace()

    def disable_training_fusion_trace(self) -> None:
        self._training_fusion_trace_enabled = False
        self._training_fusion_trace_auto_flush = False

    def clear_training_fusion_trace(self) -> None:
        self._training_fusion_trace_rows.clear()
        self._training_fusion_trace_train_step = 0
        self._training_fusion_trace_epoch_idx = 0

    def set_training_fusion_trace_context(
        self,
        *,
        train_step: int | None = None,
        epoch_idx: int | None = None,
    ) -> None:
        if train_step is not None:
            self._training_fusion_trace_train_step = train_step
        if epoch_idx is not None:
            self._training_fusion_trace_epoch_idx = epoch_idx

    def get_training_fusion_trace_rows(self) -> list[dict[str, float | int | str]]:
        return list(self._training_fusion_trace_rows)

    def export_training_fusion_trace_csv(self, output_path: str | Path | None = None) -> Path:
        destination = Path(output_path) if output_path is not None else self._training_fusion_trace_output_path
        if destination is None:
            raise ValueError("No training fusion trace output path provided.")

        destination.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "TrainStep",
            "EpochIdx",
            "EpisodeIdx",
            "EpisodeIdxMixed",
            "EpisodeStep",
            "EpisodeStepMixed",
            "Alpha",
            "FusionAlpha",
            "VisualReliability",
            "TactileReliability",
            "ReliabilityGap",
            "AlphaVariance",
            "Temperature",
            "L1Loss",
            "KLDLoss",
            "ContrastiveLoss",
            "TactileReconLoss",
            "AlphaSparsity",
            "AuxLoss",
            "TotalLoss",
        ]
        with destination.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in self._training_fusion_trace_rows:
                writer.writerow(row)
        return destination

    @staticmethod
    def _extract_trace_scalar(value: object) -> tuple[int | None, bool]:
        if value is None:
            return None, False
        if isinstance(value, Tensor):
            flat = value.detach().reshape(-1)
            if flat.numel() == 0:
                return None, False
            first = int(float(flat[0].item()))
            mixed = flat.numel() > 1 and bool((flat != flat[0]).any().item())
            return first, mixed
        if isinstance(value, np.ndarray):
            flat = value.reshape(-1)
            if flat.size == 0:
                return None, False
            first = int(float(flat[0]))
            mixed = flat.size > 1 and bool(np.any(flat != flat[0]))
            return first, mixed
        if isinstance(value, (list, tuple)):
            if len(value) == 0:
                return None, False
            first = int(float(value[0]))
            mixed = len(value) > 1 and any(int(float(item)) != first for item in value[1:])
            return first, mixed
        if isinstance(value, (int, float)):
            return int(float(value)), False
        return None, False

    def _resolve_trace_scalar(
        self,
        batch: dict[str, Tensor],
        aliases: list[str],
    ) -> tuple[int | None, bool]:
        for key in aliases:
            if key in batch:
                return self._extract_trace_scalar(batch[key])
        return None, False

    def _record_training_fusion_trace(self, batch: dict[str, Tensor], loss_dict: dict[str, float]) -> None:
        if not self._training_fusion_trace_enabled:
            return

        episode_idx, episode_idx_mixed = self._resolve_trace_scalar(
            batch,
            ["episode_idx", "episode_index", "EpisodeIdx", "episode", "Episode"],
        )
        episode_step, episode_step_mixed = self._resolve_trace_scalar(
            batch,
            ["episode_step", "EpisodeStep", "step_in_episode", "frame_idx", "frame_index", "timestep", "time_idx"],
        )
        epoch_idx, _ = self._resolve_trace_scalar(
            batch,
            ["epoch_idx", "epoch", "EpochIdx", "Epoch"],
        )

        if episode_idx is None:
            episode_idx = -1
        if episode_step is None:
            episode_step = self._training_fusion_trace_train_step
        if epoch_idx is None:
            epoch_idx = self._training_fusion_trace_epoch_idx
        else:
            self._training_fusion_trace_epoch_idx = epoch_idx

        temperature = 1.0
        if hasattr(self.model.fusion_module, "temperature"):
            temperature = self.model.fusion_module.temperature.detach().abs().clamp(min=0.1).item()

        fusion_alpha = float(loss_dict.get("fusion_alpha", self.model.fusion_module.last_alpha.item()))
        visual_reliability = float(loss_dict.get("visual_reliability", 0.0))
        tactile_reliability = float(loss_dict.get("tactile_reliability", 0.0))
        reliability_gap = float(loss_dict.get("reliability_gap", tactile_reliability - visual_reliability))
        alpha_variance = float(loss_dict.get("alpha_variance", 0.0))

        self._training_fusion_trace_rows.append(
            {
                "TrainStep": self._training_fusion_trace_train_step,
                "EpochIdx": epoch_idx,
                "EpisodeIdx": episode_idx,
                "EpisodeIdxMixed": int(episode_idx_mixed),
                "EpisodeStep": episode_step,
                "EpisodeStepMixed": int(episode_step_mixed),
                "Alpha": fusion_alpha,
                "FusionAlpha": fusion_alpha,
                "VisualReliability": visual_reliability,
                "TactileReliability": tactile_reliability,
                "ReliabilityGap": reliability_gap,
                "AlphaVariance": alpha_variance,
                "Temperature": temperature,
                "L1Loss": float(loss_dict.get("l1_loss", 0.0)),
                "KLDLoss": float(loss_dict.get("kld_loss", 0.0)),
                "ContrastiveLoss": float(loss_dict.get("contrastive_loss", 0.0)),
                "TactileReconLoss": float(loss_dict.get("tactile_recon_loss", 0.0)),
                "AlphaSparsity": float(loss_dict.get("alpha_sparsity", 0.0)),
                "AuxLoss": float(loss_dict.get("aux_loss", 0.0)),
                "TotalLoss": float(loss_dict.get("total_loss", 0.0)),
            }
        )
        self._training_fusion_trace_train_step += 1

        if self._training_fusion_trace_auto_flush and self._training_fusion_trace_output_path is not None:
            self.export_training_fusion_trace_csv(self._training_fusion_trace_output_path)

    def _record_fusion_trace(self, aux_losses: dict[str, float | Tensor]) -> None:
        if not self._fusion_trace_enabled:
            return

        temperature = 1.0
        if hasattr(self.model.fusion_module, "temperature"):
            temperature = self.model.fusion_module.temperature.detach().abs().clamp(min=0.1).item()

        fusion_alpha = self.model.fusion_module.last_alpha.item()
        visual_reliability = float(aux_losses.get("visual_reliability", 0.0))
        tactile_reliability = float(aux_losses.get("tactile_reliability", 0.0))
        reliability_gap = float(aux_losses.get("reliability_gap", tactile_reliability - visual_reliability))
        alpha_variance = float(aux_losses.get("alpha_variance", 0.0))

        self._fusion_trace_rows.append(
            {
                "EpisodeIdx": self._fusion_trace_episode_idx,
                "ModelCallIdx": self._fusion_trace_model_call_idx,
                "Alpha": fusion_alpha,
                "FusionAlpha": fusion_alpha,
                "VisualReliability": visual_reliability,
                "TactileReliability": tactile_reliability,
                "ReliabilityGap": reliability_gap,
                "AlphaVariance": alpha_variance,
                "Temperature": temperature,
            }
        )
        self._fusion_trace_model_call_idx += 1

        if self._fusion_trace_auto_flush and self._fusion_trace_output_path is not None:
            self.export_fusion_trace_csv(self._fusion_trace_output_path)
    
    def get_optim_params(self) -> dict:
        return [
            {
                "params": [
                    p
                    for n, p in self.named_parameters()
                    if not n.startswith("model.visual_backbone")
                    and not n.startswith("model.tactile_encoder")
                    and p.requires_grad
                ]
            },
            {
                "params": [
                    p
                    for n, p in self.named_parameters()
                    if n.startswith("model.visual_backbone") and p.requires_grad
                ],
                "lr": self.config.optimizer_lr_backbone,
            },
            {
                "params": [
                    p
                    for n, p in self.named_parameters()
                    if n.startswith("model.tactile_encoder") and p.requires_grad
                ],
                "lr": self.config.optimizer_lr_tactile_encoder,
            },
        ]
    
    def reset(self):
        if self._fusion_trace_enabled and self._fusion_trace_model_call_idx > 0:
            self._fusion_trace_episode_idx += 1
            self._fusion_trace_model_call_idx = 0

        if self.config.temporal_ensemble_coeff is not None:
            self.temporal_ensembler.reset()
        else:
            self._action_queue = deque([], maxlen=self.config.n_action_steps)
    
    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor]) -> Tensor:
        self.eval()
        if self.config.temporal_ensemble_coeff is not None:
            actions, _, _ = self.predict_action_chunk(batch)
            action = self.temporal_ensembler.update(actions)
            return action
        
        if len(self._action_queue) == 0:
            actions, _, _ = self.predict_action_chunk(batch)
            actions = actions[:, : self.config.n_action_steps]
            self._action_queue.extend(actions.transpose(0, 1))
        
        return self._action_queue.popleft()
    
    def predict_action_chunk(self, batch: dict[str, Tensor]) -> tuple[Tensor, tuple, dict]:
        if self.config.image_features:
            batch = dict(batch)
            obs_images = []
            for key in self.config.visual_cameras:
                if key in batch:
                    obs_images.append(batch[key])
            for key in self.config.tactile_cameras:
                if key in batch:
                    obs_images.append(batch[key])
            batch[OBS_IMAGES] = obs_images
        
        actions, latent_params, aux_losses = self.model(batch)
        self._record_fusion_trace(aux_losses)
        return actions, latent_params, aux_losses
    
    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict]:
        if self.config.image_features:
            batch = dict(batch)
            obs_images = []
            for key in self.config.visual_cameras:
                if key in batch:
                    obs_images.append(batch[key])
            for key in self.config.tactile_cameras:
                if key in batch:
                    obs_images.append(batch[key])
            batch[OBS_IMAGES] = obs_images
        
        actions_hat, (mu_hat, log_sigma_x2_hat), aux_losses = self.model(batch)
        
        # Main loss
        l1_loss = (
            F.l1_loss(batch[ACTION], actions_hat, reduction="none")
            * ~batch["action_is_pad"].unsqueeze(-1)
        ).mean()
        
        loss_dict = {"l1_loss": l1_loss.item()}
        
        # Add alpha logging
        if hasattr(self.model.fusion_module, "last_alpha"):
            loss_dict["fusion_alpha"] = self.model.fusion_module.last_alpha.item()
            alpha_hist = self.model.fusion_module.alpha_history
            valid_alpha_count = min(self.model.fusion_module.alpha_idx, alpha_hist.numel())
            valid_alpha_hist = alpha_hist[:valid_alpha_count] if valid_alpha_count > 0 else alpha_hist[:1]
            loss_dict["fusion_alpha_mean"] = valid_alpha_hist.mean().item()
            loss_dict["fusion_alpha_std"] = valid_alpha_hist.std(unbiased=False).item()
        
        # VAE loss
        if self.config.use_vae and (mu_hat is not None and log_sigma_x2_hat is not None):
            mean_kld = (
                (-0.5 * (1 + log_sigma_x2_hat - mu_hat.pow(2) - log_sigma_x2_hat.exp()))
                .sum(-1)
                .mean()
            )
            loss_dict["kld_loss"] = mean_kld.item()
            loss = l1_loss + mean_kld * self.config.kl_weight
        else:
            loss = l1_loss
        
        # Add auxiliary losses
        aux_loss_total = torch.tensor(0.0, device=loss.device)
        
        if "contrastive_loss_tensor" in aux_losses:
            contrastive_loss = aux_losses["contrastive_loss_tensor"]
            loss_dict["contrastive_loss"] = aux_losses["contrastive_loss"]
            aux_loss_total += contrastive_loss * self.config.contrastive_weight
        
        if "tactile_recon_loss_tensor" in aux_losses:
            recon_loss = aux_losses["tactile_recon_loss_tensor"]
            loss_dict["tactile_recon_loss"] = aux_losses.get("tactile_recon_loss", 0.0)
            aux_loss_total += recon_loss * self.config.reconstruction_weight
        
        if "alpha_sparsity_tensor" in aux_losses:
            alpha_sparsity = aux_losses["alpha_sparsity_tensor"]
            loss_dict["alpha_sparsity"] = aux_losses["alpha_sparsity"]
            aux_loss_total += alpha_sparsity * self.config.sparsity_weight
        
        if "alpha_variance" in aux_losses:
            # 直接记录，不加入损失（仅用于监控）
            loss_dict["alpha_variance"] = aux_losses["alpha_variance"]

        if "visual_reliability" in aux_losses:
            loss_dict["visual_reliability"] = aux_losses["visual_reliability"]
        if "tactile_reliability" in aux_losses:
            loss_dict["tactile_reliability"] = aux_losses["tactile_reliability"]
        if "reliability_gap" in aux_losses:
            loss_dict["reliability_gap"] = aux_losses["reliability_gap"]
        
        loss = loss + aux_loss_total
        loss_dict["total_loss"] = loss.item()
        loss_dict["aux_loss"] = aux_loss_total.item()
        self._record_training_fusion_trace(batch, loss_dict)
        
        return loss, loss_dict


# Backward-compatible aliases. Prefer V2-specific names in new code.
ReTacACT = ReTacACTV2
ReTacACTPolicy = ReTacACTV2Policy
