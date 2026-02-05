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
"""Diffusion Policy with Visuotactile Fusion

Extends the standard Diffusion Policy with adaptive visuotactile fusion for precision manipulation.
Key improvements:
1. Separate visual and tactile encoders
2. Temporal adaptive fusion across observation history
3. Multi-task learning with auxiliary losses
4. Data consistency validation
"""

from collections import deque
from typing import Callable

import einops
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from torch import Tensor, nn

from lerobot.policies.diffusion_visuotactile.configuration_diffusion_visuotactile import (
    DiffusionVisuotactileConfig,
)
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_IMAGES, OBS_STATE

# Import from base diffusion
from lerobot.policies.diffusion.modeling_diffusion import (
    SpatialSoftmax,
    DiffusionConditionalUnet1d,
    get_output_shape,
    _replace_submodules,
)


class TactileEncoderDiffusion(nn.Module):
    """CNN-based tactile encoder for Diffusion Policy with SpatialSoftmax pooling."""
    
    def __init__(
        self,
        input_channels: int = 3,
        encoder_dims: list[int] = [32, 64, 128, 256, 512],
        num_keypoints: int = 32,
        crop_shape: tuple[int, int] | None = None,
        crop_is_random: bool = True,
        enable_reconstruction: bool = True,
    ):
        super().__init__()
        self.num_keypoints = num_keypoints
        self.enable_reconstruction = enable_reconstruction
        
        # Optional cropping
        if crop_shape is not None:
            self.do_crop = True
            self.center_crop = torchvision.transforms.CenterCrop(crop_shape)
            if crop_is_random:
                self.maybe_random_crop = torchvision.transforms.RandomCrop(crop_shape)
            else:
                self.maybe_random_crop = self.center_crop
        else:
            self.do_crop = False
        
        # CNN encoder
        layers = []
        in_channels = input_channels
        for out_channels in encoder_dims:
            layers.extend([
                nn.Conv2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1),
                nn.GroupNorm(num_groups=out_channels // 16 if out_channels >= 16 else 1, num_channels=out_channels),
                nn.ReLU(inplace=True),
            ])
            in_channels = out_channels
        
        self.encoder = nn.Sequential(*layers)
        
        # Determine feature map shape with dry run
        if crop_shape is not None:
            dummy_h, dummy_w = crop_shape
        else:
            # Assume 480x640 input
            dummy_h, dummy_w = 480, 640
        
        dummy_input = torch.zeros(1, input_channels, dummy_h, dummy_w)
        with torch.no_grad():
            feature_map_shape = self.encoder(dummy_input).shape[1:]  # (C, H, W)
        
        # SpatialSoftmax pooling
        self.pool = SpatialSoftmax(feature_map_shape, num_kp=num_keypoints)
        self.feature_dim = num_keypoints * 2
        self.out = nn.Linear(num_keypoints * 2, self.feature_dim)
        self.relu = nn.ReLU()
        
        # Reconstruction decoder (auxiliary task)
        if self.enable_reconstruction:
            self.decoder = nn.Sequential(
                nn.ConvTranspose2d(encoder_dims[-1], 256, 4, 2, 1),
                nn.GroupNorm(16, 256),
                nn.ReLU(),
                nn.ConvTranspose2d(256, 128, 4, 2, 1),
                nn.GroupNorm(8, 128),
                nn.ReLU(),
                nn.ConvTranspose2d(128, 64, 4, 2, 1),
                nn.GroupNorm(4, 64),
                nn.ReLU(),
                nn.ConvTranspose2d(64, 32, 4, 2, 1),
                nn.GroupNorm(2, 32),
                nn.ReLU(),
                nn.ConvTranspose2d(32, 3, 4, 2, 1),
                nn.Sigmoid(),
            )
    
    def forward(self, x: Tensor, return_reconstruction: bool = False) -> tuple[Tensor, Tensor | None]:
        """
        Args:
            x: (B, 3, H, W) tactile images
            return_reconstruction: Whether to compute reconstruction
        
        Returns:
            features: (B, num_keypoints*2) tactile features
            reconstruction: (B, 3, H', W') reconstructed image or None
        """
        # Preprocessing
        if self.do_crop:
            if self.training:
                x = self.maybe_random_crop(x)
            else:
                x = self.center_crop(x)
        
        # Encode
        feature_maps = self.encoder(x)  # (B, C, H', W')
        
        # Reconstruction (for auxiliary task)
        reconstruction = None
        if return_reconstruction and self.enable_reconstruction:
            reconstruction = self.decoder(feature_maps)
        
        # Pool to keypoints
        keypoints = self.pool(feature_maps)  # (B, num_keypoints, 2)
        features = torch.flatten(keypoints, start_dim=1)  # (B, num_keypoints*2)
        
        # Final projection with ReLU
        features = self.relu(self.out(features))  # (B, feature_dim)
        
        return features, reconstruction


class TemporalAdaptiveFusionModule(nn.Module):
    """Simplified temporal adaptive fusion for Diffusion Policy.
    
    Uses MLP-based cross-modal mixing instead of attention to avoid dimension issues.
    """
    
    def __init__(
        self,
        state_dim: int,
        visual_feature_dim: int,
        tactile_feature_dim: int,
        gate_hidden_dim: int = 128,
        adaptive: bool = True,
        fixed_alpha: float = 0.5,
        use_temporal_attention: bool = False,  # Kept for compatibility
    ):
        super().__init__()
        self.adaptive = adaptive
        self.fixed_alpha = fixed_alpha
        self.visual_feature_dim = visual_feature_dim
        self.tactile_feature_dim = tactile_feature_dim
        
        # Gating network
        if self.adaptive:
            self.gate_network = nn.Sequential(
                nn.Linear(state_dim, gate_hidden_dim),
                nn.LayerNorm(gate_hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(gate_hidden_dim, gate_hidden_dim),
                nn.LayerNorm(gate_hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(gate_hidden_dim, 1),
                nn.Sigmoid(),
            )
        
        # MLP-based cross-modal mixing (simpler than attention)
        combined_dim = visual_feature_dim + tactile_feature_dim
        
        self.visual_mixer = nn.Sequential(
            nn.Linear(combined_dim, visual_feature_dim),
            nn.ReLU(),
            nn.Linear(visual_feature_dim, visual_feature_dim),
        )
        
        self.tactile_mixer = nn.Sequential(
            nn.Linear(combined_dim, tactile_feature_dim),
            nn.ReLU(),
            nn.Linear(tactile_feature_dim, tactile_feature_dim),
        )
        
        # Layer norms (work with original dimensions)
        self.ln_visual = nn.LayerNorm(visual_feature_dim)
        self.ln_tactile = nn.LayerNorm(tactile_feature_dim)
        
        # Contrastive learning projections
        self.visual_contrast_proj = nn.Sequential(
            nn.Linear(visual_feature_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
        )
        self.tactile_contrast_proj = nn.Sequential(
            nn.Linear(tactile_feature_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
        )
        
        # For logging
        self.register_buffer("last_alpha", torch.tensor(0.0))
        self.register_buffer("alpha_history", torch.zeros(100))
        self.alpha_idx = 0
    
    def compute_contrastive_loss(
        self,
        visual_features: Tensor,
        tactile_features: Tensor,
        temperature: float = 0.07,
    ) -> Tensor:
        """Compute visual-tactile alignment loss."""
        # Project to contrastive space
        visual_proj = F.normalize(self.visual_contrast_proj(visual_features), dim=-1)
        tactile_proj = F.normalize(self.tactile_contrast_proj(tactile_features), dim=-1)
        
        # Compute similarity
        logits = torch.matmul(visual_proj, tactile_proj.t()) / temperature
        labels = torch.arange(logits.shape[0], device=logits.device)
        
        loss = F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels)
        return loss * 0.5
    
    def forward(
        self,
        visual_features: Tensor,
        tactile_features: Tensor,
        robot_state: Tensor,
        compute_aux_losses: bool = True,
    ) -> tuple[Tensor, Tensor, dict]:
        """
        Args:
            visual_features: (B, n_obs_steps, visual_dim)
            tactile_features: (B, n_obs_steps, tactile_dim)
            robot_state: (B, n_obs_steps, state_dim)
            compute_aux_losses: Whether to compute auxiliary losses
        
        Returns:
            fused_features: (B, n_obs_steps, visual_dim + tactile_dim)
            alpha: (B, n_obs_steps, 1)
            aux_losses: Dictionary of auxiliary losses
        """
        batch_size, n_obs_steps, _ = robot_state.shape
        
        # Compute alpha for each timestep
        alphas = []
        for t in range(n_obs_steps):
            if self.adaptive:
                alpha_t = self.gate_network(robot_state[:, t])  # (B, 1)
            else:
                alpha_t = torch.full(
                    (batch_size, 1),
                    self.fixed_alpha,
                    device=robot_state.device,
                    dtype=robot_state.dtype,
                )
            alphas.append(alpha_t)
        
        alpha = torch.stack(alphas, dim=1)  # (B, n_obs_steps, 1)
        
        # Record alpha
        self.last_alpha = alpha.mean().detach()
        with torch.no_grad():
            self.alpha_history[self.alpha_idx % 100] = self.last_alpha
            self.alpha_idx += 1
        
        # Cross-modal mixing with MLPs
        # Concatenate visual and tactile
        combined = torch.cat([visual_features, tactile_features], dim=-1)  # (B, T, visual_dim + tactile_dim)
        
        # Get cross-modal enhanced features
        visual_enhanced = self.visual_mixer(combined)  # (B, T, visual_dim)
        tactile_enhanced = self.tactile_mixer(combined)  # (B, T, tactile_dim)
        
        # Add residual and normalize
        visual_attended = self.ln_visual(visual_enhanced + visual_features)
        tactile_attended = self.ln_tactile(tactile_enhanced + tactile_features)
        
        # True modality fusion with alpha
        # alpha: (B, T, 1), will broadcast to (B, T, D)
        fused_visual = (1 - alpha) * visual_features + alpha * visual_attended  # (B, T, visual_dim)
        fused_tactile = alpha * tactile_features + (1 - alpha) * tactile_attended  # (B, T, tactile_dim)
        
        # Concatenate fused features (keep original dimensions)
        fused_features = torch.cat([fused_visual, fused_tactile], dim=-1)  # (B, T, visual_dim + tactile_dim)
        
        # Compute auxiliary losses
        aux_losses = {}
        if compute_aux_losses and self.training:
            # Contrastive loss (use original features, flatten temporal dimension)
            visual_flat = visual_features.reshape(-1, visual_features.shape[-1])
            tactile_flat = tactile_features.reshape(-1, tactile_features.shape[-1])
            contrastive_loss = self.compute_contrastive_loss(visual_flat, tactile_flat)
            aux_losses["contrastive_loss"] = contrastive_loss.item()
            aux_losses["contrastive_loss_tensor"] = contrastive_loss
            
            # Alpha sparsity (encourage bimodal distribution)
            alpha_clamped = torch.clamp(alpha, min=1e-6, max=1-1e-6)
            sparsity_loss = -torch.mean(torch.log(alpha_clamped) + torch.log(1 - alpha_clamped))
            aux_losses["alpha_sparsity"] = sparsity_loss.item()
            aux_losses["alpha_sparsity_tensor"] = sparsity_loss
            
            # Alpha variance (encourage diversity)
            alpha_var = torch.var(alpha)
            aux_losses["alpha_variance"] = alpha_var.item()
        
        return fused_features, alpha, aux_losses


class DiffusionVisuotactileModel(nn.Module):
    """Diffusion model with visuotactile fusion for precision manipulation."""
    
    def __init__(self, config: DiffusionVisuotactileConfig):
        super().__init__()
        self.config = config
        
        # Visual encoder (for visual cameras)
        from lerobot.policies.diffusion.modeling_diffusion import DiffusionRgbEncoder
        from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
        
        # Create a temporary DiffusionConfig for visual encoder
        visual_config = DiffusionConfig(
            vision_backbone=config.vision_backbone,
            crop_shape=config.crop_shape,
            crop_is_random=config.crop_is_random,
            pretrained_backbone_weights=config.pretrained_backbone_weights,
            use_group_norm=config.use_group_norm,
            spatial_softmax_num_keypoints=config.spatial_softmax_num_keypoints,
            input_features={k: v for k, v in config.input_features.items() if k in config.visual_cameras},
        )
        
        if config.use_separate_rgb_encoder_per_camera:
            self.visual_encoders = nn.ModuleList([
                DiffusionRgbEncoder(visual_config) for _ in config.visual_cameras
            ])
            self.use_separate_visual_encoders = True
        else:
            self.visual_encoder = DiffusionRgbEncoder(visual_config)
            self.use_separate_visual_encoders = False
        
        # Tactile encoder
        self.tactile_encoder = TactileEncoderDiffusion(
            input_channels=3,
            encoder_dims=config.tactile_encoder_dims,
            num_keypoints=config.tactile_feature_dim // 2,  # *2 because spatial coords
            crop_shape=config.crop_shape,
            crop_is_random=config.crop_is_random,
            enable_reconstruction=True,
        )
        
        # Adaptive fusion module
        if config.robot_state_feature:
            state_dim = config.robot_state_feature.shape[0]
        else:
            raise ValueError("Robot state required for fusion")
        
        visual_feat_dim = config.spatial_softmax_num_keypoints * 2
        # When using shared encoder, features from all cameras are concatenated
        # So the total dimension is (num_keypoints * 2) * num_cameras
        visual_feat_dim *= len(config.visual_cameras)
        
        self.fusion_module = TemporalAdaptiveFusionModule(
            state_dim=state_dim,
            visual_feature_dim=visual_feat_dim,
            tactile_feature_dim=config.tactile_feature_dim,
            gate_hidden_dim=config.fusion_gate_hidden_dim,
            adaptive=config.adaptive_fusion,
            fixed_alpha=config.fixed_fusion_alpha,
            use_temporal_attention=config.use_temporal_fusion,
        )
        
        # Calculate global conditioning dimension
        # [robot_state, fused_visual, fused_tactile] × n_obs_steps
        self.global_cond_dim = (
            state_dim + visual_feat_dim + config.tactile_feature_dim
        ) * config.n_obs_steps
        
        if config.env_state_feature:
            self.global_cond_dim += config.env_state_feature.shape[0] * config.n_obs_steps
        
        # U-Net denoising network
        # Create a DiffusionConfig for U-Net (it expects config object)
        from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
        unet_config = DiffusionConfig(
            down_dims=config.down_dims,
            kernel_size=config.kernel_size,
            n_groups=config.n_groups,
            diffusion_step_embed_dim=config.diffusion_step_embed_dim,
            use_film_scale_modulation=config.use_film_scale_modulation,
            input_features=config.input_features,
            output_features=config.output_features,
        )
        self.unet = DiffusionConditionalUnet1d(
            config=unet_config,
            global_cond_dim=self.global_cond_dim,
        )
        
        # Noise scheduler
        if config.noise_scheduler_type == "DDPM":
            self.noise_scheduler = DDPMScheduler(
                num_train_timesteps=config.num_train_timesteps,
                beta_start=config.beta_start,
                beta_end=config.beta_end,
                beta_schedule=config.beta_schedule,
                clip_sample=config.clip_sample,
                clip_sample_range=config.clip_sample_range,
                prediction_type=config.prediction_type,
            )
        elif config.noise_scheduler_type == "DDIM":
            self.noise_scheduler = DDIMScheduler(
                num_train_timesteps=config.num_train_timesteps,
                beta_start=config.beta_start,
                beta_end=config.beta_end,
                beta_schedule=config.beta_schedule,
                clip_sample=config.clip_sample,
                clip_sample_range=config.clip_sample_range,
                prediction_type=config.prediction_type,
            )
        else:
            raise ValueError(f"Unsupported noise scheduler: {config.noise_scheduler_type}")
        
        # Data consistency check flag
        self._data_consistency_checked = False
    
    def _check_data_consistency(self, batch: dict[str, Tensor]):
        """Check data pipeline consistency (only on first forward)."""
        if self._data_consistency_checked:
            return
        
        print("\n" + "="*70)
        print("🔍 Diffusion Visuotactile - 数据一致性检查")
        print("="*70)
        
        # Check batch structure
        print(f"Batch keys: {list(batch.keys())}")
        print(f"OBS_IMAGES shape: {batch[OBS_IMAGES].shape if OBS_IMAGES in batch else 'N/A'}")
        print(f"OBS_STATE shape: {batch[OBS_STATE].shape if OBS_STATE in batch else 'N/A'}")
        
        # Check cameras
        if OBS_IMAGES in batch:
            images = batch[OBS_IMAGES]  # (B, n_obs_steps, n_cameras, C, H, W)
            print(f"\n观察:")
            print(f"  Images shape: {images.shape}")
            print(f"  Expected: (B, {self.config.n_obs_steps}, {len(self.config.visual_cameras) + 1}, 3, H, W)")
            
            n_cameras = images.shape[2]
            expected_cameras = len(self.config.visual_cameras) + 1  # +1 for tactile
            
            if n_cameras != expected_cameras:
                print(f"  ⚠️  警告: 相机数量不匹配! 期望{expected_cameras}，实际{n_cameras}")
            
            # Check individual camera data
            for i, cam in enumerate(self.config.visual_cameras):
                if i < n_cameras:
                    img = images[:, 0, i]  # First timestep
                    print(f"  ✓ Visual cam{i} ({cam}): shape={img.shape}, range=[{img.min():.3f}, {img.max():.3f}]")
            
            if n_cameras > len(self.config.visual_cameras):
                tac_img = images[:, 0, -1]  # Last camera assumed to be tactile
                print(f"  ✓ Tactile ({self.config.tactile_camera}): shape={tac_img.shape}, range=[{tac_img.min():.3f}, {tac_img.max():.3f}]")
                
                # Check if tactile is different from visual
                if len(self.config.visual_cameras) > 0:
                    vis_img = images[:, 0, 0]
                    diff = torch.abs(tac_img - vis_img).mean()
                    print(f"    → Difference from visual cam0: {diff:.3f}")
                    if diff < 0.01:
                        print(f"    ⚠️  警告: 触觉图像与视觉图像几乎相同！")
        
        print("="*70)
        print("✅ 数据一致性检查完成\n")
        
        self._data_consistency_checked = True
    
    def _prepare_global_conditioning(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict]:
        """Prepare global conditioning with visuotactile fusion."""
        batch_size = batch[OBS_STATE].shape[0]
        n_obs_steps = batch[OBS_STATE].shape[1]
        
        aux_losses = {}
        
        # Encode visual images
        if self.use_separate_visual_encoders:
            # Separate encoder per camera
            images = batch[OBS_IMAGES]  # (B, T, N, C, H, W)
            visual_features_list = []
            
            for i, encoder in enumerate(self.visual_encoders):
                # Extract camera i across all timesteps
                cam_images = images[:, :, i]  # (B, T, C, H, W)
                cam_images_flat = einops.rearrange(cam_images, "b t ... -> (b t) ...")
                cam_features = encoder(cam_images_flat)  # (B*T, D)
                cam_features = einops.rearrange(
                    cam_features, "(b t) d -> b t d", b=batch_size, t=n_obs_steps
                )
                visual_features_list.append(cam_features)
            
            visual_features = torch.cat(visual_features_list, dim=-1)  # (B, T, N*D)
        else:
            # Shared encoder
            images = batch[OBS_IMAGES][:, :, :len(self.config.visual_cameras)]  # (B, T, N_vis, C, H, W)
            images_flat = einops.rearrange(images, "b t n ... -> (b t n) ...")
            visual_feat_flat = self.visual_encoder(images_flat)  # (B*T*N, D)
            visual_features = einops.rearrange(
                visual_feat_flat, "(b t n) d -> b t (n d)",
                b=batch_size, t=n_obs_steps, n=len(self.config.visual_cameras)
            )
        
        # Encode tactile images
        tactile_images = batch[OBS_IMAGES][:, :, -1]  # (B, T, C, H, W) - assume last camera is tactile
        tactile_images_flat = einops.rearrange(tactile_images, "b t ... -> (b t) ...")
        
        tactile_feat_flat, tactile_recon = self.tactile_encoder(
            tactile_images_flat,
            return_reconstruction=self.training
        )
        
        tactile_features = einops.rearrange(
            tactile_feat_flat, "(b t) d -> b t d", b=batch_size, t=n_obs_steps
        )
        
        # Compute tactile reconstruction loss
        if self.training and tactile_recon is not None:
            target_size = tactile_recon.shape[-2:]
            tactile_target = F.interpolate(
                tactile_images_flat, size=target_size, mode='bilinear', align_corners=False
            )
            recon_loss = F.mse_loss(tactile_recon, tactile_target)
            aux_losses["tactile_recon_loss"] = recon_loss.item()
            aux_losses["tactile_recon_loss_tensor"] = recon_loss
        
        # Adaptive fusion
        fused_features, alpha, fusion_aux_losses = self.fusion_module(
            visual_features=visual_features,
            tactile_features=tactile_features,
            robot_state=batch[OBS_STATE],
            compute_aux_losses=self.training,
        )
        
        # Merge auxiliary losses
        aux_losses.update(fusion_aux_losses)
        
        # Prepare global conditioning
        # Flatten temporal dimension: (B, T, D) -> (B, T*D)
        robot_state_flat = torch.flatten(batch[OBS_STATE], start_dim=1)
        fused_features_flat = torch.flatten(fused_features, start_dim=1)
        
        global_cond_parts = [robot_state_flat, fused_features_flat]
        
        if self.config.env_state_feature and OBS_ENV_STATE in batch:
            env_state_flat = torch.flatten(batch[OBS_ENV_STATE], start_dim=1)
            global_cond_parts.append(env_state_flat)
        
        global_cond = torch.cat(global_cond_parts, dim=-1)  # (B, global_cond_dim)
        
        return global_cond, aux_losses
    
    def compute_loss(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict]:
        """Compute diffusion training loss with auxiliary losses."""
        
        # Check data consistency
        if self.training:
            self._check_data_consistency(batch)
        
        # Prepare global conditioning with fusion
        global_cond, aux_losses = self._prepare_global_conditioning(batch)
        
        # Get actions
        actions = batch[ACTION]  # (B, horizon, action_dim)
        
        # Sample random timesteps
        batch_size = actions.shape[0]
        timesteps = torch.randint(
            0,
            self.noise_scheduler.config.num_train_timesteps,
            (batch_size,),
            device=actions.device,
            dtype=torch.long,
        )
        
        # Add noise to actions
        noise = torch.randn(actions.shape, device=actions.device)
        noisy_actions = self.noise_scheduler.add_noise(actions, noise, timesteps)
        
        # Predict
        pred = self.unet(noisy_actions, timesteps, global_cond=global_cond)
        
        # Compute target based on prediction type
        if self.config.prediction_type == "epsilon":
            target = noise
        elif self.config.prediction_type == "sample":
            target = actions
        else:
            raise ValueError(f"Unsupported prediction type: {self.config.prediction_type}")
        
        # MSE loss
        if self.config.do_mask_loss_for_padding and "action_is_pad" in batch:
            mask = ~batch["action_is_pad"]
            mse_loss = (F.mse_loss(pred, target, reduction="none") * mask.unsqueeze(-1)).mean()
        else:
            mse_loss = F.mse_loss(pred, target)
        
        loss_dict = {"mse_loss": mse_loss.item()}
        
        # Add auxiliary losses
        total_loss = mse_loss
        
        if "contrastive_loss_tensor" in aux_losses:
            contrastive_loss = aux_losses["contrastive_loss_tensor"]
            total_loss += contrastive_loss * self.config.contrastive_weight
            loss_dict["contrastive_loss"] = aux_losses["contrastive_loss"]
        
        if "tactile_recon_loss_tensor" in aux_losses:
            recon_loss = aux_losses["tactile_recon_loss_tensor"]
            total_loss += recon_loss * self.config.reconstruction_weight
            loss_dict["tactile_recon_loss"] = aux_losses["tactile_recon_loss"]
        
        if "alpha_sparsity_tensor" in aux_losses:
            sparsity_loss = aux_losses["alpha_sparsity_tensor"]
            total_loss += sparsity_loss * self.config.sparsity_weight
            loss_dict["alpha_sparsity"] = aux_losses["alpha_sparsity"]
        
        # Add alpha statistics
        if hasattr(self.fusion_module, "last_alpha"):
            loss_dict["fusion_alpha"] = self.fusion_module.last_alpha.item()
            alpha_hist = self.fusion_module.alpha_history
            loss_dict["fusion_alpha_mean"] = alpha_hist.mean().item()
            loss_dict["fusion_alpha_std"] = alpha_hist.std().item()
        
        if "alpha_variance" in aux_losses:
            loss_dict["alpha_variance"] = aux_losses["alpha_variance"]
        
        loss_dict["total_loss"] = total_loss.item()
        aux_loss_value = total_loss.item() - mse_loss.item()
        loss_dict["aux_loss"] = aux_loss_value
        
        return total_loss, loss_dict
    
    def conditional_sample(
        self,
        batch: dict[str, Tensor],
        num_inference_steps: int | None = None,
    ) -> Tensor:
        """Generate actions via iterative denoising."""
        batch_size = batch[OBS_STATE].shape[0]
        device = batch[OBS_STATE].device
        
        # Build OBS_IMAGES if not present (for inference)
        if OBS_IMAGES not in batch and self.config.image_features:
            batch = dict(batch)
            images_list = []
            for cam in self.config.visual_cameras:
                if cam in batch:
                    images_list.append(batch[cam])
            if self.config.tactile_camera in batch:
                images_list.append(batch[self.config.tactile_camera])
            batch[OBS_IMAGES] = torch.stack(images_list, dim=2)
        
        # Prepare conditioning
        global_cond, _ = self._prepare_global_conditioning(batch)
        
        # Set inference timesteps
        if num_inference_steps is None:
            num_inference_steps = self.config.num_train_timesteps
        self.noise_scheduler.set_timesteps(num_inference_steps, device=device)
        
        # Start from random noise
        sample = torch.randn(
            (batch_size, self.config.horizon, self.config.action_feature.shape[0]),
            device=device,
        )
        
        # Iterative denoising
        for t in self.noise_scheduler.timesteps:
            # Predict noise or sample
            timesteps = t.unsqueeze(0).repeat(batch_size)
            model_output = self.unet(sample, timesteps, global_cond=global_cond)
            
            # One denoising step
            sample = self.noise_scheduler.step(model_output, t, sample).prev_sample
        
        return sample


class DiffusionVisuotactilePolicy(PreTrainedPolicy):
    """Diffusion Policy with Visuotactile Fusion for precision manipulation."""
    
    config_class = DiffusionVisuotactileConfig
    name = "diffusion_visuotactile"
    
    def __init__(self, config: DiffusionVisuotactileConfig):
        super().__init__(config)
        config.validate_features()
        self.config = config
        
        self.model = DiffusionVisuotactileModel(config)
        
        self.reset()
    
    def get_optim_params(self) -> dict:
        """Get optimizer parameter groups with different learning rates."""
        return [
            {
                "params": [
                    p
                    for n, p in self.named_parameters()
                    if not n.startswith("model.visual_encoder")
                    and not n.startswith("model.visual_encoders")
                    and not n.startswith("model.tactile_encoder")
                    and p.requires_grad
                ]
            },
            {
                "params": [
                    p
                    for n, p in self.named_parameters()
                    if (n.startswith("model.visual_encoder") or n.startswith("model.visual_encoders"))
                    and p.requires_grad
                ],
                "lr": self.config.optimizer_lr,  # Same as main for visual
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
        """Reset for new episode."""
        self._action_queue = deque(maxlen=self.config.n_action_steps)
        self._obs_queue = deque(maxlen=self.config.n_obs_steps)
    
    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Tensor]) -> Tensor:
        """Predict full action horizon using diffusion sampling."""
        self.eval()
        
        # Build OBS_IMAGES if needed
        if self.config.image_features and OBS_IMAGES not in batch:
            batch = dict(batch)
            images_list = []
            for cam in self.config.visual_cameras:
                if cam in batch:
                    images_list.append(batch[cam])
            if self.config.tactile_camera in batch:
                images_list.append(batch[self.config.tactile_camera])
            
            # Stack cameras: (B, T, N, C, H, W)
            batch[OBS_IMAGES] = torch.stack(images_list, dim=2)
        
        num_inference_steps = self.config.num_inference_steps or self.config.num_train_timesteps
        actions = self.model.conditional_sample(batch, num_inference_steps=num_inference_steps)
        
        return actions
    
    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor]) -> Tensor:
        """Select action using diffusion sampling."""
        self.eval()
        
        # Build observation queue
        self._obs_queue.append(batch)
        
        # Generate full horizon of actions if queue is empty
        if len(self._action_queue) == 0:
            # Stack observations from queue
            if len(self._obs_queue) < self.config.n_obs_steps:
                # Pad with first observation if not enough history
                while len(self._obs_queue) < self.config.n_obs_steps:
                    self._obs_queue.appendleft(self._obs_queue[0])
            
            # Build batched observation
            obs_list = list(self._obs_queue)
            stacked_batch = {}
            
            for key in obs_list[0].keys():
                if key == OBS_IMAGES:
                    # Stack images: [(B, N, C, H, W), ...] -> (B, T, N, C, H, W)
                    stacked_batch[key] = torch.stack([obs[key] for obs in obs_list], dim=1)
                else:
                    # Stack other features: [(B, D), ...] -> (B, T, D)
                    stacked_batch[key] = torch.stack([obs[key] for obs in obs_list], dim=1)
            
            # Generate actions
            num_inference_steps = self.config.num_inference_steps or self.config.num_train_timesteps
            actions = self.model.conditional_sample(
                stacked_batch,
                num_inference_steps=num_inference_steps,
            )  # (B, horizon, action_dim)
            
            # Queue actions for execution
            start_idx = self.config.n_obs_steps - 1
            end_idx = start_idx + self.config.n_action_steps
            actions_to_execute = actions[:, start_idx:end_idx]
            
            self._action_queue.extend(actions_to_execute.transpose(0, 1))
        
        return self._action_queue.popleft()
    
    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict]:
        """Training forward pass."""
        # Build OBS_IMAGES if not already present
        if self.config.image_features and OBS_IMAGES not in batch:
            batch = dict(batch)
            # Stack all cameras: [visual_cameras, tactile_camera]
            images_list = []
            for cam in self.config.visual_cameras:
                if cam in batch:
                    images_list.append(batch[cam])
            if self.config.tactile_camera in batch:
                images_list.append(batch[self.config.tactile_camera])
            
            # Stack: (B, T, N, C, H, W)
            batch[OBS_IMAGES] = torch.stack(images_list, dim=2)
        
        loss, loss_dict = self.model.compute_loss(batch)
        
        return loss, loss_dict
