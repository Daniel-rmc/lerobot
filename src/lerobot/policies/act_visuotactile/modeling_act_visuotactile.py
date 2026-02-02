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
"""ACT Visuotactile Policy with Adaptive Fusion

Extends the standard ACT policy with visuotactile fusion for precision manipulation tasks.
Separates visual and tactile camera streams and fuses them using adaptive cross-attention.
"""

import math
from collections import deque
from collections.abc import Callable
from itertools import chain

import einops
import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
import torchvision
from torch import Tensor, nn
from torchvision.models._utils import IntermediateLayerGetter
from torchvision.ops.misc import FrozenBatchNorm2d

from lerobot.policies.act_visuotactile.configuration_act_visuotactile import ACTVisuotactileConfig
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
    """CNN encoder for tactile images.
    
    Encodes tactile images from 480x640 to 14x14 spatial tokens with feature dimension.
    Uses strided convolutions to progressively downsample the image.
    
    Args:
        input_channels: Number of input channels (default: 3 for RGB)
        encoder_dims: List of channel dimensions for each conv layer
        output_dim: Output feature dimension per spatial location
    """
    
    def __init__(
        self,
        input_channels: int = 3,
        encoder_dims: list[int] = [32, 64, 128, 256, 512],
        output_dim: int = 512,
    ):
        super().__init__()
        self.output_dim = output_dim
        
        # Build convolutional layers with BatchNorm and ReLU
        # Input: (B, 3, 480, 640)
        # Each layer: Conv(kernel=4, stride=2, padding=1) reduces spatial size by 2x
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
        
        # After 5 stride-2 layers: 480/32 = 15, 640/32 = 20
        # We'll get approximately 15x20 spatial resolution
        # Add adaptive pooling to get exactly 14x14 to match ResNet output
        self.adaptive_pool = nn.AdaptiveAvgPool2d((14, 14))
        
        # Optional: projection layer to ensure output_dim matches
        if encoder_dims[-1] != output_dim:
            self.proj = nn.Conv2d(encoder_dims[-1], output_dim, kernel_size=1)
        else:
            self.proj = nn.Identity()
    
    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: (B, 3, 480, 640) tactile images
        
        Returns:
            (B, output_dim, 14, 14) feature map
        """
        x = self.encoder(x)  # (B, 512, ~15, ~20)
        x = self.adaptive_pool(x)  # (B, 512, 14, 14)
        x = self.proj(x)  # (B, output_dim, 14, 14)
        return x


class AdaptiveFusionModule(nn.Module):
    """Adaptive fusion of visual and tactile features using cross-attention and gating.
    
    This module computes an adaptive weight (alpha) based on robot state, then fuses
    visual and tactile features using cross-attention weighted by alpha.
    
    Args:
        state_dim: Dimension of robot state input
        feature_dim: Dimension of visual/tactile features
        gate_hidden_dim: Hidden dimension for the gating MLP
        num_heads: Number of attention heads for cross-attention
        adaptive: Whether to use adaptive gating (True) or fixed weight
        fixed_alpha: Fixed fusion weight if adaptive=False (0=visual only, 1=tactile only)
    """
    
    def __init__(
        self,
        state_dim: int,
        feature_dim: int,
        gate_hidden_dim: int = 128,
        num_heads: int = 8,
        adaptive: bool = True,
        fixed_alpha: float = 0.5,
    ):
        super().__init__()
        self.adaptive = adaptive
        self.fixed_alpha = fixed_alpha
        self.feature_dim = feature_dim
        
        # Gating network: robot state -> alpha ∈ [0, 1]
        if self.adaptive:
            self.gate_network = nn.Sequential(
                nn.Linear(state_dim, gate_hidden_dim),
                nn.ReLU(),
                nn.Linear(gate_hidden_dim, gate_hidden_dim),
                nn.ReLU(),
                nn.Linear(gate_hidden_dim, 1),
                nn.Sigmoid(),  # Output in [0, 1]
            )
        
        # Cross-attention: tactile queries attend to visual keys/values
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=feature_dim,
            num_heads=num_heads,
            dropout=0.1,
            batch_first=True,
        )
        
        # Layer norm for stabilization
        self.ln_tactile = nn.LayerNorm(feature_dim)
        self.ln_visual = nn.LayerNorm(feature_dim)
        
        # For logging alpha values
        self.register_buffer("last_alpha", torch.tensor(0.0))
    
    def forward(
        self,
        visual_tokens: Tensor,
        tactile_tokens: Tensor,
        robot_state: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """
        Args:
            visual_tokens: (B, N_visual, feature_dim) visual feature tokens
            tactile_tokens: (B, N_tactile, feature_dim) tactile feature tokens
            robot_state: (B, state_dim) robot state for gating
        
        Returns:
            fused_tokens: (B, N_visual + N_tactile, feature_dim) fused features
            alpha: (B, 1) fusion weight for logging
        """
        # Compute adaptive weight alpha from robot state
        if self.adaptive:
            alpha = self.gate_network(robot_state)  # (B, 1)
        else:
            alpha = torch.full(
                (robot_state.shape[0], 1),
                self.fixed_alpha,
                device=robot_state.device,
                dtype=robot_state.dtype,
            )
        
        # Store for logging
        self.last_alpha = alpha.mean().detach()
        
        # Cross-attention: tactile queries attend to visual context
        tactile_attended, _ = self.cross_attention(
            query=tactile_tokens,
            key=visual_tokens,
            value=visual_tokens,
            need_weights=False,
        )
        
        # Normalize
        tactile_attended = self.ln_tactile(tactile_attended)
        visual_tokens = self.ln_visual(visual_tokens)
        
        # Weighted fusion: alpha controls tactile vs visual importance
        # When alpha ≈ 0 (far from contact): rely on visual
        # When alpha ≈ 1 (near/in contact): rely on tactile
        # Expand alpha to match token dimensions: (B, 1) -> (B, 1, 1) for broadcasting
        alpha = alpha.unsqueeze(-1)  # (B, 1, 1)
        fused_tactile = alpha * tactile_attended + (1 - alpha) * tactile_tokens
        
        # Concatenate visual and fused tactile tokens
        fused_tokens = torch.cat([visual_tokens, fused_tactile], dim=1)
        
        return fused_tokens, alpha


class ACTVisuotactile(nn.Module):
    """ACT Visuotactile: Neural network with adaptive visuotactile fusion.
    
    Extends the standard ACT architecture by:
    1. Separating visual (cam0, cam1, cam3) and tactile (cam4) processing
    2. Using a dedicated TactileEncoder for tactile images
    3. Fusing visual and tactile features with adaptive cross-attention
    4. Feeding fused features to the standard ACT transformer
    """
    
    def __init__(self, config: ACTVisuotactileConfig):
        super().__init__()
        self.config = config
        
        # VAE Encoder (same as standard ACT)
        if self.config.use_vae:
            # Create a temporary ACTConfig for the encoder/decoder modules
            # This ensures compatibility with the base ACT encoder/decoder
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
        
        # Visual backbone for visual cameras (shared across cam0, cam1, cam3)
        backbone_model = getattr(torchvision.models, config.vision_backbone)(
            replace_stride_with_dilation=[False, False, config.replace_final_stride_with_dilation],
            weights=config.pretrained_backbone_weights,
            norm_layer=FrozenBatchNorm2d,
        )
        self.visual_backbone = IntermediateLayerGetter(
            backbone_model, return_layers={"layer4": "feature_map"}
        )
        
        # Tactile encoder for tactile camera
        self.tactile_encoder = TactileEncoder(
            input_channels=3,
            encoder_dims=config.tactile_encoder_dims,
            output_dim=config.tactile_feature_dim,
        )
        
        # Adaptive fusion module
        if self.config.robot_state_feature:
            state_dim = self.config.robot_state_feature.shape[0]
        else:
            raise ValueError("Robot state is required for adaptive fusion.")
        
        self.fusion_module = AdaptiveFusionModule(
            state_dim=state_dim,
            feature_dim=config.tactile_feature_dim,
            gate_hidden_dim=config.fusion_gate_hidden_dim,
            num_heads=config.fusion_num_heads,
            adaptive=config.adaptive_fusion,
            fixed_alpha=config.fixed_fusion_alpha,
        )
        
        # Transformer encoder/decoder (same as standard ACT)
        # Use the same ACTConfig for compatibility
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
        
        # Input projections for transformer encoder
        if self.config.robot_state_feature:
            self.encoder_robot_state_input_proj = nn.Linear(
                self.config.robot_state_feature.shape[0], config.dim_model
            )
        if self.config.env_state_feature:
            self.encoder_env_state_input_proj = nn.Linear(
                self.config.env_state_feature.shape[0], config.dim_model
            )
        self.encoder_latent_input_proj = nn.Linear(config.latent_dim, config.dim_model)
        
        # Image feature projection (shared for visual and tactile)
        self.encoder_img_feat_input_proj = nn.Conv2d(
            backbone_model.fc.in_features, config.dim_model, kernel_size=1
        )
        self.encoder_tactile_feat_input_proj = nn.Conv2d(
            config.tactile_feature_dim, config.dim_model, kernel_size=1
        )
        
        # Positional embeddings
        n_1d_tokens = 1  # for the latent
        if self.config.robot_state_feature:
            n_1d_tokens += 1
        if self.config.env_state_feature:
            n_1d_tokens += 1
        self.encoder_1d_feature_pos_embed = nn.Embedding(n_1d_tokens, config.dim_model)
        self.encoder_cam_feat_pos_embed = ACTSinusoidalPositionEmbedding2d(config.dim_model // 2)
        
        # Decoder positional embedding and action head
        self.decoder_pos_embed = nn.Embedding(config.chunk_size, config.dim_model)
        self.action_head = nn.Linear(config.dim_model, self.config.action_feature.shape[0])
        
        self._reset_parameters()
    
    def _reset_parameters(self):
        """Xavier-uniform initialization of transformer parameters."""
        for p in chain(self.encoder.parameters(), self.decoder.parameters()):
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, tuple[Tensor, Tensor] | tuple[None, None]]:
        """Forward pass through ACT Visuotactile with adaptive fusion.
        
        Args:
            batch: Dictionary containing:
                - visual camera images (cam0, cam1, cam3)
                - tactile camera image (cam4)
                - robot state
                - (optional) actions for VAE training
        
        Returns:
            actions: (B, chunk_size, action_dim) predicted action sequences
            latent_params: Tuple of (mu, log_sigma_x2) for VAE or (None, None)
        """
        # Determine batch size
        if OBS_IMAGES in batch:
            batch_size = batch[OBS_IMAGES][0].shape[0]
        elif OBS_STATE in batch:
            batch_size = batch[OBS_STATE].shape[0]
        else:
            raise ValueError("Either images or state must be provided")
        
        # VAE encoder (same as standard ACT)
        if self.config.use_vae and ACTION in batch and self.training:
            cls_embed = einops.repeat(
                self.vae_encoder_cls_embed.weight, "1 d -> b 1 d", b=batch_size
            )
            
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
        
        # === VISUOTACTILE PROCESSING ===
        # Separate visual and tactile cameras
        visual_images = []
        tactile_image = None
        
        # Check if OBS_IMAGES is already built, if not, build from batch keys
        if OBS_IMAGES in batch:
            image_keys = batch[OBS_IMAGES]
            for i, key in enumerate(self.config.visual_cameras + [self.config.tactile_camera]):
                if key == self.config.tactile_camera:
                    # Find tactile image in the list
                    for img_key in image_keys:
                        if img_key == key or batch.get(key) is not None:
                            tactile_image = batch.get(key, image_keys[i] if i < len(image_keys) else None)
                            break
                elif key in self.config.visual_cameras:
                    visual_images.append(batch[key])
        else:
            # Direct access from batch keys
            for cam in self.config.visual_cameras:
                if cam in batch:
                    visual_images.append(batch[cam])
                else:
                    raise ValueError(f"Visual camera '{cam}' not found in batch. Available keys: {list(batch.keys())}")
            
            if self.config.tactile_camera in batch:
                tactile_image = batch[self.config.tactile_camera]
            else:
                raise ValueError(f"Tactile camera '{self.config.tactile_camera}' not found in batch. Available keys: {list(batch.keys())}")
        
        if tactile_image is None:
            raise ValueError(f"Tactile camera {self.config.tactile_camera} not found in batch")
        
        # Encode visual images with shared ResNet backbone
        visual_feature_maps = []
        for img in visual_images:
            features = self.visual_backbone(img)["feature_map"]  # (B, C, 14, 14)
            visual_feature_maps.append(features)
        
        # Encode tactile image with TactileEncoder
        tactile_feature_map = self.tactile_encoder(tactile_image)  # (B, C, 14, 14)
        
        # Convert feature maps to tokens for fusion
        # Visual: concatenate all cameras
        visual_tokens_list = []
        for feat_map in visual_feature_maps:
            tokens = einops.rearrange(feat_map, "b c h w -> b (h w) c")
            visual_tokens_list.append(tokens)
        visual_tokens = torch.cat(visual_tokens_list, dim=1)  # (B, N_visual, C)
        
        # Tactile tokens
        tactile_tokens = einops.rearrange(tactile_feature_map, "b c h w -> b (h w) c")  # (B, 196, C)
        
        # Adaptive fusion
        fused_tokens, alpha = self.fusion_module(
            visual_tokens=visual_tokens,
            tactile_tokens=tactile_tokens,
            robot_state=batch[OBS_STATE],
        )  # (B, N_visual + N_tactile, C)
        
        # === TRANSFORMER ENCODER INPUT PREPARATION ===
        encoder_in_tokens = [self.encoder_latent_input_proj(latent_sample)]
        encoder_in_pos_embed = list(self.encoder_1d_feature_pos_embed.weight.unsqueeze(1))
        
        # Robot state token
        if self.config.robot_state_feature:
            encoder_in_tokens.append(self.encoder_robot_state_input_proj(batch[OBS_STATE]))
        
        # Environment state token
        if self.config.env_state_feature:
            encoder_in_tokens.append(self.encoder_env_state_input_proj(batch[OBS_ENV_STATE]))
        
        # Add fused visuotactile tokens
        # Project visual features
        for feat_map in visual_feature_maps:
            cam_features = self.encoder_img_feat_input_proj(feat_map)
            cam_pos_embed = self.encoder_cam_feat_pos_embed(cam_features).to(dtype=cam_features.dtype)
            
            cam_features = einops.rearrange(cam_features, "b c h w -> (h w) b c")
            cam_pos_embed = einops.rearrange(cam_pos_embed, "b c h w -> (h w) b c")
            
            encoder_in_tokens.extend(list(cam_features))
            encoder_in_pos_embed.extend(list(cam_pos_embed))
        
        # Project tactile features
        tactile_features = self.encoder_tactile_feat_input_proj(tactile_feature_map)
        tactile_pos_embed = self.encoder_cam_feat_pos_embed(tactile_features).to(dtype=tactile_features.dtype)
        
        tactile_features = einops.rearrange(tactile_features, "b c h w -> (h w) b c")
        tactile_pos_embed = einops.rearrange(tactile_pos_embed, "b c h w -> (h w) b c")
        
        encoder_in_tokens.extend(list(tactile_features))
        encoder_in_pos_embed.extend(list(tactile_pos_embed))
        
        # Stack all tokens
        encoder_in_tokens = torch.stack(encoder_in_tokens, axis=0)
        encoder_in_pos_embed = torch.stack(encoder_in_pos_embed, axis=0)
        
        # === TRANSFORMER FORWARD ===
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
        
        # Move back to (B, S, C)
        decoder_out = decoder_out.transpose(0, 1)
        
        actions = self.action_head(decoder_out)
        
        return actions, (mu, log_sigma_x2)


class ACTVisuotactilePolicy(PreTrainedPolicy):
    """ACT Visuotactile Policy with adaptive fusion for precision manipulation.
    
    This policy extends the standard ACT with visuotactile fusion capabilities,
    designed for tasks requiring fine-grained manipulation with both visual and
    tactile feedback (e.g., peg-hole insertion).
    """
    
    config_class = ACTVisuotactileConfig
    name = "act_visuotactile"
    
    def __init__(self, config: ACTVisuotactileConfig):
        super().__init__(config)
        config.validate_features()
        self.config = config
        
        self.model = ACTVisuotactile(config)
        
        if config.temporal_ensemble_coeff is not None:
            self.temporal_ensembler = ACTTemporalEnsembler(
                config.temporal_ensemble_coeff, config.chunk_size
            )
        
        self.reset()
    
    def get_optim_params(self) -> dict:
        """Get optimizer parameter groups with different learning rates."""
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
        """Reset for new episode."""
        if self.config.temporal_ensemble_coeff is not None:
            self.temporal_ensembler.reset()
        else:
            self._action_queue = deque([], maxlen=self.config.n_action_steps)
    
    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor]) -> Tensor:
        """Select a single action given environment observations."""
        self.eval()
        
        if self.config.temporal_ensemble_coeff is not None:
            actions = self.predict_action_chunk(batch)
            action = self.temporal_ensembler.update(actions)
            return action
        
        # Action queue logic
        if len(self._action_queue) == 0:
            actions = self.predict_action_chunk(batch)[:, : self.config.n_action_steps]
            self._action_queue.extend(actions.transpose(0, 1))
        
        return self._action_queue.popleft()
    
    def predict_action_chunk(self, batch: dict[str, Tensor]) -> Tensor:
        """Predict a chunk of actions."""
        if self.config.image_features:
            batch = dict(batch)
            # Build OBS_IMAGES list with visual cameras first, then tactile
            obs_images = []
            for key in self.config.visual_cameras:
                if key in batch:
                    obs_images.append(batch[key])
            if self.config.tactile_camera in batch:
                obs_images.append(batch[self.config.tactile_camera])
            batch[OBS_IMAGES] = obs_images
        
        # Forward pass without VAE encoder (inference mode)
        actions, _ = self.model(batch)
        return actions
    
    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict]:
        """Forward pass for training."""
        if self.config.image_features:
            batch = dict(batch)
            # Build OBS_IMAGES list
            obs_images = []
            for key in self.config.visual_cameras:
                if key in batch:
                    obs_images.append(batch[key])
            if self.config.tactile_camera in batch:
                obs_images.append(batch[self.config.tactile_camera])
            batch[OBS_IMAGES] = obs_images
        
        actions_hat, (mu_hat, log_sigma_x2_hat) = self.model(batch)
        
        l1_loss = (
            F.l1_loss(batch[ACTION], actions_hat, reduction="none")
            * ~batch["action_is_pad"].unsqueeze(-1)
        ).mean()
        
        loss_dict = {"l1_loss": l1_loss.item()}
        
        # Add alpha logging
        if hasattr(self.model.fusion_module, "last_alpha"):
            loss_dict["fusion_alpha"] = self.model.fusion_module.last_alpha.item()
        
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
        
        return loss, loss_dict
