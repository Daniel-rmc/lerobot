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
from dataclasses import dataclass, field

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import NormalizationMode
from lerobot.optim.optimizers import AdamConfig
from lerobot.optim.schedulers import DiffuserSchedulerConfig


@PreTrainedConfig.register_subclass("diffusion_visuotactile")
@dataclass
class DiffusionVisuotactileConfig(PreTrainedConfig):
    """Configuration for Diffusion Policy with Visuotactile Fusion.
    
    Extends the standard Diffusion Policy with adaptive visuotactile fusion for precision
    manipulation tasks. Designed for peg-hole insertion and fine-grained assembly.
    
    Key additions over DiffusionConfig:
    - Separate visual and tactile camera specifications
    - Adaptive fusion module configuration
    - Auxiliary loss weights for contrastive learning and reconstruction
    
    Args:
        n_obs_steps: Number of observation steps (default: 2 for temporal context).
        horizon: Action prediction horizon.
        n_action_steps: Actions executed per policy invocation.
        visual_cameras: List of visual camera feature keys.
        tactile_camera: Tactile camera feature key.
        tactile_encoder_dims: CNN channel dimensions for tactile encoder.
        tactile_feature_dim: Output dimension for tactile features (after SpatialSoftmax).
        fusion_gate_hidden_dim: Hidden dimension for adaptive fusion gate MLP.
        fusion_num_heads: Number of attention heads for cross-attention fusion.
        adaptive_fusion: Whether to use adaptive fusion or fixed weight.
        fixed_fusion_alpha: Fixed fusion weight if adaptive_fusion=False.
        contrastive_weight: Weight for visual-tactile contrastive learning loss.
        reconstruction_weight: Weight for tactile reconstruction loss.
        sparsity_weight: Weight for alpha sparsity regularization.
        vision_backbone: ResNet backbone for visual cameras.
        crop_shape: Crop size for images (H, W).
        crop_is_random: Random crop at training, center crop at eval.
        pretrained_backbone_weights: Pretrained weights for ResNet.
        use_group_norm: Use GroupNorm instead of BatchNorm.
        spatial_softmax_num_keypoints: Number of keypoints for SpatialSoftmax pooling.
        use_separate_rgb_encoder_per_camera: Separate encoder per visual camera.
        down_dims: U-Net downsampling dimensions.
        kernel_size: Convolutional kernel size in U-Net.
        n_groups: Group norm group size in U-Net.
        diffusion_step_embed_dim: Timestep embedding dimension.
        use_film_scale_modulation: Use FiLM scale modulation.
        noise_scheduler_type: Noise scheduler ("DDPM" or "DDIM").
        num_train_timesteps: Training diffusion steps.
        beta_schedule: Beta schedule type.
        beta_start: Starting beta value.
        beta_end: Ending beta value.
        prediction_type: Prediction target ("epsilon" or "sample").
        clip_sample: Clip samples during inference.
        clip_sample_range: Clipping range magnitude.
        num_inference_steps: Denoising steps at inference.
        do_mask_loss_for_padding: Mask loss for padded actions.
    """
    
    # Input / output structure
    n_obs_steps: int = 2
    horizon: int = 16
    n_action_steps: int = 8
    
    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.MEAN_STD,
            "TACTILE": NormalizationMode.MEAN_STD,
            "STATE": NormalizationMode.MIN_MAX,
            "ACTION": NormalizationMode.MIN_MAX,
        }
    )
    
    drop_n_last_frames: int = 7
    
    # Visuotactile-specific configuration
    visual_cameras: list[str] = field(
        default_factory=lambda: [
            "observation.images.cam0",
            "observation.images.cam1",
            "observation.images.cam3",
        ]
    )
    tactile_camera: str = "observation.images.cam4"
    
    # Tactile encoder architecture
    tactile_encoder_dims: list[int] = field(default_factory=lambda: [32, 64, 128, 256, 512])
    tactile_feature_dim: int = 64  # After SpatialSoftmax (32 keypoints × 2 coords = 64)
    
    # Adaptive fusion parameters
    fusion_gate_hidden_dim: int = 128
    fusion_num_heads: int = 8
    adaptive_fusion: bool = True
    fixed_fusion_alpha: float = 0.5
    use_temporal_fusion: bool = False  # Simplified fusion without temporal attention
    
    # Auxiliary loss weights
    contrastive_weight: float = 0.1
    reconstruction_weight: float = 0.5
    sparsity_weight: float = 0.05
    
    # Vision backbone for visual cameras
    vision_backbone: str = "resnet18"
    crop_shape: tuple[int, int] | None = None  # No crop for 480x640 images
    crop_is_random: bool = True
    pretrained_backbone_weights: str | None = None
    use_group_norm: bool = True
    spatial_softmax_num_keypoints: int = 32  # For visual cameras
    use_separate_rgb_encoder_per_camera: bool = False
    
    # U-Net architecture
    down_dims: tuple[int, ...] = (512, 1024, 2048)
    kernel_size: int = 5
    n_groups: int = 8
    diffusion_step_embed_dim: int = 128
    use_film_scale_modulation: bool = True
    
    # Noise scheduler
    noise_scheduler_type: str = "DDPM"
    num_train_timesteps: int = 100
    beta_schedule: str = "squaredcos_cap_v2"
    beta_start: float = 0.0001
    beta_end: float = 0.02
    prediction_type: str = "epsilon"
    clip_sample: bool = True
    clip_sample_range: float = 1.0
    
    # Inference
    num_inference_steps: int | None = None
    
    # Loss computation
    do_mask_loss_for_padding: bool = False
    
    # Training presets
    optimizer_lr: float = 1e-4
    optimizer_betas: tuple = (0.95, 0.999)
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = 1e-6
    optimizer_lr_tactile_encoder: float = 5e-4  # Higher LR for tactile encoder
    scheduler_name: str = "cosine"
    scheduler_warmup_steps: int = 500
    
    def __post_init__(self):
        super().__post_init__()
        
        # Validate vision backbone
        if not self.vision_backbone.startswith("resnet"):
            raise ValueError(
                f"`vision_backbone` must be one of the ResNet variants. Got {self.vision_backbone}."
            )
        
        # Validate diffusion parameters
        supported_prediction_types = ["epsilon", "sample"]
        if self.prediction_type not in supported_prediction_types:
            raise ValueError(
                f"`prediction_type` must be one of {supported_prediction_types}. Got {self.prediction_type}."
            )
        
        supported_noise_schedulers = ["DDPM", "DDIM"]
        if self.noise_scheduler_type not in supported_noise_schedulers:
            raise ValueError(
                f"`noise_scheduler_type` must be one of {supported_noise_schedulers}. "
                f"Got {self.noise_scheduler_type}."
            )
        
        # Check U-Net compatibility
        downsampling_factor = 2 ** len(self.down_dims)
        if self.horizon % downsampling_factor != 0:
            raise ValueError(
                f"horizon should be divisible by downsampling_factor. "
                f"Got {self.horizon=} and downsampling_factor={downsampling_factor}"
            )
        
        # Visuotactile validation
        if len(self.visual_cameras) == 0:
            raise ValueError("At least one visual camera must be specified.")
        
        if not self.tactile_camera:
            raise ValueError("A tactile camera must be specified.")
        
        if not self.adaptive_fusion and not (0.0 <= self.fixed_fusion_alpha <= 1.0):
            raise ValueError(
                f"`fixed_fusion_alpha` must be in [0, 1]. Got {self.fixed_fusion_alpha}."
            )
    
    def get_optimizer_preset(self) -> AdamConfig:
        return AdamConfig(
            lr=self.optimizer_lr,
            betas=self.optimizer_betas,
            eps=self.optimizer_eps,
            weight_decay=self.optimizer_weight_decay,
        )
    
    def get_scheduler_preset(self) -> DiffuserSchedulerConfig:
        return DiffuserSchedulerConfig(
            name=self.scheduler_name,
            num_warmup_steps=self.scheduler_warmup_steps,
        )
    
    def validate_features(self) -> None:
        """Validate input/output features."""
        # Check visual cameras
        for cam in self.visual_cameras:
            if cam not in self.input_features:
                raise ValueError(
                    f"Visual camera '{cam}' not found in input features. "
                    f"Available: {list(self.input_features.keys())}"
                )
        
        # Check tactile camera
        if self.tactile_camera not in self.input_features:
            raise ValueError(
                f"Tactile camera '{self.tactile_camera}' not found in input features. "
                f"Available: {list(self.input_features.keys())}"
            )
        
        # Check robot state (required for fusion gate)
        if not self.robot_state_feature:
            raise ValueError("Robot state (observation.state) is required for adaptive fusion.")
        
        # Validate crop shape
        if self.crop_shape is not None:
            for key, image_ft in self.image_features.items():
                if self.crop_shape[0] > image_ft.shape[1] or self.crop_shape[1] > image_ft.shape[2]:
                    raise ValueError(
                        f"crop_shape {self.crop_shape} doesn't fit in {key} shape {image_ft.shape}"
                    )
        
        # Check image shapes consistency (visual cameras)
        visual_shapes = [self.input_features[cam].shape for cam in self.visual_cameras if cam in self.input_features]
        if len(set(visual_shapes)) > 1:
            raise ValueError(f"All visual cameras must have the same shape. Got {visual_shapes}")
        
        # Check tactile shape matches visual (for consistency)
        if self.tactile_camera in self.input_features:
            tactile_shape = self.input_features[self.tactile_camera].shape
            if visual_shapes and tactile_shape != visual_shapes[0]:
                raise ValueError(
                    f"Tactile camera shape {tactile_shape} doesn't match visual camera shape {visual_shapes[0]}"
                )
    
    @property
    def observation_delta_indices(self) -> list:
        return list(range(1 - self.n_obs_steps, 1))
    
    @property
    def action_delta_indices(self) -> list:
        return list(range(1 - self.n_obs_steps, 1 - self.n_obs_steps + self.horizon))
    
    @property
    def reward_delta_indices(self) -> None:
        return None
