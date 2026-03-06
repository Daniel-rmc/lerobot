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
from lerobot.optim.optimizers import AdamWConfig


@PreTrainedConfig.register_subclass("retac_act")
@dataclass
class ReTacACTConfig(PreTrainedConfig):
    """Configuration class for the ReTac-ACT policy with True Modality Fusion.

    This extends the standard ACT policy with visuotactile fusion capabilities for precision
    manipulation tasks. It separates visual and tactile camera streams and fuses them using
    an adaptive cross-attention mechanism.

    Defaults are configured for training on precision assembly tasks with visual-tactile feedback.

    The parameters you will most likely need to change are the ones which depend on the environment / sensors.
    Those are: `input_shapes`, `output_shapes`, `visual_cameras`, and `tactile_camera`.

    Notes on the inputs and outputs:
        - At least three visual camera keys (visual_cameras) are required as inputs.
        - One tactile camera key (tactile_camera) is required as input.
        - The key "observation.state" is required as input for the adaptive fusion gate.
        - "action" is required as an output key.

    Args:
        n_obs_steps: Number of environment steps worth of observations to pass to the policy.
        chunk_size: The size of the action prediction "chunks" in units of environment steps.
        n_action_steps: The number of action steps to run in the environment for one invocation of the policy.
        visual_cameras: List of visual camera feature keys (e.g., ["observation.images.cam0", "observation.images.cam1", "observation.images.cam3"]).
        tactile_camera: Tactile camera feature key (e.g., "observation.images.cam4").
        tactile_encoder_dims: List of channel dimensions for the tactile CNN encoder layers.
        tactile_feature_dim: Output feature dimension for tactile encoder (should match visual tokens).
        fusion_gate_hidden_dim: Hidden dimension for the adaptive fusion gate MLP.
        fusion_num_heads: Number of attention heads for cross-attention fusion.
        adaptive_fusion: Whether to use adaptive fusion (True) or fixed fusion weight.
        fixed_fusion_alpha: If adaptive_fusion=False, the fixed weight for tactile vs visual (0=visual only, 1=tactile only).
        normalization_mapping: Dictionary mapping feature types to normalization modes.
        vision_backbone: Name of the torchvision resnet backbone to use for encoding visual images.
        pretrained_backbone_weights: Pretrained weights from torchvision to initialize the backbone.
        replace_final_stride_with_dilation: Whether to replace the ResNet's final 2x2 stride with dilation.
        pre_norm: Whether to use "pre-norm" in the transformer blocks.
        dim_model: The transformer blocks' main hidden dimension.
        n_heads: The number of heads to use in the transformer blocks' multi-head attention.
        dim_feedforward: The dimension to expand the transformer's hidden dimension to in feed-forward layers.
        feedforward_activation: The activation to use in the transformer block's feed-forward layers.
        n_encoder_layers: The number of transformer layers to use for the transformer encoder.
        n_decoder_layers: The number of transformer layers to use for the transformer decoder.
        use_vae: Whether to use a variational objective during training.
        latent_dim: The VAE's latent dimension.
        n_vae_encoder_layers: The number of transformer layers to use for the VAE's encoder.
        temporal_ensemble_coeff: Coefficient for exponential weighting scheme for temporal ensembling.
        dropout: Dropout to use in the transformer layers.
        kl_weight: The weight to use for the KL-divergence component of the loss.
    """

    # Input / output structure.
    n_obs_steps: int = 1
    chunk_size: int = 100
    n_action_steps: int = 100

    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.MEAN_STD,
            "TACTILE": NormalizationMode.MEAN_STD,
            "STATE": NormalizationMode.MEAN_STD,
            "ACTION": NormalizationMode.MEAN_STD,
        }
    )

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
    tactile_feature_dim: int = 512  # Should match visual backbone output dimension
    
    # Adaptive fusion parameters
    fusion_gate_hidden_dim: int = 128
    fusion_num_heads: int = 8
    adaptive_fusion: bool = True
    fixed_fusion_alpha: float = 0.5  # Used only if adaptive_fusion=False

    # Architecture.
    # Vision backbone for visual cameras
    vision_backbone: str = "resnet18"
    pretrained_backbone_weights: str | None = "ResNet18_Weights.IMAGENET1K_V1"
    replace_final_stride_with_dilation: int = False
    
    # Transformer layers.
    pre_norm: bool = False
    dim_model: int = 512
    n_heads: int = 8
    dim_feedforward: int = 3200
    feedforward_activation: str = "relu"
    n_encoder_layers: int = 4
    n_decoder_layers: int = 1
    
    # VAE.
    use_vae: bool = True
    latent_dim: int = 32
    n_vae_encoder_layers: int = 4

    # Inference.
    temporal_ensemble_coeff: float | None = None

    # Training and loss computation.
    dropout: float = 0.1
    kl_weight: float = 10.0

    # Training preset
    optimizer_lr: float = 1e-5
    optimizer_weight_decay: float = 1e-4
    optimizer_lr_backbone: float = 1e-5
    optimizer_lr_tactile_encoder: float = 1e-4  # Separate LR for tactile encoder

    # ReTac-ACT specific: Auxiliary loss weights
    contrastive_weight: float = 0.1  # InfoNCE loss weight
    reconstruction_weight: float = 0.5  # Tactile reconstruction loss weight
    sparsity_weight: float = 0.05  # Alpha sparsity regularization weight
    
    # Ablation study controls
    enable_tactile_reconstruction: bool = True  # Set to False for −TacRecon ablation
    enable_state_gate: bool = True  # Set to False for −StateGate ablation (use fixed α=0.5)
    enable_cross_attention: bool = True  # Set to False for −CrossAttn ablation

    def __post_init__(self):
        super().__post_init__()

        """Input validation."""
        if not self.vision_backbone.startswith("resnet"):
            raise ValueError(
                f"`vision_backbone` must be one of the ResNet variants. Got {self.vision_backbone}."
            )
        if self.temporal_ensemble_coeff is not None and self.n_action_steps > 1:
            raise NotImplementedError(
                "`n_action_steps` must be 1 when using temporal ensembling."
            )
        if self.n_action_steps > self.chunk_size:
            raise ValueError(
                f"The chunk size is the upper bound for the number of action steps. Got "
                f"{self.n_action_steps} for `n_action_steps` and {self.chunk_size} for `chunk_size`."
            )
        if self.n_obs_steps != 1:
            raise ValueError(
                f"Multiple observation steps not handled yet. Got `n_obs_steps={self.n_obs_steps}`"
            )
        
        # Visuotactile-specific validation
        if len(self.visual_cameras) == 0:
            raise ValueError("At least one visual camera must be specified in `visual_cameras`.")
        
        if not self.tactile_camera:
            raise ValueError("A tactile camera must be specified in `tactile_camera`.")
        
        if not self.adaptive_fusion and not (0.0 <= self.fixed_fusion_alpha <= 1.0):
            raise ValueError(
                f"`fixed_fusion_alpha` must be in [0, 1]. Got {self.fixed_fusion_alpha}."
            )

    def get_optimizer_preset(self) -> AdamWConfig:
        return AdamWConfig(
            lr=self.optimizer_lr,
            weight_decay=self.optimizer_weight_decay,
        )

    def get_scheduler_preset(self) -> None:
        return None

    def validate_features(self) -> None:
        """Validate that required features are present in the input."""
        # Check that we have at least some image features (visual or tactile)
        if not self.image_features:
            raise ValueError("At least one image feature (visual or tactile) must be provided.")
        
        # Check that visual cameras are present in input features
        for cam in self.visual_cameras:
            if cam not in self.input_features:
                raise ValueError(
                    f"Visual camera '{cam}' specified in config but not found in input features. "
                    f"Available features: {list(self.input_features.keys())}"
                )
        
        # Check that tactile camera is present in input features
        if self.tactile_camera not in self.input_features:
            raise ValueError(
                f"Tactile camera '{self.tactile_camera}' specified in config but not found in input features. "
                f"Available features: {list(self.input_features.keys())}"
            )
        
        # Check that state is present (needed for adaptive fusion gate)
        if not self.robot_state_feature:
            raise ValueError(
                "Robot state (observation.state) is required for adaptive fusion gate."
            )

    @property
    def observation_delta_indices(self) -> None:
        return None

    @property
    def action_delta_indices(self) -> list:
        return list(range(self.chunk_size))

    @property
    def reward_delta_indices(self) -> None:
        return None
