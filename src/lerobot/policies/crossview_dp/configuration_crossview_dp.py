from dataclasses import dataclass, field
from typing import List, Optional

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import FeatureType, NormalizationMode
from lerobot.optim.optimizers import AdamConfig
from lerobot.optim.schedulers import DiffuserSchedulerConfig


@PreTrainedConfig.register_subclass("crossview_dp")
@dataclass
class CrossViewDiffusionConfig(PreTrainedConfig):
    """Configuration for CrossView Diffusion Policy."""

    # --- 1. 输入 / 输出结构 ---
    n_obs_steps: int = 2
    n_action_steps: int = 8

    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.MEAN_STD,
            "STATE": NormalizationMode.MIN_MAX,
            "ACTION": NormalizationMode.MIN_MAX,
        }
    )

    # --- 2. CrossView 核心配置 ---
    # 主视角（Query）与辅助视角（Context）
    target_cam_key: str = "observation.images.cam0"
    context_cam_keys: List[str] = field(default_factory=lambda: ["observation.images.cam1", "observation.images.cam2"])

    # 图像配置
    image_size: int = 224
    patch_size: int = 16

    # 网络参数
    embed_dim: int = 768
    num_heads: int = 8
    dropout: float = 0.1

    # Masking
    mask_ratio_min: float = 0.0
    mask_ratio_max: float = 0.0

    # 预训练权重路径（CrossView Encoder）
    pretrained_crossview_path: Optional[str] = None

    # --- 3. Diffusion 参数 ---
    num_train_timesteps: int = 1000
    num_inference_steps: int | None = 16
    beta_schedule: str = "squaredcos_cap_v2"
    beta_start: float = 0.0001
    beta_end: float = 0.02
    prediction_type: str = "epsilon"
    clip_sample: bool = True

    # U-Net 结构
    down_dims: List[int] = field(default_factory=lambda: [256, 512, 1024])
    kernel_size: int = 5
    n_groups: int = 8
    diffusion_step_embed_dim: int = 128
    use_film_scale_modulation: bool = True

    # --- 4. 训练预设 ---
    optimizer_lr: float = 1e-4
    optimizer_betas: tuple = (0.95, 0.999)
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = 1e-6
    scheduler_name: str = "cosine"
    scheduler_warmup_steps: int = 500

    def __post_init__(self) -> None:
        super().__post_init__()

        supported_prediction_types = ["epsilon", "sample"]
        if self.prediction_type not in supported_prediction_types:
            raise ValueError(
                f"`prediction_type` must be one of {supported_prediction_types}. Got {self.prediction_type}."
            )

        if self.image_size % self.patch_size != 0:
            raise ValueError("`image_size` must be divisible by `patch_size`.")

        if self.image_size % 32 != 0:
            raise ValueError("`image_size` must be divisible by 32 for the target CNN encoder.")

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
        if len(self.image_features) == 0 and self.env_state_feature is None:
            raise ValueError("You must provide at least one image or the environment state among the inputs.")

        if self.target_cam_key not in self.input_features:
            raise ValueError(f"target_cam_key '{self.target_cam_key}' is not in input_features.")

        for key in self.context_cam_keys:
            if key not in self.input_features:
                raise ValueError(f"context_cam_key '{key}' is not in input_features.")

        for key in [self.target_cam_key, *self.context_cam_keys]:
            ft = self.input_features.get(key)
            if ft is None or ft.type is not FeatureType.VISUAL:
                raise ValueError(f"'{key}' must be a VISUAL feature for CrossView.")

        if len(self.image_features) > 0:
            first_image_key, first_image_ft = next(iter(self.image_features.items()))
            for key, image_ft in self.image_features.items():
                if image_ft.shape != first_image_ft.shape:
                    raise ValueError(
                        f"`{key}` does not match `{first_image_key}`, but we expect all image shapes to match."
                    )

    @property
    def observation_delta_indices(self) -> list:
        return list(range(1 - self.n_obs_steps, 1))

    @property
    def action_delta_indices(self) -> list:
        return list(range(1 - self.n_obs_steps, 1 - self.n_obs_steps + self.n_action_steps))

    @property
    def reward_delta_indices(self) -> None:
        return None