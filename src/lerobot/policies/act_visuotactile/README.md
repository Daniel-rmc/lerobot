# ACT Visuotactile Policy

Adaptive visuotactile fusion policy for precision manipulation tasks based on the Action Chunking Transformer (ACT).

## Overview

This policy extends the standard ACT with visuotactile fusion capabilities, designed for tasks requiring fine-grained manipulation with both visual and tactile feedback (e.g., peg-hole insertion, precision assembly).

### Key Features

- **Separate Visual and Tactile Processing**: Visual cameras (cam0, cam1, cam3) processed by shared ResNet; tactile camera (cam4) processed by dedicated CNN encoder
- **Adaptive Fusion**: Learnable gating network dynamically adjusts visual/tactile importance based on robot state
- **Cross-Attention Mechanism**: Tactile features attend to visual context for rich multimodal representation
- **Seamless Integration**: Compatible with lerobot training and inference pipelines

## Architecture

```
Visual Cameras (cam0,1,3) → ResNet → Visual Tokens
                                            ↓
Tactile Camera (cam4) → TactileEncoder → Tactile Tokens → Cross-Attention Fusion
                                            ↑                       ↓
Robot State → Adaptive Gate (alpha) ────────────────────────────────┘
                                                                     ↓
                                                            Fused Tokens
                                                                     ↓
                                                    Transformer Encoder/Decoder
                                                                     ↓
                                                              Action Prediction
```

## Usage

### Training

```bash
bash lerobot/scripts_rmc/train_act_visuotactile.sh
```

Key configuration parameters:
- `--policy.type=act_visuotactile`
- `--policy.visual_cameras='["observation.images.cam0","observation.images.cam1","observation.images.cam3"]'`
- `--policy.tactile_camera="observation.images.cam4"`
- `--policy.adaptive_fusion=true`
- `--policy.fusion_gate_hidden_dim=128`

### Inference

```bash
lerobot-record \
  --policy-path outputs/task/model_dir/pretrained_model \
  --robot-type=your_robot \
  --fps=10
```

## Configuration

### Input Features

Must include:
- 3+ visual cameras with type `VISUAL`
- 1 tactile camera with type `TACTILE`
- Robot state with type `STATE` (required for adaptive gate)

Example:
```python
input_features = {
    "observation.images.cam0": {"type": "VISUAL", "shape": [3, 480, 640]},
    "observation.images.cam1": {"type": "VISUAL", "shape": [3, 480, 640]},
    "observation.images.cam3": {"type": "VISUAL", "shape": [3, 480, 640]},
    "observation.images.cam4": {"type": "TACTILE", "shape": [3, 480, 640]},
    "observation.state": {"type": "STATE", "shape": [7]},
}
```

### Normalization

```python
normalization_mapping = {
    "VISUAL": "MEAN_STD",
    "TACTILE": "MEAN_STD",
    "STATE": "MEAN_STD",
    "ACTION": "MEAN_STD",
}
```

### Visuotactile-Specific Parameters

- `visual_cameras`: List of visual camera keys (default: ["observation.images.cam0", "cam1", "cam3"])
- `tactile_camera`: Tactile camera key (default: "observation.images.cam4")
- `tactile_encoder_dims`: CNN channel dimensions (default: [32, 64, 128, 256, 512])
- `tactile_feature_dim`: Output feature dimension (default: 512)
- `fusion_gate_hidden_dim`: Hidden dimension for gating MLP (default: 128)
- `fusion_num_heads`: Number of cross-attention heads (default: 8)
- `adaptive_fusion`: Enable adaptive gating (default: True)
- `fixed_fusion_alpha`: Fixed weight if adaptive=False (default: 0.5)

## Monitoring

The policy logs the fusion weight `alpha` during training:
- `fusion_alpha`: Current adaptive weight (0=visual dominant, 1=tactile dominant)

Expected behavior:
- During approach phase: α ≈ 0-0.3 (rely on vision)
- During contact/insertion: α ≈ 0.7-1.0 (rely on tactile)

## Performance

Expected improvements over visual-only ACT:
- **Success Rate**: 15-25% improvement on tight-tolerance assembly
- **Final Alignment**: Significant improvement in "last 1mm" positioning
- **Robustness**: Better handling of visual occlusion during insertion

## Citation

Based on:
- ACT: Zhao et al., "Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware" (2023)
- Visuotactile Learning: Various works on cross-modal fusion for robotic manipulation
