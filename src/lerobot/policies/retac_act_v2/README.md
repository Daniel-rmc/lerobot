# ReTac-ACT: Reconstruction-enhanced Tactile Action Chunking Transformer

**ReTac-ACT** is a transformer-based visuotactile policy designed for contact-rich precision manipulation tasks. It addresses the fundamental challenge of **modality reliability shift**: during precision assembly, visual observations degrade near contact due to end-effector occlusion, while tactile signals become increasingly informative. ReTac-ACT adaptively balances these modalities through a novel state-conditioned fusion mechanism.

---

## 🚀 Key Innovations

### 1. **Dynamic Modality-Level Fusion**
Unlike vanilla ACT that treats all modalities equally throughout an episode, ReTac-ACT introduces an **adaptive fusion module** that dynamically reweights visual and tactile contributions based on the current manipulation phase.

**Core Components:**
- **Reliability-Aware Gating Network**: A 3-layer MLP that computes a scalar gate `α_t ∈ (0,1)` from robot state plus learned visual/tactile reliability descriptors
- **Modality Reliability Estimators**: Lightweight heads summarize projected token features, spatial dispersion, response entropy, peak response ratio, and cross-stream consistency
- **Temperature Scaling**: Learnable temperature parameter `τ` enables sharp modality-switching behavior when the task benefits from it
- **Reciprocal Weighting**: Ensures both modalities are affected proportionally, creating an information bottleneck

```
α_t = sigmoid((g(x_t, r_V, r_T) + r_T - r_V) / |τ|)
```

When `α_t ≈ 0`, the policy favors vision (free-space approach phase).  
When `α_t ≈ 1`, the policy emphasizes tactile cues (contact phase).

---

### 2. **Bidirectional Cross-Modal Attention**
To enable **mutual enhancement** between modalities, we introduce bidirectional cross-attention before fusion:

- **Visual-to-Tactile**: Tactile features query visual context to understand the broader scene
- **Tactile-to-Visual**: Visual features query tactile contact cues to disambiguate occlusions

```
T̃ = LN(T + MHA(Q=T, K=V, V=V))
Ṽ = LN(V + MHA(Q=V, K=T, V=T))
```

This bidirectional exchange encourages complementary information flow, where visual context enhances tactile interpretation and tactile contact cues help resolve visual ambiguities.

---

### 3. **Adaptive Modality Weighting with Reciprocal Fusion**
The fusion mechanism applies the gate `α_t` in a **reciprocal manner** to both modalities:

```
V* = (1 - α_t) · V + α_t · Ṽ
T* = α_t · T + (1 - α_t) · T̃
```

**Why Reciprocal?**  
This design prevents the policy from trivially concatenating all signals. When the network increases reliance on one modality, the other is proportionally down-weighted, forcing the policy to learn meaningful modality-switching behavior.

---

### 4. **Tactile Encoder with Reconstructive Decoder**
Raw tactile images contain high-frequency contact details that are often lost through generic backbones. We introduce:

- **5-Layer CNN Encoder**: Progressively increases channels `{32, 64, 128, 256, 512}` with adaptive pooling to `14×14`
- **Transposed-Convolution Decoder**: Reconstructs input tactile images during training via L2 loss

**Purpose:**  
This auxiliary reconstruction task prevents tactile feature collapse, especially early in training when tactile signals may be noisy or underutilized.

```
L_rec = ||Î_t - I_t||²₂
```

---

### 5. **Contrastive Modality Alignment**
To enforce **semantic consistency** between visual and tactile representations of the same scene, we apply an InfoNCE-style contrastive loss:

- Mean-pool token sequences to global descriptors
- Project to shared 128-dim embedding space via 2-layer MLPs
- Compute symmetric contrastive loss with temperature `τ_con = 0.07`

```
L_con = 1/2 (ℓ_InfoNCE(f_V(V̄), f_T(T̄)) + ℓ_InfoNCE(f_T(T̄), f_V(V̄)))
```

This loss pulls together embeddings from synchronized observations while pushing apart mismatched pairs.

---

### 6. **Optional Alpha Sparsity Regularization**
If a task specifically benefits from strongly bimodal switching, an optional sparsity regularization can be enabled:

``` 
L_sparsity = -𝔼[α_t log(α_t) + (1 - α_t) log(1 - α_t)]
```

This term is now **disabled by default** so that `α_t` is primarily learned from task loss and reliability cues rather than a hand-crafted prior.

---

## 📐 Architecture Overview

```
Input Observations
├── Visual (3 RGB cameras @ 480×640)
│   └── ResNet-18 → Feature Maps (512×15×20) → Visual Tokens
├── Tactile (1+ GelSight sensors @ 480×640)
│   └── 5-Layer CNN → Feature Maps (512×14×14) → Tactile Tokens
│       └── Decoder (training only) → Reconstructed Tactile Images
└── Proprioception (14-DOF robot state)
    └── Reliability-Aware Gate Network → α_t

Fusion Module
├── Bidirectional Cross-Attention
│   ├── Visual → Tactile: Ṽ
│   └── Tactile → Visual: T̃
├── Modality Reliability Estimation
│   ├── Visual Reliability: state-independent learned quality score
│   └── Tactile Reliability: state-independent learned quality score
├── Reciprocal Modality Weighting
│   ├── V* = (1-α)·V + α·Ṽ
│   └── T* = α·T + (1-α)·T̃
└── Auxiliary Losses
    ├── Contrastive Alignment (L_con)
    └── Alpha Sparsity (L_sparsity)

Transformer Backbone (ACT-style)
├── 4-Layer Encoder (dim=512, heads=8)
├── 1-Layer Decoder (chunk_size=k)
└── Conditional VAE (latent_dim=32)

Output: Action Chunk {a_t, ..., a_{t+k-1}}
```

---

## 🎯 Training Objective

The total loss combines action prediction, VAE regularization, and auxiliary objectives:

```
L = L_ℓ1 + λ_KL·L_KL + λ_con·L_con + λ_rec·L_rec + λ_sparsity·L_sparsity
```

**Loss Weights:**
- `λ_KL = 10.0` (VAE latent regularization)
- `λ_con = 0.1` (contrastive modality alignment)
- `λ_rec = 0.5` (tactile reconstruction)
- `λ_sparsity = 0.0` by default (optional alpha sparsity prior)

**Optimizer:**
- AdamW with learning rate `1e-5` for overall network
- Separate learning rate `1e-4` for tactile encoder
- Weight decay `1e-4`

---

## 🔧 Configuration

Key hyperparameters in `ReTacACTConfig`:

```python
# Architecture
dim_model = 512
n_heads = 8
n_encoder_layers = 4
n_decoder_layers = 1
dropout = 0.1

# Fusion Module
fusion_gate_hidden_dim = 128
fusion_num_heads = 8
adaptive_fusion = True  # Enable state-conditioned fusion
use_modality_reliability = True  # Let alpha depend on learned visual/tactile reliability

# Tactile Encoder
tactile_cameras = ["observation.images.cam4"]  # shared encoder, extensible to multiple tactile streams
tactile_encoder_dims = [32, 64, 128, 256, 512]
tactile_feature_dim = 512

# Loss Weights
contrastive_weight = 0.1
reconstruction_weight = 0.5
sparsity_weight = 0.0  # optional, off by default

# VAE
use_vae = True
latent_dim = 32
n_vae_encoder_layers = 4

# Training
chunk_size = 100
n_obs_steps = 1
temporal_ensemble_coeff = 0.01
```

---

## 📊 Experimental Validation

ReTac-ACT has been validated on precision assembly tasks with:
- **Peg geometries**: Square, Hexagon, Round
- **Clearances**: 0.05mm to 0.5mm (extremely tight tolerances)
- **Sensors**: Multi-view RGB cameras + one or more GelSight tactile sensors

**Key Results:**
- Successfully handles severe visual occlusion during contact
- Learns interpretable modality-switching behavior
- Outperforms baseline methods that use naive modality concatenation

---

## 🛠️ Usage

### Installation
```bash
pip install lerobot
pip install numpy matplotlib
```

### Quick Start
```python
from lerobot.policies.retac_act_v2 import ReTacACTPolicy, ReTacACTConfig

# Load pre-trained policy
config = ReTacACTConfig.from_pretrained("path/to/checkpoint")
policy = ReTacACTPolicy(config)

# Inference
observations = {
    "observation.images.cam_left_wrist": ...,
    "observation.images.cam_right_wrist": ...,
    "observation.images.cam_top": ...,
    "observation.images.tactile_left": ...,
    "observation.state": ...,
}
actions = policy.select_action(observations)
```

### Training from Demonstrations
```python
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

# Load dataset
dataset = LeRobotDataset("your_dataset")

# Train policy
policy.train()
for batch in dataloader:
    loss, loss_dict = policy.forward(batch)
    loss.backward()
    optimizer.step()
```

### Fusion Diagnostics
```python
# Enable inference-time fusion trace recording.
policy.enable_fusion_trace("debug_logs/debug_alpha_trajectory.csv", auto_flush=True)

# Optional: explicitly set the first episode index.
policy.set_fusion_trace_episode(0)

# Run rollouts as usual.
action = policy.select_action(observations)

# At the end of evaluation, write the consolidated CSV if you did not use auto_flush.
policy.export_fusion_trace_csv()
```

```python
# Enable training-time fusion trace recording.
policy.enable_training_fusion_trace("train_logs/fusion_train_trace.csv", auto_flush=True)

for epoch_idx in range(num_epochs):
    policy.set_training_fusion_trace_context(epoch_idx=epoch_idx)
    for batch in dataloader:
        loss, loss_dict = policy.forward(batch)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

# Export once at the end if you did not use auto_flush.
policy.export_training_fusion_trace_csv()
```

The exported CSV is backward-compatible with the old `Alpha` column and now additionally includes:
- `FusionAlpha`
- `VisualReliability`
- `TactileReliability`
- `ReliabilityGap`
- `AlphaVariance`
- `Temperature`

Training trace CSVs also include:
- `TrainStep`
- `EpochIdx`
- `EpisodeIdx`
- `EpisodeStep`
- `EpisodeIdxMixed` / `EpisodeStepMixed`

```bash
# Plot inference-time phase curves from one file or a whole debug_logs directory.
python code/policies/retac_act_v2/plot_fusion_dynamics.py \
  eval/3.6/test1/debug_logs \
  --recursive \
  --output results/retac_fusion_phase.png \
  --aggregate-csv results/retac_fusion_phase.csv

# Plot training metrics against optimizer step.
python code/policies/retac_act_v2/plot_fusion_dynamics.py \
  train_logs/fusion_train_trace.csv \
  --mode step \
  --output results/retac_fusion_step.png

# Plot training-time phase curves only when your trace contains meaningful
# per-episode ordering, e.g. a debug/validation loader exposing EpisodeIdx
# and EpisodeStep or frame_idx/frame_index.
python code/policies/retac_act_v2/plot_fusion_dynamics.py \
  train_logs/fusion_train_trace.csv \
  --mode phase \
  --output results/retac_train_phase.png
```

If your training batches are shuffled across many episodes, prefer `--mode step`.
`--mode phase` is most informative for inference rollouts or validation/debug traces that preserve episode order.

---

## 📝 Citation

If you use ReTac-ACT in your research, please cite:

```bibtex
@inproceedings{retac_act_2026,
  title={ReTac-ACT: Reconstruction-enhanced Tactile Action Chunking for Contact-Rich Manipulation},
  author={Your Name et al.},
  booktitle={IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
  year={2026}
}
```

---

## 🔗 Related Work

ReTac-ACT builds upon:
- **ACT** (Action Chunking with Transformers): Base temporal action chunking framework
- **Multimodal Fusion**: Adaptive attention mechanisms for heterogeneous sensors
- **Tactile Manipulation**: Leveraging contact-rich information for precision tasks

---

## 📧 Contact

For questions or issues, please open a GitHub issue or contact the authors.
