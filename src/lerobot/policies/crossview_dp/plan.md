# CrossView-DP 接入计划

## 目标
- 在 lerobot 中注册 `crossview_dp` 策略，支持训练与推理。
- 与现有 ACT / Diffusion 训练方式一致，提供可复用训练脚本。
- 训练产物可直接被 `lerobot_record.py` 加载推理。

## 计划步骤
1. **策略注册**
   - 在策略工厂中加入 `crossview_dp`：`get_policy_class`、`make_policy_config`。
   - 在预/后处理器工厂中复用 Diffusion 处理器逻辑。
   - 在策略导出入口加入 `CrossViewDiffusionConfig`。

2. **配置与模型适配**
   - 补全 `CrossViewDiffusionConfig` 所需的优化器/调度器/特征校验/时间索引方法。
   - 规范化 `normalization_mapping` 为 FeatureType 维度（VISUAL/STATE/ACTION）。
   - 在 `CrossViewEncoder` 中加入对输入图像尺寸的统一（resize 到 224），确保 ViT/MLP 形状一致。

3. **训练脚本**
   - 新增 `scripts_rmc/train_crossview_dp.sh`，结构对齐 `train_diffusion.sh`。
   - 支持 `--policy.target_cam_key`、`--policy.context_cam_keys`、`--policy.n_obs_steps` 等关键参数。

4. **推理方式说明**
   - 训练后使用 `lerobot_record.py --policy.path=<pretrained_model>` 即可推理，参数与现有 DP/ACT 一致。

## 交付物
- 策略代码与工厂注册更新
- CrossView-DP 配置完善
- 训练脚本
- 推理使用说明（在回复中给出示例命令）
