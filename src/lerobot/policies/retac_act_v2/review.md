# ReTac-ACT Review

日期：2026-03-31

## 结论

原始实现虽然能训练、推理和真机运行，但 `alpha` 驱动的动态视觉-触觉融合并没有真正进入 ACT 动作主干，因此并未完整实现 README 承诺的“随任务状态动态融合”。`alpha` 长期停在 `0.5` 附近并不是简单超参问题，而是由损失设计和前向链路共同导致的。

## 关键发现

1. `fused_tokens` 被计算出来了，但没有送入 ACT encoder，动作主损失无法训练 gate network。
2. `alpha_sparsity` 使用了错误方向的正则，当前目标实际上会把 `alpha` 往 `0.5` 拉。
3. 其余辅助损失基本不依赖 `alpha`，导致 gate 几乎只受错误正则项驱动。
4. `ReTacACTConfig` 的导出和工厂链路不完整，文档与实现不一致。
5. 配置文件中的辅助 loss 权重没有被真正使用，代码里是硬编码常量。
6. tactile 输入原始实现只支持单路配置，但可以扩展为多路共享编码器方案。

## 本次已修复

1. 让融合后的 token 真正进入 encoder，打通 `alpha -> fused tokens -> action loss` 的梯度链路。
2. 将 `alpha` 正则改为最小化 Bernoulli 熵，正确鼓励 `alpha` 向 `0/1` 收敛。
3. 将辅助 loss 权重改为读取 `ReTacACTConfig`，不再硬编码。
4. 接通 `ReTacACTConfig` 的导出、`config_class` 和 factory/processor 分支。
5. 将 tactile 配置改为“单路兼容、可扩展多路”：保留 `tactile_camera` 兼容旧配置，新增 `tactile_cameras` 作为正式扩展接口。

## 建议后续验证

1. 重新训练后观察 `train/fusion_alpha_std` 是否显著高于旧版本。
2. 统计不同任务阶段的 `alpha` 分布，确认接近接触时 `alpha` 是否明显上升。
3. 做一个对照实验：固定 `alpha=0.5` vs 动态 `alpha`，验证成功率和接触阶段稳定性是否拉开差距。
