# scripts_rmc

用于集中管理你新增/自定义的脚本（训练、评估、工具等）。

当前包含：
- `train_pi05.sh`：PI05 训练脚本（自动选 GPU，Accelerate 启动）
- `train_smolvla.sh`：SmolVLA 训练脚本（自动选 GPU，Accelerate 启动）
- `train_act.sh`：ACT 训练脚本（自动选 GPU，Accelerate 启动；适配本地自采数据集）
- `eval_libero.sh`：在 LIBERO 仿真环境进行评估（含 EGL 无头、重命名映射）

使用方式：
- 进入仓库根目录后，直接运行：`bash scripts_rmc/train_pi05.sh ...`
- 或添加可执行权限后：`./scripts_rmc/train_pi05.sh ...`

ACT 快速开始：
- 单卡：`bash scripts_rmc/train_act.sh`
- 指定多卡：`bash scripts_rmc/train_act.sh --gpu_ids=0,1` 或 `--gpu_num=2`
	- 按需修改脚本内的 `DATASET_REPO_ID`、`DATASET_ROOT`、`CHUNK_SIZE`、`N_ACTION_STEPS` 等变量。

建议：将后续新增的脚本（如数据工具、真机评测启动器等）也放入此目录，便于统一管理。
