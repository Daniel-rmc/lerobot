#!/bin/bash
###############################################################################
# Script: run_all_ablation_experiments.sh
# Desc  : 一键运行所有ReTac-ACT消融实验
# Author: AI Assistant  
# Date  : $(date +%Y-%m-%d)
###############################################################################
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=============================================="
echo "🔬 ReTac-ACT 消融实验套件"
echo "=============================================="
echo ""
echo "将依次运行以下消融实验："
echo "  1. −TacRecon (移除触觉重建)"
echo "  2. −StateGate (移除状态门控，固定α=0.5)"
echo "  3. −CrossAttn (移除交叉注意力)"
echo ""
echo "⚠️  注意：每个实验需要约 X 小时训练时间"
echo "⚠️  注意：确保有足够的GPU资源"
echo ""
read -p "是否继续？[y/N] " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "❌ 已取消"
    exit 1
fi

GPU_PARAM="${1:---gpu_num=1}"

echo ""
echo "=============================================="
echo "实验 1/3: −TacRecon"
echo "=============================================="
"$SCRIPT_DIR/train_retac_act_ablation_no_tacrecon.sh" "$GPU_PARAM"

echo ""
echo "=============================================="
echo "实验 2/3: −StateGate"
echo "=============================================="
"$SCRIPT_DIR/train_retac_act_ablation_no_stategate.sh" "$GPU_PARAM"

echo ""
echo "=============================================="
echo "实验 3/3: −CrossAttn"
echo "=============================================="
"$SCRIPT_DIR/train_retac_act_ablation_no_crossattn.sh" "$GPU_PARAM"

echo ""
echo "=============================================="
echo "✅ 所有消融实验完成！"
echo "=============================================="
echo ""
echo "请检查以下输出目录："
echo "  - outputs/A3/IROS_retac_act_ablation_NoTacRecon_*"
echo "  - outputs/A3/IROS_retac_act_ablation_NoStateGate_*"
echo "  - outputs/A3/IROS_retac_act_ablation_NoCrossAttn_*"
echo ""

exit 0
