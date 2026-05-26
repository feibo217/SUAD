#!/bin/bash
# run_all.sh — 一键运行所有实验 (Fig 5.5 ~ Fig 5.13)
set -e

DEVICE=${1:-cuda:0}
SEEDS="42 100 2024"

echo "========== 实验开始 =========="
echo "Device: $DEVICE"
echo "Seeds:  $SEEDS"

# Fig 5.5: Cell2Cell 基线对比 (GDSC2 s1->t1)
bash scripts/fig5_5_cell2cell_baselines.sh $DEVICE

# Fig 5.6: Cell2Cell 基线对比 (PRISM s1->t1)
bash scripts/fig5_6_cell2cell_prism.sh $DEVICE

# Fig 5.7: Cell2Organoid GDSC->COAD
bash scripts/fig5_7_cell2organoid_gdsc_coad.sh $DEVICE

# Fig 5.8: Cell2Organoid GDSC->BLCA
bash scripts/fig5_8_cell2organoid_gdsc_blca.sh $DEVICE

# Fig 5.9: Cell2Organoid PRISM->COAD
bash scripts/fig5_9_cell2organoid_prism_coad.sh $DEVICE

# Fig 5.10: Cell2Organoid PRISM->BLCA
bash scripts/fig5_10_cell2organoid_prism_blca.sh $DEVICE

# Fig 5.11: Ablation - DA方法对比
bash scripts/fig5_11_da_ablation.sh $DEVICE

# Fig 5.12: Ablation - SUAD-NR模块消融
bash scripts/fig5_12_suad_nr_ablation.sh $DEVICE

# Fig 5.13: Experiment 3 — 患者推理
bash scripts/fig5_13_patient_inference.sh $DEVICE

echo "========== 所有实验完成 =========="
