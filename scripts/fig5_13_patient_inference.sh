#!/bin/bash
# Fig 5.13: Experiment 3 — Patient inference with bootstrap
DEVICE=${1:-cuda:0}
N_BOOTSTRAP=10

DATASETS="Patient_COAD_TPM_GDSC Patient_BLCA_TPM_GDSC"
DOMAIN_PAIRS="cell2organoid_gdsc_to_coad cell2organoid_gdsc_to_blca"

for pair in $DOMAIN_PAIRS; do
  for dataset in $DATASETS; do
    # 实验3 用 AL 最后一轮；路径含数据集名，避免跨数据集覆盖
    DATASET="GDSC2_AUC_crossdomain"
    CKPT="checkpoints/${DATASET}/AL/SUAD_1__42/SUAD_1_round10.pth"
    echo "[Fig5.13] dataset=$dataset pair=$pair"
    python scripts/exp3_patient_inference.py \
      --cfg_file config/base.yml \
      --domain_pair $pair \
      --method suad_nr \
      --ckpt_path $CKPT \
      --patient_dataset $dataset \
      --n_bootstrap $N_BOOTSTRAP \
      --device $DEVICE
  done
done
