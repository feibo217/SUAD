#!/bin/bash
# Fig 5.5: Cell2Cell baselines on GDSC2 s1->t1
DEVICE=${1:-cuda:0}
SEEDS="42 100 2024"
DOMAIN_PAIR="cell2cell_gdsc2_s1_to_t1"
METHODS="random margin kmeans badge coreset alpha_mix entropy typiclust suad_v1 suad_nr"

for seed in $SEEDS; do
  for method in $METHODS; do
    echo "[Fig5.5] seed=$seed method=$method"
    python train.py \
      --cfg_file config/base.yml \
      --domain_pair $DOMAIN_PAIR \
      --method $method \
      --device $DEVICE \
      --run_times $seed
  done
done
