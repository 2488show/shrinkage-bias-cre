#!/bin/bash
# Chapter 3 fair ablation: 2 arms x 3 seeds = 6 runs
# Same optimizer, schedule, batch size, data, augmentation, seeds, early-stopping rule.
# Each arm stops on its own validation metric with patience 20.
# Skips runs whose result JSON already exists (crash-resume safe).
set -e
cd ~/proto-test

PYTHON=./venv312/bin/python
SCRIPT=train_malinois_arms.py
OUTDIR=malinois_ft_results
SEEDS="42 123 456"

echo "=== Starting fine-tune runs: $(date) ==="

for MODE in compose direct; do
  for SEED in $SEEDS; do
    RESULT_FILE=${OUTDIR}/${MODE}_seed${SEED}.json
    if [ -f "$RESULT_FILE" ]; then
      echo ""
      echo ">>> $MODE seed=$SEED  SKIPPED (result exists: $RESULT_FILE)"
      continue
    fi
    echo ""
    echo ">>> $MODE seed=$SEED  started: $(date)"
    $PYTHON -I $SCRIPT \
      --mode $MODE --seed $SEED \
      --max_epochs 50 --patience 20 \
      --batch_size 1076 --lr 3e-4 \
      --out_dir $OUTDIR \
      2>&1 | tee ${OUTDIR}/${MODE}_seed${SEED}.log
    echo ">>> $MODE seed=$SEED  finished: $(date)"
  done
done

echo ""
echo "=== All runs complete: $(date) ==="
echo "Results in $OUTDIR/"
