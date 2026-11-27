#!/bin/bash
# Chapter 3 fair ablation: 2 arms x 3 seeds = 6 runs, plain L1 loss.
# Reordered: compose_42 (done), compose_123, direct_42, compose_456, direct_123, direct_456
# Same optimizer, schedule, batch size, data, augmentation, seeds, early-stopping rule.
# Each arm stops on its own validation metric with patience 20.
# Skips runs whose result JSON already exists (crash-resume safe).
set -e
cd ~/proto-test

PYTHON=./venv312/bin/python
SCRIPT=train_malinois_arms.py
OUTDIR=malinois_ft_results

RUNS="compose:123 direct:42 compose:456 direct:123 direct:456"

echo "=== Starting L1 fine-tune runs: $(date) ==="

for RUN in $RUNS; do
  MODE=${RUN%%:*}
  SEED=${RUN##*:}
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

echo ""
echo "=== All L1 runs complete: $(date) ==="
echo "Results in $OUTDIR/"
