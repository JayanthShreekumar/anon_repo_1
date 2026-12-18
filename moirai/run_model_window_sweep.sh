#!/usr/bin/env bash
set -euo pipefail

# Activate the uni2ts environment before running this script.
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1

mkdir -p outputs/moirai
moirai_sweep_id="$(date +%Y%m%d_%H%M%S_%N)"
moirai_job=0

# Launch all 18 pipelines, alternating GPUs. Each GPU receives three runs of
# each model size. Training, calibration and testing stay sequential per run.
for chunk in 8 16; do
  for seconds in 16 32 64; do
    for size in small base large; do
      device="cuda:$((moirai_job % 2))"
      moirai_job=$((moirai_job + 1))
      moirai_run_dir="outputs/moirai/search11_${size}_w${seconds}_k${chunk}_${moirai_sweep_id}"

      nohup env -u WANDB_SERVICE bash -c '
        set -euo pipefail

        python -B -m moirai.train \
          --config moirai/moirai.toml \
          --pretrained "Salesforce/moirai-1.1-R-$2" \
          --sample-rate-hz 0.5 \
          --window-seconds "$3" --stride-seconds "$3" \
          --chunk-length "$4" --regular-chunk-stride "$4" \
          --transition-chunk-stride 1 \
          --epochs 20 --seed 7 --device "$5" \
          --output-dir "$1"

        python -B -m moirai.evaluate calibrate \
          --checkpoint "$1/checkpoint" --device "$5"

        python -B -m moirai.evaluate evaluate \
          --checkpoint "$1/checkpoint" --device "$5" --no-gate
      ' moirai "$moirai_run_dir" "$size" "$seconds" "$chunk" "$device" \
        > "${moirai_run_dir}.log" 2>&1 < /dev/null &

      printf 'PID %s | %s | %s.log\n' "$!" "$device" "$moirai_run_dir"
    done
  done
done
