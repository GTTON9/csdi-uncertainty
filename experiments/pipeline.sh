#!/usr/bin/env bash
# Every training and evaluation step of the report, run serially; steps whose output exists are skipped.
#   bash experiments/pipeline.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
mkdir -p logs results checkpoints

train() {
  local name=$1; shift
  [[ -f checkpoints/$name.json ]] && return 0
  $PY -u experiments/train.py --name "$name" "$@" 2>&1 | grep --line-buffered -vi "warn" > "logs/train_$name.log"
}
run() {
  local out=$1; shift
  [[ -f results/$out ]] && return 0
  $PY -u experiments/run.py "$@" 2>&1 | grep --line-buffered -vi "warn" > "logs/run_${out%.*}.log"
}

ALL="spike level frequency variance amplitude"
SWAP="level amplitude frequency"
Q="--n-samples 16"

# ---------------------------------------------------------------- base model, seed 0
train base_s0 --seed 0
run calib__base_s0.csv calib --model base_s0
run e1__base_s0.parquet grid --model base_s0 --tag e1 --mags 1 2 4 --vis 0 0.25 0.5 0.75
run swap__base_s0.parquet swap --model base_s0 --kinds $SWAP --mags 4 --n-windows 150 $Q
run probe__base_s0.parquet grid --model base_s0 --tag probe --mags 4 --vis 0 0.5 $Q
run deploy__base_s0.parquet deploy --model base_s0 --mags 2 4 $Q
run e2_scatter_r0.5__base_s0.parquet grid --model base_s0 --tag e2_scatter_r0.5 --rate 0.5 --mags 4 --vis 0.5 $Q
for r in 0.3 0.5; do
  run e2_block_r${r}__base_s0.parquet grid --model base_s0 --tag e2_block_r$r --rate $r --shape block --mags 4 --vis 0.5 $Q
done
for L in 6 24; do
  run e3_L${L}__base_s0.parquet grid --model base_s0 --tag e3_L$L --L $L --kinds level frequency variance amplitude --mags 4 --vis 0.5 $Q
done
for st in 20 10 5; do
  run calib_steps${st}__base_s0.csv calib --model base_s0 --tag calib_steps$st --steps $st --rates 0.3
  run e4_steps${st}__base_s0.parquet grid --model base_s0 --tag e4_steps$st --steps $st --mags 4 --vis 0.5 $Q
done
run calib_ddim10__base_s0.csv calib --model base_s0 --tag calib_ddim10 --steps 10 --ddim --rates 0.3
run e4_ddim10__base_s0.parquet grid --model base_s0 --tag e4_ddim10 --steps 10 --ddim --mags 4 --vis 0.5 $Q

# ---------------------------------------------------------------- C: positive control
train contam_s0 --seed 0 --contaminate 0.5
run calib__contam_s0.csv calib --model contam_s0 --rates 0.3
run probe__contam_s0.parquet grid --model contam_s0 --tag probe --mags 4 --vis 0 0.5 0.75 $Q
run swap__contam_s0.parquet swap --model contam_s0 --kinds $SWAP --mags 4 --n-windows 150 $Q
run e1__contam_s0.parquet grid --model contam_s0 --tag e1 --mags 1 2 4 --vis 0 0.25 0.5 0.75
run deploy__contam_s0.parquet deploy --model contam_s0 --mags 2 4 $Q

# ---------------------------------------------------------------- other seeds (M4 ensemble, seed band)
for s in 1 2 3 4; do
  train base_s$s --seed $s
  run swap__base_s$s.parquet swap --model base_s$s --kinds $SWAP --mags 4 --n-windows 150 $Q
  run probe__base_s$s.parquet grid --model base_s$s --tag probe --mags 4 --vis 0 0.5 $Q
done
run calib__base_s1.csv calib --model base_s1 --rates 0.3

# ---------------------------------------------------------------- M3: no cross-channel (feature) attention
for s in 0 1 2; do
  train nofeat_s$s --seed $s --no-feature-attn
  run swap__nofeat_s$s.parquet swap --model nofeat_s$s --kinds $SWAP --mags 4 --n-windows 150 $Q
done
run calib__nofeat_s0.csv calib --model nofeat_s0 --rates 0.3
run probe__nofeat_s0.parquet grid --model nofeat_s0 --tag probe --mags 4 --vis 0 0.5 $Q

# ---------------------------------------------------------------- E5: training-set size, heavy tails
train n1000_s0 --n-train 1000
train n20000_s0 --n-train 20000
train tnoise_s0 --noise t
for m in n1000_s0 n20000_s0; do
  run calib__$m.csv calib --model $m --rates 0.3
  run probe__$m.parquet grid --model $m --tag probe --mags 4 --vis 0.5 $Q
done
run calib__tnoise_s0.csv calib --model tnoise_s0 --noise t --rates 0.3
run probe__tnoise_s0.parquet grid --model tnoise_s0 --tag probe --noise t --mags 4 --vis 0 0.5 $Q
run swap__tnoise_s0.parquet swap --model tnoise_s0 --noise t --kinds $SWAP --mags 4 --n-windows 150 $Q
run e1__tnoise_s0.parquet grid --model tnoise_s0 --noise t --tag e1 --mags 1 2 4 --vis 0 0.25 0.5 0.75
run deploy__tnoise_s0.parquet deploy --model tnoise_s0 --noise t --mags 2 4 $Q

# ---------------------------------------------------------------- R: ETTh1 transfer
train etth1_s0 --dataset etth1
train etth1_nofeat_s0 --dataset etth1 --no-feature-attn
run calib__etth1_s0.csv calib --model etth1_s0 --dataset etth1 --rates 0.3
run etth1grid__etth1_s0.parquet grid --model etth1_s0 --dataset etth1 --tag etth1grid --mags 4 --vis 0 0.5 $Q
for m in etth1_s0 etth1_nofeat_s0; do
  run swap__$m.parquet swap --model $m --dataset etth1 --kinds level amplitude --mags 4 $Q
done
run calib__etth1_nofeat_s0.csv calib --model etth1_nofeat_s0 --dataset etth1 --rates 0.3
run e1__etth1_s0.parquet grid --model etth1_s0 --dataset etth1 --tag e1 --mags 1 2 4 --vis 0 0.25 0.5 0.75
run deploy__etth1_s0.parquet deploy --model etth1_s0 --dataset etth1 --mags 2 4 $Q
echo "pipeline finished"
