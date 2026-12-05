#!/usr/bin/env bash
# Standard Speech Commands v2-12 race: the PyTorch baselines and our model on
# the same features, then single-thread batch-1 latency of every winner.
#
# Usage: scripts/kws/race.sh PHASE...   (phases run in the order given)
#   setup      download and extract Speech Commands v2 and its test set into
#              $WORK/dl, create the uv environment $WORK/venv (nothing is
#              installed outside $WORK) and build the features into $WORK/feats
#   sweep      train each baseline at every learning rate in $LRS, seed 0,
#              and keep the one with the best validation accuracy (never test)
#   seeds      train each baseline at its chosen rate with seeds 0..$SEEDS-1,
#              exporting each to ONNX
#   ours       train our model with $OURS_FLAGS on the same features, one
#              run per seed, saving each model
#   latency    for every model, the seed with the best validation accuracy:
#              median single-thread batch-1 latency ($REPEATS interleaved
#              rounds), ONNX Runtime for the baselines and
#              learning.FastPredictor for ours, each in its own process
#   summary    print mean and spread of validation and test accuracy per model
#
# Environment:
#   WORK        work directory (default /mnt/ssd1/coimnet-work/kws)
#   DEVICE      torch device for baseline training (default cuda)
#   LRS         learning rates to sweep (default "1e-3 3e-3 1e-2")
#   SEEDS       seeds per model (default 10)
#   EPOCHS      training epochs for every model (default 24)
#   REPEATS     latency rounds (default 3)
#   OURS_FLAGS  seqkmnist flags for our model (required by "ours"), without
#               --data-dir, --seq, --seed, --epochs and --save
#
# Every process runs at nice 19 with one CPU thread (OMP, MKL, GOMAXPROCS),
# so the host stays responsive; baseline training uses the GPU.
set -euo pipefail

WORK=${WORK:-/mnt/ssd1/coimnet-work/kws}
DEVICE=${DEVICE:-cuda}
LRS=${LRS:-"1e-3 3e-3 1e-2"}
SEEDS=${SEEDS:-10}
EPOCHS=${EPOCHS:-24}
REPEATS=${REPEATS:-3}
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
PY="nice -n 19 $WORK/venv/bin/python -I"
RES=$WORK/results
MODELS=("bcresnet1" "dscnn" "gru --hidden 80" "lstm --hidden 68")
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 GOMAXPROCS=1
mkdir -p "$WORK" "$RES"

key() { echo "$1" | tr -d ' -' ; }

setup() {
  mkdir -p "$WORK/dl/full" "$WORK/dl/testset"
  local base=https://storage.googleapis.com/download.tensorflow.org/data
  for f in speech_commands_v0.02.tar.gz speech_commands_test_set_v0.02.tar.gz; do
    if [ ! -s "$WORK/dl/$f" ]; then
      curl -fL --retry 4 -o "$WORK/dl/$f.part" "$base/$f"
      mv -f "$WORK/dl/$f.part" "$WORK/dl/$f"
    fi
  done
  [ -d "$WORK/dl/full/yes" ] || tar -xzf "$WORK/dl/speech_commands_v0.02.tar.gz" -C "$WORK/dl/full"
  [ -d "$WORK/dl/testset/yes" ] || tar -xzf "$WORK/dl/speech_commands_test_set_v0.02.tar.gz" -C "$WORK/dl/testset"
  if [ ! -x "$WORK/venv/bin/python" ]; then
    uv venv --python 3.12 "$WORK/venv"
    local index=https://download.pytorch.org/whl/cpu
    [ "$DEVICE" = cuda ] && index=https://download.pytorch.org/whl/cu128
    uv pip install --python "$WORK/venv/bin/python" --index-url "$index" torch
    uv pip install --python "$WORK/venv/bin/python" numpy onnx onnxruntime
  fi
  [ -s "$WORK/feats/test.seq" ] || $PY "$HERE/prepare.py" --full "$WORK/dl/full" --test "$WORK/dl/testset" --out "$WORK/feats"
  (cd "$REPO" && go build -o "$WORK/seqkmnist" ./examples/seqkmnist)
}

train() { # model-and-flags lr seed [extra...]
  local m=$1 lr=$2 seed=$3; shift 3
  # shellcheck disable=SC2086
  $PY "$HERE/baselines.py" --data "$WORK/feats" --model $m --lr "$lr" --seed "$seed" \
    --epochs "$EPOCHS" --device "$DEVICE" --threads 1 "$@"
}

sweep() {
  for m in "${MODELS[@]}"; do
    local k; k=$(key "$m")
    for lr in $LRS; do
      grep -q "\"lr\": $lr," "$RES/sweep-$k.jsonl" 2>/dev/null && continue
      train "$m" "$lr" 0 >> "$RES/sweep-$k.jsonl"
    done
    $PY -c 'import json,sys; r=max((json.loads(l) for l in open(sys.argv[1])), key=lambda r: r["val"]); print(r["lr"])' \
      "$RES/sweep-$k.jsonl" > "$RES/lr-$k"
    echo "$m: lr $(cat "$RES/lr-$k")"
  done
}

seeds() {
  mkdir -p "$WORK/onnx"
  for m in "${MODELS[@]}"; do
    local k lr; k=$(key "$m"); lr=$(cat "$RES/lr-$k")
    for ((s = 0; s < SEEDS; s++)); do
      [ -s "$WORK/onnx/$k-s$s.onnx" ] && continue
      train "$m" "$lr" "$s" --onnx "$WORK/onnx/$k-s$s.onnx" >> "$RES/seeds-$k.jsonl"
    done
  done
}

ours() {
  : "${OURS_FLAGS:?set OURS_FLAGS to the seqkmnist recipe flags}"
  mkdir -p "$WORK/ours"
  for ((s = 0; s < SEEDS; s++)); do
    [ -s "$WORK/ours/s$s.json" ] && continue
    # shellcheck disable=SC2086
    nice -n 19 "$WORK/seqkmnist" --data-dir "$WORK/feats" --seq --seed "$s" --epochs "$EPOCHS" \
      --eval-final-only $OURS_FLAGS --report "$WORK/ours/s$s.report.json" --save "$WORK/ours/s$s.json" \
      | tee "$WORK/ours/s$s.log"
  done
}

best_seed() { # jsonl file -> seed with the best validation accuracy
  $PY -c 'import json,sys; print(max((json.loads(l) for l in open(sys.argv[1])), key=lambda r: r["val"])["seed"])' "$1"
}

latency() {
  local ours_best=""
  if ls "$WORK"/ours/s*.report.json >/dev/null 2>&1; then
    ours_best=$($PY -c '
import glob, json, re
ps = sorted(glob.glob("'"$WORK"'/ours/s*.report.json"))
best = max(ps, key=lambda p: json.load(open(p))["val_accuracy"])
print(re.search(r"s(\d+)\.report", best).group(1))')
  fi
  for ((r = 1; r <= REPEATS; r++)); do
    for m in "${MODELS[@]}"; do
      local k s; k=$(key "$m"); s=$(best_seed "$RES/seeds-$k.jsonl")
      taskset -c 0 $PY "$HERE/latency.py" --model "$WORK/onnx/$k-s$s.onnx" --test "$WORK/feats/test.seq" >> "$RES/latency.jsonl"
    done
    if [ -n "$ours_best" ]; then
      taskset -c 0 nice -n 19 "$WORK/seqkmnist" --data-dir "$WORK/feats" --seq --load "$WORK/ours/s$ours_best.json" \
        --fast-predict --lean --bench "$RES/ours-latency-r$r.json"
    fi
  done
}

summary() {
  $PY - "$RES" <<'EOF'
import glob, json, statistics, sys
for p in sorted(glob.glob(sys.argv[1] + "/seeds-*.jsonl")):
    rs = [json.loads(l) for l in open(p)]
    v, t = [r["val"] for r in rs], [r["test"] for r in rs]
    sd = lambda x: statistics.stdev(x) if len(x) > 1 else 0.0
    print(f'{rs[0]["model"]:10s} params {rs[0]["params"]:6d} lr {rs[0]["lr"]:g} seeds {len(rs):2d}  '
          f'val {statistics.mean(v):.4f}±{sd(v):.4f}  test {statistics.mean(t):.4f}±{sd(t):.4f}')
ours = [json.load(open(p)) for p in sorted(glob.glob(sys.argv[1] + "/../ours/s*.report.json"))]
if ours:
    v, t = [r["val_accuracy"] for r in ours], [r["test_accuracy"] for r in ours]
    sd = lambda x: statistics.stdev(x) if len(x) > 1 else 0.0
    print(f'ours       params {ours[0]["parameters"]:6d} seeds {len(ours):2d}  '
          f'val {statistics.mean(v):.4f}±{sd(v):.4f}  test {statistics.mean(t):.4f}±{sd(t):.4f}')
for p in sorted(glob.glob(sys.argv[1] + "/latency.jsonl")):
    by = {}
    for l in open(p):
        r = json.loads(l)
        by.setdefault(r["model"], []).append(r)
    for m, rs in by.items():
        print(f'{m}: median of rounds {statistics.median(r["median_ms"] for r in rs):.4f} ms, '
              f'peak RSS {max(r["peak_rss_mb"] for r in rs)} MB')
rs = [json.load(open(p)) for p in sorted(glob.glob(sys.argv[1] + "/ours-latency-r*.json"))]
if rs:
    print(f'{rs[0]["model"]}: median of rounds {statistics.median(r["latency"]["p50_ms"] for r in rs):.4f} ms, '
          f'peak RSS {max(r["peak_rss_bytes"] for r in rs) / 2**20:.1f} MB')
EOF
}

for phase in "$@"; do
  case $phase in
    setup | sweep | seeds | ours | latency | summary) "$phase" ;;
    *) echo "unknown phase $phase" >&2; exit 2 ;;
  esac
done
