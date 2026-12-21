#!/usr/bin/env bash
# Experiment A (21 Dec 2026): does weighting the tokenizer's training text like the model's own training
# data (flag, the 32B cycle) beat v2's recipe? No new languages.
#
# Two 262k tokenizers, both on text streamed from flag's release files and both pinning v2's characters,
# so only the weighting differs:
#   flag weights  shares of flag's training plan (sonata/stable.csv), in characters: English 54.5%,
#                 code 11.9%, math 12.2%, EU languages 21.5% in proportion to their flag budget
#   v2 weights    v2's recipe: English 70%, code 7%, math 5%, 18% split equally over the EU languages
# The report compares them with v2 and with the Prelude-data proxy (v2's recipe on Prelude's baby data).
# Georgian is not in flag, so neither tokenizer sees Georgian text.
#
#   cd <work dir> && tmux new -s flagA 'bash <repo>/experiments/2026-12-21_flag_weights.sh 2>&1 | tee -a logs/flagA.log'
# PART=build|train|report runs one part (default all, in order). build streams about 35 GB of text and
# needs little memory; each training peaks at about 84 GB, so don't run train next to another training.
# Restartable: finished parts are skipped.
set -uo pipefail
CODE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
# shellcheck disable=SC1091
[ -f "$CODE_DIR/local.env" ] && source "$CODE_DIR/local.env"
export TOKMIX_WORK=${TOKMIX_WORK:-$PWD}
: "${TOKENIZER_REPO:?set TOKENIZER_REPO to the OpenEuroLLM tokenizer repo}"
export TOKENIZER_REPO
PART=${PART:-all}
VOCAB=${VOCAB:-262144}
TOTAL_GB=${TOTAL_GB:-20}
D=runs/flag_${TOTAL_GB}gb
V2=${V2:-$TOKENIZER_REPO/spm_v2_262k}
PROXY=${PROXY:-runs/eub_20gb/models/eu_baby_v256k}   # v2's recipe on Prelude data (earlier work)
FLORES_DIR=${FLORES_DIR:-}
cd "$TOKMIX_WORK" || exit 1
mkdir -p logs
# shellcheck disable=SC1091
if [ -z "${VIRTUAL_ENV:-}" ]; then
  for v in "$CODE_DIR/.venv" "$TOKMIX_WORK/.venv"; do [ -f "$v/bin/activate" ] && { source "$v/bin/activate"; break; }; done
fi
export HF_HUB_CACHE=${HF_HUB_CACHE:-$TOKMIX_WORK/.hf-cache}
ts() { date '+%F %T'; }
want() { [ "$PART" = all ] || [ "$PART" = "$1" ]; }
fl=(); [ -n "$FLORES_DIR" ] && fl=(--flores-dir "$FLORES_DIR")

if want build && [ ! -f "$D/data/stats_v2.json" ]; then
  echo "$(ts) [build] $TOTAL_GB GB corpus from flag release files, weights flag and v2"
  python -u "$CODE_DIR/scripts/build_flag_mix.py" --out-dir "$D/data" --total-gb "$TOTAL_GB" \
    --weights flag,v2 --cm-extra 1.5 > "logs/flagA_build.log" 2>&1 \
    || { echo "$(ts) [build] FAILED, see logs/flagA_build.log"; exit 1; }
  grep "flag:\|v2:\|downloadable\|done in" "logs/flagA_build.log"
fi

if want train; then
  for w in flag v2; do
    M=$D/models/${w}_weights_v$((VOCAB / 1024))k
    if [ -f "$M/tokenizer.model" ]; then echo "$(ts) [train] $w weights: already done"; continue; fi
    echo "$(ts) [train] $w weights -> $M"
    python -u "$CODE_DIR/scripts/train_spm_ext.py" --repo "$TOKENIZER_REPO" --input "$D/data/mix_$w.txt" \
      --output_dir "$M" --vocab_size "$VOCAB" --required-chars-from "$V2/tokenizer.model" \
      > "logs/flagA_train_$w.log" 2>&1 || { echo "$(ts) [train] $w FAILED, see logs/flagA_train_$w.log"; exit 1; }
    tail -n 1 "logs/flagA_train_$w.log"
  done
fi

if want report; then
  models=()
  for w in flag v2; do
    M=$D/models/${w}_weights_v$((VOCAB / 1024))k
    [ -f "$M/tokenizer.model" ] && models+=(--model "flag data, $w weights=$M")
  done
  prox=(); [ -f "$PROXY/tokenizer.model" ] && prox=(--proxy "$PROXY")
  echo "$(ts) [report] ${models[*]} ${prox[*]}"
  python -u "$CODE_DIR/scripts/fertility_multi.py" --root "$TOKMIX_WORK" --repo "$TOKENIZER_REPO" --cache-dir "$HF_HUB_CACHE" \
    "${prox[@]}" "${models[@]}" --heldout-dir "$D/data/heldout" --out-dir runs/flagA_report "${fl[@]}" \
    > logs/flagA_report.log 2>&1 || echo "$(ts) [report] FAILED, see logs/flagA_report.log"
  grep -h "WARN" logs/flagA_report.log || true
  # shellcheck disable=SC2046
  tar czf flagA-results.tar.gz $(ls -d logs/flagA*.log "$D"/data/{plan.json,stats_flag.json,stats_v2.json} \
    runs/flagA_report/{report.md,fertility_all.csv} "$D"/models/*/train_info.json 2>/dev/null)
  echo "=== $(ts) finished. Send: $TOKMIX_WORK/flagA-results.tar.gz ==="
fi
