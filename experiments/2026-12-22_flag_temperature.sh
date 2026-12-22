#!/usr/bin/env bash
# Experiment A2 (22 Dec 2026): weights between v2's equal split and flag's proportions, with Georgian.
#
# Follows experiments/2026-12-21_flag_weights.sh and reuses its flag text (runs/flag_20gb/data). Every
# tokenizer keeps flag's split between English (54.5%), code (11.9%), math (12.2%) and the EU languages
# together (21.5%), and divides the EU share in proportion to (flag share)^A:
#   t0 = equal, t0.3, t0.5, t0.7, flag (= t1, proportional); plus v2 (v2's recipe) as before.
# flag has no Georgian, so Georgian text comes from HPLT 3.0, with an assumed flag share of 0.1%
# (KA_SHARE; about Macedonian's and Icelandic's, which have similar amounts of web text).
# All six are retrained with Georgian; each pins v2's characters; 262k entries.
#
#   cd <work dir> && tmux new -s flagA2 'bash <repo>/experiments/2026-12-22_flag_temperature.sh 2>&1 | tee -a logs/flagA2.log'
# PART=georgian|train|report runs one part (default all, in order). Each training peaks at about 87 GB:
# nothing else heavy on the machine. A mix is written (20 GB), trained on, then deleted.
# Restartable: finished tokenizers are skipped.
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
WEIGHTS=${WEIGHTS:-t0 t0.3 t0.5 t0.7 flag v2}
KA_SHARE=${KA_SHARE:-0.001}
D=runs/flag_${TOTAL_GB}gb
KA=runs/single/kat_Geor
V2=${V2:-$TOKENIZER_REPO/spm_v2_262k}
PROXY=${PROXY:-runs/eub_20gb/models/eu_baby_v256k}
FLORES_DIR=${FLORES_DIR:-}
FLAG_RESOURCES=${FLAG_RESOURCES:-}   # flag plan / counts / file list (default: scripts/resources/flag)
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
res=(); [ -n "$FLAG_RESOURCES" ] && res=(--resources "$FLAG_RESOURCES")
[ -f "$D/data/stats.json" ] || { echo "$(ts) missing $D/data/stats.json: run experiments/2026-12-21_flag_weights.sh (PART=build) first"; exit 1; }

if want georgian; then
  echo "$(ts) [georgian] text, 64k tokenizer and entries-needed sweep from HPLT 3.0"
  SIZES="1" bash "$CODE_DIR/bin/prep_language.sh" kat_Geor || { echo "$(ts) [georgian] FAILED"; exit 1; }
fi

if want train; then
  [ -f "$KA/data/kat_Geor_1gb.txt" ] || { echo "$(ts) missing $KA/data/kat_Geor_1gb.txt (PART=georgian)"; exit 1; }
  for w in $WEIGHTS; do
    M=$D/models/${w}_ka_v$((VOCAB / 1024))k
    if [ -f "$M/tokenizer.model" ]; then echo "$(ts) [train] $w: already done"; continue; fi
    echo "$(ts) [train] $w: writing the mix"
    python -u "$CODE_DIR/scripts/build_flag_mix.py" --out-dir "$D/data" --total-gb "$TOTAL_GB" --reuse --weights "$w" \
      --extra-part "ka=$KA/data/kat_Geor_1gb.txt" --extra-heldout "ka=$KA/data/heldout.jsonl" \
      --assume-share "ka=$KA_SHARE" "${res[@]}" > "logs/flagA2_mix_$w.log" 2>&1 \
      || { echo "$(ts) [train] $w: mix FAILED, see logs/flagA2_mix_$w.log"; exit 1; }
    grep "NOT ENOUGH" "logs/flagA2_mix_$w.log" || true
    echo "$(ts) [train] $w -> $M"
    python -u "$CODE_DIR/scripts/train_spm_ext.py" --repo "$TOKENIZER_REPO" --input "$D/data/mix_$w.txt" \
      --output_dir "$M" --vocab_size "$VOCAB" --required-chars-from "$V2/tokenizer.model" \
      > "logs/flagA2_train_$w.log" 2>&1 || { echo "$(ts) [train] $w FAILED, see logs/flagA2_train_$w.log"; exit 1; }
    tail -n 1 "logs/flagA2_train_$w.log"
    rm -f "$D/data/mix_$w.txt"
  done
fi

if want report; then
  models=()
  for w in $WEIGHTS; do
    M=$D/models/${w}_ka_v$((VOCAB / 1024))k
    lab=$w; [ "$w" = v2 ] && lab="v2 recipe"   # "v2" is taken by the real v2 tokenizer
    [ -f "$M/tokenizer.model" ] && models+=(--model "$lab=$M")
  done
  prox=(); [ -f "$PROXY/tokenizer.model" ] && prox=(--proxy "$PROXY")
  echo "$(ts) [report] ${models[*]}"
  python -u "$CODE_DIR/scripts/fertility_multi.py" --root "$TOKMIX_WORK" --repo "$TOKENIZER_REPO" --cache-dir "$HF_HUB_CACHE" \
    "${prox[@]}" "${models[@]}" --heldout-dir "$D/data/heldout" --out-dir runs/flagA2_report "${fl[@]}" \
    > logs/flagA2_report.log 2>&1 || echo "$(ts) [report] FAILED, see logs/flagA2_report.log"
  grep -h "WARN" logs/flagA2_report.log || true
  # shellcheck disable=SC2046
  tar czf flagA2-results.tar.gz $(ls -d logs/flagA2*.log "$D"/data/stats_*.json runs/flagA2_report/{report.md,fertility_all.csv} \
    "$D"/models/*_ka_v*/train_info.json "$KA"/results 2>/dev/null)
  echo "=== $(ts) finished. Send: $TOKMIX_WORK/flagA2-results.tar.gz ==="
fi
