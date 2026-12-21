#!/usr/bin/env bash
# The two experiments for the changed language list (21 Dec 2026), kept as a record and as an example.
#   best    v2 + Arabic, Russian                       (searched from 256k = v2's size, up only)
#   second  v2 + Arabic, Russian, Chinese (Simplified + Traditional), Japanese, Korean, Hindi,
#           Farsi, Vietnamese, Hebrew                   (searched from 288k, 8k steps, down or up)
# Limits: new languages >= best outside tokenizer (FLORES+), each EU language, code and math within 0.5%
# of v2, English within 1% of v2 with a 40% floor; 20 GB corpus with extra code/math text
# (runs/eub_20gb_cm); EU languages give back extra share they don't need.
#
# Expects the tok-zh work dir layout (configs/languages_tok-zh.json) and these inputs in it, made by
# earlier steps: runs/eub_20gb_cm/data (build_baby_mix.py --cm-extra), runs/eub_20gb/models/eu_baby_v256k
# (EU-only proxy), runs/single/hin_Deva/data_big/hin_Deva_3gb.txt, runs/hant/data_big/zhhant_0.5gb.txt,
# runs/vsearch2_v288k (warm start).
#
#   cd <work dir> && tmux new -s new 'bash <repo>/experiments/2026-12-21_new_languages.sh 2>&1 | tee -a logs/new.log'
# PART=prep|best|second|report runs one part (default all, in that order). To use two machines:
#   PART=prep first, then PART=best on one machine and PART=second on another, then PART=report.
# Restartable: finished parts are skipped.
set -uo pipefail
CODE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
# shellcheck disable=SC1091
[ -f "$CODE_DIR/local.env" ] && source "$CODE_DIR/local.env"
export TOKMIX_WORK=${TOKMIX_WORK:-$PWD}
: "${TOKENIZER_REPO:?set TOKENIZER_REPO to the OpenEuroLLM tokenizer repo}"
export TOKENIZER_REPO
PART=${PART:-all}
STEP=${STEP:-8192}
FLORES_DIR=${FLORES_DIR:-}
B=runs/eub_20gb
# settings shared by both searches
export EU_DATA=runs/eub_20gb_cm/data REF_MODEL=$B/models/eu_baby_v256k \
       LANG_CONFIG=$CODE_DIR/configs/languages_tok-zh.json HANT_FILE=runs/hant/data_big/zhhant_0.5gb.txt \
       STEP FLORES_DIR
cd "$TOKMIX_WORK" || exit 1
mkdir -p logs
# shellcheck disable=SC1091
if [ -z "${VIRTUAL_ENV:-}" ]; then
  for v in "$CODE_DIR/.venv" "$TOKMIX_WORK/.venv"; do [ -f "$v/bin/activate" ] && { source "$v/bin/activate"; break; }; done
fi
export HF_HUB_CACHE=${HF_HUB_CACHE:-$TOKMIX_WORK/.hf-cache}
ts() { date '+%F %T'; }
fl=(); [ -n "$FLORES_DIR" ] && fl=(--flores-dir "$FLORES_DIR")
want() { [ "$PART" = all ] || [ "$PART" = "$1" ]; }
for f in $EU_DATA/stats.json $REF_MODEL/tokenizer.model \
         runs/single/hin_Deva/data_big/hin_Deva_3gb.txt $HANT_FILE; do
  [ -f "$f" ] || { echo "$(ts) missing $f (made by earlier steps)"; exit 1; }
done

# ---------------------------------------------------------------- prep: Vietnamese, Hebrew
if want prep; then
  for L in vie_Latn heb_Hebr; do
    SIZES="1 2" bash "$CODE_DIR/bin/prep_language.sh" "$L" || exit 1
  done
fi

# ---------------------------------------------------------------- best: v2 + Arabic, Russian
if want best; then
  echo "$(ts) [best] v2 + Arabic, Russian: from 256k, up in $STEP steps if needed"
  TAG=new_best LANGS="ar ru" START_VOCAB=262144 MIN_VOCAB=262144 FILES="" \
    bash "$CODE_DIR/bin/run_vocab_search.sh" || echo "$(ts) [best] search ended with an error"
fi

# ---------------------------------------------------------------- second: nine languages
if want second; then
  echo "$(ts) [second] nine new languages: from 288k, $STEP steps"
  TAG=new_second LANGS="zh_hans zh_hant ja ko ru hi ar fa vi he" START_VOCAB=294912 \
    INIT_FROM=runs/vsearch2_v288k \
    FILES="hi=runs/single/hin_Deva/data_big/hin_Deva_3gb.txt vi=runs/single/vie_Latn/data/vie_Latn_2gb.txt he=runs/single/heb_Hebr/data/heb_Hebr_2gb.txt" \
    bash "$CODE_DIR/bin/run_vocab_search.sh" || echo "$(ts) [second] search ended with an error"
fi

# ---------------------------------------------------------------- report
if want report; then
  tuned=()
  for t in new_best new_second; do
    if [ -f "runs/${t}_found.txt" ]; then d=$(cat "runs/${t}_found.txt")
    else d=$(find runs -maxdepth 1 -type d -name "${t}_v*k" | sort -V | tail -n 1); fi
    [ -n "$d" ] && tuned+=(--tuned "${t#new_} ${d##*_}=$d")
  done
  echo "$(ts) [report] ${tuned[*]}"
  python -u "$CODE_DIR/scripts/fertility_multi.py" --root "$TOKMIX_WORK" --repo "$TOKENIZER_REPO" \
    --cache-dir "$HF_HUB_CACHE" --proxy "$REF_MODEL" --heldout-dir $B/data/heldout "${tuned[@]}" \
    --out-dir runs/new_report "${fl[@]}" > logs/new_report.log 2>&1 || echo "$(ts) [report] FAILED, see logs/new_report.log"
  grep -h "WARN" logs/new_report.log || true
  # shellcheck disable=SC2046
  tar czf new-results.tar.gz $(ls -d logs/new.log logs/new_best_summary.tsv logs/new_second_summary.tsv \
    runs/new_best_v*/{summary.md,iterations.csv,result.json,targets.json} \
    runs/new_second_v*/{summary.md,iterations.csv,result.json,targets.json} runs/new_*_found.txt \
    runs/single/{vie_Latn,heb_Hebr}/results runs/new_report/{report.md,fertility_all.csv} 2>/dev/null)
  echo "=== $(ts) finished. Send: $TOKMIX_WORK/new-results.tar.gz ==="
fi
