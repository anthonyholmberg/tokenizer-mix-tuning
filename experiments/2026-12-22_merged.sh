#!/usr/bin/env bash
# Experiment B on flag bases (22 Dec 2026): the new-language vocab searches of
# experiments/2026-12-21_new_languages.sh, rerun on top of the flag weightings from
# experiments/2026-12-22_flag_temperature.sh.
#
#   EU base   flag text (runs/flag_20gb/data) at BASE = t0.3 or t0.5 (shares in stats_<BASE>.json), with Georgian
#   limits    as before, except the reference: each EU language, English, code and math are compared with the
#             base's own tokenizer without new languages (runs/flag_20gb/models/<BASE>_ka_v256k), not with v2.
#             "Adding the new languages may cost each EU language at most 0.5%."
#   sets      best    v2 + Arabic, Russian                                    from 256k, up only
#             second  + Chinese (Simplified, Traditional), Japanese, Korean,  from 288k, down or up
#                     Hindi, Farsi, Vietnamese, Hebrew
#   start     the new languages' shares (not the EU shares) of the Prelude runs, and the same targets
#
# One base per machine (each training peaks at about 90 GB):
#   dellgb102:  cd <work dir> && tmux new -s m03 'BASE=t0.3 bash <repo>/experiments/2026-12-22_merged.sh 2>&1 | tee -a logs/merged_t0.3.log'
#   dellgb103:  cd <work dir> && tmux new -s m05 'BASE=t0.5 bash <repo>/experiments/2026-12-22_merged.sh 2>&1 | tee -a logs/merged_t0.5.log'
# Each machine ends with a report and merged-<BASE>-results.tar.gz. SETS="best" or "second" runs one set.
# Restartable: finished sizes are skipped.
set -uo pipefail
CODE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
# shellcheck disable=SC1091
[ -f "$CODE_DIR/local.env" ] && source "$CODE_DIR/local.env"
export TOKMIX_WORK=${TOKMIX_WORK:-$PWD}
: "${TOKENIZER_REPO:?set TOKENIZER_REPO to the OpenEuroLLM tokenizer repo}"
: "${BASE:?set BASE=t0.3 or BASE=t0.5}"
export TOKENIZER_REPO
SETS=${SETS:-best second}
D=${FLAG_DIR:-runs/flag_20gb}
BASE_MODEL=${BASE_MODEL:-$D/models/${BASE}_ka_v256k}
INIT_BEST=${INIT_BEST:-runs/new_best_v256k}        # Prelude runs: start shares and targets
INIT_SECOND=${INIT_SECOND:-runs/new_second_v296k}
TARGETS_SECOND=${TARGETS_SECOND:-runs/new_second_v288k/targets.json}
FLORES_DIR=${FLORES_DIR:-}
cd "$TOKMIX_WORK" || exit 1
mkdir -p logs
# shellcheck disable=SC1091
if [ -z "${VIRTUAL_ENV:-}" ]; then
  for v in "$CODE_DIR/.venv" "$TOKMIX_WORK/.venv"; do [ -f "$v/bin/activate" ] && { source "$v/bin/activate"; break; }; done
fi
export HF_HUB_CACHE=${HF_HUB_CACHE:-$TOKMIX_WORK/.hf-cache}
ts() { date '+%F %T'; }
fl=(); [ -n "$FLORES_DIR" ] && fl=(--flores-dir "$FLORES_DIR")
for f in "$D/data/stats_$BASE.json" "$BASE_MODEL/tokenizer.model" "$D/data/parts/ka.txt" \
         "$INIT_BEST/iterations.csv" "$INIT_BEST/targets.json"; do
  [ -f "$f" ] || { echo "$(ts) missing $f"; exit 1; }
done

# shared by both sets: the flag base, compared with its own tokenizer
export EU_DATA=$D/data EU_STATS=$D/data/stats_$BASE.json V2=$BASE_MODEL REF_MODEL=$BASE_MODEL \
       LANG_CONFIG=$CODE_DIR/configs/languages_tok-zh.json HANT_FILE=runs/hant/data_big/zhhant_0.5gb.txt \
       INIT_NEW_ONLY=1 FLORES_DIR
export STEP=${STEP:-8192} MAX_VOCAB=${MAX_VOCAB:-393216}

for set in $SETS; do
  case $set in
    best)
      echo "$(ts) [$BASE best] v2 + Arabic, Russian on the $BASE base: from 256k, up only"
      TAG=m_${BASE}_best LANGS="ar ru" START_VOCAB=${START_BEST:-262144} MIN_VOCAB=${MIN_BEST:-262144} FILES="" \
        INIT_FROM=$INIT_BEST TARGETS_JSON=$INIT_BEST/targets.json \
        bash "$CODE_DIR/bin/run_vocab_search.sh" || echo "$(ts) [$BASE best] search ended with an error" ;;
    second)
      [ -f "$TARGETS_SECOND" ] || { echo "$(ts) missing $TARGETS_SECOND"; continue; }
      echo "$(ts) [$BASE second] nine new languages on the $BASE base: from 288k"
      TAG=m_${BASE}_second LANGS="zh_hans zh_hant ja ko ru hi ar fa vi he" \
        START_VOCAB=${START_SECOND:-294912} MIN_VOCAB=${MIN_SECOND:-262144} INIT_FROM=$INIT_SECOND TARGETS_JSON=$TARGETS_SECOND \
        FILES="hi=runs/single/hin_Deva/data_big/hin_Deva_3gb.txt vi=runs/single/vie_Latn/data/vie_Latn_2gb.txt he=runs/single/heb_Hebr/data/heb_Hebr_2gb.txt" \
        bash "$CODE_DIR/bin/run_vocab_search.sh" || echo "$(ts) [$BASE second] search ended with an error" ;;
    *) echo "$(ts) unknown set $set (best, second)" ;;
  esac
done

# report: v2, the base without new languages, and the winner of each set
models=(--model "$BASE base=$BASE_MODEL")
for set in best second; do
  [ -f "runs/m_${BASE}_${set}_found.txt" ] && models+=(--tuned "$BASE $set=$(cat "runs/m_${BASE}_${set}_found.txt")")
done
echo "$(ts) [$BASE report] ${models[*]}"
python -u "$CODE_DIR/scripts/fertility_multi.py" --root "$TOKMIX_WORK" --repo "$TOKENIZER_REPO" --cache-dir "$HF_HUB_CACHE" \
  "${models[@]}" --heldout-dir "$D/data/heldout" --out-dir "runs/merged_${BASE}_report" "${fl[@]}" \
  > "logs/merged_${BASE}_report.log" 2>&1 || echo "$(ts) [$BASE report] FAILED, see logs/merged_${BASE}_report.log"
grep -h "WARN" "logs/merged_${BASE}_report.log" || true
# shellcheck disable=SC2046
tar czf "merged-${BASE}-results.tar.gz" $(ls -d "logs/merged_${BASE}"*.log logs/m_"${BASE}"_*_summary.tsv \
  runs/m_"${BASE}"_*_v*k/{summary.md,iterations.csv,result.json,targets.json} runs/m_"${BASE}"_*_found.txt \
  "runs/merged_${BASE}_report"/{report.md,fertility_all.csv} 2>/dev/null)
echo "=== $(ts) $BASE finished. Send: $TOKMIX_WORK/merged-${BASE}-results.tar.gz ==="
