#!/usr/bin/env bash
# Prepare one new language for the tuner: text from HPLT 3.0, a 64k tokenizer on 1 GB (its characters
# are pinned in every mixed run), truncated copies of it, and the "entries needed" sweep against the
# outside tokenizers. Writes the layout configs/languages.json expects:
#   runs/single/<code>/data/<code>_<n>gb.txt, data/heldout.jsonl
#   runs/single/<code>/models/<code>_1gb_v64k/  (+ _v8k ... _v48k)
#   runs/single/<code>/results/
#
#   bin/prep_language.sh vie_Latn                 # from the work dir
#   SIZES="1 2" bin/prep_language.sh heb_Hebr     # also a 2 GB file, for bigger shares
#
# <code> is the HPLT/FLORES+ code. Settings (environment; also read from local.env in the repo root):
#   TOKENIZER_REPO (required), TOKMIX_WORK (default: current dir), SIZES (GB, default "1"),
#   HPLT (map base URL), HF_MODELS (outside tokenizers), FLORES_DIR. Restartable: done steps are skipped.
set -uo pipefail
L=${1:?usage: prep_language.sh <flores_code, e.g. vie_Latn>}
CODE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
# shellcheck disable=SC1091
[ -f "$CODE_DIR/local.env" ] && source "$CODE_DIR/local.env"
WORK=${TOKMIX_WORK:-$PWD}
: "${TOKENIZER_REPO:?set TOKENIZER_REPO to the OpenEuroLLM tokenizer repo}"
HPLT=${HPLT:-https://data.hplt-project.org/three/sorted}
SIZES=${SIZES:-1}
HF_MODELS=${HF_MODELS:-Qwen/Qwen3-8B openai/gpt-oss-20b google/gemma-3-4b-it}
FLORES_DIR=${FLORES_DIR:-}
S="$CODE_DIR/scripts"
cd "$WORK" || exit 1
mkdir -p logs
# shellcheck disable=SC1091
if [ -z "${VIRTUAL_ENV:-}" ]; then
  for v in "$CODE_DIR/.venv" "$WORK/.venv"; do [ -f "$v/bin/activate" ] && { source "$v/bin/activate"; break; }; done
fi
export HF_HUB_CACHE=${HF_HUB_CACHE:-$WORK/.hf-cache}
export TOKENIZERS_PARALLELISM=false
ts() { date '+%F %T'; }
fl=(); [ -n "$FLORES_DIR" ] && fl=(--flores-dir "$FLORES_DIR")
case " $SIZES " in *" 1 "*) ;; *) SIZES="1 $SIZES" ;; esac   # the 64k tokenizer needs the 1 GB file

D=runs/single/$L
mkdir -p "$D/data" "$D/models" "$D/results"
if [ ! -f "$D/data/.done" ]; then
  echo "$(ts) [$L] text from HPLT ($SIZES GB)"
  # shellcheck disable=SC2086
  if python -u "$S/prepare_data.py" --map-url "$HPLT/$L.map" --out-dir "$D/data" --prefix "$L" \
       --sizes-gb $SIZES > "logs/prep_$L.log" 2>&1; then
    touch "$D/data/.done"
  else
    echo "$(ts) [$L] data FAILED, see logs/prep_$L.log"; exit 1
  fi
fi
M=$D/models/${L}_1gb_v64k
if [ ! -f "$M/.done" ]; then
  echo "$(ts) [$L] 64k tokenizer on 1 GB"
  if python -u "$S/train_spm_ext.py" --repo "$TOKENIZER_REPO" --input "$D/data/${L}_1gb.txt" --output_dir "$M" \
       --vocab_size 65536 > "logs/train_$L.log" 2>&1; then
    touch "$M/.done"
  else
    echo "$(ts) [$L] training FAILED, see logs/train_$L.log"; exit 1
  fi
  python "$S/truncate_spm.py" --model "$M/tokenizer.model" --sizes 8192 12288 16384 24576 32768 49152 \
    --out-pattern "$D/models/${L}_1gb_v{k}k/tokenizer.model" >> "logs/truncate_$L.log"
fi
if [ ! -f "$D/results/.done" ]; then
  echo "$(ts) [$L] entries needed vs outside tokenizers"
  # shellcheck disable=SC2086
  if python -u "$S/eval_lang.py" --models-dir "$D/models" --repo "$TOKENIZER_REPO" --heldout "$D/data/heldout.jsonl" \
       --flores-langs "$L" eng_Latn --out-dir "$D/results" --cache-dir "$HF_HUB_CACHE" \
       --hf-models $HF_MODELS --title "$L" "${fl[@]}" > "logs/eval_$L.log" 2>&1; then
    touch "$D/results/.done"
  else
    echo "$(ts) [$L] eval FAILED (tuning can still run), see logs/eval_$L.log"
  fi
fi
echo "$(ts) [$L] done"
