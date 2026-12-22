#!/usr/bin/env bash
# Vocab-size search: the smallest vocabulary at which a language set meets every limit
# (new languages >= best outside tokenizer; each EU language, code and math within CM_TOL / 0.5% of
# the reference; English within 1%) with English at or above its 40% floor.
#
# Starts at START_VOCAB. If that converges, it steps DOWN by STEP until a size fails (never below
# MIN_VOCAB) and reports the smallest size that converged. If it does not converge, it steps UP by STEP
# until a size converges or MAX_VOCAB is passed. Each size starts from the last round of the previous
# size (the first from INIT_FROM, if given). The special tokens stay the same; only learned merges change.
#
# Run it from the work dir (or set TOKMIX_WORK). Settings (environment; also read from local.env in the
# repo root if it exists):
#   TOKENIZER_REPO  OpenEuroLLM tokenizer repo (required)
#   EU_DATA         EU mix dir with stats.json and parts/ (required; made by build_baby_mix.py)
#   REF_MODEL       EU-only proxy trained on that mix; its characters are always pinned (required)
#   V2              reference model (default $TOKENIZER_REPO/spm_v2_262k)
#   TAG             output name: runs/${TAG}_v<k>k (one per size), runs/${TAG}_found.txt (the winner),
#                   logs/${TAG}_summary.tsv (one line per size)   (default vsearch)
#   LANGS           new-language keys from LANG_CONFIG (default: zh_hans zh_hant ja ko ru hi ar fa vi he)
#   LANG_CONFIG     language registry (default configs/languages.json)
#   START_VOCAB     first size (default 294912 = 288k); STEP (default 8192 = 8k)
#   MIN_VOCAB       smallest size tried when stepping down (default 262144 = v2's size)
#   MAX_VOCAB       largest size tried when stepping up (default 393216 = 384k)
#   INIT_FROM       run dir whose last round seeds the first size (default none)
#   FILES           extra "key=path" data files, space-separated (default none)
#   HANT_FILE       Traditional Chinese text, if not the registry's (default none)
#   TARGETS_JSON    fixed targets for the new languages (default: measured once, by the first size)
#   EU_STATS        shares file of the EU base (default $EU_DATA/stats.json), e.g. $EU_DATA/stats_t0.3.json
#   INIT_NEW_ONLY   1: the first size takes only the new languages' shares from INIT_FROM (another EU base)
#   CM_TOL (0.005), EU_LOWER (1), FLORES_DIR, EXTRA_TUNE (extra tune_mix.py arguments)
set -uo pipefail
CODE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
# shellcheck disable=SC1091
[ -f "$CODE_DIR/local.env" ] && source "$CODE_DIR/local.env"
WORK=${TOKMIX_WORK:-$PWD}
: "${TOKENIZER_REPO:?set TOKENIZER_REPO to the OpenEuroLLM tokenizer repo}"
: "${EU_DATA:?set EU_DATA to the EU mix dir (stats.json + parts/), relative to the work dir}"
: "${REF_MODEL:?set REF_MODEL to the EU-only proxy model dir, relative to the work dir}"
V2=${V2:-$TOKENIZER_REPO/spm_v2_262k}
TAG=${TAG:-vsearch}
LANGS=${LANGS:-zh_hans zh_hant ja ko ru hi ar fa vi he}
LANG_CONFIG=${LANG_CONFIG:-$CODE_DIR/configs/languages.json}
START_VOCAB=${START_VOCAB:-294912}
STEP=${STEP:-8192}
MIN_VOCAB=${MIN_VOCAB:-262144}
MAX_VOCAB=${MAX_VOCAB:-393216}
INIT_FROM=${INIT_FROM:-}
CM_TOL=${CM_TOL:-0.005}
EU_LOWER=${EU_LOWER:-1}   # 1: EU languages give extra share back once they are > 0.5% better than the reference
HANT_FILE=${HANT_FILE:-}
FILES=${FILES:-}
TARGETS_JSON=${TARGETS_JSON:-}
EXTRA_TUNE=${EXTRA_TUNE:-}
EU_STATS=${EU_STATS:-}
INIT_NEW_ONLY=${INIT_NEW_ONLY:-0}
FLORES_DIR=${FLORES_DIR:-}
cd "$WORK" || exit 1
mkdir -p logs runs
# shellcheck disable=SC1091
if [ -z "${VIRTUAL_ENV:-}" ]; then
  for v in "$CODE_DIR/.venv" "$WORK/.venv"; do [ -f "$v/bin/activate" ] && { source "$v/bin/activate"; break; }; done
fi
export HF_HUB_CACHE=${HF_HUB_CACHE:-$WORK/.hf-cache}
export TOKENIZERS_PARALLELISM=false
ts() { date '+%F %T'; }
# run dir for a vocab size: runs/<tag>_v256k, or runs/<tag>_v<size> when the size is not a multiple of 1024
run_dir() { if (( $1 % 1024 == 0 )); then echo "runs/${TAG}_v$(( $1 / 1024 ))k"; else echo "runs/${TAG}_v$1"; fi; }
# field FILE KEY [SUBKEY]: a value from result.json
field() {
  python -c 'import json, sys
d = json.load(open(sys.argv[1]))
for k in sys.argv[2:]:
    d = (d or {}).get(k)
print(d)' "$@" 2>/dev/null
}
fl=(); [ -n "$FLORES_DIR" ] && fl=(--flores-dir "$FLORES_DIR")
file_args=()
for f in $FILES; do file_args+=(--file "$f"); [ -f "${f#*=}" ] || { echo "$(ts) missing ${f#*=}"; exit 1; }; done
[ -n "$HANT_FILE" ] && file_args+=(--hant-file "$HANT_FILE")
for f in "${EU_STATS:-$EU_DATA/stats.json}" "$REF_MODEL/tokenizer.model" "$V2/tokenizer.model"; do
  [ -f "$f" ] || { echo "$(ts) missing $f"; exit 1; }
done

summary=logs/${TAG}_summary.tsv
[ -f "$summary" ] || printf "vocab\tconverged\tstop\trounds\tenglish_share\tout_dir\n" > "$summary"
prev=$INIT_FROM

run_size() {  # vocab -> sets conv, stop, out
  local V=$1
  out=$(run_dir "$V")
  # a size that stopped before its first round (rounds 0) is not a result: run it again
  if [ -f "$out/result.json" ] && [ "$(field "$out/result.json" rounds)" != 0 ]; then
    echo "$(ts) $V: already done ($out)"
  else
    local init=() tj=() eul=() es=()
    # shellcheck disable=SC2207
    [ -n "$prev" ] && init=($(python "$CODE_DIR/scripts/init_args.py" "$prev" --any))
    [ -n "$TARGETS_JSON" ] && tj=(--targets-json "$TARGETS_JSON")
    [ "$EU_LOWER" = 1 ] && eul=(--eu-lower)
    [ -n "$EU_STATS" ] && es=(--eu-stats "$EU_STATS")
    # the first size may start from a run on another EU base: take only its new-language shares
    [ "$INIT_NEW_ONLY" = 1 ] && [ -n "$prev" ] && [ "$prev" = "$INIT_FROM" ] && init+=(--init-only-new)
    echo "=== $(ts) vocab $V ($((V / 1024))k) -> $out ${init[*]} ==="
    # shellcheck disable=SC2086
    python -u "$CODE_DIR/scripts/tune_mix.py" --root "$WORK" --repo "$TOKENIZER_REPO" --cache-dir "$HF_HUB_CACHE" \
      --lang-config "$LANG_CONFIG" --vocab "$V" --out-dir "$out" --eu-data-dir "$EU_DATA" --eu-ref "$V2" \
      --req-base "$REF_MODEL" --eu-eval floresplus --flores-splits devtest dev \
      --langs $LANGS --margin 0 --max-iters 20 --cm-tol "$CM_TOL" "${eul[@]}" "${es[@]}" \
      "${file_args[@]}" "${tj[@]}" "${fl[@]}" "${init[@]}" $EXTRA_TUNE \
      || echo "$(ts) vocab $V: tuning ended with an error"
  fi
  if [ ! -f "$out/result.json" ]; then conv=""; stop="error"; rounds=""; return; fi
  conv=$(field "$out/result.json" converged)
  stop=$(field "$out/result.json" stop)
  rounds=$(field "$out/result.json" rounds)
  local en; en=$(field "$out/result.json" last en_share)
  printf "%s\t%s\t%s\t%s\t%s\t%s\n" "$V" "$conv" "$stop" "$(field "$out/result.json" rounds)" "$en" "$out" >> "$summary"
  echo "$(ts) vocab $V: converged=$conv stop=$stop English share $en"
  # every later size uses the targets the first size measured, so all sizes chase the same numbers
  [ -z "$TARGETS_JSON" ] && [ -f "$out/targets.json" ] && TARGETS_JSON=$out/targets.json
  prev=$out
}

found=""
V=$START_VOCAB
run_size "$V"
if [ "$conv" = "True" ]; then
  found=$V
  # step down until a size fails
  while (( V - STEP >= MIN_VOCAB )); do
    V=$((V - STEP))
    run_size "$V"
    if [ "$conv" = "True" ]; then found=$V; else break; fi
  done
else
  while :; do
    if [ "$rounds" = 0 ]; then   # stopped before training anything: the vocabulary size is not the problem
      echo "$(ts) stopped before the first round ($stop); a bigger vocabulary will not help, see $out/summary.md and the log"
      break
    fi
    case "$stop" in
      en_floor|en_tol|max_iters) ;;   # a bigger vocabulary may help
      stuck) echo "$(ts) shares stuck (out of text: $(field "$out/result.json" out_of_text)): more data needed, not more vocab"; break ;;
      *) echo "$(ts) stopped ($stop); see $out/summary.md"; break ;;
    esac
    (( V + STEP <= MAX_VOCAB )) || break
    V=$((V + STEP))
    run_size "$V"
    if [ "$conv" = "True" ]; then found=$V; break; fi
  done
fi

if [ -n "$found" ]; then
  run_dir "$found" > "runs/${TAG}_found.txt"
  echo "=== $(ts) $TAG: smallest vocabulary that meets every limit: $found ($(run_dir "$found")) ==="
else
  rm -f "runs/${TAG}_found.txt"
  echo "=== $(ts) $TAG: no vocabulary from $MIN_VOCAB to $MAX_VOCAB met every limit; see $summary ==="
fi
cat "$summary"
