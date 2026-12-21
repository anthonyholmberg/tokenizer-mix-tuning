# tokenizer-mix-tuning

Finds the training-data language mix (and, if needed, the vocabulary size) for a SentencePiece BPE
tokenizer that adds new languages to OpenEuroLLM's v2 tokenizer without making the EU languages,
English, code or math worse.

The idea: train a full tokenizer from a mix, measure every language, move share of the training text
towards languages that miss their target and away from those that overshoot, and repeat until one
training run meets every limit. English gets whatever share is left, with a floor.

> **Status: incomplete.** The scripts import helper modules that are not in this repo yet:
> `eval_lang.py`, `langmap.py`, `train_spm_ext.py`, `fertility_compare.py`, `prepare_data.py`,
> `truncate_spm.py` and `build_baby_mix.py`. Nothing runs until they are added to `scripts/`.

## What it checks

Characters per token on FLORES+ (devtest + dev), compared with a reference tokenizer (default v2):

| Who | Limit (as used by `bin/run_vocab_search.sh`) |
|---|---|
| Each new language | ≥ best of Qwen3-8B, gemma-3-4b-it, gpt-oss-20b; up to +3% before its share is lowered |
| Each EU language | ≥ 0.995 × reference (per language, not the average) |
| English | ≥ 0.99 × reference, and ≥ 40% of the training text |
| Code (Python), math (MATH + GSM8K) | ≥ 0.995 × reference |

## Requirements

- Python 3.9+ and `pip install -r requirements.txt`
- The OpenEuroLLM tokenizer repo (`TOKENIZER_REPO`): `spm/train_spm_tok.py` (the v2 training recipe),
  `spm/v2_eval_suite.jsonl`, `spm/eu_lang_val.jsonl` and the v2 model in `spm_v2_262k/`
- A Hugging Face login with access to the gated
  [`openlanguagedata/flores_plus`](https://huggingface.co/datasets/openlanguagedata/flores_plus)
  (`hf auth login`; check with `hf auth whoami`), or a local copy (`FLORES_DIR`)
- Memory: a 256k tokenizer on 20 GB of text peaks at about 84 GB of RAM. Run one training per machine.

## Setup

```bash
git clone <this repo> tokenizer-mix-tuning && cd tokenizer-mix-tuning
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp local.env.example local.env      # set TOKENIZER_REPO and TOKMIX_WORK
```

Code and data are kept apart. Everything the scripts read and write (text, models, `runs/`, `logs/`)
lives in a **work dir** (`TOKMIX_WORK`, default: the directory you run from). All relative paths in
commands and configs are relative to it.

## Usage

Run from the work dir with the venv active. `<repo>` is this repo.

**1. EU mix and proxy.** Build the EU corpus (English, EU languages, code, math) with
`build_baby_mix.py`. It writes `<dir>/stats.json` (total bytes, share per source) and `<dir>/parts/<key>.txt`.
Then train an EU-only tokenizer on it with `train_spm_ext.py`. Its characters are always pinned.

**2. Each new language.** Text from HPLT 3.0, a 64k tokenizer whose characters get pinned, and a sweep
of how many entries the language needs:

```bash
bash <repo>/bin/prep_language.sh arb_Arab
SIZES="1 2" bash <repo>/bin/prep_language.sh vie_Latn    # also a 2 GB file, if it needs a bigger share
```

**3. Vocab search.** Finds the smallest vocabulary at which the languages meet every limit. A size that
passes steps down until one fails. A size that fails steps up until one passes:

```bash
EU_DATA=runs/eu/data REF_MODEL=runs/eu/models/eu_v256k \
TAG=ar_ru LANGS="ar ru" START_VOCAB=262144 MIN_VOCAB=262144 \
  bash <repo>/bin/run_vocab_search.sh 2>&1 | tee -a logs/ar_ru.log
```

All settings are listed at the top of `bin/run_vocab_search.sh`. Restarting the same command skips
sizes that already have a `result.json`. To tune one size only, call `scripts/tune_mix.py` directly
(`--help` lists the options).

**4. Report.** Fertility (tokens per word) against v1 and v2 on FLORES-200, FLORES+, held-out text,
Wikipedia, code, math, chat and PDFs:

```bash
python <repo>/scripts/fertility_multi.py --proxy runs/eu/models/eu_v256k \
  --tuned "ar_ru=$(cat runs/ar_ru_found.txt)" --out-dir runs/report
```

`experiments/2026-12-21_new_languages.sh` runs all four parts for the two December 2026 experiments
and is a full worked example.

## Outputs

| Path | What |
|---|---|
| `runs/<tag>_v<k>k/summary.md` | Shares and results per round, as a table |
| `runs/<tag>_v<k>k/iterations.csv` | The same, every number |
| `runs/<tag>_v<k>k/result.json` | Converged or not, why it stopped (`converged`, `en_floor`, `en_tol`, `max_iters`, `stuck`, `train_failed`) |
| `runs/<tag>_v<k>k/targets.json` | Target per new language |
| `runs/<tag>_v<k>k/models/iter_NN/` | The tokenizer trained in each round |
| `runs/<tag>_found.txt` | Run dir of the smallest size that met every limit |
| `logs/<tag>_summary.tsv` | One line per size tried |
| `<out-dir>/report.md`, `fertility_all.csv` | Fertility report |

## Adding a language

Add an entry to `configs/languages.json` (key, FLORES+ code, starting share), run
`bin/prep_language.sh <code>`, and pass the key in `LANGS`. If your files are elsewhere, give `text` and
`pin_model` paths in the entry (see `configs/languages_tok-zh.json`) or override one file with
`FILES="key=path"`.

## Good to know

- **FLORES+ access.** An expired Hugging Face login once made FLORES+ fail silently. `tune_mix.py` now
  stops instead, and `fertility_multi.py` warns.
- **Out of text.** A language's file caps its share (1 GB = 5% of a 20 GB mix). The loop logs
  "out of text" and the search stops with `stuck`. Prepare a bigger file (`SIZES`) and pass it with `FILES`.
- **Long lines.** SentencePiece silently drops lines over 4,192 bytes. The data prep splits them.
- **Held-out text** is training-like text, so it favours our own tokenizers. FLORES+ is the fair comparison.
- **`tune_mix.py` defaults** (`--margin 0.02`, `--eu-eval suite`, `--max-iters 12`) are older than the
  recipe above. `bin/run_vocab_search.sh` passes the current settings explicitly.

## Layout

```
bin/            run_vocab_search.sh, prep_language.sh
scripts/        tune_mix.py (the loop), init_args.py, fertility_multi.py, common.py
configs/        languages.json (new-language registry), languages_tok-zh.json (GB10 work-dir layout)
experiments/    dated run scripts, kept as a record
local.env       your paths (git-ignored; copy from local.env.example)
```
