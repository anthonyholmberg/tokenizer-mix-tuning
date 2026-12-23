# tokenizer-mix-tuning

Tools for choosing the **training text mix** (and, if needed, the **vocabulary size**) of OpenEuroLLM's next
tokenizer: one that adds new languages, such as Arabic and Russian, to the v2 tokenizer without making the
EU languages, English, code or math worse.

A tokenizer learns its vocabulary from a sample of text, and languages that make up more of that sample
get more entries. These scripts search for the sample mix that meets a set of per-language limits:
train a full tokenizer, measure every language, move text towards the languages that miss their limit,
and repeat.

- **Results so far:** [docs/language-mix-experiments-2026-12.pdf](docs/language-mix-experiments-2026-12.pdf)
  (summary below)
- **The experiments, step by step:** [experiments/README.md](experiments/README.md)

## Results so far (December 2026)

- **Arabic + Russian fit in v2's size** (262,144 entries) on every base tried, at about 0.3% cost to the
  EU languages.
- **All nine new languages** (Arabic, Russian, Chinese, Japanese, Korean, Hindi, Farsi, Vietnamese, Hebrew)
  need 296k–336k entries, depending on the base mix and the 40% English floor.
- **Weighting the EU languages like the next model's data** (`flag`) saves 3–5% of tokens on the text the
  model reads, but makes the smallest languages 10–33% worse. In-between weightings (t0.3, t0.5) keep most
  of the gain at a lower cost.
- **Georgian** improves on v2 with HPLT text, at very little vocabulary.

Open decisions are listed in the PDF (section 8).

## How it works

```
 text mix (shares) ──► train tokenizer ──► measure every language ──► adjust shares ──┐
        ▲                                                                              │
        └──────────────────────────────── until every limit is met ◄──────────────────┘
```

- **The tuning loop** (`scripts/tune_mix.py`) runs this cycle at one vocabulary size. English gets
  whatever share is left.
- **The vocab search** (`bin/run_vocab_search.sh`) runs the loop at several sizes, in steps of 8,192, and
  reports the smallest size where everything passes.
- **Every tokenizer** uses v2's recipe (SentencePiece BPE, byte fallback, digits split, the same fixed
  entries) and keeps v2's characters. Only the mix changes.

### The limits

Measured in characters per token on FLORES+ (devtest + dev):

| Who | Limit | Compared with |
|---|---|---|
| Each new language | At least as good as the best of Qwen3-8B, gemma-3-4b-it, gpt-oss-20b | outside tokenizers |
| Each EU language (not the average) | At most 0.5% worse | the reference (`V2`): v2, or a base tokenizer without new languages |
| English | At most 1% worse, and at least 40% of the training text | the reference |
| Code (Python), math (MATH + GSM8K) | At most 0.5% worse | the reference |

## Requirements

- **Python** 3.10+ and `pip install -r requirements.txt`.
- **The OpenEuroLLM tokenizer repo** (private), with v2's training recipe (`spm/train_spm_tok.py`), its
  eval sets (`spm/v2_eval_suite.jsonl`, `spm/eu_lang_val.jsonl`) and the v2 model (`spm_v2_262k/`).
- **FLORES+ access**: the dataset [`openlanguagedata/flores_plus`](https://huggingface.co/datasets/openlanguagedata/flores_plus)
  is gated. Accept its terms, run `hf auth login`, and check with `hf auth whoami`. Or use a local copy
  (`FLORES_DIR`).
- **Memory**: a 256k tokenizer on 20 GB of text needs about 90 GB of RAM. Run one training per machine.

## Setup

```bash
git clone https://github.com/anthonyholmberg/tokenizer-mix-tuning
cd tokenizer-mix-tuning
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp local.env.example local.env       # then set your paths in local.env
```

**Code and data are kept apart.** Everything the scripts read and write (text, models, `runs/`, `logs/`)
lives in a **work dir** that you choose. All relative paths in commands and configs are relative to it.

| Setting (`local.env` or environment) | What |
|---|---|
| `TOKENIZER_REPO` | Checkout of the OpenEuroLLM tokenizer repo (required) |
| `TOKMIX_WORK` | Work dir (default: the directory you run from) |
| `HF_HUB_CACHE` | Hugging Face cache (default: `$TOKMIX_WORK/.hf-cache`) |
| `FLORES_DIR` | Local FLORES+ copy, laid out as `<split>/<code>.jsonl` (optional) |

The shell scripts read `local.env` themselves. For the Python scripts, run `source local.env` first, or
pass `--repo`, `--root` and `--flores-dir`.

## Usage

Run from the work dir with the venv active; `<repo>` is this repo. The `experiments/` scripts run complete
experiments end to end and are the best worked examples. The steps below are what they do.

### 1. Prepare each new language

Text from HPLT 3.0, a 64k tokenizer on it (its characters are kept in every mix), and a sweep of how many
vocabulary entries the language needs to match the outside tokenizers:

```bash
bash <repo>/bin/prep_language.sh arb_Arab
SIZES="1 2" bash <repo>/bin/prep_language.sh vie_Latn    # also a 2 GB file, for a bigger share
```

Georgian (`kat_Geor`) is prepared the same way. The base mix below needs it, because `flag` has no
Georgian.

### 2. Build the base mix

The base is the English / EU-language / code / math part of the text, before new languages are added.
`build_flag_mix.py` streams it from the `flag` cycle's release files (the 32B model's data) and weights it
like `flag`'s training plan:

```bash
python <repo>/scripts/build_flag_mix.py --out-dir runs/flag_20gb/data --dry-run      # show the plan only
python <repo>/scripts/build_flag_mix.py --out-dir runs/flag_20gb/data --total-gb 20 --cm-extra 1.5 \
  --weights t0.3 --extra-part ka=runs/single/kat_Geor/data/kat_Geor_1gb.txt \
  --extra-heldout ka=runs/single/kat_Geor/data/heldout.jsonl --assume-share ka=0.001
```

`--weights` sets how the EU share is divided:

| Value | Split |
|---|---|
| `t0` | Equal for every EU language |
| `t0.3`, `t0.5`, … | In between: each language in proportion to (flag share)^A |
| `flag` (= `t1`) | Proportional to `flag`'s data |
| `v2` | v2's own recipe: 70% English, 7% code, 5% math, 18% EU languages split equally |

Several values can be given at once (`--weights t0.3,t0.5`). `--reuse` writes more mixes later from the
text already downloaded.

Then train the base tokenizer. It's the reference for step 3:

```bash
python <repo>/scripts/train_spm_ext.py --input runs/flag_20gb/data/mix_t0.3.txt \
  --output_dir runs/flag_20gb/models/t0.3_ka_v256k --vocab_size 262144 \
  --required-chars-from "$TOKENIZER_REPO/spm_v2_262k/tokenizer.model"
```

`build_baby_mix.py` builds the older base from Prelude's `baby` data at v2's recipe, the base used in the
first experiment.

### 3. Search for the vocabulary size

```bash
EU_DATA=runs/flag_20gb/data EU_STATS=runs/flag_20gb/data/stats_t0.3.json \
V2=runs/flag_20gb/models/t0.3_ka_v256k REF_MODEL=runs/flag_20gb/models/t0.3_ka_v256k \
TAG=ar_ru LANGS="ar ru" START_VOCAB=262144 MIN_VOCAB=262144 \
  bash <repo>/bin/run_vocab_search.sh 2>&1 | tee -a logs/ar_ru.log
```

- **Direction:** a size that passes steps down until one fails; a size that fails steps up until one
  passes.
- **Settings:** all of them are listed at the top of `bin/run_vocab_search.sh`.
- **Restarting:** run the same command again; sizes with a result are skipped.
- **One size only:** run `scripts/tune_mix.py` directly (`--help` lists its options).

### 4. Report

Fertility (tokens per word) against v1 and v2 on FLORES-200, FLORES+, held-out text, Wikipedia, code, math,
chat and PDFs:

```bash
python <repo>/scripts/fertility_multi.py --model "t0.3 base=runs/flag_20gb/models/t0.3_ka_v256k" \
  --tuned "ar_ru=$(cat runs/ar_ru_found.txt)" --heldout-dir runs/flag_20gb/data/heldout --out-dir runs/report
```

## Outputs

| Path | What |
|---|---|
| `runs/<tag>_v<k>k/summary.md` | Shares and results per round, as a table |
| `runs/<tag>_v<k>k/iterations.csv` | The same, every number |
| `runs/<tag>_v<k>k/result.json` | Converged or not, and why it stopped |
| `runs/<tag>_v<k>k/models/iter_NN/` | The tokenizer of each round |
| `runs/<tag>_found.txt` | The smallest size that met every limit |
| `logs/<tag>_summary.tsv` | One line per size tried |
| `<out-dir>/report.md`, `fertility_all.csv` | Fertility report |

## Adding a language

1. Add it to `configs/languages.json`: a key, its FLORES+ code and a starting share.
2. Run `bin/prep_language.sh <code>`.
3. Pass the key in `LANGS`.

If your files are elsewhere, give `text` and `pin_model` paths in the entry (see
`configs/languages_tok-zh.json`, the layout of the GB10 work dir), or override one file with
`FILES="key=path"`.

## Good to know

- **FLORES+ access.** An expired Hugging Face login once made FLORES+ fail silently. The scripts now stop
  or warn.
- **Out of text.** A language's file limits its share (1 GB = 5% of a 20 GB mix). The search then stops with
  `stuck`. Prepare a bigger file (`SIZES`) and pass it with `FILES`.
- **Long lines.** SentencePiece silently drops lines over 4,192 bytes, so the data prep splits them.
- **Held-out text** is training-like and favours our own tokenizers; FLORES+ is the fair comparison.
- **`tune_mix.py` defaults** (`--margin 0.02`, `--eu-eval suite`, `--max-iters 12`) predate the current
  recipe. `bin/run_vocab_search.sh` passes the current settings explicitly.
- **Refreshing the `flag` inputs.** `scripts/resources/flag/` holds a copy of `flag`'s training plan, counts
  and file list from
  [OpenEuroLLM/training-data-collection](https://github.com/OpenEuroLLM/training-data-collection). Refresh
  it with `python tools/update_flag_resources.py <checkout of that repo>`.

## Layout

```
bin/            run_vocab_search.sh (vocab search), prep_language.sh (new language from HPLT)
scripts/        tune_mix.py           the tuning loop
                build_flag_mix.py     base mix from flag data (flag, tA or v2 weights)
                build_baby_mix.py     base mix from Prelude data (v2 recipe)
                prepare_data.py       HPLT text for one language
                train_spm_ext.py      training with v2's recipe and kept characters
                fertility_multi.py    fertility report
                eval_lang.py          entries-needed sweep; token counting
                init_args.py, truncate_spm.py, langmap.py, common.py   helpers
                resources/            flag plan and file lists, Prelude file list
configs/        languages.json (new languages), languages_tok-zh.json (GB10 work-dir layout)
experiments/    one script per experiment, with a README
tools/          update_flag_resources.py
docs/           results report
```
