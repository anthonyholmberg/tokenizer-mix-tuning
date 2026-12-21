#!/usr/bin/env python3
"""Evaluate single-language tokenizer sweeps on FLORES+ devtest and held-out HPLT text.

Answers "how many vocabulary entries does this language need to match the outside tokenizers?".
Any model dir named <label>_v<k>k is "ours"; the tables have one row per label and one column per size.
Also provides the SpmTok / HfTok token counters used by tune_mix.py.

Tokenizers evaluated:
  * ours:      <models-dir>/<label>_v<k>k/tokenizer.model   (raw SentencePiece)
  * sanity:    <models-dir>/direct_*/tokenizer.model
  * v2:        <repo>/spm_v2_262k, <repo>/spm_v2_128k             (raw SentencePiece)
  * HF refs:   --hf-models (skipped with a note if they fail to load, e.g. gated)

Eval sets:
  flores_<lang>  FLORES+ devtest sentences (cmn_Hans, cmn_Hant, eng_Latn)
  hplt_heldout   held-out HPLT documents of the language, split into paragraphs (one
                 paragraph per line is also how training text is presented, so
                 newlines are not counted against any tokenizer)

Metrics per (tokenizer, eval set):
  tokens_per_unit    tokens per sentence/paragraph
  chars_per_token    Unicode characters per token (higher = better compression)
  bytes_per_token    UTF-8 bytes per token
  byte_fallback_frac share of tokens that are <0xNN> byte pieces (blank for
                     byte-level BPE tokenizers, where it is not defined)
  parity_vs_en_v2    tokens for this FLORES set / tokens v2-256k needs for the
                     same sentences in English (FLORES is parallel)

Token counts include every token the tokenizer emits for the text, byte
pieces included, and exclude BOS/EOS.
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import sentencepiece as spm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import flores_dir_default, require_repo, tokenizer_repo_default  # noqa: E402
from truncate_spm import load as load_proto, stats as proto_stats  # noqa: E402

BYTE_PIECE = re.compile(r"^<0x[0-9A-Fa-f]{2}>$")
OURS = re.compile(r"^(?P<label>.+)_v(?P<k>[\d.]+)k$")


def log(msg):
    print(msg, flush=True)


# ---------------------------------------------------------------- data
def load_flores(lang, flores_dir, cache_dir):
    if flores_dir:
        path = Path(flores_dir) / "devtest" / f"{lang}.jsonl"
    else:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download("openlanguagedata/flores_plus", f"devtest/{lang}.jsonl",
                               repo_type="dataset", cache_dir=cache_dir)
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line)["text"])
    return out


def load_heldout(path):
    paras = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            for p in json.loads(line)["text"].split("\n"):
                p = p.rstrip("\r")
                if p.strip():
                    paras.append(p)
    return paras


# ---------------------------------------------------------------- tokenizers
class SpmTok:
    def __init__(self, path):
        self.sp = spm.SentencePieceProcessor(model_file=str(path))
        self.is_byte = [self.sp.IsByte(i) for i in range(self.sp.GetPieceSize())]
        self.unk = self.sp.unk_id()
        self.has_bytes = any(self.is_byte)

    def count(self, texts):
        tok = byt = unk = 0
        for ids in self.sp.encode(texts, out_type=int, num_threads=8):
            tok += len(ids)
            byt += sum(1 for i in ids if self.is_byte[i])
            unk += sum(1 for i in ids if i == self.unk)
        return tok, byt, unk


class HfTok:
    def __init__(self, name, cache_dir):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(name, cache_dir=cache_dir)
        vocab = self.tok.get_vocab()
        self.byte_ids = {i for t, i in vocab.items() if BYTE_PIECE.match(t)}
        self.has_bytes = len(self.byte_ids) >= 256
        self.unk = self.tok.unk_token_id

    def count(self, texts):
        tok = byt = unk = 0
        for i in range(0, len(texts), 512):
            enc = self.tok(texts[i:i + 512], add_special_tokens=False)["input_ids"]
            for ids in enc:
                tok += len(ids)
                if self.has_bytes:
                    byt += sum(1 for x in ids if x in self.byte_ids)
                if self.unk is not None:
                    unk += sum(1 for x in ids if x == self.unk)
        return tok, byt, unk


def collect_tokenizers(models_dir, repo, hf_models, cache_dir):
    toks = []  # (name, family, data_gb, vocab, tokenizer_obj, model_stats)
    for d in sorted(Path(models_dir).iterdir()):
        mp = d / "tokenizer.model"
        if not mp.is_file():
            continue
        m = OURS.match(d.name)
        st = proto_stats(load_proto(mp))
        if d.name.startswith("direct_"):
            toks.append((d.name, "sanity", None, st["vocab"], SpmTok(mp), st))
        elif m:
            toks.append((d.name, "ours", m["label"], st["vocab"], SpmTok(mp), st))
    for sub in ("spm_v2_262k", "spm_v2_128k"):
        mp = Path(repo) / sub / "tokenizer.model"
        if mp.is_file():
            toks.append((f"oellm_{sub}", "baseline", None, None, SpmTok(mp), None))
        else:
            log(f"[skip] {mp} not found")
    for name in hf_models:
        try:
            t = HfTok(name, cache_dir)
            toks.append((name, "baseline", None, len(t.tok), t, None))
            log(f"[ok] loaded {name}")
        except Exception as e:  # gated, offline, etc.
            log(f"[skip] {name}: {type(e).__name__}: {str(e)[:200]}")
    return toks


# ---------------------------------------------------------------- reporting
def _runkey(label):
    nums = re.findall(r"[\d.]+", str(label))
    try:
        return (str(label).split("_")[0], float(nums[-1].strip(".")) if nums else 0.0, str(label))
    except ValueError:
        return (str(label), 0.0, str(label))


def table(rows, set_name, metric, fmt="{:.3f}"):
    ours = [r for r in rows if r["family"] == "ours" and r["eval_set"] == set_name]
    if not ours:
        return f"(no rows for {set_name})\n"
    gbs = sorted({r["run"] for r in ours}, key=_runkey)
    vocabs = sorted({r["vocab"] for r in ours})
    cell = {(r["run"], r["vocab"]): r[metric] for r in ours}
    lines = [f"**{metric}** on `{set_name}` (rows: run, cols: vocab)", "",
             "| run | " + " | ".join(f"{v // 1024}k" if v % 1024 == 0 else str(v) for v in vocabs) + " |",
             "|---" * (len(vocabs) + 1) + "|"]
    for g in gbs:
        vals = []
        for v in vocabs:
            x = cell.get((g, v))
            vals.append("" if x in (None, "") else fmt.format(x))
        lines.append(f"| {g} | " + " | ".join(vals) + " |")
    base = [r for r in rows if r["family"] == "baseline" and r["eval_set"] == set_name]
    if base:
        lines += ["", "| baseline | " + metric + " |", "|---|---|"]
        for r in base:
            x = r[metric]
            lines.append(f"| {r['tokenizer']} | {'' if x in (None, '') else fmt.format(x)} |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--repo", default=tokenizer_repo_default(), help="tokenizer repo, for the v2 models (env TOKENIZER_REPO)")
    ap.add_argument("--heldout", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--flores-langs", nargs="+", required=True, help="FLORES+ codes, e.g. vie_Latn eng_Latn")
    ap.add_argument("--flores-dir", default=flores_dir_default(),
                    help="local FLORES+ copy (devtest/<lang>.jsonl; env FLORES_DIR); default: download")
    ap.add_argument("--hf-models", nargs="*", default=["Qwen/Qwen3-8B", "openai/gpt-oss-20b", "google/gemma-3-4b-it"])
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--title", default="")
    args = ap.parse_args()
    args.repo = str(require_repo(args.repo))

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    sets = {}
    for lang in args.flores_langs:
        try:
            sets[f"flores_{lang}"] = load_flores(lang, args.flores_dir, args.cache_dir)
        except Exception as e:
            log(f"[skip] FLORES+ {lang}: {type(e).__name__}: {e}")
    if Path(args.heldout).is_file():
        sets["hplt_heldout"] = load_heldout(args.heldout)
    for k in [k for k, v in sets.items() if not v]:
        log(f"[skip] eval set {k} is empty")
        del sets[k]
    for k, v in sets.items():
        log(f"eval set {k}: {len(v)} units, {sum(len(x) for x in v)} chars")

    toks = collect_tokenizers(args.models_dir, args.repo, args.hf_models, args.cache_dir)
    log(f"{len(toks)} tokenizers")

    en_ref = None
    if "flores_eng_Latn" in sets:
        for name, fam, _, _, t, _ in toks:
            if name == "oellm_spm_v2_262k":
                en_ref = t.count(sets["flores_eng_Latn"])[0]

    rows = []
    for name, fam, gb, vocab, t, _ in toks:
        for set_name, texts in sets.items():
            if fam in ("ours", "sanity") and set_name == "flores_eng_Latn":
                continue  # single-language tokenizers: English is meaningless
            n_tok, n_byte, n_unk = t.count(texts)
            chars = sum(len(x) for x in texts)
            byts = sum(len(x.encode("utf-8")) for x in texts)
            rows.append({
                "tokenizer": name, "family": fam, "run": gb if gb is not None else "",
                "vocab": vocab if vocab is not None else "", "eval_set": set_name,
                "units": len(texts), "chars": chars, "bytes": byts, "tokens": n_tok,
                "tokens_per_unit": n_tok / len(texts),
                "chars_per_token": chars / n_tok, "bytes_per_token": byts / n_tok,
                "byte_fallback_frac": (n_byte / n_tok) if t.has_bytes else "",
                "byte_tokens_per_char": (n_byte / chars) if t.has_bytes else "",
                "unk": n_unk,
                "parity_vs_en_v2": (n_tok / en_ref) if (en_ref and set_name.startswith("flores_")) else "",
            })
        log(f"  evaluated {name}")

    fields = list(rows[0].keys()) if rows else []
    with (out / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    with (out / "model_stats.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["tokenizer", "run", "vocab", "meta", "chars", "merges", "content_pieces", "mean_merge_len_chars"])
        for name, fam, gb, _, _, st in toks:
            if st:
                w.writerow([name, gb if gb is not None else "", st["vocab"], st["meta"], st["chars"],
                            st["merges"], st["content_pieces"], st["mean_merge_len_chars"]])

    # sanity: direct-trained 16k vs truncated 16k on the same data
    sanity = []
    for name, fam, _, _, t, _ in toks:
        if fam != "sanity":
            continue
        twin = name[len("direct_"):]
        tw = next((x for x in toks if x[0] == twin), None)
        if not tw:
            sanity.append(f"{name}: no truncated twin found")
            continue
        a, b = t.sp, tw[4].sp
        pa = {a.IdToPiece(i) for i in range(a.GetPieceSize())}
        pb_ = {b.IdToPiece(i) for i in range(b.GetPieceSize())}
        jac = len(pa & pb_) / len(pa | pb_)
        same = 0
        test = next((v for k, v in sets.items() if k.startswith("flores_") and k != "flores_eng_Latn"), [])
        for s in test:
            same += a.encode(s) == b.encode(s)
        sanity.append(f"{name} vs {twin}: piece-set Jaccard {jac:.4f}; "
                      f"identical tokenization on {same}/{len(test)} FLORES sentences")

    md = [f"# Tokenizer sweep: {args.title}", ""]
    for set_name in sets:
        if set_name == "flores_eng_Latn":
            continue
        md.append(table(rows, set_name, "chars_per_token"))
    for set_name in sets:
        if set_name.startswith("flores_") and set_name != "flores_eng_Latn":
            md.append(table(rows, set_name, "parity_vs_en_v2"))
    for set_name in sets:
        if set_name != "flores_eng_Latn":
            md.append(table(rows, set_name, "byte_tokens_per_char", "{:.4f}"))
    md += ["## Sanity check (truncation vs direct training)", ""] + [f"- {s}" for s in sanity] + [""]
    md += ["Full numbers: metrics.csv, model_stats.csv"]
    (out / "summary.md").write_text("\n".join(md), encoding="utf-8")
    log("\n".join(md))


if __name__ == "__main__":
    main()
