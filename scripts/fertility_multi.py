#!/usr/bin/env python3
"""EU-language fertility on several eval sets, everything compared with v2.

Eval sets (each per language, English included):
  flores200   FLORES-200, 200 sentences (repo spm/v2_eval_suite.jsonl): the v2 model card's set
  floresplus  FLORES+ devtest + dev (about 2,000 sentences)
  heldout     held-out Prelude training text (build_baby_mix.py), paragraphs; note that v1/v2 were
              trained on these release shards, so this set is not unseen for them
  wikipedia   Wikipedia, 200 sentences (repo spm/eu_lang_val.jsonl): the v1 report's set (no Georgian)
  domains     the v2 suite's other domains: Python code, math (MATH + GSM8K), chat (ChatML), PDFs (5 languages)

Fertility = tokens per word, computed exactly as the tokenizer repo's spm/fertility.py (the method behind the
v2 model card): words = whitespace split, framework specials excluded, byte-fallback pieces counted,
averaged per sentence.
Models: v1 and v2 from the tokenizer repo (--v1, --v2; skipped if missing), the real-data proxy
(--proxy), tuned runs (--tuned LABEL=TUNE_DIR: the converged round, else the last), extra --model LABEL=DIR.
Relative paths are relative to --root (the work dir).

Outputs (--out-dir): fertility_all.csv, report.md
"""
import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import flores_dir_default, require_repo, tokenizer_repo_default, work_dir_default  # noqa: E402
from langmap import EU_KEYS, NAMES, flores_code, load_flores_splits  # noqa: E402

import sentencepiece as spm  # noqa: E402


# --- identical to the tokenizer repo's spm/fertility.py ----------------------
def count_words(text):
    text = text.strip()
    return len(re.split(r"\s+", text)) if text else 0


def is_spm_special(piece):
    if piece.startswith("<0x") and piece.endswith(">") and len(piece) == 6:
        return False  # byte-fallback = real content
    return piece in {"<s>", "</s>", "<unk>", "<pad>", "<bos>", "<eos>"} or (piece.startswith("<") and piece.endswith(">"))
# -----------------------------------------------------------------------------


def tuned_model(root, tune_dir):
    """(label, model dir) of a tuning run's converged round, else its last round; (None, None) if none."""
    f = root / tune_dir / "iterations.csv"
    if not f.is_file():
        return None, None
    rows = list(csv.DictReader(open(f)))
    if not rows:
        return None, None
    conv = [r for r in rows if r.get("converged") == "True"]
    r = conv[-1] if conv else rows[-1]
    it = int(r["iter"])
    return f"tuned (round {it}{'' if conv else ', not converged'})", root / tune_dir / f"models/iter_{it:02d}"

DOMAIN_NAMES = {"code:Python": "Code (Python)", "math:math_gsm": "Math (MATH + GSM8K)",
                "chat:chatml_multi": "Chat (ChatML)", "pdf:en": "PDF English", "pdf:de": "PDF German",
                "pdf:fr": "PDF French", "pdf:es": "PDF Spanish", "pdf:it": "PDF Italian"}
SET_LABEL = {"flores200": "FLORES-200 (v2 suite, 200 sentences)", "floresplus": "FLORES+ devtest+dev",
             "heldout": "Held-out training text", "wikipedia": "Wikipedia (repo, 200 sentences)"}


def fert(sp, special, texts):
    vals = []
    for t in texts:
        w = count_words(t)
        if w:
            vals.append(sum(0 if special[i] else 1 for i in sp.EncodeAsIds(t)) / w)
    return sum(vals) / len(vals) if vals else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=work_dir_default(), help="work dir (env TOKMIX_WORK, default: current dir)")
    ap.add_argument("--repo", default=tokenizer_repo_default(), help="OpenEuroLLM tokenizer repo (env TOKENIZER_REPO)")
    ap.add_argument("--v1", default=None, help="v1 model dir (default: <repo>/spm_175gb_v2)")
    ap.add_argument("--v2", default=None, help="v2 model dir (default: <repo>/spm_v2_262k)")
    ap.add_argument("--proxy", default=None, help="real-data EU-only proxy model dir (relative to root)")
    ap.add_argument("--heldout-dir", default=None, help="dir with heldout/<lang>.jsonl (relative to root)")
    ap.add_argument("--tuned", action="append", default=[], help="LABEL=TUNE_DIR")
    ap.add_argument("--model", action="append", default=[], help="LABEL=DIR")
    ap.add_argument("--max-heldout-units", type=int, default=3000)
    ap.add_argument("--flores-dir", default=flores_dir_default(), help="local FLORES+ copy (env FLORES_DIR)")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    root, repo = Path(args.root).resolve(), require_repo(args.repo)
    langs = ["en"] + EU_KEYS

    # ---- eval sets
    sets = defaultdict(dict)  # set -> lang -> [texts]
    for line in open(repo / "spm" / "v2_eval_suite.jsonl", encoding="utf-8"):
        o = json.loads(line)
        if o.get("domain") == "flores" and o["lang"] in langs:
            sets["flores200"].setdefault(o["lang"], []).append(o["text"])
        elif o.get("domain") != "flores":
            sets["domains"].setdefault(f"{o['domain']}:{o['lang']}", []).append(o["text"])
    for l in langs:
        c = flores_code(l, args.flores_dir)
        if c:
            t = load_flores_splits(c, ("devtest", "dev"), args.flores_dir, args.cache_dir)
            if t:
                sets["floresplus"][l] = t
    miss = [l for l in langs if l not in sets["floresplus"]]
    if miss:
        print(f"[WARN] FLORES+ missing for {len(miss)} languages: {' '.join(miss)} (check `hf auth whoami`)", flush=True)
    if args.heldout_dir:
        for l in langs:
            p = root / args.heldout_dir / f"{l}.jsonl"
            if p.is_file():
                units = []
                for line in open(p, encoding="utf-8"):
                    for para in json.loads(line)["text"].split("\n"):
                        if count_words(para) >= 5:
                            units.append(para)
                    if len(units) >= args.max_heldout_units:
                        break
                sets["heldout"][l] = units[: args.max_heldout_units]
    for line in open(repo / "spm" / "eu_lang_val.jsonl", encoding="utf-8"):
        o = json.loads(line)
        if o["lang"] in langs:
            sets["wikipedia"].setdefault(o["lang"], []).append(o["text"])

    # ---- models
    models = [("v1", Path(args.v1) if args.v1 else repo / "spm_175gb_v2"),
              ("v2", Path(args.v2) if args.v2 else repo / "spm_v2_262k")]
    if args.proxy:
        models.append(("real-data proxy", root / args.proxy))
    for t in args.tuned:
        lab, d = t.split("=", 1)
        l2, p2 = tuned_model(root, d)
        if l2:
            models.append((f"{lab} {l2.replace('tuned ', '')}", p2))
        else:
            print(f"[skip] {lab}: no iterations.csv in {d}")
    for m in args.model:
        lab, d = m.split("=", 1)
        models.append((lab, root / d))
    models = [(l, p) for l, p in models if (p / "tokenizer.model").is_file() or print(f"[skip] {l}: no model in {p}")]
    if "v2" not in [l for l, _ in models]:
        raise SystemExit("the report compares everything with v2: no v2 model found (--v2)")

    res = defaultdict(dict)  # (set, lang) -> model -> fertility
    for lab, p in models:
        sp = spm.SentencePieceProcessor(model_file=str(p / "tokenizer.model"))
        special = [is_spm_special(sp.IdToPiece(i)) for i in range(sp.GetPieceSize())]
        for s, per in sets.items():
            for l, texts in per.items():
                res[(s, l)][lab] = fert(sp, special, texts)
        print(f"computed {lab}", flush=True)

    out = Path(args.out_dir) if Path(args.out_dir).is_absolute() else root / args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    labels = [l for l, _ in models]
    dup = sorted({l for l in labels if labels.count(l) > 1})
    if dup:  # results are stored by label: a repeated label would silently overwrite another model
        raise SystemExit(f"two models share the label(s) {dup}; give each --model / --tuned its own label")
    with open(out / "fertility_all.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["set", "lang", "name"] + labels)
        for (s, l), d in sorted(res.items()):
            w.writerow([s, l, NAMES.get(l, DOMAIN_NAMES.get(l, l))] + [f"{d[m]:.4f}" if d.get(m) else "" for m in labels])

    # ---- report
    cmp_models = [l for l in labels if l not in ("v1", "v2")]
    md = ["# EU-language fertility vs v2 (tokens per word, lower is better)", "",
          "Models: " + "; ".join(labels) + ". Changes are relative to v2: negative = fewer tokens than v2.", "",
          "## Summary: average over the EU languages (English separate)", ""]
    md.append("| Eval set | n langs | " + " | ".join(labels) + " | " +
              " | ".join(f"{m} vs v2 (mean / worst)" for m in cmp_models) + " | English: " +
              " / ".join(cmp_models) + " vs v2 |")
    md.append("|---|---:|" + "---:|" * (len(labels) + len(cmp_models) + 1))
    for s in ["flores200", "floresplus", "heldout", "wikipedia"]:
        ls = [l for l in EU_KEYS if (s, l) in res and all(res[(s, l)].get(m) for m in labels)]
        if not ls:
            continue
        mean = {m: sum(res[(s, l)][m] for l in ls) / len(ls) for m in labels}
        cells = [SET_LABEL[s], str(len(ls))] + [f"{mean[m]:.3f}" for m in labels]
        for m in cmp_models:
            ch = {l: 100 * (res[(s, l)][m] / res[(s, l)]["v2"] - 1) for l in ls}
            wl = max(ch, key=ch.get)
            cells.append(f"{100 * (mean[m] / mean['v2'] - 1):+.1f}% / {ch[wl]:+.1f}% {NAMES[wl]}")
        en = res.get((s, "en"), {})
        cells.append(" / ".join(f"{100 * (en[m] / en['v2'] - 1):+.1f}%" if en.get(m) and en.get("v2") else "–"
                                for m in cmp_models))
        md.append("| " + " | ".join(cells) + " |")
    for s in ["flores200", "floresplus", "heldout", "wikipedia"]:
        if not any(k[0] == s for k in res):
            continue
        md += ["", f"## {SET_LABEL[s]}", "",
               "| Language | " + " | ".join(labels) + " | " + " | ".join(f"{m} vs v2" for m in cmp_models) + " |",
               "|---|" + "---:|" * (len(labels) + len(cmp_models))]
        for l in langs:
            d = res.get((s, l))
            if not d:
                continue
            cells = [NAMES[l]] + [f"{d[m]:.2f}" if d.get(m) else "" for m in labels]
            cells += [f"{100 * (d[m] / d['v2'] - 1):+.1f}%" if d.get(m) and d.get("v2") else "" for m in cmp_models]
            md.append("| " + " | ".join(cells) + " |")
    dom = [k for k in DOMAIN_NAMES if ("domains", k) in res]
    if dom:
        md += ["", "## Other domains (v2 eval suite)", "",
               "| Domain | " + " | ".join(labels) + " | " + " | ".join(f"{m} vs v2" for m in cmp_models) + " |",
               "|---|" + "---:|" * (len(labels) + len(cmp_models))]
        for k in dom:
            d = res[("domains", k)]
            cells = [DOMAIN_NAMES[k]] + [f"{d[m]:.2f}" if d.get(m) else "" for m in labels]
            cells += [f"{100 * (d[m] / d['v2'] - 1):+.1f}%" if d.get(m) and d.get("v2") else "" for m in cmp_models]
            md.append("| " + " | ".join(cells) + " |")
    (out / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[:14]))


if __name__ == "__main__":
    main()
