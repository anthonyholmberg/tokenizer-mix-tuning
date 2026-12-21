#!/usr/bin/env python3
"""Build the tokenizer proxy corpus from Prelude's real training data (the `baby` release files).

These are the same release shards v2 was trained on. Files are streamed from
https://data.openeurollm.eu and reading stops once enough text is collected, so only
a small part of each (very large) shard is downloaded.

Mix (v2's): English 70%, code 7%, math 5%, the 35 EU languages 18% split equally.
  English: dclm, nemotron-cc, finepdfs(-edu) eng, olmo-mix   code: starcoder
  math: finemath, megamath   EU language: hplt-3.0, nemotron-cc-opus, nemotron-cc-tower+,
  finepdfs, finepdfs-edu (whatever exists for that language)
Within a bucket, sources get text in proportion to their size.

EU-language files hold --eu-extra x their base share (code and math --cm-extra x), so the tuning loop can give a
language more share. Every --heldout-every-th document of an EU language (and English) goes
to a disjoint held-out set instead, for evaluation.

Outputs (--out-dir): parts/{en,code,math,<xx>}.txt, heldout/<xx>.jsonl, eu_mix.txt
(base-share corpus for the EU-only proxy tokenizer), stats.json (total_bytes and the base share per
bucket, read by tune_mix.py --eu-data-dir).

  build_baby_mix.py --out-dir runs/eub_20gb_cm/data --total-gb 20 --cm-extra 3
"""
import argparse
import json
import random
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from langmap import BABY, EU_KEYS  # noqa: E402
from prepare_data import iter_docs, nbytes, paragraphs, split_long  # noqa: E402

GiB = 1024 ** 3
FILES = Path(__file__).resolve().parent / "resources" / "baby_release_files.json"
LANG_RE = re.compile(r"/release/(?:parallel/[^/]+/)?([a-z]{3}_[A-Z][a-z]{3})/")
CODE2KEY = {c: k for k, cs in BABY.items() for c in cs}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def classify(url):
    """-> (bucket, source) ; bucket in en/code/math/<xx> or None."""
    rest = url.split("/prelude/baby/", 1)[1]
    dataset, after = rest.split("/release/", 1)
    m = LANG_RE.search(url)
    lang = m.group(1) if m else None
    if dataset.startswith("starcoder"):
        return "code", dataset
    if dataset.startswith(("finemath", "megamath")):
        return "math", dataset + "/" + after.split("/")[0]
    if dataset.startswith(("dclm", "nemotron-cc-1.0", "olmo-mix")) or lang == "eng_Latn":
        part = after.split("/")[0] if dataset.startswith(("nemotron-cc-1.0", "olmo-mix")) else ""
        return "en", f"{dataset}/{part}".rstrip("/")
    if lang and lang in CODE2KEY:
        return CODE2KEY[lang], f"{dataset}/{lang}"
    return None, None


def pick(files, k):
    """Up to k files spread evenly over the list."""
    if len(files) <= k:
        return files
    step = len(files) / k
    return [files[int(i * step)] for i in range(k)]


def stream_file(url, quota, raw, heldout_every, heldout_quota, retries=3):
    """Collect training lines (quota bytes) and held-out docs (heldout_quota bytes) from one file."""
    session = requests.Session()
    lines, held, got, hgot, docs = [], [], 0, 0, 0
    for attempt in range(retries + 1):
        try:
            for doc in iter_docs(url, session, skip=docs):
                docs += 1
                text = doc.get("text") or ""
                if not text.strip():
                    continue
                if heldout_every and hgot < heldout_quota and docs % heldout_every == 0:
                    held.append(text)
                    hgot += nbytes(text)
                elif got < quota:
                    if raw:
                        t = text.rstrip("\n")
                        lines.append(t)
                        got += nbytes(t) + 1
                    else:
                        for p in paragraphs(text):
                            for piece in split_long(p):
                                lines.append(piece)
                                got += nbytes(piece) + 1
                if got >= quota and (hgot >= heldout_quota or not heldout_every):
                    break
                if got >= quota and docs > 200000:  # don't read forever just for held-out text
                    break
            break
        except Exception as e:
            if attempt == retries:
                log(f"  GIVING UP {url.split('/prelude/baby/')[1]} after {docs} docs: {type(e).__name__}: {e}")
                break
            time.sleep(10 * (attempt + 1))
    return lines, held, got, hgot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--total-gb", type=float, default=6.0, help="base corpus size (GiB of text)")
    ap.add_argument("--eu-extra", type=float, default=2.5, help="EU-language text collected, x base share")
    ap.add_argument("--cm-extra", type=float, default=1.0, help="code and math text collected, x base share")
    ap.add_argument("--files-per-source", type=int, default=4)
    ap.add_argument("--heldout-every", type=int, default=25)
    ap.add_argument("--heldout-mb", type=float, default=4.0, help="held-out text per EU language (and English)")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--files-json", default=str(FILES))
    ap.add_argument("--url-prefix", default=None, help="replace https://data.openeurollm.eu (testing)")
    args = ap.parse_args()

    out = args.out_dir
    (out / "parts").mkdir(parents=True, exist_ok=True)
    (out / "heldout").mkdir(parents=True, exist_ok=True)
    files = json.loads(Path(args.files_json).read_text())
    if args.url_prefix:
        for f in files:
            f["url"] = f["url"].replace("https://data.openeurollm.eu", args.url_prefix)

    total = args.total_gb * GiB
    base = {"en": 0.70, "code": 0.07, "math": 0.05, **{k: 0.18 / len(EU_KEYS) for k in EU_KEYS}}
    collect = {k: base[k] * total * (args.eu_extra if k in EU_KEYS else args.cm_extra if k in ("code", "math") else 1.0)
               for k in base}

    sources = defaultdict(lambda: defaultdict(list))  # bucket -> source -> [file]
    for f in files:
        b, s = classify(f["url"])
        if b in base:
            sources[b][s].append(f)
    missing = [k for k in base if k not in sources]
    if missing:
        log(f"WARNING: no release files for {missing}")

    jobs = []  # (bucket, url, quota, raw, heldout_every, heldout_quota)
    for b, srcs in sources.items():
        size = {s: sum(f["size"] for f in fl) for s, fl in srcs.items()}
        tot = sum(size.values())
        held_total = args.heldout_mb * 1024 ** 2 if b not in ("code", "math") else 0
        for s, fl in srcs.items():
            chosen = pick(fl, args.files_per_source)
            share = size[s] / tot
            for f in chosen:
                q = collect[b] * share / len(chosen) * 1.03
                hq = held_total * share / len(chosen)
                jobs.append((b, f["url"], q, b in ("code", "math"), args.heldout_every if hq else 0, hq))
    log(f"{len(jobs)} file streams for {len(sources)} buckets; base corpus {args.total_gb} GiB, "
        f"EU text x{args.eu_extra}")

    results = defaultdict(lambda: {"lines": [], "held": [], "bytes": 0, "hbytes": 0, "files": 0})
    t0 = time.time()

    def run(job):
        b, url, q, raw, he, hq = job
        return b, url, stream_file(url, q, raw, he, hq)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, (b, url, (lines, held, got, hgot)) in enumerate(ex.map(run, jobs), 1):
            r = results[b]
            r["lines"] += lines
            r["held"] += held
            r["bytes"] += got
            r["hbytes"] += hgot
            r["files"] += 1
            if i % 20 == 0 or i == len(jobs):
                log(f"  {i}/{len(jobs)} streams done ({(time.time() - t0) / 60:.1f} min)")

    stats = {"total_bytes": int(total), "shares": base, "bytes": {}, "heldout_bytes": {}, "short": {}}
    with open(out / "eu_mix.txt", "w", encoding="utf-8") as mix:
        for b in base:
            r = results.get(b)
            if not r or not r["lines"]:
                stats["short"][b] = 0
                continue
            random.Random(13).shuffle(r["lines"])
            budget, written = base[b] * total, 0
            with open(out / "parts" / f"{b}.txt", "w", encoding="utf-8") as f:
                for ln in r["lines"]:
                    f.write(ln + "\n")
                    if written < budget:
                        mix.write(ln + "\n")
                        written += nbytes(ln) + 1
            stats["bytes"][b] = r["bytes"]
            if r["bytes"] < collect[b] * 0.9:
                stats["short"][b] = round(r["bytes"] / collect[b], 3)
            if r["held"]:
                with open(out / "heldout" / f"{b}.jsonl", "w", encoding="utf-8") as f:
                    for t in r["held"]:
                        f.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")
                stats["heldout_bytes"][b] = r["hbytes"]
    stats["minutes"] = round((time.time() - t0) / 60, 1)
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    log(f"done in {stats['minutes']} min; short buckets (fraction of target): {stats['short'] or 'none'}")


if __name__ == "__main__":
    main()
