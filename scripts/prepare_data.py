#!/usr/bin/env python3
"""Build tokenizer-training text for one language from HPLT 3.0 by streaming.

  prepare_data.py --lang vie_Latn --out-dir runs/single/vie_Latn/data --sizes-gb 1 2

Nothing is downloaded in full: each shard is streamed through zstd and the
read stops once that shard's byte quota is met.

Sources: the HPLT 3.0 map file lists shards named <WDS-bin>_<n>.jsonl.zst.
We take `--files-per-bin` shards from each of the top `--n-bins` WDS bins, so
the sample is not only the very top quality bin. Held-out documents come
from a shard that is not used for training.

Output format mirrors the v2 corpus (the tokenizer repo's data/catalogue_split.py): document text
is written raw, so every paragraph is one line, which is what SentencePiece
treats as one "sentence". Lines longer than SPLIT_AT bytes are split at
sentence-final punctuation (then hard-cut), because SentencePiece silently
skips lines longer than max_sentence_length (default 4192 bytes) and
train_spm_tok.py does not raise it. How much text that would have dropped is
recorded in stats.json.

Outputs (in --out-dir):
  <prefix>_<size>gb.txt nested training files (each is a prefix of the next,
                       after one global shuffle of paragraphs)
  heldout.jsonl        {"text": ...} full documents for in-domain eval
  stats.json           sources, byte counts, long-line stats, label counts
"""
import argparse
import collections
import io
import json
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
import zstandard

GiB = 1024 ** 3
SPM_MAX_LINE_BYTES = 4192    # SentencePiece default max_sentence_length
SPLIT_AT = 4000              # we keep every line at or below this many bytes
HARD_CUT_CHARS = 1000        # <= 4 bytes/char in UTF-8 -> <= 4000 bytes
SENT_END = re.compile(r"(?<=[。！？；!?;।؟۔])")
SHARD_RE = re.compile(r"/(\d+)_(\d+)\.jsonl\.zst$")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def nbytes(s):
    return len(s.encode("utf-8"))


def split_long(line):
    """Split a line so every piece is <= SPLIT_AT bytes."""
    if nbytes(line) <= SPLIT_AT:
        return [line]
    out, cur, cur_b = [], [], 0

    def flush():
        nonlocal cur, cur_b
        if cur:
            out.append("".join(cur))
        cur, cur_b = [], 0

    for seg in (s for s in SENT_END.split(line) if s):
        sb = nbytes(seg)
        if sb > SPLIT_AT:
            flush()
            for i in range(0, len(seg), HARD_CUT_CHARS):
                out.append(seg[i:i + HARD_CUT_CHARS])
            continue
        if cur_b + sb > SPLIT_AT:
            flush()
        cur.append(seg)
        cur_b += sb
    flush()
    return [p for p in out if p.strip()]


def paragraphs(text):
    for p in text.split("\n"):
        p = p.rstrip("\r")
        if p.strip():
            yield p


def iter_docs(url, session, skip=0):
    """Yield parsed JSON docs from a .jsonl.zst URL, skipping the first `skip`."""
    resp = session.get(url, stream=True, timeout=(30, 300))
    resp.raise_for_status()
    resp.raw.decode_content = True
    dctx = zstandard.ZstdDecompressor(max_window_size=2 ** 31)
    try:
        with dctx.stream_reader(resp.raw) as reader:
            text_stream = io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
            for i, line in enumerate(text_stream):
                if i < skip:
                    continue
                line = line.strip()
                if line:
                    yield json.loads(line)
    finally:
        resp.close()


def top_lang(doc):
    lang = doc.get("lang")
    if isinstance(lang, list) and lang:
        return str(lang[0])
    return str(lang)


def collect_training(url, quota_bytes, retries=4):
    """Read paragraphs from one shard until quota_bytes of text are collected."""
    session = requests.Session()
    lines, got = [], 0
    st = collections.Counter()
    filters, langs = collections.Counter(), collections.Counter()
    docs_done = 0
    for attempt in range(retries + 1):
        try:
            for doc in iter_docs(url, session, skip=docs_done):
                docs_done += 1
                text = doc.get("text") or ""
                filters[str(doc.get("filter"))] += 1
                langs[top_lang(doc)] += 1
                st["docs"] += 1
                for p in paragraphs(text):
                    pb = nbytes(p)
                    st["paragraphs"] += 1
                    if pb > SPM_MAX_LINE_BYTES:
                        st["paragraphs_over_4192B"] += 1
                        st["bytes_over_4192B"] += pb
                    for piece in split_long(p):
                        lines.append(piece)
                        got += nbytes(piece)
                if got >= quota_bytes:
                    break
            break
        except Exception as e:  # network hiccup: resume after the docs already read
            if attempt == retries:
                log(f"  GIVING UP on {url} after {docs_done} docs: {e}")
                break
            log(f"  retry {attempt + 1} for {url} at doc {docs_done}: {e}")
            time.sleep(10 * (attempt + 1))
    st["bytes"] = got
    if got < quota_bytes:
        log(f"  WARNING {url}: shard ended/failed at {got / GiB:.3f} GiB < quota {quota_bytes / GiB:.3f}")
    log(f"  done {url.rsplit('/', 1)[-1]}: {st['docs']} docs, {got / GiB:.3f} GiB")
    return url, lines, dict(st), dict(filters.most_common(10)), dict(langs.most_common(10))


def collect_heldout(url, n_docs, retries=4):
    session = requests.Session()
    docs = []
    for attempt in range(retries + 1):
        try:
            for doc in iter_docs(url, session, skip=len(docs)):
                text = doc.get("text") or ""
                if text.strip():
                    docs.append(text)
                if len(docs) >= n_docs:
                    break
            break
        except Exception as e:
            if attempt == retries:
                log(f"  GIVING UP on held-out {url}: {e}")
                break
            time.sleep(10 * (attempt + 1))
    return docs


def choose_sources(urls, n_bins, files_per_bin):
    by_bin = collections.defaultdict(list)
    unparsed = []
    for u in urls:
        m = SHARD_RE.search(u)
        if m:
            by_bin[int(m.group(1))].append((int(m.group(2)), u))
        else:
            unparsed.append(u)
    if not by_bin:
        log(f"WARNING: no <bin>_<n>.jsonl.zst names in map; using first {n_bins * files_per_bin} URLs")
        train = urls[: n_bins * files_per_bin]
        rest = urls[n_bins * files_per_bin:]
        return train, (rest[0] if rest else None), {}
    bins = sorted(by_bin, reverse=True)
    for b in bins:
        by_bin[b].sort()
    chosen_bins = bins[:n_bins]
    train = [u for b in chosen_bins for _, u in by_bin[b][:files_per_bin]]
    used = set(train)
    # held-out: an unused shard, preferring the chosen bins (similar quality)
    heldout = None
    for b in chosen_bins + bins[n_bins:]:
        for _, u in by_bin[b]:
            if u not in used:
                heldout = u
                break
        if heldout:
            break
    layout = {str(b): len(by_bin[b]) for b in bins}
    return train, heldout, layout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default=None, help="HPLT 3.0 code, e.g. vie_Latn (gives --map-url and --prefix)")
    ap.add_argument("--hplt", default="https://data.hplt-project.org/three/sorted", help="HPLT 3.0 map base URL")
    ap.add_argument("--map-url", default=None, help="map file URL (default: <hplt>/<lang>.map)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--sizes-gb", type=float, nargs="+", default=[0.25, 0.5, 1.0, 2.0],
                    help="training file sizes in GiB of UTF-8 text")
    ap.add_argument("--n-bins", type=int, default=6)
    ap.add_argument("--files-per-bin", type=int, default=2)
    ap.add_argument("--oversample", type=float, default=1.10,
                    help="collect this much more than the largest size, in case a shard runs short")
    ap.add_argument("--heldout-docs", type=int, default=3000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--prefix", default=None, help="output files are <prefix>_<size>gb.txt (default: --lang)")
    args = ap.parse_args()
    if not args.map_url:
        if not args.lang:
            ap.error("give --lang or --map-url")
        args.map_url = f"{args.hplt}/{args.lang}.map"
    if not args.prefix:
        args.prefix = args.lang or Path(args.map_url).stem

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sizes = sorted(args.sizes_gb)

    log(f"fetching map {args.map_url}")
    r = requests.get(args.map_url, timeout=60)
    r.raise_for_status()
    urls = [u.strip() for u in r.text.splitlines() if u.strip()]
    log(f"map lists {len(urls)} shards")
    train_urls, heldout_url, layout = choose_sources(urls, args.n_bins, args.files_per_bin)
    log(f"shards per WDS bin: {layout}")
    log(f"training shards ({len(train_urls)}):")
    for u in train_urls:
        log(f"  {u}")
    log(f"held-out shard: {heldout_url}")
    if not train_urls:
        sys.exit("no training shards chosen")

    total_target = int(sizes[-1] * GiB * args.oversample)
    quota = total_target // len(train_urls) + 1
    log(f"quota per shard: {quota / GiB:.3f} GiB (target {total_target / GiB:.2f} GiB)")

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(collect_training, u, quota) for u in train_urls]
        hfut = ex.submit(collect_heldout, heldout_url, args.heldout_docs) if heldout_url else None
        for f in futs:
            results.append(f.result())
        heldout_docs = hfut.result() if hfut else []

    all_lines = []
    for _, lines, _, _, _ in results:
        all_lines.extend(lines)
    random.Random(args.seed).shuffle(all_lines)
    total_bytes = sum(nbytes(x) for x in all_lines)
    log(f"collected {len(all_lines)} lines, {total_bytes / GiB:.3f} GiB")
    if total_bytes < sizes[-1] * GiB:
        log(f"WARNING: only {total_bytes / GiB:.3f} GiB collected; largest file will be short")

    files = {}
    for s in sizes:
        target = s * GiB
        name = f"{args.prefix}_{s:g}gb.txt"
        path = args.out_dir / name
        written, n = 0, 0
        with path.open("w", encoding="utf-8") as f:
            for line in all_lines:
                if written >= target:
                    break
                f.write(line + "\n")
                written += nbytes(line)
                n += 1
        files[name] = {"lines": n, "bytes": written, "gib": round(written / GiB, 4)}
        log(f"wrote {name}: {n} lines, {written / GiB:.3f} GiB")

    with (args.out_dir / "heldout.jsonl").open("w", encoding="utf-8") as f:
        for t in heldout_docs:
            f.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")
    log(f"wrote heldout.jsonl: {len(heldout_docs)} docs")

    agg = collections.Counter()
    for _, _, st, _, _ in results:
        agg.update(st)
    stats = {
        "map_url": args.map_url,
        "shards_per_bin": layout,
        "heldout_shard": heldout_url,
        "heldout_docs": len(heldout_docs),
        "files": files,
        "totals": dict(agg),
        "share_of_bytes_in_lines_over_4192B": (agg["bytes_over_4192B"] / agg["bytes"]) if agg["bytes"] else None,
        "per_shard": [
            {"url": u, "stats": st, "filter_field": fl, "top_lang": lg}
            for u, _, st, fl, lg in results
        ],
    }
    (args.out_dir / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    log("done")


if __name__ == "__main__":
    main()
