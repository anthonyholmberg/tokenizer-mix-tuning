#!/usr/bin/env python3
"""Build a tokenizer corpus from the flag cycle's own release files, weighted like flag's training plan.

The plan (resources/flag/stable.csv, from OpenEuroLLM/training-data-collection flag/sonata) gives a token
budget for every dataset part and language. Each budget is turned into characters of text with that part's
characters per token (resources/flag/release_counts.csv), then summed per bucket: en, code, math and the
EU-language keys. Untagged rows: mixture-vitae counts as English, nemotron-mind as math; parallel data
(dochplt, fineopus) is left out. A bucket's text comes from its parts that have release files
(resources/flag/release_files.json), in proportion to their planned text; parts without files are
left out and the others fill their place.

--weights decides the bucket shares of each mix written:
  flag   shares of flag's planned text (characters); the same as t1
  tA     flag's English / code / math / EU-total split, with the EU total divided in proportion to
         (flag share)^A: t1 = flag, t0 = equal, t0.5 in between (temperature sampling)
  v2     v2's recipe: English 70%, code 7%, math 5%, 18% split equally over the EU languages present
Several can be given (flag,v2): the text is collected once, for the largest share any of them needs.

A language flag lacks (Georgian) can be added from a local text file (--extra-part ka=PATH, one
paragraph per line) with an assumed share of flag's planned text (--assume-share ka=0.001).
--reuse skips the download and writes new mixes from the parts/ of an earlier run.

Shares are in characters; stats.json converts them to bytes with the bytes per character of the
collected text, because tune_mix.py works in bytes. EU-language text is collected at --eu-extra x the
largest share (code and math --cm-extra x), so tune_mix.py can raise a share. Every --heldout-every-th
document of English and the EU languages goes to held-out text instead.

Outputs (--out-dir): parts/<bucket>.txt, heldout/<bucket>.jsonl, mix_<weights>.txt (the corpus at those
shares, for training a tokenizer directly), stats.json (shares in bytes of the first --weights, read by
tune_mix.py --eu-data-dir), stats_<weights>.json, plan.json (shares, sources, coverage).

  build_flag_mix.py --out-dir runs/flag_20gb/data --total-gb 20 --weights flag,v2 --cm-extra 3
  build_flag_mix.py --out-dir runs/flag_20gb/data --reuse --weights t0.5 \
      --extra-part ka=runs/single/kat_Geor/data/kat_Geor_1gb.txt --assume-share ka=0.001
"""
import argparse
import csv
import json
import random
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_baby_mix import pick  # noqa: E402
from langmap import BABY, EU_KEYS  # noqa: E402
from prepare_data import iter_docs, nbytes, paragraphs, split_long  # noqa: E402

GiB = 1024 ** 3
RES = Path(__file__).resolve().parent / "resources" / "flag"
URL = "https://data.openeurollm.eu/flag/"
CODE2KEY = {c: k for k, cs in BABY.items() for c in cs}
CODE2KEY.update({"nno_Latn": "no", "nob_Latn": "no", "nor_Latn": "no", "ekk_Latn": "et", "est_Latn": "et",
                 "lvs_Latn": "lv", "lav_Latn": "lv", "ltg_Latn": "lv", "als_Latn": "sq", "sqi_Latn": "sq",
                 "srp_Latn": "sr", "srp_Cyrl": "sr"})
RAW = ("code", "math")  # whole documents, no paragraph split
N_SHARDS = 64           # random temp shards per bucket (shuffle without holding a bucket in memory)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def bucket_of(dataset, language, tags):
    """-> en / code / math / EU key, or None (left out)."""
    if dataset.startswith("mixture-vitae"):
        return "en"
    if dataset.startswith("nemotron-mind"):
        return "math"
    if "code" in tags:
        return "code"
    if "math" in tags:
        return "math"
    if language == "eng_Latn":
        return "en"
    return CODE2KEY.get(language)


def load_plan(res):
    """-> {bucket: [{dataset, part, chars, files}]}, chars per bucket (all rows), parts left out."""
    cpt, by_ds = {}, defaultdict(list)
    with open(res / "release_counts.csv") as fh:
        for r in csv.DictReader(fh):
            if r["chars"] and r["tokens"] and int(r["tokens"]):
                cpt[(r["dataset"], r["sub"])] = int(r["chars"]) / int(r["tokens"])
                by_ds[r["dataset"]].append(cpt[(r["dataset"], r["sub"])])
    files = defaultdict(list)
    for f in json.loads((res / "release_files.json").read_text()):
        ds, rest = f["path"].split("/release/", 1)
        files[ds].append({"path": f["path"], "rest": rest, "size": f["size"]})

    def chars_per_token(d, part, lang):
        for key in [(d, part), (d, lang), (d, f"clean/{lang}"), (d, f"noisy/{lang}"), (d, "")]:
            if key in cpt:
                return cpt[key]
        return sum(by_ds[d]) / len(by_ds[d]) if by_ds[d] else 3.5

    plan, total, skipped = defaultdict(list), defaultdict(float), []
    with open(res / "stable.csv") as fh:
        rows = csv.reader(fh)
        head = next(rows)
        i = {k: head.index(k) for k in ("dataset", "part", "language", "tags", "budget")}
        for r in rows:
            d, part, lang, tags, budget = (r[i["dataset"]], r[i["part"]], r[i["language"]],
                                           r[i["tags"]].split(), float(r[i["budget"]] or 0))
            b = bucket_of(d, lang, tags)
            if b is None or budget <= 0:
                skipped.append(f"{d}/{part}")
                continue
            chars = budget * chars_per_token(d, part, lang)
            total[b] += chars
            prefix = f"{part}/" if part else ""
            fl = [f for f in files.get(d, []) if f["rest"].startswith(prefix)]
            plan[b].append({"dataset": d, "part": part, "chars": chars, "files": fl})
    return plan, dict(total), skipped


def weight_sets(names, total, assumed=None):
    """Bucket shares (characters) per weight set. total: flag's planned characters per bucket;
    assumed: {bucket: share of flag's planned text} for languages flag lacks."""
    assumed = assumed or {}
    s = sum(total.values())
    f = {b: c / s for b, c in total.items()}
    f.update(assumed)
    top = {b: f[b] for b in ("en", "code", "math") if b in f}
    eu = [k for k in EU_KEYS if k in f]
    eu_total = 1 - sum(top.values())
    out = {}
    for name in names:
        if name == "v2":
            out[name] = {"en": 0.70, "code": 0.07, "math": 0.05, **{k: 0.18 / len(eu) for k in eu}}
            continue
        if name == "flag":
            a = 1.0
        elif name.startswith("t"):
            try:
                a = float(name[1:])
            except ValueError:
                raise SystemExit(f"bad --weights {name}: use t<exponent>, e.g. t0.5")
        else:
            raise SystemExit(f"unknown --weights {name} (flag, v2, t<exponent>)")
        w = {k: f[k] ** a if f[k] > 0 else 0.0 for k in eu}
        z = sum(w.values())
        out[name] = {**top, **{k: eu_total * w[k] / z for k in eu}}
    return out


def kv(items, cast=str):
    out = {}
    for it in items:
        k, _, v = it.partition("=")
        if not v:
            raise SystemExit(f"expected KEY=VALUE, got {it}")
        out[k] = cast(v)
    return out


def file_stats(path):
    """(characters, bytes) of a text file, read in blocks."""
    chars = size = 0
    with open(path, encoding="utf-8") as fh:
        while True:
            block = fh.read(1 << 24)
            if not block:
                break
            chars += len(block)
            size += len(block.encode("utf-8"))
    return chars, size


def stream(url, quota_chars, raw, heldout_every, heldout_chars, retries=3):
    """Lines (quota_chars characters) and held-out docs (heldout_chars) from one release file."""
    session = requests.Session()
    lines, held, got, hgot, docs = [], [], 0, 0, 0
    for attempt in range(retries + 1):
        try:
            for doc in iter_docs(url, session, skip=docs):
                docs += 1
                text = doc.get("text") or ""
                if not text.strip():
                    continue
                if heldout_every and hgot < heldout_chars and docs % heldout_every == 0:
                    held.append(text)
                    hgot += len(text)
                elif got < quota_chars:
                    if raw:
                        t = text.rstrip("\n")
                        lines.append(t)
                        got += len(t) + 1
                    else:
                        for p in paragraphs(text):
                            for piece in split_long(p):
                                lines.append(piece)
                                got += len(piece) + 1
                if got >= quota_chars and (hgot >= heldout_chars or not heldout_every or docs > 200000):
                    break
            break
        except Exception as e:
            if attempt == retries:
                log(f"  GIVING UP {url} after {docs} docs: {type(e).__name__}: {e}")
                break
            time.sleep(10 * (attempt + 1))
    return lines, held, got, hgot


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--total-gb", type=float, default=20.0,
                    help="corpus size, in units of 2^30 characters (about GiB for Latin-script text)")
    ap.add_argument("--weights", default="flag,v2", help="comma-separated weight sets: flag, v2 (first goes to stats.json)")
    ap.add_argument("--eu-extra", type=float, default=2.5, help="EU-language text collected, x the largest share")
    ap.add_argument("--cm-extra", type=float, default=1.0, help="code and math text collected, x the largest share")
    ap.add_argument("--files-per-source", type=int, default=2)
    ap.add_argument("--heldout-every", type=int, default=25)
    ap.add_argument("--heldout-mb", type=float, default=4.0, help="held-out text per EU language and English (M chars)")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--resources", type=Path, default=RES)
    ap.add_argument("--url-prefix", default=URL, help="base URL of the flag release files")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and stop")
    ap.add_argument("--reuse", action="store_true",
                    help="no download: write the mixes from parts/ of an earlier run in --out-dir")
    ap.add_argument("--extra-part", action="append", default=[], metavar="KEY=PATH",
                    help="text for a language flag lacks, one paragraph per line (linked as parts/KEY.txt)")
    ap.add_argument("--extra-heldout", action="append", default=[], metavar="KEY=PATH",
                    help="held-out documents for it (jsonl with text; linked as heldout/KEY.jsonl)")
    ap.add_argument("--assume-share", action="append", default=[], metavar="KEY=FRACTION",
                    help="its share of flag's planned text, e.g. ka=0.001 (needed for flag and t weights)")
    args = ap.parse_args()

    plan, total, skipped = load_plan(args.resources)
    extra_parts = kv(args.extra_part)
    assumed = kv(args.assume_share, float)
    for k in extra_parts:
        if k not in EU_KEYS:
            raise SystemExit(f"--extra-part {k}: not an EU-language key")
        if k in plan:
            raise SystemExit(f"--extra-part {k}: flag already has {k}")
        if not Path(extra_parts[k]).is_file():
            raise SystemExit(f"--extra-part {k}: no file {extra_parts[k]}")
    names = [w.strip() for w in args.weights.split(",") if w.strip()]
    if any(n != "v2" for n in names) and set(extra_parts) - set(assumed):
        raise SystemExit(f"--assume-share needed for {sorted(set(extra_parts) - set(assumed))} with flag or t weights")
    sets = weight_sets(names, total, {k: assumed.get(k, 0.0) for k in extra_parts})
    buckets = sorted(plan, key=lambda b: -total[b])
    tchars = args.total_gb * GiB
    extra = {b: args.cm_extra if b in RAW else 1.0 if b == "en" else args.eu_extra for b in buckets}
    collect = {b: max(s.get(b, 0) for s in sets.values()) * tchars * extra[b] for b in buckets}

    coverage, jobs = {}, []
    for b in buckets:
        srcs = [s for s in plan[b] if s["files"]]
        have = sum(s["chars"] for s in srcs)
        coverage[b] = have / total[b] if total[b] else 0
        held_total = 0 if b in RAW else args.heldout_mb * 1e6
        for s in srcs:
            chosen = pick(sorted(s["files"], key=lambda f: f["path"]), args.files_per_source)
            share = s["chars"] / have
            for f in chosen:
                q = collect[b] * share / len(chosen) * 1.03
                hq = held_total * share / len(chosen)
                jobs.append((b, args.url_prefix.rstrip("/") + "/" + f["path"], q, b in RAW,
                             args.heldout_every if hq else 0, hq))
    missing_eu = [k for k in EU_KEYS if k not in plan]
    log(f"{len(buckets)} buckets ({len(buckets) - 3} EU languages; not in flag: {missing_eu or 'none'}), "
        f"{len(jobs)} file streams, left out of the plan: {len(skipped)} parts")
    for name, s in sets.items():
        eu = sum(v for k, v in s.items() if k not in ("en", "code", "math"))
        log(f"  {name}: en {s.get('en', 0):.1%}  code {s.get('code', 0):.1%}  math {s.get('math', 0):.1%}  EU {eu:.1%}")
    log("  downloadable share of each bucket's planned text: "
        + " ".join(f"{b}:{coverage[b]:.0%}" for b in sorted(buckets, key=lambda b: coverage[b])))
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "plan.json").write_text(json.dumps({
        "weights": sets, "planned_chars": total, "coverage": coverage, "collect_chars": collect,
        "sources": {b: [{"dataset": s["dataset"], "part": s["part"], "chars": s["chars"], "files": len(s["files"])}
                        for s in plan[b]] for b in buckets},
        "left_out": skipped, "source": (args.resources / "SOURCE.txt").read_text().strip()
        if (args.resources / "SOURCE.txt").exists() else None}, indent=1))
    if args.dry_run:
        return

    t0 = time.time()
    if args.reuse:
        got = reuse_got(out, buckets)
    else:
        got = download(args, out, jobs, buckets, t0)
    for k, path in extra_parts.items():  # languages flag lacks: link their text and held-out
        link(out / "parts" / f"{k}.txt", Path(path))
        c, b = file_stats(path)
        got[k] = {"chars": c, "bytes": b, "hchars": 0, "files": 1}
        collect[k] = c
        buckets.append(k)
    for k, path in kv(args.extra_heldout).items():
        link(out / "heldout" / f"{k}.jsonl", Path(path))
    write_mixes(args, out, sets, buckets, got, collect, coverage, tchars, t0, write_stats=not args.reuse)


def link(dst, src):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    dst.symlink_to(src.resolve())


def reuse_got(out, buckets):
    """Per-bucket characters and bytes of an earlier run's parts, from its stats.json."""
    f = out / "stats.json"
    if not f.is_file():
        raise SystemExit(f"--reuse: no {f} (run once without --reuse first)")
    st = json.loads(f.read_text())
    got = {}
    for b in buckets:
        size = st["bytes"].get(b, 0)
        bpc = st["bytes_per_char"].get(b, 1.0) or 1.0
        got[b] = {"chars": size / bpc, "bytes": size, "hchars": st.get("heldout_chars", {}).get(b, 0), "files": 0}
        if not (out / "parts" / f"{b}.txt").is_file():
            raise SystemExit(f"--reuse: missing {out}/parts/{b}.txt")
    log(f"reusing parts/ in {out}")
    return got


def download(args, out, jobs, buckets, t0):
    tmp = out / "tmp"
    for d in ("parts", "heldout", "tmp"):
        (out / d).mkdir(exist_ok=True)
    rng = random.Random(13)
    shards = {}  # (bucket, i) -> open file
    got = defaultdict(lambda: {"chars": 0, "bytes": 0, "hchars": 0, "files": 0})
    held_fh = {}

    def run(job):
        b, url, q, raw, he, hq = job
        return b, stream(url, q, raw, he, hq)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for n, (b, (lines, held, c, hc)) in enumerate(ex.map(run, jobs), 1):
            g = got[b]
            for ln in lines:
                i = rng.randrange(N_SHARDS)
                fh = shards.get((b, i)) or shards.setdefault((b, i), open(tmp / f"{b}.{i:02d}", "w", encoding="utf-8"))
                fh.write(ln + "\n")
                g["bytes"] += nbytes(ln) + 1
            g["chars"] += c
            g["files"] += 1
            if held:
                fh = held_fh.get(b) or held_fh.setdefault(b, open(out / "heldout" / f"{b}.jsonl", "w", encoding="utf-8"))
                for t in held:
                    fh.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")
                g["hchars"] += hc
            if n % 25 == 0 or n == len(jobs):
                log(f"  {n}/{len(jobs)} streams done ({(time.time() - t0) / 60:.1f} min)")
    for fh in list(shards.values()) + list(held_fh.values()):
        fh.close()

    # parts/<b>.txt: shards concatenated, each shuffled in memory
    for b in buckets:
        with open(out / "parts" / f"{b}.txt", "w", encoding="utf-8") as fo:
            for i in range(N_SHARDS):
                p = tmp / f"{b}.{i:02d}"
                if p.exists():
                    lines = p.read_text(encoding="utf-8").splitlines()
                    rng.shuffle(lines)
                    fo.write("\n".join(lines) + ("\n" if lines else ""))
                    p.unlink()
    tmp.rmdir()
    return dict(got)


def write_mixes(args, out, sets, buckets, got, collect, coverage, tchars, t0, write_stats):
    bpc = {b: got[b]["bytes"] / got[b]["chars"] if got[b]["chars"] else 1.0 for b in buckets}
    short = {b: round(got[b]["chars"] / collect[b], 3) for b in buckets
             if not args.reuse and got[b]["chars"] < 0.9 * collect[b]}
    for k, (name, s) in enumerate(sets.items()):
        lacking = {b: round(got[b]["chars"] / (s[b] * tchars), 2) for b in buckets
                   if s.get(b, 0) > 0 and got[b]["chars"] < s[b] * tchars}
        if lacking:
            log(f"  {name}: NOT ENOUGH TEXT (have / need): {lacking}; these buckets end up below their share")
        wb = {b: s.get(b, 0) * bpc[b] for b in buckets if s.get(b, 0) > 0}
        z = sum(wb.values())
        shares = {b: v / z for b, v in wb.items()}
        total_bytes = int(tchars * z)
        # the mix itself: each bucket's first share x total bytes of its part file
        with open(out / f"mix_{name}.txt", "w", encoding="utf-8") as mix:
            for b, sh in shares.items():
                budget, written = sh * total_bytes, 0
                with open(out / "parts" / f"{b}.txt", encoding="utf-8") as fi:
                    for ln in fi:
                        if written >= budget:
                            break
                        mix.write(ln)
                        written += nbytes(ln)
        stats = {"total_bytes": total_bytes, "shares": shares, "weights": name, "char_shares": s,
                 "bytes_per_char": bpc, "bytes": {b: got[b]["bytes"] for b in buckets},
                 "heldout_chars": {b: got[b]["hchars"] for b in buckets if got[b]["hchars"]},
                 "short": short, "lacking": lacking, "coverage": coverage, "minutes": round((time.time() - t0) / 60, 1)}
        (out / f"stats_{name}.json").write_text(json.dumps(stats, indent=2))
        if k == 0 and write_stats:
            (out / "stats.json").write_text(json.dumps(stats, indent=2))
        log(f"  wrote mix_{name}.txt ({total_bytes / GiB:.1f} GiB)")
    log(f"done in {(time.time() - t0) / 60:.1f} min; short buckets (fraction of target): {short or 'none'}")


if __name__ == "__main__":
    main()
