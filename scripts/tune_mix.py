#!/usr/bin/env python3
"""Tune the tokenizer training mix until one training run reaches every target.

Each round: build a corpus from the current shares, train one full tokenizer
(every character of every language pinned), measure every language, adjust the
shares, repeat.

Fixed:   each EU language and code/math keep their share from the EU mix
         (--eu-data-dir/stats.json); an EU language gets MORE share when it falls
         outside the tolerance (and, with --eu-lower, gives extra share back when
         it is comfortably better than the reference).
Tuned:   the new languages (--langs; registry in configs/languages.json).
English: whatever share is left.

Targets (FLORES characters per token):
  new language  >= best of the external tokenizers x (1 + --margin), and not
                   more than --band above that (above that, share is handed back)
  EU language   >= (1 - --eu-tol) x the reference (--eu-ref, default v2)
  English       >= (1 - --en-tol) x the reference; share >= --en-floor
  code / math   >= (1 - --cm-tol) x the reference (only with --cm-tol)
Measured on the tokenizer repo's v2 eval suite (EU languages, code, math, pdf,
chat) or FLORES+ (--eu-eval), and FLORES+ (new languages).

All relative paths are relative to --root (the work dir).
Outputs in --out-dir: iterations.csv, summary.md (updated every round),
models/iter_NN/, targets.json, required_chars.txt, result.json, logs/.
"""
import argparse
import csv
import json
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (DEFAULT_LANG_CONFIG, flores_dir_default, load_languages, require_repo,  # noqa: E402
                    tokenizer_repo_default, work_dir_default)
from eval_lang import HfTok, SpmTok  # noqa: E402
from langmap import flores_code, load_flores_splits  # noqa: E402
from train_spm_ext import single_chars  # noqa: E402

GiB = 1024 ** 3
CM = {"code": "code:Python", "math": "math:math_gsm"}  # share key -> v2-suite domain used for --cm-tol
NEW = {}  # language registry, filled from --lang-config in main()


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_corpus(sources, budgets, out_path):
    """Write line prefixes of each source file up to its byte budget."""
    written = {}
    with open(out_path, "wb") as out:
        for name, path in sources.items():
            budget, got = budgets[name], 0
            if budget <= 0:
                written[name] = 0
                continue
            with open(path, "rb") as f:
                for line in f:
                    if got >= budget:
                        break
                    out.write(line if line.endswith(b"\n") else line + b"\n")
                    got += len(line)
            written[name] = got
    return written


def evaluate(model_path, sets):
    t = SpmTok(model_path)
    res = {}
    for key, texts in sets.items():
        n_tok, n_byte, _ = t.count(texts)
        chars = sum(len(x) for x in texts)
        res[key] = {"cpt": chars / n_tok, "bpc": n_byte / chars}
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=work_dir_default(), help="work dir (env TOKMIX_WORK, default: current dir)")
    ap.add_argument("--repo", default=tokenizer_repo_default(),
                    help="OpenEuroLLM tokenizer repo (env TOKENIZER_REPO)")
    ap.add_argument("--lang-config", default=str(DEFAULT_LANG_CONFIG),
                    help="language registry JSON (default: configs/languages.json)")
    ap.add_argument("--out-dir", default="runs/tune")
    ap.add_argument("--vocab", type=int, default=262144)
    ap.add_argument("--eu-ref", default=None, help="reference model dir (default: v2, <repo>/spm_v2_262k)")
    ap.add_argument("--zh-file", default=None, help="shortcut for --file zh_hans=PATH")
    ap.add_argument("--hant-file", default=None, help="shortcut for --file zh_hant=PATH")
    ap.add_argument("--single-size", default="1", help="GB value put into {size} in the registry's text paths")
    ap.add_argument("--file", action="append", default=[], metavar="KEY=PATH",
                    help="override one new language's data file, e.g. hi=runs/single/hin_Deva/data_big/hin_Deva_3gb.txt")
    ap.add_argument("--langs", nargs="+", default=None,
                    help="new languages to include (keys of the language registry; default: all)")
    ap.add_argument("--required-chars-models", nargs="*", default=None,
                    help="default: the EU tokenizer plus one model per selected language")
    ap.add_argument("--margin", type=float, default=0.02)
    ap.add_argument("--band", type=float, default=0.03)
    ap.add_argument("--eu-tol", type=float, default=0.005)
    ap.add_argument("--en-tol", type=float, default=0.01)
    ap.add_argument("--en-floor", type=float, default=0.40)
    ap.add_argument("--k", type=float, default=10.0, help="share change exponent (1/elasticity of c/t to share)")
    ap.add_argument("--max-iters", type=int, default=12)
    ap.add_argument("--eu-max-step", type=float, default=1.25, help="largest share increase per round for an EU language")
    ap.add_argument("--hf-models", nargs="*", default=["Qwen/Qwen3-8B", "openai/gpt-oss-20b", "google/gemma-3-4b-it"])
    ap.add_argument("--targets-json", default=None, help="skip HF baselines; JSON {flores_code: target c/t}")
    ap.add_argument("--flores-dir", default=flores_dir_default(), help="local FLORES+ copy (env FLORES_DIR)")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--eu-parts-dir", default=None,
                    help="where the EU-language text files are (default: <eu-data-dir>/parts)")
    ap.add_argument("--init-from", default=None, help="iterations.csv of an earlier tuning run to start from")
    ap.add_argument("--init-iter", type=int, default=None, help="round of --init-from to start from (default: last)")
    ap.add_argument("--eu-data-dir", required=True,
                    help="EU mix dir with stats.json and parts/ (en, code, math), made by build_baby_mix.py "
                         "or build_flag_mix.py")
    ap.add_argument("--eu-stats", default=None,
                    help="shares file to use (default <eu-data-dir>/stats.json), e.g. <eu-data-dir>/stats_t0.3.json")
    ap.add_argument("--init-only-new", action="store_true",
                    help="with --init-from: take only the new languages' shares (the run used another EU base)")
    ap.add_argument("--eu-eval", choices=["suite", "floresplus"], default="suite",
                    help="EU languages and English measured on the v2 suite's 200 FLORES sentences, "
                         "or on full FLORES+ (--flores-splits)")
    ap.add_argument("--cm-tol", type=float, default=None,
                    help="also keep code (v2 suite Python) and math (MATH+GSM8K) within this fraction of the reference, "
                         "raising their share like an EU language (default: not checked; needs extra code/math text, "
                         "build_baby_mix.py --cm-extra)")
    ap.add_argument("--eu-lower", action="store_true",
                    help="also lower an EU language's extra share (never below its base share) when it is more than "
                         "--eu-tol better than the reference, aiming at --eu-lower-to; frees room for English, code and "
                         "the new languages once a bigger vocabulary has made the EU languages comfortably better than v2")
    ap.add_argument("--eu-lower-to", type=float, default=1.0025,
                    help="with --eu-lower: the EU chars/token ratio vs the reference to aim for (default 1.0025)")
    ap.add_argument("--allow-missing-pins", action="store_true",
                    help="train without a language's pinned characters when its 64k model is missing (default: stop)")
    ap.add_argument("--allow-flores-fallback", action="store_true",
                    help="tune on the v2 suite's FLORES-200 sentences for languages whose FLORES+ fails to load "
                         "(default: stop with an error)")
    ap.add_argument("--flores-splits", nargs="+", default=["devtest"], help="FLORES+ splits for all FLORES+ sets")
    ap.add_argument("--req-base", required=True,
                    help="model whose characters are always pinned (the EU-only proxy trained on the EU mix)")
    args = ap.parse_args()

    repo = require_repo(args.repo)
    args.repo = str(repo)
    if args.eu_ref is None:
        args.eu_ref = str(repo / "spm_v2_262k")
    NEW.update(load_languages(args.lang_config))
    if args.langs is None:
        args.langs = list(NEW)
    unknown = [k for k in args.langs if k not in NEW]
    if unknown:
        raise SystemExit(f"unknown --langs {unknown}; known: {list(NEW)} (from {args.lang_config})")
    if args.zh_file:
        args.file.append(f"zh_hans={args.zh_file}")
    if args.hant_file:
        args.file.append(f"zh_hant={args.hant_file}")
    if args.eu_parts_dir is None:
        args.eu_parts_dir = str(Path(args.eu_data_dir) / "parts")

    root = Path(args.root).resolve()
    out = root / args.out_dir
    (out / "models").mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------ sources and fixed shares
    stats_file = root / (args.eu_stats or Path(args.eu_data_dir) / "stats.json")
    eu_stats = json.loads(stats_file.read_text())
    log(f"EU base shares from {stats_file}")
    total = eu_stats["total_bytes"]
    parts = root / args.eu_data_dir / "parts"
    fixed = {k: v for k, v in eu_stats["shares"].items() if k != "en" and v > 0}
    eu_langs = [k for k in fixed if k not in ("code", "math")]
    eu_parts = root / args.eu_parts_dir
    sources = {k: parts / f"{k}.txt" for k in ["en", "code", "math"] if k in fixed or k == "en"}
    for k in eu_langs:
        p = eu_parts / f"{k}.txt"
        sources[k] = p if p.is_file() and p.stat().st_size > 0 else parts / f"{k}.txt"
    for k in [k for k, p in sources.items() if not p.is_file()]:
        log(f"[skip] no text for {k} ({sources[k]}); dropping it from the mix")
        del sources[k]
        fixed.pop(k, None)
        if k in eu_langs:
            eu_langs.remove(k)
    log(f"EU-language text for {len(eu_langs)} languages "
        f"({sum(1 for k in eu_langs if sources[k].parent == eu_parts)} from {eu_parts})")
    new_files = {k: root / e["text"].replace("{size}", args.single_size) for k, e in NEW.items()}
    for spec in args.file:
        k, _, pth = spec.partition("=")
        if k not in NEW or not pth:
            raise SystemExit(f"--file expects KEY=PATH with KEY in {list(NEW)}: {spec}")
        new_files[k] = root / pth
        log(f"data file for {k}: {new_files[k]}")
    new = [k for k in NEW if k in args.langs and new_files[k].is_file()]
    missing = [k for k in args.langs if k not in new]
    for k in missing:
        log(f"[missing] no data for {k}: {new_files[k]}")
    if missing:
        raise SystemExit(f"no training text for {missing}: build it first (a language is never dropped silently)")
    sources.update({k: new_files[k] for k in new})
    avail = {k: p.stat().st_size for k, p in sources.items()}
    log(f"corpus size per round {total / GiB:.2f} GiB; EU languages {len(eu_langs)}; new {new}")

    # ------------------------------------------------ eval sets
    sets = defaultdict(list)
    with open(Path(args.repo) / "spm" / "v2_eval_suite.jsonl", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            sets[f"{o['domain']}:{o['lang']}"].append(o["text"])
    for k in new:
        code = NEW[k]["flores"]
        sets[f"floresplus:{code}"] = load_flores_splits(code, args.flores_splits, args.flores_dir, args.cache_dir)
    empty = [k for k in new if not sets[f"floresplus:{NEW[k]['flores']}"]]
    if empty:
        raise SystemExit(f"FLORES+ missing for new languages {empty}: their targets are measured on it; "
                         "check `hf auth whoami` and access to openlanguagedata/flores_plus, or set FLORES_DIR")
    if args.eu_eval == "floresplus":
        missing = []
        for l in ["en"] + eu_langs:
            code = flores_code(l, args.flores_dir)
            texts = load_flores_splits(code, args.flores_splits, args.flores_dir, args.cache_dir) if code else []
            if texts:
                sets[f"flores:{l}"] = texts
            else:
                missing.append(l)
                log(f"[warn] no FLORES+ for {l}; keeping the v2 suite's sentences")
        if missing and not args.allow_flores_fallback:
            raise SystemExit(f"FLORES+ missing for {len(missing)} languages ({' '.join(missing)}): check `hf auth whoami` "
                             "and access to openlanguagedata/flores_plus, or pass --allow-flores-fallback")
        log(f"EU languages measured on FLORES+ {'+'.join(args.flores_splits)}")
    sets = dict(sets)

    # ------------------------------------------------ reference + targets
    ref = evaluate(root / args.eu_ref / "tokenizer.model", sets)
    tfile = out / "targets.json"
    if args.targets_json:
        targets = json.loads((root / args.targets_json).read_text())
    elif tfile.is_file():
        targets = json.loads(tfile.read_text())
    else:
        best = {}
        for name in args.hf_models:
            try:
                t = HfTok(name, args.cache_dir)
            except Exception as e:
                log(f"[skip] baseline {name}: {e}")
                continue
            for k in new:
                code = NEW[k]["flores"]
                texts = sets[f"floresplus:{code}"]
                cpt = sum(len(x) for x in texts) / t.count(texts)[0]
                if cpt > best.get(code, (0, ""))[0]:
                    best[code] = (cpt, name)
        targets = {code: {"target": v * (1 + args.margin), "best_external": v, "by": n} for code, (v, n) in best.items()}
    tfile.write_text(json.dumps(targets, indent=2))
    for code, t in targets.items():
        if isinstance(t, (int, float)):
            targets[code] = {"target": float(t), "best_external": None, "by": "given"}
    log("targets: " + ", ".join(f"{c} {t['target']:.3f}" for c, t in targets.items()))
    for k in [k for k in new if NEW[k]["flores"] not in targets]:
        log(f"[skip] no target for {k} (no baseline could be evaluated); dropping it")
        new.remove(k)
        del sources[k]

    # ------------------------------------------------ pinned characters
    req = set()
    req_models = args.required_chars_models
    if req_models is None:
        req_models = [args.req_base] + [NEW[k]["pin_model"] for k in new]
    for m in req_models:
        p = root / m / "tokenizer.model"
        if p.is_file():
            req |= set(single_chars(p))
        elif args.allow_missing_pins:
            log(f"[skip] pinned-chars model missing: {p}")
        else:
            raise SystemExit(f"pinned-chars model missing: {p} (train it first, or pass --allow-missing-pins)")
    req_file = out / "required_chars.txt"
    req_file.write_text("".join(sorted(req)), encoding="utf-8")
    log(f"pinning {len(req)} characters")

    # ------------------------------------------------ loop
    shares = dict(fixed)
    shares.update({k: NEW[k]["start_share"] for k in new})
    if args.init_from:
        prev = list(csv.DictReader(open(root / args.init_from)))
        row = next(r for r in prev if int(r["iter"]) == args.init_iter) if args.init_iter else prev[-1]
        for k in new:
            if row.get(f"share_{k}"):
                shares[k] = float(row[f"share_{k}"])
        if not args.init_only_new:
            for l in eu_langs:
                if row.get(f"eushare_{l}"):
                    shares[l] = float(row[f"eushare_{l}"])
            for c in CM:
                if row.get(f"cmshare_{c}"):
                    shares[c] = float(row[f"cmshare_{c}"])
        log(f"starting from round {row['iter']} of {args.init_from}"
            + (" (new-language shares only)" if args.init_only_new else ""))
        # shares in iterations.csv are rounded to 5 decimals: a run that ended exactly at the English
        # floor can come back a hair below it; scale the other shares down to fit
        rest = sum(v for k, v in shares.items() if k != "en")
        if 1.0 - args.en_floor < rest < 1.0 - args.en_floor + 0.01:
            for k in shares:
                if k != "en":
                    shares[k] *= (1.0 - args.en_floor) / rest
    # starting shares that leave English below its floor (e.g. new-language shares taken from a run on a
    # base with more English): scale the new languages down to fit; the loop then moves share between them
    rest = sum(v for k, v in shares.items() if k != "en")
    if rest > 1.0 - args.en_floor + 1e-9:
        room = 1.0 - args.en_floor - sum(v for k, v in shares.items() if k not in new and k != "en")
        cur = sum(shares[k] for k in new)
        if room <= 0:
            raise SystemExit(f"the EU base alone leaves English below its {args.en_floor:.0%} floor")
        for k in new:
            shares[k] *= room / cur
        log(f"start shares of the new languages scaled by {room / cur:.3f} to keep English at its "
            f"{args.en_floor:.0%} floor ({cur:.1%} -> {room:.1%} of the text)")
    base_eu = {k: fixed[k] for k in eu_langs}
    rows, best_iter = [], None
    stop, out_of_text = "max_iters", []
    for it in range(1, args.max_iters + 1):
        shares["en"] = 1.0 - sum(v for k, v in shares.items() if k != "en")
        if shares["en"] < args.en_floor - 1e-6:
            log(f"STOP: English share would be {shares['en']:.3f} < floor {args.en_floor}: "
                f"targets not reachable at vocab {args.vocab} with these settings")
            stop = "en_floor"
            break
        budgets = {k: min(avail[k], int(shares[k] * total)) for k in sources}
        short = [k for k in sources if shares[k] * total > avail[k] * 1.001]
        if short:
            log(f"  data-limited sources (using all available): {short}")
        name = f"iter_{it:02d}"
        corpus = out / "corpus.txt"
        log(f"{name}: building corpus (en {shares['en']:.3f}; " +
            ", ".join(f"{k} {shares[k]:.4f}" for k in new) + ")")
        written = build_corpus(sources, budgets, corpus)
        mdir = out / "models" / name
        log(f"{name}: training vocab {args.vocab}")
        with open(out / "logs" / f"{name}.log", "w") as lf:
            rc = subprocess.call([sys.executable, "-u", str(Path(__file__).with_name("train_spm_ext.py")),
                                  "--repo", args.repo, "--input", str(corpus), "--output_dir", str(mdir),
                                  "--vocab_size", str(args.vocab), "--required-chars-file", str(req_file)],
                                 stdout=lf, stderr=subprocess.STDOUT)
        if rc != 0:
            log(f"{name}: training FAILED (see {out / 'logs' / (name + '.log')})")
            stop = "train_failed"
            break
        res = evaluate(mdir / "tokenizer.model", sets)

        # ---- status
        status, ok = {}, True
        for k in new:
            code = NEW[k]["flores"]
            r = res[f"floresplus:{code}"]["cpt"] / targets[code]["target"]
            status[k] = r
            ok &= 1.0 <= r <= 1.0 + args.band
        eu_ratio = {l: res[f"flores:{l}"]["cpt"] / ref[f"flores:{l}"]["cpt"] for l in eu_langs if f"flores:{l}" in res}
        en_ratio = res["flores:en"]["cpt"] / ref["flores:en"]["cpt"]
        other = {k: res[k]["cpt"] / ref[k]["cpt"] for k in res if k.split(":")[0] in ("code", "math", "pdf", "chat")}
        worst_l = min(eu_ratio, key=eu_ratio.get)
        ok &= eu_ratio[worst_l] >= 1 - args.eu_tol
        cm_ratio = {c: other[d] for c, d in CM.items() if args.cm_tol is not None and d in other and c in shares}
        if cm_ratio:
            ok &= min(cm_ratio.values()) >= 1 - args.cm_tol
        en_ok = en_ratio >= 1 - args.en_tol
        row = {"iter": it, "en_share": round(shares["en"], 4),
               **{f"share_{k}": round(shares[k], 5) for k in new},
               **{f"vs_target_{k}": round(status[k], 4) for k in new},
               **{f"cpt_{k}": round(res["floresplus:" + NEW[k]["flores"]]["cpt"], 4) for k in new},
               "en_vs_ref": round(en_ratio, 4), "eu_worst": f"{worst_l} {eu_ratio[worst_l]:.4f}",
               "eu_mean_vs_ref": round(sum(eu_ratio.values()) / len(eu_ratio), 4),
               **{f"{k}_vs_ref": round(v, 4) for k, v in sorted(other.items())},
               **{f"eushare_{l}": round(shares[l], 5) for l in eu_langs if shares[l] > base_eu[l] * 1.0001},
               **{f"cmshare_{c}": round(shares[c], 5) for c in cm_ratio},
               "converged": ok and en_ok}
        rows.append(row)
        log(f"{name}: " + ", ".join(f"{k} {status[k]:.3f}" for k in new) +
            f" | EU worst {worst_l} {eu_ratio[worst_l]:.4f} | en {en_ratio:.4f}" +
            "".join(f" | {c} {v:.4f}" for c, v in cm_ratio.items()))
        write_reports(out, rows, targets, new, args, len(req), fixed)
        if ok and en_ok:
            best_iter = name
            log(f"CONVERGED at {name}")
            stop = "converged"
            break
        if ok and not en_ok:
            log(f"STOP: all language targets met but English lost {1 - en_ratio:.2%} (> {args.en_tol:.0%})")
            stop = "en_tol"
            break

        # ---- update shares
        before = dict(shares)
        for k in new:
            r = status[k]
            if r < 1.0:
                f = min(2.0, (1.005 / r) ** args.k)
            elif r > 1.0 + args.band:
                f = max(0.7, ((1.0 + args.band / 2) / r) ** args.k)
            else:
                f = 1.0
            shares[k] = min(shares[k] * f, avail[k] / total)
        capped = []
        for l, r in eu_ratio.items():
            if r < 1 - args.eu_tol:
                want = shares[l] * min(args.eu_max_step, ((1 - args.eu_tol / 2) / r) ** args.k)
                shares[l] = max(shares[l], min(want, avail[l] / total))
                if want > avail[l] / total * 1.001:
                    capped.append(l)
            elif args.eu_lower and r > 1 + args.eu_tol and shares[l] > base_eu[l] * 1.0001:
                f = max(1 / args.eu_max_step, (args.eu_lower_to / r) ** args.k)
                shares[l] = max(base_eu[l], shares[l] * f)
        for c, r in cm_ratio.items():
            if r < 1 - args.cm_tol:
                want = shares[c] * min(args.eu_max_step, ((1 - args.cm_tol / 2) / r) ** args.k)
                shares[c] = max(shares[c], min(want, avail[c] / total))
                if want > avail[c] / total * 1.001:
                    capped.append(c)
        out_of_text = capped
        if capped:
            log(f"  out of text (need more data to raise their share): {capped}")
        # keep English at or above the floor: if the proposed increases don't fit, use only the room left
        en_next = 1.0 - sum(v for k, v in shares.items() if k != "en")
        if en_next < args.en_floor:
            inc = {k: shares[k] - before[k] for k in shares if k != "en" and shares[k] > before[k]}
            total_inc = sum(inc.values())
            room = total_inc - (args.en_floor - en_next)
            if room <= 1e-6:
                for k in inc:
                    shares[k] = before[k]
                log(f"STOP: English is at its {args.en_floor:.0%} floor and targets are not all met: "
                    f"this round is the best this vocab size allows under the floor")
                stop = "en_floor"
                break
            f = room / total_inc
            for k, d in inc.items():
                shares[k] = before[k] + d * f
            log(f"  English floor reached: using {f:.0%} of the proposed share increases")
        if all(abs(shares[k] - before[k]) < 1e-9 for k in shares if k != "en"):
            log("STOP: shares no longer change (stuck); see the message above for languages out of text")
            stop = "stuck"
            break
    corpus = out / "corpus.txt"
    if corpus.exists():
        corpus.unlink()
    # machine-readable outcome (used by run_vocab_search.sh)
    (out / "result.json").write_text(json.dumps({
        "vocab": args.vocab, "converged": best_iter is not None, "best_iter": best_iter,
        "stop": stop, "out_of_text": out_of_text, "rounds": len(rows),
        "last": rows[-1] if rows else None}, indent=2, default=str))
    log(f"done; converged: {best_iter or 'no'}; stop: {stop}; see {out / 'summary.md'}")


def write_reports(out, rows, targets, new, args, n_req, base):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(out / "iterations.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    md = ["# Mix tuning", "",
          f"vocab {args.vocab}; pinned characters {n_req}; new-language target = best external x {1 + args.margin:.2f} "
          f"(band +{args.band:.0%}); EU tolerance {args.eu_tol:.1%}; English tolerance {args.en_tol:.0%}, floor {args.en_floor:.0%}; "
          f"reference (ref) = {args.eu_ref}; EU eval = {args.eu_eval}" +
          (f"; code/math tolerance {args.cm_tol:.1%}" if args.cm_tol is not None else ""), "",
          "Targets (FLORES+ chars/token): " + ", ".join(
              f"{c} {t['target']:.3f}" + (f" ({t['by'].split('/')[-1]} {t['best_external']:.3f})" if t.get("best_external") else "")
              for c, t in targets.items()), "",
          "Shares and result vs target (1.000 = exactly on target) per round:", "",
          "| iter | English | " + " | ".join(new) + " | EU worst vs ref | English vs ref | code / math vs ref | done |",
          "|" + "---|" * (len(new) + 6)]
    for r in rows:
        cells = [str(r["iter"]), f"{r['en_share']:.1%}"]
        cells += [f"{r[f'share_{k}']:.2%} → {r[f'vs_target_{k}']:.3f}" for k in new]
        cm = [f"{r[k]:.4f}" for k in ("code:Python_vs_ref", "math:math_gsm_vs_ref") if k in r]
        if "cmshare_code" in r or "cmshare_math" in r:
            cm.append(f"(shares {r.get('cmshare_code', base.get('code', 0)):.1%} / {r.get('cmshare_math', base.get('math', 0)):.1%})")
        cells += [r["eu_worst"], f"{r['en_vs_ref']:.4f}", " / ".join(cm[:2]) + (" " + cm[2] if len(cm) > 2 else ""),
                  "yes" if r["converged"] else ""]
        md.append("| " + " | ".join(cells) + " |")
    last = rows[-1]
    md += ["", "Last round, other domains vs ref: " +
           ", ".join(f"{k[:-7]} {v:.4f}" for k, v in last.items() if k.endswith("_vs_ref") and k not in ("en_vs_ref",)),
           "", "EU languages given extra share: " +
           (", ".join(f"{k[8:]} {v:.3%}" for k, v in last.items() if k.startswith("eushare_")) or "none")]
    cm_last = {k[8:]: v for k, v in last.items() if k.startswith("cmshare_")}
    if cm_last:
        md += ["", f"Code/math shares (base code {base.get('code', 0):.0%}, math {base.get('math', 0):.0%}): " + ", ".join(f"{k} {v:.2%}" for k, v in cm_last.items())]
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
