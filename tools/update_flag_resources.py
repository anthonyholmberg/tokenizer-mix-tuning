#!/usr/bin/env python3
"""Copy what build_flag_mix.py needs from a checkout of OpenEuroLLM/training-data-collection.

  git clone --depth 1 https://github.com/OpenEuroLLM/training-data-collection
  python tools/update_flag_resources.py training-data-collection

Writes scripts/resources/flag/:
  stable.csv           the flag training plan (flag/sonata/stable.csv): token budget per dataset, part, language
  release_counts.csv   characters, tokens and documents per release part (flag/*/counts/**/release.json)
  release_files.json   every release .jsonl.zst with its size (flag/manifest.json)
  SOURCE.txt           commit of the checkout these came from
"""
import argparse
import csv
import json
import re
import shutil
import subprocess
from pathlib import Path

LANG = re.compile(r"([a-z]{3}_[A-Z][a-z]{3})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkout", help="local clone of OpenEuroLLM/training-data-collection")
    repo = Path(ap.parse_args().checkout)
    flag = repo / "flag"
    out = Path(__file__).resolve().parent.parent / "scripts" / "resources" / "flag"
    out.mkdir(parents=True, exist_ok=True)

    shutil.copyfile(flag / "sonata" / "stable.csv", out / "stable.csv")

    rows = []
    for f in sorted(flag.glob("*/counts/**/release.json")):
        ds = f.relative_to(flag).parts[0]
        sub = "/".join(f.relative_to(flag / ds / "counts").parts[:-1])
        d = json.loads(f.read_text())
        langs = LANG.findall(sub)
        rows.append({"dataset": ds, "sub": sub, "lang": langs[-1] if langs else "",
                     "chars": d.get("characters"), "tokens": d.get("tokens"), "documents": d.get("documents"),
                     "files": d.get("files"), "tokenizer": d.get("tokenizer")})
    with open(out / "release_counts.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    files = []
    for line in (flag / "manifest.json").read_text().splitlines():
        if line.strip():
            m = json.loads(line)
            if "/release/" in m["path"] and m["path"].endswith(".jsonl.zst"):
                files.append({"path": m["path"], "size": m["size"]})
    (out / "release_files.json").write_text(json.dumps(files, indent=0))

    try:
        commit = subprocess.run(["git", "-C", str(repo), "log", "-1", "--format=%H %cd"],
                                capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        commit = "unknown"
    (out / "SOURCE.txt").write_text(f"OpenEuroLLM/training-data-collection {commit}\n")
    print(f"{out}: plan rows {sum(1 for _ in open(out / 'stable.csv')) - 1}, count parts {len(rows)}, "
          f"release files {len(files)} ({commit})")


if __name__ == "__main__":
    main()
