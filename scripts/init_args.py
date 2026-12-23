#!/usr/bin/env python3
"""Print tune_mix.py arguments that start a new tuning run from an earlier one.

  python scripts/init_args.py RUN_DIR [--any]

Prints "--init-from RUN_DIR/iterations.csv --init-iter N" for the earlier run's converged round.
Without --any, prints nothing when that run did not converge (the new run then starts from
tune_mix.py's default guess). With --any, a run that did not converge gives its last round.
Messages go to stderr, so the output can be used directly in a shell command.
"""
import csv
import sys
from pathlib import Path


def main():
    if "-h" in sys.argv or "--help" in sys.argv:
        print(__doc__)
        return
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    any_round = "--any" in sys.argv
    if not args:
        sys.exit(__doc__)
    d = Path(args[0])
    f = d / "iterations.csv"
    if not f.is_file():
        print(f"[init] no {f}; using the default starting guess", file=sys.stderr)
        return
    rows = list(csv.DictReader(open(f)))
    if not rows:
        print(f"[init] {f} is empty; using the default starting guess", file=sys.stderr)
        return
    conv = [r for r in rows if str(r.get("converged")).lower() == "true"]
    if conv:
        r = conv[0]
        print(f"[init] starting from {d}, converged round {r['iter']}", file=sys.stderr)
    elif any_round:
        r = rows[-1]
        print(f"[init] starting from {d}, last round {r['iter']} (did not converge)", file=sys.stderr)
    else:
        print(f"[init] {d} did not converge; using the default starting guess", file=sys.stderr)
        return
    print(f"--init-from {f} --init-iter {r['iter']}")


if __name__ == "__main__":
    main()
