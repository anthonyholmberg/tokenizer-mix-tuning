#!/usr/bin/env python3
"""Cut a SentencePiece BPE model down to smaller vocab sizes.

SentencePiece BPE learns merges greedily, and each merge doesn't depend on the
target vocab size, so a model trained at vocab V is a model trained at a
smaller vocab N plus extra merges. Model layout (bpe_model_trainer.cc):
  meta pieces (unk/bos/eos/pad, user-defined symbols, 256 byte pieces)
  | learned merges, in merge order (descending score)
  | required single characters (from character_coverage), lowest scores
Cutting to N keeps every meta piece and every single character, plus the
first N - (meta + chars) merges. eval_lang.py compares a truncated model with one
trained directly at that size, if a direct_<name> model dir exists.

Usage:
  truncate_spm.py --model models/zh_1gb_64k/tokenizer.model \
      --sizes 8192 16384 32768 --out-pattern 'models/zh_1gb_v{k}k/tokenizer.model'
"""
import argparse
import json
from pathlib import Path

from sentencepiece import sentencepiece_model_pb2 as pb

NORMAL = pb.ModelProto.SentencePiece.NORMAL


def load(path):
    m = pb.ModelProto()
    m.ParseFromString(Path(path).read_bytes())
    return m


def split_pieces(m):
    fixed, merges = [], []
    for i, p in enumerate(m.pieces):
        if p.type == NORMAL and len(p.piece) > 1:
            merges.append(i)
        else:
            fixed.append(i)
    # merges must already be in descending-score order; check it
    scores = [m.pieces[i].score for i in merges]
    if any(a < b for a, b in zip(scores, scores[1:])):
        raise RuntimeError("merged pieces are not in descending score order; refusing to truncate")
    return fixed, merges


def stats(m):
    fixed, merges = split_pieces(m)
    n_chars = sum(1 for i in fixed if m.pieces[i].type == NORMAL)
    n_meta = len(fixed) - n_chars
    mean_len = (sum(len(m.pieces[i].piece.replace("\u2581", "")) for i in merges) / len(merges)) if merges else 0.0
    return {"vocab": len(m.pieces), "meta": n_meta, "chars": n_chars, "merges": len(merges),
            "content_pieces": n_chars + len(merges), "mean_merge_len_chars": round(mean_len, 3)}


def truncate(m, vocab_size):
    fixed, merges = split_pieces(m)
    budget = vocab_size - len(fixed)
    if budget < 0:
        raise ValueError(f"vocab {vocab_size} < meta+chars {len(fixed)}")
    keep = set(fixed) | set(merges[:budget])
    out = pb.ModelProto()
    out.CopyFrom(m)
    del out.pieces[:]
    out.pieces.extend(p for i, p in enumerate(m.pieces) if i in keep)
    out.trainer_spec.vocab_size = len(out.pieces)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--sizes", type=int, nargs="+", required=True)
    ap.add_argument("--out-pattern", required=True, help="path with {k} = size/1024, e.g. models/x_v{k}k/tokenizer.model")
    args = ap.parse_args()

    m = load(args.model)
    print(json.dumps({"source": args.model, **stats(m)}))
    for n in sorted(args.sizes):
        out_path = Path(args.out_pattern.format(k=f"{n / 1024:g}"))
        try:
            t = truncate(m, n)
        except ValueError as e:
            print(json.dumps({"skipped": n, "reason": str(e)}))
            continue
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(t.SerializeToString())
        print(json.dumps({"wrote": str(out_path), **stats(t)}))


if __name__ == "__main__":
    main()
