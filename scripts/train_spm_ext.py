#!/usr/bin/env python3
"""Train a tokenizer with the tokenizer repo's spm/train_spm_tok.py (v2's recipe), with two optional extras.

Every v2 setting comes from the repo's train_spm_bpe(); this wrapper only
  * adds SentencePiece's `required_chars` (characters kept regardless of
    character_coverage), taken from the single characters of another model,
  * defaults input_sentence_size to 1e9 so proxy corpora are used in full,
and logs wall time and peak memory.

  train_spm_ext.py --input a.txt,b.txt --output_dir models/x --vocab_size 262144 \
      [--repo <tokenizer repo>] [--required-chars-from models/zh_1gb_v64k/tokenizer.model]
"""
import argparse
import json
import resource
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import require_repo, tokenizer_repo_default  # noqa: E402


def single_chars(model_path):
    from sentencepiece import sentencepiece_model_pb2 as pb
    m = pb.ModelProto()
    m.ParseFromString(Path(model_path).read_bytes())
    normal = pb.ModelProto.SentencePiece.NORMAL
    return "".join(p.piece for p in m.pieces if p.type == normal and len(p.piece) == 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=tokenizer_repo_default(), help="tokenizer repo (env TOKENIZER_REPO)")
    ap.add_argument("--input", required=True, help="comma-separated text files")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--vocab_size", type=int, required=True)
    ap.add_argument("--character_coverage", type=float, default=0.9995)
    ap.add_argument("--input_sentence_size", type=int, default=1_000_000_000)
    ap.add_argument("--required-chars-from", default=None)
    ap.add_argument("--required-chars-file", default=None, help="UTF-8 file whose characters are all pinned")
    args = ap.parse_args()

    sys.path.insert(0, str(require_repo(args.repo) / "spm"))
    import sentencepiece as spm
    import train_spm_tok as T

    extra = {}
    if args.required_chars_from:
        extra["required_chars"] = single_chars(args.required_chars_from)
        print(f"required_chars: {len(extra['required_chars'])} characters from {args.required_chars_from}", flush=True)
    if args.required_chars_file:
        chars = "".join(sorted(set(Path(args.required_chars_file).read_text(encoding="utf-8")) - {"\n", "\r"}))
        extra["required_chars"] = "".join(sorted(set(extra.get("required_chars", "")) | set(chars)))
        print(f"required_chars: {len(extra['required_chars'])} characters (incl. {args.required_chars_file})", flush=True)

    orig = spm.SentencePieceTrainer.Train

    def patched(*a, **kw):
        kw.update(extra)
        return orig(*a, **kw)

    spm.SentencePieceTrainer.Train = staticmethod(patched)

    t0 = time.time()
    T.train_spm_bpe(
        input_files=[s for s in args.input.split(",") if s],
        output_dir=args.output_dir,
        vocab_size=args.vocab_size,
        character_coverage=args.character_coverage,
        input_sentence_size=args.input_sentence_size,
        num_unused=128,
        unused_token_prefix="<unused_>",
    )
    info = {"output_dir": args.output_dir, "seconds": round(time.time() - t0, 1),
            "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2, 2),
            "required_chars": len(extra.get("required_chars", ""))}
    Path(args.output_dir, "train_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
