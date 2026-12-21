"""Shared settings for the scripts: where the work dir and the tokenizer repo are, and the language registry.

Two locations, both outside this repo:
  work dir        data, models, runs and logs (--root, env TOKMIX_WORK, default: the current directory)
  tokenizer repo  the OpenEuroLLM tokenizer repo (--repo, env TOKENIZER_REPO): train_spm_bpe, the v2 eval
                  suite (spm/v2_eval_suite.jsonl, spm/eu_lang_val.jsonl) and the v2 model (spm_v2_262k/)
"""
import json
import os
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_LANG_CONFIG = CODE_DIR / "configs" / "languages.json"


def work_dir_default():
    return os.environ.get("TOKMIX_WORK", ".")


def tokenizer_repo_default():
    return os.environ.get("TOKENIZER_REPO")


def flores_dir_default():
    """Local FLORES+ copy (<dir>/<split>/<code>.jsonl), env FLORES_DIR; None = download from Hugging Face."""
    return os.environ.get("FLORES_DIR") or None


def require_repo(repo):
    if not repo:
        raise SystemExit("no tokenizer repo: pass --repo or set TOKENIZER_REPO "
                         "(the OpenEuroLLM tokenizer repo with spm/ and spm_v2_262k/)")
    p = Path(repo)
    if not (p / "spm").is_dir():
        raise SystemExit(f"{p} does not look like the tokenizer repo (no spm/ folder)")
    return p


def load_languages(path=None):
    """Language registry: key -> {flores, start_share, text, pin_model}.

    text and pin_model are paths relative to the work dir; {code} is the FLORES+ code and {size} the
    --single-size value. Entries without text/pin_model take them from "_defaults".
    """
    path = Path(path or DEFAULT_LANG_CONFIG)
    cfg = json.loads(path.read_text(encoding="utf-8"))
    defaults = cfg.get("_defaults", {})
    langs = {}
    for key, entry in cfg.items():
        if key.startswith("_"):
            continue
        e = {**defaults, **entry}
        for field in ("flores", "start_share", "text", "pin_model"):
            if field not in e:
                raise SystemExit(f"{path}: language {key} has no '{field}'")
        e["text"] = e["text"].replace("{code}", e["flores"])
        e["pin_model"] = e["pin_model"].replace("{code}", e["flores"])
        langs[key] = e
    return langs
