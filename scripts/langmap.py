"""Language keys used across the scripts and their codes in FLORES+ and the baby collection.

Keys are the v2 eval suite's two-letter codes (plus 'en'). Each maps to candidate
codes; the first one that exists in the data source is used.
"""
import json
from pathlib import Path

NAMES = {"en": "English", "bg": "Bulgarian", "bs": "Bosnian", "ca": "Catalan", "cs": "Czech", "da": "Danish",
         "de": "German", "el": "Greek", "es": "Spanish", "et": "Estonian", "eu": "Basque", "fi": "Finnish",
         "fr": "French", "ga": "Irish", "gl": "Galician", "hr": "Croatian", "hu": "Hungarian", "is": "Icelandic",
         "it": "Italian", "ka": "Georgian", "lt": "Lithuanian", "lv": "Latvian", "mk": "Macedonian", "mt": "Maltese",
         "nl": "Dutch", "no": "Norwegian", "pl": "Polish", "pt": "Portuguese", "ro": "Romanian", "sk": "Slovak",
         "sl": "Slovenian", "sq": "Albanian", "sr": "Serbian", "sv": "Swedish", "tr": "Turkish", "uk": "Ukrainian"}

# FLORES+ file codes (devtest/<code>.jsonl)
FLORES = {"en": ["eng_Latn"], "bg": ["bul_Cyrl"], "bs": ["bos_Latn"], "ca": ["cat_Latn"], "cs": ["ces_Latn"],
          "da": ["dan_Latn"], "de": ["deu_Latn"], "el": ["ell_Grek"], "es": ["spa_Latn"],
          "et": ["ekk_Latn", "est_Latn"], "eu": ["eus_Latn"], "fi": ["fin_Latn"], "fr": ["fra_Latn"],
          "ga": ["gle_Latn"], "gl": ["glg_Latn"], "hr": ["hrv_Latn"], "hu": ["hun_Latn"], "is": ["isl_Latn"],
          "it": ["ita_Latn"], "ka": ["kat_Geor"], "lt": ["lit_Latn"], "lv": ["lvs_Latn", "lav_Latn"],
          "mk": ["mkd_Cyrl"], "mt": ["mlt_Latn"], "nl": ["nld_Latn"], "no": ["nob_Latn"], "pl": ["pol_Latn"],
          "pt": ["por_Latn"], "ro": ["ron_Latn"], "sk": ["slk_Latn"], "sl": ["slv_Latn"],
          "sq": ["als_Latn", "sqi_Latn"], "sr": ["srp_Cyrl"], "sv": ["swe_Latn"], "tr": ["tur_Latn"],
          "uk": ["ukr_Cyrl"]}

# codes used in the baby release files (all candidates are used: they are different sources)
BABY = dict(FLORES)
BABY["no"] = ["nob_Latn", "nno_Latn"]

EU_KEYS = [k for k in NAMES if k != "en"]

_flores_files = None


def flores_available(flores_dir=None):
    """Set of 'split/code' strings available in FLORES+."""
    global _flores_files
    if _flores_files is not None:
        return _flores_files
    if flores_dir:
        _flores_files = {f"{p.parent.name}/{p.stem}" for p in Path(flores_dir).glob("*/*.jsonl")}
    else:
        from huggingface_hub import HfApi
        try:
            files = HfApi().list_repo_files("openlanguagedata/flores_plus", repo_type="dataset")
        except Exception as e:  # offline, expired login, no access to the gated dataset
            print(f"[warn] cannot list FLORES+ on Hugging Face ({type(e).__name__}: {str(e)[:200]}); "
                  "check `hf auth whoami`, or set FLORES_DIR to a local copy", flush=True)
            files = []
        _flores_files = {f[:-len(".jsonl")] for f in files if f.endswith(".jsonl")}
    return _flores_files


def flores_code(key, flores_dir=None):
    avail = flores_available(flores_dir)
    for c in FLORES.get(key, [key]):
        if f"devtest/{c}" in avail:
            return c
    return None


def load_flores_splits(code, splits=("devtest", "dev"), flores_dir=None, cache_dir=None):
    out = []
    for split in splits:
        if flores_dir:
            path = Path(flores_dir) / split / f"{code}.jsonl"
            if not path.is_file():
                continue
        else:
            from huggingface_hub import hf_hub_download
            try:
                path = hf_hub_download("openlanguagedata/flores_plus", f"{split}/{code}.jsonl",
                                       repo_type="dataset", cache_dir=cache_dir)
            except Exception as e:
                print(f"[warn] FLORES+ {split}/{code}: download failed ({type(e).__name__}: {str(e)[:200]})",
                      flush=True)
                continue
        with open(path, encoding="utf-8") as f:
            out += [json.loads(l)["text"] for l in f if l.strip()]
    return out
