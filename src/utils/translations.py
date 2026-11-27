"""English <-> Bahasa Malaysia label helpers for BIMT UI and English TTS."""

from __future__ import annotations

import json
from pathlib import Path
import re

from src.utils import config

TRANSLATIONS_PATH = config.DATA_DIR / "bim_translations.json"
_CACHE: dict[Path, dict[str, str]] = {}
_VARIANT_SUFFIX = re.compile(r"\s*\(varian\s+(\d+)\)\s*$", re.IGNORECASE)


def load_translations(path: Path | str | None = None) -> dict[str, str]:
    """Load the class_id -> English gloss mapping from ``data/bim_translations.json``."""
    target = Path(path) if path is not None else TRANSLATIONS_PATH
    resolved = target.resolve()
    if resolved in _CACHE:
        return dict(_CACHE[resolved])
    if not resolved.is_file():
        return {}
    payload = json.loads(resolved.read_text(encoding="utf-8"))
    cleaned = {str(k): str(v).strip() for k, v in payload.items() if str(v).strip()}
    _CACHE[resolved] = cleaned
    return dict(cleaned)


def get_english_label(class_id: str, fallback: str = "") -> str:
    """Return the English gloss for ``class_id`` (falls back to ``fallback``)."""
    table = load_translations()
    eng = table.get(class_id.strip(), "").strip()
    return eng or fallback or class_id.replace("_", " ").capitalize()


def get_english_speech(class_id: str, fallback: str = "") -> str:
    """Return a clean spoken English phrase (uses the first option if slash-separated)."""
    eng = get_english_label(class_id, fallback=fallback)
    primary = eng.split("/")[0].strip()
    return primary or eng


def format_bilingual(class_id: str, label_ms: str) -> str:
    """Format a BIM class as ``English (Malay)``, e.g. ``Thank you (Terima kasih)``."""
    ms_clean = label_ms.strip()
    variant_match = _VARIANT_SUFFIX.search(ms_clean)
    if variant_match:
        ms_clean = _VARIANT_SUFFIX.sub(f" v{variant_match.group(1)}", ms_clean).strip()

    eng = get_english_label(class_id, fallback=ms_clean)
    if eng.lower() == ms_clean.lower():
        return eng
    return f"{eng} ({ms_clean})"
