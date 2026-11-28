from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

from src.utils import config

REQUIRED_FIELDS: tuple[str, ...] = ("id", "label_ms", "category", "preview_asset")
SNAKE_CASE_PATTERN = re.compile(r"^[a-z][a-z0-9]*(?:_[a-z0-9]+)*$")

_CACHE: dict[Path, list[dict[str, str]]] = {}


def canonical_class_id(class_id: str) -> str:
    """Match alternate sign forms in practice without merging classifier outputs."""
    return re.sub(r"_2$", "", class_id.strip())


class VocabularyValidationError(ValueError):
    """Raised when bim_dictionary.json fails structural or content validation."""


def clear_vocabulary_cache() -> None:
    """Clear the cached vocabulary entries (useful for testing or reloading)."""
    _CACHE.clear()


def _validate_dictionary(payload: Any, source_path: Path) -> list[dict[str, str]]:
    if not isinstance(payload, dict):
        raise VocabularyValidationError(
            f"Invalid top-level structure in {source_path}: expected JSON object, got {type(payload).__name__}."
        )

    version = payload.get("version")
    if not isinstance(version, str) or not version.strip():
        raise VocabularyValidationError(
            f"Invalid or missing 'version' field in {source_path}."
        )

    entries = payload.get("entries")
    if not isinstance(entries, list) or len(entries) == 0:
        raise VocabularyValidationError(
            f"Invalid 'entries' field in {source_path}: expected a non-empty list."
        )

    seen_ids: set[str] = set()
    seen_previews: set[str] = set()
    validated_entries: list[dict[str, str]] = []

    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise VocabularyValidationError(
                f"Entry at index {idx} in {source_path} must be a JSON object."
            )

        missing = [field for field in REQUIRED_FIELDS if field not in entry]
        if missing:
            raise VocabularyValidationError(
                f"Entry at index {idx} in {source_path} is missing required field(s): {missing}."
            )

        cleaned_entry: dict[str, str] = {}
        for field in REQUIRED_FIELDS:
            value = entry[field]
            if not isinstance(value, str) or not value.strip():
                raise VocabularyValidationError(
                    f"Entry at index {idx} in {source_path} has empty or non-string '{field}'."
                )
            cleaned_entry[field] = value.strip()

        vocab_id = cleaned_entry["id"]
        if not SNAKE_CASE_PATTERN.match(vocab_id):
            raise VocabularyValidationError(
                f"Entry at index {idx} has invalid ID '{vocab_id}': must be lowercase snake_case."
            )

        if vocab_id in seen_ids:
            raise VocabularyValidationError(
                f"Duplicate vocabulary ID '{vocab_id}' found at index {idx} in {source_path}."
            )
        seen_ids.add(vocab_id)

        preview_asset = cleaned_entry["preview_asset"]
        if preview_asset in seen_previews:
            raise VocabularyValidationError(
                f"Duplicate preview_asset '{preview_asset}' found at index {idx} in {source_path}."
            )
        seen_previews.add(preview_asset)

        validated_entries.append(cleaned_entry)

    return validated_entries


def load_vocabulary(dictionary_path: Path | str | None = None) -> list[dict[str, str]]:
    """Load and validate the BIM vocabulary dictionary once, preserving class order."""
    target_path = Path(dictionary_path) if dictionary_path is not None else Path(config.DICTIONARY_PATH)
    resolved_path = target_path.resolve()

    if resolved_path in _CACHE:
        return copy.deepcopy(_CACHE[resolved_path])

    if not resolved_path.is_file():
        raise FileNotFoundError(f"Vocabulary dictionary not found: {resolved_path}")

    try:
        with resolved_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
    except json.JSONDecodeError as exc:
        raise VocabularyValidationError(
            f"Malformed JSON in {resolved_path}: {exc}"
        ) from exc

    validated = _validate_dictionary(payload, resolved_path)
    _CACHE[resolved_path] = validated
    return copy.deepcopy(validated)


def get_class_ids(dictionary_path: Path | str | None = None) -> list[str]:
    """Return ordered vocabulary IDs matching model class indices."""
    return [entry["id"] for entry in load_vocabulary(dictionary_path)]


def get_id_to_index(dictionary_path: Path | str | None = None) -> dict[str, int]:
    """Return a mapping from vocabulary ID to its integer class index."""
    return {entry["id"]: idx for idx, entry in enumerate(load_vocabulary(dictionary_path))}
