"""Unit tests for src/utils/vocabulary.py."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.utils.vocabulary import (
    VocabularyValidationError,
    clear_vocabulary_cache,
    get_class_ids,
    get_id_to_index,
    load_vocabulary,
)


@pytest.fixture(autouse=True)
def _reset_cache() -> None:
    clear_vocabulary_cache()


def _write_dict(tmp_path: Path, payload: object) -> Path:
    path = tmp_path / "bim_dictionary.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def test_load_project_dictionary_succeeds() -> None:
    entries = load_vocabulary()
    assert len(entries) == 117
    ids = {entry["id"] for entry in entries}
    assert "panas" in ids
    assert "panas_2" not in ids
    assert "saya_sayang_awak" in ids
    assert entries[0]["id"] == "abang"
    assert entries[0]["label_ms"] == "Abang"
    assert set(entries[0].keys()) == {"id", "label_ms", "category", "preview_asset"}


def test_class_order_helpers(tmp_path: Path) -> None:
    path = _write_dict(
        tmp_path,
        {
            "version": "1.0",
            "entries": [
                {
                    "id": "terima_kasih",
                    "label_ms": "Terima kasih",
                    "category": "courtesy",
                    "preview_asset": "assets/sign_previews/terima_kasih.gif",
                },
                {
                    "id": "tolong",
                    "label_ms": "Tolong",
                    "category": "assistance",
                    "preview_asset": "assets/sign_previews/tolong.gif",
                },
            ],
        },
    )
    assert get_class_ids(path) == ["terima_kasih", "tolong"]
    assert get_id_to_index(path) == {"terima_kasih": 0, "tolong": 1}


def test_load_vocabulary_caches_single_read(tmp_path: Path) -> None:
    path = _write_dict(
        tmp_path,
        {
            "version": "1.0",
            "entries": [
                {
                    "id": "air",
                    "label_ms": "Air",
                    "category": "common_needs",
                    "preview_asset": "assets/sign_previews/air.gif",
                }
            ],
        },
    )
    first = load_vocabulary(path)
    # Corrupt the file on disk after first load; cached call should still return valid copy
    path.write_text("CORRUPTED", encoding="utf-8")
    second = load_vocabulary(path)
    assert first == second


def test_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    missing_path = tmp_path / "does_not_exist.json"
    with pytest.raises(FileNotFoundError):
        load_vocabulary(missing_path)


def test_malformed_json_rejected(tmp_path: Path) -> None:
    path = tmp_path / "malformed.json"
    path.write_text("{ invalid json", encoding="utf-8")
    with pytest.raises(VocabularyValidationError):
        load_vocabulary(path)


@pytest.mark.parametrize(
    "bad_payload",
    [
        ["not", "a", "dict"],  # invalid top-level structure
        {"version": "", "entries": []},  # invalid version / empty entries
        {"version": "1.0", "entries": "not_a_list"},  # entries not a list
        {"version": "1.0", "entries": []},  # empty entries list
        {
            "version": "1.0",
            "entries": [
                {
                    "id": "air",
                    "label_ms": "Air",
                    "category": "common_needs",
                    # missing preview_asset
                }
            ],
        },
        {
            "version": "1.0",
            "entries": [
                {
                    "id": "air",
                    "label_ms": "   ",  # empty string value
                    "category": "common_needs",
                    "preview_asset": "assets/sign_previews/air.gif",
                }
            ],
        },
        {
            "version": "1.0",
            "entries": [
                {
                    "id": "TerimaKasih",  # not lowercase snake_case
                    "label_ms": "Terima kasih",
                    "category": "courtesy",
                    "preview_asset": "assets/sign_previews/terima_kasih.gif",
                }
            ],
        },
        {
            "version": "1.0",
            "entries": [
                {
                    "id": "baik",
                    "label_ms": "Baik",
                    "category": "courtesy",
                    "preview_asset": "assets/sign_previews/baik.gif",
                },
                {
                    "id": "baik",  # duplicate ID
                    "label_ms": "Baik 2",
                    "category": "courtesy",
                    "preview_asset": "assets/sign_previews/baik_2.gif",
                },
            ],
        },
        {
            "version": "1.0",
            "entries": [
                {
                    "id": "baik",
                    "label_ms": "Baik",
                    "category": "courtesy",
                    "preview_asset": "assets/sign_previews/same.gif",
                },
                {
                    "id": "boleh",
                    "label_ms": "Boleh",
                    "category": "courtesy",
                    "preview_asset": "assets/sign_previews/same.gif",  # duplicate preview path
                },
            ],
        },
    ],
)
def test_invalid_dictionary_rejected(tmp_path: Path, bad_payload: object) -> None:
    path = _write_dict(tmp_path, bad_payload)
    with pytest.raises(VocabularyValidationError):
        load_vocabulary(path)
