"""Build the canonical 117-class dictionary from official BIM-SIGN metadata."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def display_label(class_id: str, variant_note: str) -> str:
    base = class_id[:-2] if class_id.endswith("_2") else class_id
    label = base.replace("_", " ").capitalize()
    if class_id.endswith("_2") or variant_note.strip():
        label += " (varian 2)" if class_id.endswith("_2") else ""
    return label


def normalized_category(raw: str) -> str:
    return raw.strip().lower().replace("/", "_").replace(" ", "_")


def build_dictionary(vocabulary_csv: Path) -> dict:
    with vocabulary_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = sorted(csv.DictReader(handle), key=lambda row: int(row["gloss_id"]))
    entries = [
        {
            "id": row["gloss_malay"].strip(),
            "label_ms": display_label(row["gloss_malay"].strip(), row.get("variant_note", "")),
            "category": normalized_category(row["semantic_category"]),
            "preview_asset": f"assets/sign_previews/{row['gloss_malay'].strip()}.gif",
        }
        for row in rows
    ]
    if len(entries) != 117:
        raise ValueError(f"Expected 117 BIM-SIGN classes, found {len(entries)}.")
    return {"version": "2.0-full-117", "entries": entries}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("vocabulary_csv", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/bim_dictionary.json"))
    args = parser.parse_args()
    payload = build_dictionary(args.vocabulary_csv)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(payload['entries'])} classes to {args.output}")


if __name__ == "__main__":
    main()
