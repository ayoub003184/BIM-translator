# Team 1 ↔ Team 2 Alignment Table (temporary)

This is a temporary working table. Both teams use it to agree on shared values before they are fixed in `src/utils/config.py`, `data/bim_dictionary.json` and the model package. It is an internal planning file: remove it before final packaging and don't copy it into the report or slides.

**How to use**
- Write your team's answer in your own column: `✅ yes`, `❌ no`, or `✏️` followed by your suggestion.
- Put longer comments in **Notes** at the bottom, under the item number.
- When both teams say yes, set **Status** to `✅ Agreed`. Team 2 then updates `config.py` to match.
- Please don't edit the other team's column.

**Status key:** `❓ Open` · `💬 Discussing` · `✅ Agreed`

> The final gloss list is still being selected by Team 2 (Data). The items below are about format and rules, so they don't depend on which glosses we pick.

---

## Data

| # | Item | Proposal | Team 1 | Team 2 | Status |
|---|------|----------|--------|--------|--------|
| 1 | Dataset | **BIM-SIGN Pose** ([zenodo.org/records/21631884](https://zenodo.org/records/21631884)), CC BY-NC 4.0. It has 117 glosses, ~130 clips each, MediaPipe Holistic keypoints and no videos. Team 2 picks 20–25 glosses. Any self-recorded data is an optional, separately labelled supplement. Licence and provenance go in Team 2's dataset summary. | | ✅ yes | ❓ Open |
| 2 | Feature version | Use **raw `landmarks_full_1662`**, not `normalized_1662` or `keypoints_258`, so the live extractor can reproduce it exactly. | | ✅ yes | ❓ Open |
| 3 | Landmark order and `feature_dim` | pose 33×4 → face 468×3 → left hand 21×3 → right hand 21×3 = **1662**. Team 2 will verify this against the dataset docs. | | ✅ yes | ❓ Open |
| 4 | Normalization | Training normalization (if any) is recorded in `preprocessing.json`, and the app applies exactly the same step at inference. | | ✅ yes | ❓ Open |
| 5 | Missing landmarks | Zero-filled (fixed in `PROJECT_CONTEXT.md`). | | ✅ yes | ❓ Open |
| 6 | Class IDs and order | Vocabulary IDs use the dataset gloss names (e.g. `terima_kasih`), not its numeric `gloss_id`. The selected glosses are re-indexed **0..N-1 in the order of `data/bim_dictionary.json`**, append only (never insert or reorder), and `label_map.json` follows the same order. | | ✅ yes | ❓ Open |
| 7 | Excluded clips | Skip the 27 clips in the dataset's `review_candidates.csv`: failed extraction, <10 frames, >300 frames, and `.mov` files with no 1662-d data. | | ✅ yes | ❓ Open |
| 8 | Class imbalance | Most glosses have ~120 clips, but `hi` has 404. If it is chosen, either cap it or handle it with class weights. Team 1 to decide. | | ✅ yes | ❓ Open |

## Sequences and split

| # | Item | Proposal | Team 1 | Team 2 | Status |
|---|------|----------|--------|--------|--------|
| 9 | 30-frame slicing | Non-empty clips are 5–712 frames, and 846 have fewer than 30. Team 1's `sequence_slicer.py` handles both padding and trimming. Team 2 uses it to convert the data. ETA? | | ✅ yes | ❓ Open |
| 10 | Live window | At inference the app uses a rolling window of the **last 30 camera frames**. Is this consistent with how the slicer samples frames? Proposed buffer API: `SequenceBuffer` with `push(vector)`, `is_full()`, `get()` and `clear()`. Team 1 confirms or changes it. | | ✅ yes | ❓ Open |
| 11 | File layout | Public: `data/keypoints/raw/<id>/<canonical_id>.npy`, e.g. `raw/terima_kasih/terima_kasih_0001.npy`. Self-recorded: `raw/<id>/self_<signer>_<session>_<nn>.npy` + `self_recording_metadata.csv`. float32, shape (30, 1662). Keypoints are not committed to Git; delivered via a shared drive (see `docs/dataset_summary.md`). | | ✅ yes | ❓ Open |
| 12 | Split | The dataset has **no signer or participant IDs**, and its 80/10/10 split is stratified by gloss only. Team 1 decides the split method. `RANDOM_SEED = 42`. All windows cut from the same clip stay in the same split, so near-duplicates don't leak. The limitation is recorded in the dataset summary. | | ✅ yes | ❓ Open |

## Model and runtime

| # | Item | Proposal | Team 1 | Team 2 | Status |
|---|------|----------|--------|--------|--------|
| 13 | Confidence and stability | Show a subtitle only when confidence ≥ **0.80** and the same class wins **≥ 4 of the last 5** predictions. To be tuned on validation results. | | ✅ yes | ❓ Open |
| 14 | Model package | `models/weights/bim_bilstm.keras` (Keras 3 format), `label_map.json` and `preprocessing.json`, plus a checksum or version. | | ✅ yes | ❓ Open |
| 15 | Environment | Python 3.11, tensorflow 2.19.1, keras 3.15.1, numpy 1.26.4, mediapipe 0.10.21 (see `requirements.txt`). The demo may run on a MacBook. | | ✅ yes | ❓ Open |
| 16 | Size limit | Moodle limit is 20 MB. Keypoints (~650 MB for 25 glosses) go via drive link. The model and metadata must stay small. Weight budget? | | ✅ yes | ❓ Open |
| 17 | Timeline | First loadable checkpoint and inference example: Day 3? Team 2 uses a dummy model with the same input and output until then. | | ✅ yes | ❓ Open |
| 18 | Model package format | Team 2 adopts Team 1's format from `models/export_package.py` (bim_bilstm.keras, label_map.json, preprocessing.json, package_manifest.json). The app loads it with `load_model_package()` and preprocesses with `apply_preprocessing()`, so training and live inference share one implementation. | | ✅ yes | ❓ Open |

## Extra items

Add new rows here if something else needs agreeing.

| # | Item | Proposal | Team 1 | Team 2 | Status |
|---|------|----------|--------|--------|--------|
| 18 | | | | | |
| 19 | | | | | |
| 20 | | | | | |

---

## Notes

Write longer comments here, under the item number, with your team name. Example: `**#9 (Team 1):** slicer will be pushed on ...`

**#1:**

**#2:**

**#9:**

**#12:**

**#16:**

---

## Change log

| Date | Team | Change |
|------|------|--------|
| 2026-11-24 | Team 2 | First version: 17 items proposed by Team 2, waiting for Team 1 |
| 2026-11-27 | Team 2 | #11 updated to match dataset summary; added #18 (adopt Team 1's package format) |
| | | |
