# Dataset Summary & Transparency Report

**Project:** BIM-translator (Bahasa Isyarat Malaysia Sign Language Translation)  
**Owner:** Member 1 (Team 2 — Dataset, Vocabulary & MediaPipe Feature Extraction)  
**Status:** Feature contract locked (`FEATURE_DIM = 1662`); raw `.npy` export pending Team 1's `sequence_slicer.py`  
**Last Updated:** 2026-11-26  

---

## 1. Dataset Version, Citation, Licence & Checksums

| Field | Value |
| :--- | :--- |
| **Primary Dataset Name** | BIM-SIGN Pose: Malaysian Sign Language Skeletal Pose Dataset (v1) |
| **Published Date** | July 29, 2026 |
| **Zenodo Record & DOI** | https://zenodo.org/records/21631884 (`10.5281/zenodo.21631884`) |
| **Project Page** | https://bim-sign.github.io/ |
| **Citation** | Japar, N., & Abdul Raki, M. T. (2026). *BIM-SIGN Pose: Malaysian Sign Language Skeletal Pose Dataset* (v1) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.21631884 |
| **Licence** | Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0) |
| **Upstream MD5 (`landmarks_full_1662.zip`, 7.2 GB)** | `fc007c5473e6ea4cc7eece4b46e3964f` (official Zenodo checksum) |
| **Upstream MD5 (`metadata.zip`, 229.5 kB)** | `5333ca2bcfabbb60d70b0a5bc2ea5455` (official Zenodo checksum) |
| **Exported Archive MD5 (`bim_keypoints_raw_v1.zip`)** | *Pending export once Team 1 pushes `sequence_slicer.py`* |

### Third-Party References & Licences
* **BIM Linguistic Verification:** Malaysian Federation of the Deaf (MFD) BIM Sign Bank — used to verify the Malay meaning (`label_ms`) of every selected class rather than relying on English glosses alone.
* **Core Software Dependencies:** `mediapipe==0.10.21` (Apache 2.0), `opencv-python` (Apache 2.0), `numpy` (BSD-3-Clause).
* **Sign Preview Assets:** Managed by Team 2 Member 3 under `assets/sign_previews/<id>.gif`; preview filenames are synchronized with `data/bim_dictionary.json`.
* **Non-Commercial Compliance Note:** Because BIM-SIGN Pose v1 is licensed under **CC BY-NC 4.0**, the dataset and derived models in this repository are strictly for non-commercial academic/educational use with attribution.

---

## 2. Locked Feature Representation & Extractor Compatibility

All shared constants are defined in `src/utils/config.py` and enforced by `src/vision/mediapipe_extractor.py` (`LandmarkExtractor`) and `tests/test_extractor.py`:

* **Feature Dimension (`FEATURE_DIM`):** `1662`
* **Sequence Length (`SEQUENCE_LENGTH`):** `30` frames per standardized training clip (sliced via Team 1's `sequence_slicer.py`)
* **Target Array Spec:** Shape `(30, 1662)`, dtype `float32`, zero `NaN` values
* **Deterministic Landmark Order (`LANDMARK_ORDER`):**
  1. `pose`: 33 landmarks × 4 values `(x, y, z, visibility)` = **132**
  2. `face`: 468 landmarks × 3 values `(x, y, z)` = **1,404**
  3. `left_hand`: 21 landmarks × 3 values `(x, y, z)` = **63**
  4. `right_hand`: 21 landmarks × 3 values `(x, y, z)` = **63**
  * Total: `132 + 1,404 + 63 + 63 = 1,662`
* **Normalization:** Raw MediaPipe Holistic coordinates (`x, y` normalized to image frame `[0, 1]`, relative `z`, pose `visibility` in `[0, 1]`); no extra anchor re-centering applied unless jointly revised with Team 1.
* **Missing-Landmark Policy:** If any landmark group is undetected in a frame, the entire group slice is zero-filled (`0.0`) without changing vector length or group offsets.
* **Live Parity:** `LandmarkExtractor.extract(frame_bgr)` returns `(vector, results)` where `vector` matches the exact layout, ordering, dtype, and zero-fill policy of the offline training arrays; `results` is exposed strictly for UI skeleton overlay rendering.
* **Runtime Environment Note:** `mediapipe==0.10.21` (required for `mp.solutions.holistic`) provides wheels for **Python 3.9–3.12** only (verified clean with Python 3.12; all 31 repository tests pass).

---

## 3. Vocabulary Selection & Per-Class Sample Breakdown

* **Dictionary File:** `data/bim_dictionary.json` (v1.0, loaded once via `src/utils/vocabulary.py`).
* **Vocabulary Scope:** 25 practical everyday conversational BIM classes in immutable class-index order (`00` to `24`), lowercase `snake_case` IDs, each containing `id`, `label_ms`, `category`, and `preview_asset`.
* **Dataset Filtering Summary:**
  * Selected raw clips across 25 classes (`landmarks_full_1662`): **3,453**
  * QC-flagged outlier clips excluded: **6**
  * Final clean public clips (`1662`-dim): **3,447**
  * Class count range: max **`hi` (404 clips)**, min **`tolong` (93 clips)** (~4.34× imbalance ratio).

| Index | `class_id` | Raw Clips | Excluded (QC) | Clean Clips |
| :---: | :--- | :---: | :---: | :---: |
| 00 | `hi` | 404 | 0 | 404 |
| 01 | `selamat_pagi` | 122 | 4 | 118 |
| 02 | `apa_khabar` | 132 | 0 | 132 |
| 03 | `khabar_baik` | 124 | 0 | 124 |
| 04 | `terima_kasih` | 122 | 0 | 122 |
| 05 | `baik` | 184 | 0 | 184 |
| 06 | `boleh` | 123 | 0 | 123 |
| 07 | `jangan` | 147 | 0 | 147 |
| 08 | `air` | 123 | 0 | 123 |
| 09 | `makan` | 122 | 0 | 122 |
| 10 | `minum` | 122 | 0 | 122 |
| 11 | `tandas` | 122 | 0 | 122 |
| 12 | `tidur` | 124 | 1 | 123 |
| 13 | `tolong` | 93 | 0 | 93 |
| 14 | `hospital` | 123 | 0 | 123 |
| 15 | `polis` | 122 | 0 | 122 |
| 16 | `masalah` | 136 | 0 | 136 |
| 17 | `saya` | 123 | 0 | 123 |
| 18 | `awak` | 123 | 1 | 122 |
| 19 | `nama` | 133 | 0 | 133 |
| 20 | `apa` | 130 | 0 | 130 |
| 21 | `mana` | 127 | 0 | 127 |
| 22 | `siapa` | 127 | 0 | 127 |
| 23 | `suka` | 123 | 0 | 123 |
| 24 | `pergi` | 122 | 0 | 122 |
| **Total** | **25 classes** | **3,453** | **6** | **3,447** |

---

## 4. Exclusion Log (Quality Control)

All 27 entries in `metadata/review_candidates.csv` were audited against the 25 selected vocabulary classes. None of the `.mov` clips lacking 1662-dim landmarks (`258-d only`) or zero-frame unreadable clips fall within the selected 25 classes. Exactly 6 clips are flagged and excluded prior to training export:

| Sample ID | Class ID | Raw Frames | Exclusion Reason (`review_candidates.csv`) |
| :--- | :--- | :---: | :--- |
| `awak_0018` | `awak` | 5 | Very short (`<10 frames`) |
| `tidur_0017` | `tidur` | 8 | Very short (`<10 frames`) |
| `selamat_pagi_0073` | `selamat_pagi` | 305 | Very long (`>300 frames`) — possible runaway recording |
| `selamat_pagi_0091` | `selamat_pagi` | 312 | Very long (`>300 frames`) — possible runaway recording |
| `selamat_pagi_0098` | `selamat_pagi` | 370 | Very long (`>300 frames`) — possible runaway recording |
| `selamat_pagi_0100` | `selamat_pagi` | 325 | Very long (`>300 frames`) — possible runaway recording |

---

## 5. Provenance, Storage & Optional Self-Recorded Supplements

* **External Delivery:** Bulk `.npy` sequences under `data/keypoints/raw/` are excluded from Git (`.gitignore`) and delivered to Team 1 via shared cloud archive alongside the written handoff note.
* **Strict Provenance Naming:**
  * Public dataset clips: `data/keypoints/raw/<class_id>/<class_id>_<nnnn>.npy` (preserving original anonymous IDs).
  * Optional self-recorded supplements (via `collect_data.py`): `data/keypoints/raw/<class_id>/self_<signer>_<session>_<nn>.npy` accompanied by `self_recording_metadata.csv`.
* **Privacy & Consent:** `collect_data.py` enforces explicit informed consent confirmation before capture, uses anonymous signer codes (`S1`, `S2`), enforces a minimum hand-visibility ratio, and **never writes raw RGB video to disk**.

---

## 6. Participant / Session Assumptions & Splitting Limitations

* **Public Subset Limitation (Critical):** Upstream BIM-SIGN Pose v1 metadata does **not** expose an explicit `signer_id` or `session_id` per clip. Consequently, strict signer-disjoint train/validation/test splitting **cannot be guaranteed** on the public subset alone; near-duplicate recordings or same-signer clips may appear across splits, which can make offline validation accuracy slightly optimistic compared to unseen live signers.
* **Recommended Splitting Strategy for Team 1:**
  1. Use class-stratified splitting on the public subset (essential given the 404 vs. 93 class imbalance) with a fixed random seed.
  2. If optional self-recorded clips are added, keep them grouped by `signer_id` / `session_id` (e.g., hold out an entire signer or session strictly for realistic cross-signer evaluation, never leaking the same self-recorded session into both train and test).

---

## 7. Known Issues & Operational Risks

1. **Class Imbalance:** `hi` (404) has over 4× more samples than `tolong` (93). Team 1 should consider class-weighted cross-entropy loss, balanced sampling, or targeted supplementary recording via `collect_data.py` for low-count classes.
2. **Temporal Compression on Compound Signs:** Multi-part or slower signs (notably `selamat_pagi` and `air`) have longer raw median frame counts and undergo stronger temporal compression when standardized to 30 frames.
3. **Domain Shift in Live Webcam Inference:** Public recordings may differ from live webcam conditions in camera angle, distance, lighting, and signing speed. Live demos should follow the framing and lighting guidance embedded in `collect_data.py`.
4. **Upstream Slicer Dependency:** Final `(30, 1662)` `.npy` archive export is intentionally gated on Team 1's `sequence_slicer.py` to guarantee zero preprocessing mismatch between offline training and online inference.