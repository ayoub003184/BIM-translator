# Dataset Summary, Preprocessing & Attribution Report

**Project:** BIMT — Bahasa Isyarat Malaysia Sign Language Translator  
**Dataset Scope:** Full 117-class `BIM-SIGN Pose v1` isolated sign vocabulary  
**Feature Contract:** `SEQUENCE_LENGTH = 30`, `FEATURE_DIM = 1662`, `normalization = "signer_zscore"`  
**Last Updated:** 2026-11-28  

---

## 1. Primary Dataset Version, Citation, Licence & Checksums

| Field | Value |
| :--- | :--- |
| **Primary Dataset Name** | BIM-SIGN Pose: Malaysian Sign Language Skeletal Pose Dataset (v1) |
| **Zenodo Record & DOI** | https://zenodo.org/records/21631884 (`10.5281/zenodo.21631884`) |
| **Project Page** | https://bim-sign.github.io/ |
| **Citation** | Japar, N., & Abdul Raki, M. T. (2026). *BIM-SIGN Pose: Malaysian Sign Language Skeletal Pose Dataset* (v1) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.21631884 |
| **Licence** | Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0) |
| **Upstream MD5 (`landmarks_full_1662.zip`)** | `fc007c5473e6ea4cc7eece4b46e3964f` (verified) |
| **Upstream MD5 (`metadata.zip`)** | `5333ca2bcfabbb60d70b0a5bc2ea5455` (verified) |

### Third-Party Media & Linguistic Attributions
* **BIM Vocabulary & Gloss Translations:** Synchronized with official `BIM-SIGN` `gloss_vocabulary.csv` (`data/bim_dictionary.json` and `data/bim_translations.json`), cross-checked with the Malaysian Federation of the Deaf (MFD) BIM Sign Bank.
* **Real Human BIM Sign Previews (`assets/sign_previews/<id>.mp4`):** 36 isolated sign video clips trimmed and cropped for non-commercial educational Quiz & Practice use via `scripts/fetch_real_bim_videos.py`, attributed to:
  * **Unit PBIM — Malaysian Federation of the Deaf (MFD)** (`https://www.youtube.com/channel/UCcTR3G_8WDv3V7MqnYtN1gw`): *Keluarga (`hiw_GgzhXnk`)*, *Cuaca (`IO2fKm3pn1Q`)*, *Jadual (`tla0SRJuphs`)*, and *Pekerjaan (`JTE6xETSzwY`)*.
  * **Cikgu Sign Language Channel (`#cikgooTUBE`)**: *Isyarat Ucapan Ringkas (`sgxPmVvxC1s`)* and *Isyarat Kata Bantu, Kerja & Sifat (`9R7Qshw9yiA`)*.
  * **Linda Off BIM Educational Series**: *Kata Tanya (`CrHaVEZawGA`)* and *Kata Sifat (`fj4ypYNj9_o`)*.
* **Fallback Skeletal Previews (`assets/sign_previews/<id>.gif`):** 117 animated skeletal GIFs rendered directly from `BIM-SIGN Pose v1` landmark sequences via `scripts/generate_sign_previews.py` so every vocabulary entry has an offline preview.
* **Non-Commercial Compliance:** Strictly non-commercial academic coursework (`AIT202`).

---

## 2. Locked Feature Layout & Camera-Invariant Normalization (`signer_zscore`)

All shared constants live in `src/utils/config.py` and are enforced across `src/vision/mediapipe_extractor.py`, `models/export_package.py`, and `src/utils/model_adapter.py`:

* **Input Tensor Shape:** `(30, 1662)` `float32`, zero `NaN`/`Inf` values
* **Landmark Group Order (`LANDMARK_ORDER`):**
  1. `pose`: 33 landmarks × 4 values `(x, y, z, visibility)` = **132** (`[0:132]`)
  2. `face`: 468 landmarks × 3 values `(x, y, z)` = **1,404** (`[132:1536]`)
  3. `left_hand`: 21 landmarks × 3 values `(x, y, z)` = **63** (`[1536:1599]`)
  4. `right_hand`: 21 landmarks × 3 values `(x, y, z)` = **63** (`[1599:1662]`)
* **Missing-Landmark Policy (`zero_fill`):** Undetected landmark groups in a frame are zero-filled (`0.0`). In live webcam inference (`PredictionWorker`), brief 1–4 frame hand-tracking dropouts from fast motion blur push zero-filled hand slices without wiping the 30-frame window; 5+ consecutive no-hand frames reset the buffer and mark a clean inter-sign gap.
* **Camera-Invariant `signer_zscore` Preprocessing (`normalize_signer_centered`):**
  1. **Upper-Body Torso Anchor & Scale:** Computes sequence-median shoulder midpoint `(pose[11], pose[12])` and 2D shoulder width across valid frames, normalizing upper-body coordinates independent of whether the user stands 2 m away (studio dataset) or sits 50 cm from a laptop webcam.
  2. **Desk-Crop Noise Suppression:** Zeros lower-body landmarks `pose[23..32]` (hips, knees, ankles), which are occluded beneath desks in laptop webcam setups.
  3. **Balanced Face Weighting:** Re-centers the 468 face landmarks on `face[1]` (nose tip), scales by inter-cheek width (`face[234]` to `face[454]`), and weights by `0.18` so 1,404 face coordinates do not drown out the 126 hand features.
  4. **Body-Relative Wrists + Palm-Local 3D Finger Geometry:** Expresses each hand wrist (`hand[0]`) relative to the shoulder midpoint/scale so arm trajectory and signing height are preserved, while normalizing the 20 finger joints (`hand[1..20]`) relative to the wrist and palm size (`||hand[9] - hand[0]||`) for crisp handshape discrimination, followed by training-split per-feature z-score standardization.

---

## 3. Full 117-Class Dataset Splits & Quality Control

* **Vocabulary (`data/bim_dictionary.json` v2.0-full-117):** All 117 official `BIM-SIGN Pose v1` classes in canonical `gloss_id` order, paired with English translations in `data/bim_translations.json` (`English (Malay)` UI display and English TTS speech).
* **Quality Control:** Flagged outlier recordings in official `review_candidates.csv` (ultra-short `<10` frame glitches and `>300` frame runaway recordings) are excluded during `scripts/prepare_bimsign_dataset.py`.
* **Stratified Leakage-Free Splits (`max_samples_per_class = 180`, `seed = 42`):**
  * **Train:** `12,046` sequences across `117` classes
  * **Validation:** `1,488` sequences across `117` classes
  * **Test:** `1,488` sequences across `117` classes
  * **Class Imbalance Handling:** Balanced inverse-frequency class weights (`--use-class-weights`), label smoothing (`0.05`), and online scale/noise/temporal-speed augmentation (`--augment`).

---

## 4. Operational Notes & Limitations

1. **Isolated Sign Scope:** Training and live recognition operate on individual BIM signs. Each completed gesture produces one label; sentence and phrase assembly have been removed. Hand-lowering gaps delimit live attempts.
2. **Participant Metadata Limitation:** Upstream `BIM-SIGN Pose v1` does not publish per-clip `signer_id`; `signer_zscore` geometric normalization mitigates cross-camera and cross-signer framing shift during live webcam usage.
3. **High-Stakes Disclaimer:** Intended strictly for educational coursework and communication assistance; not certified for medical, legal, or emergency interpretation.
