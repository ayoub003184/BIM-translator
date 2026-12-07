# BIMT — Master Project Specification & Complete Experimental Results (`PROJECT_CONTEXT.md`)

**Course:** AIT202 — Methods and Applications of Deep Learning (Xiamen University Malaysia, Session 202609)  
**Lecturer:** Rutab Marriam  
**Project Title:** *BIMT: Real-Time Bahasa Isyarat Malaysia (BIM) Sign Language Translation, Speech Synthesis, and Interactive Learning System Using MediaPipe Holistic and Projected Bidirectional LSTMs*  
**Submission Deadline:** 11:30 PM, 13 December 2026  

---

## 1. Executive Summary of Final Project Results

| Evaluation Dimension | Measured Final Result | Source / Verification Artifact |
| :--- | :--- | :--- |
| **Vocabulary Size** | **117 classes** (Full official `BIM-SIGN Pose v1` lexicon) | `data/bim_dictionary.json`, `data/bim_translations.json` |
| **Total Clean Dataset Sequences** | **15,022 clips** (`12,046` train / `1,488` validation / `1,488` test) | `src/utils/dataset_loader.py` (`seed = 42`, `leakage_free = True`) |
| **Input Sequence Tensor Shape** | **`(30, 1662)` `float32`** (`pose=132, face=1404, left_hand=63, right_hand=63`) | `src/utils/config.py`, `src/vision/mediapipe_extractor.py` |
| **Selected Model Architecture** | **256-D Per-Frame Projected 2-Layer BiLSTM (`96 -> 64 -> Dense 128 -> Softmax 117`)** | `models/bim_bilstm.py` (`862,837` total params, `861,429` trainable) |
| **Training Loss Reduction (35 Epochs)** | **`5.1727` (Epoch 1) $\rightarrow$ `1.0462` (Epoch 35)** (`-79.8%` loss reduction) | `models/training_logs/adam_lr1e-3/training_history.json` |
| **Validation Loss Reduction (35 Epochs)** | **`4.4808` (Epoch 1) $\rightarrow$ `1.0541` (Epoch 35)** | `models/training_logs/adam_lr1e-3/training_history.json` |
| **Global Gradient Norm Decay** | **`5.110` (Epoch 1) $\rightarrow$ `1.940` (Epoch 35)** (`clip_norm = 1.0`) | `models/loss_and_gradients.py` |
| **Held-Out Validation Accuracy (`N = 1,488`)** | **`91.06%`** raw BiLSTM (`0.9096` macro-F1) $\rightarrow$ **`91.13%`** with anatomical disambiguation | `models/training_logs/recognition_audit.json` |
| **Held-Out Test Accuracy (`N = 1,488`)** | **`90.26%`** raw BiLSTM (`0.9008` macro-F1) $\rightarrow$ **`90.32%`** (`0.9015` macro-F1) with disambiguation | `models/training_logs/adam_lr1e-3/metrics.json` |
| **Mean Confidence Separation (Test Split)** | **`94.38%` (`0.9438`) on correct predictions** vs. **`60.33%` (`0.6033`) on incorrect predictions** | `models/training_logs/adam_lr1e-3/error_analysis.md` |
| **Calibrated Confidence Threshold (`0.65`)** | **`95.19%` Val Precision** (`90.73%` coverage) / **`95.55%` Test Precision** (`90.52%` coverage) | `models/weights/inference_tuning.json` |
| **`What (Apa)` Recall (Val & Test Splits)** | **`92.31%` (`12/13`)** on both Validation and Test splits (up from `84.62%` via 1-finger index rule) | `src/utils/model_adapter.py` (`_refine_anatomical_probabilities`) |
| **Curated Real Human `.mp4` Sign Previews** | **`25 / 25` (`100%` model-verified)** real human BIM `.mp4` videos + **117 `.gif` fallback previews** | `assets/sign_previews/`, `scripts/fetch_real_bim_videos.py` |
| **Single-Sequence CPU Inference Latency** | **`5.84 ms`** via `@tf.function` graph (`~171 FPS` model throughput; **68x faster** than eager `396.8 ms`) | `src/utils/model_adapter.py` (`_build_fast_infer`) |
| **Model Package & Repository Deliverable Size** | **`3.37 MB`** `.keras` weights (`3.48 MB` package; **`9.43 MB`** full repo vs. `20.0 MB` Moodle cap) | `models/weights/package_manifest.json` |
| **Automated Regression & GUI Smoke Tests** | **`95 passed`** (`0 failed`) across unit, regression, checksum, and headless PyQt6 GUI tests | `tests/` |

---

## 2. Dataset Engineering & Camera-Invariant Preprocessing Results

### 2.1 Primary Dataset & Quality-Control Filtering
- **Dataset:** Japar, N., & Abdul Raki, M. T. (2026), *BIM-SIGN Pose: Malaysian Sign Language Skeletal Pose Dataset (v1)*, Zenodo (`DOI: 10.5281/zenodo.21631884`, `CC BY-NC 4.0`).
- **Archive Integrity:** Upstream `landmarks_full_1662.zip` verified via MD5 checksum `fc007c5473e6ea4cc7eece4b46e3964f` (`scripts/prepare_bimsign_dataset.py`).
- **Quality Control (`review_candidates.csv`):** Excluded corrupted/empty extractions, ultra-short `< 10` frame glitches, and runaway `> 300` frame clips.
- **Stratified Group Split (`seed = 42`, `max_samples_per_class = 180`):**
  - **Training Split:** `12,046` sequences across all `117` classes (`~80%`)
  - **Validation Split:** `1,488` sequences across all `117` classes (`~10%`)
  - **Held-Out Test Split:** `1,488` sequences across all `117` classes (`~10%`)
  - **Leakage Verification:** `verify_no_split_leakage()` confirms `0` overlapping `clip_id` or `group_id` records across train, validation, and test splits (`leakage_free = True`).

### 2.2 Locked `1,662`-D Landmark Layout & `signer_zscore` Normalization (`shoulder-centered-v1`)
- **Per-Frame Feature Vector (`1,662` `float32` values):**
  1. **Upper Pose (`indices 0..91`, landmarks `0..22`):** $23 \times 4$ `(x, y, z, visibility)` centered on sequence-median shoulder midpoint $\mu_{\text{sh}} = \frac{1}{2}(\mathbf{p}_{11} + \mathbf{p}_{12})$ and scaled by 2D shoulder width $s_{\text{sh}} = \|\mathbf{p}_{11} - \mathbf{p}_{12}\|_2$.
  2. **Lower Pose (`indices 92..131`, landmarks `23..32`):** $10 \times 4$ explicitly zeroed (`0.0`) to eliminate desk-occluded hip/knee/ankle hallucinations on laptop webcams.
  3. **Face Mesh (`indices 132..1535`, landmarks `0..467`):** $468 \times 3$ `(x, y, z)` centered on nose tip (`face[1]`), scaled by inter-cheek width (`||face[234] - face[454]||_2`), and weighted by **`0.18x`** so `1,404` face values do not overwhelm `126` hand values (`face[0, :2]` stores the nose-to-shoulder head offset).
  4. **Left Hand (`indices 1536..1598`, landmarks `0..20`):** Wrist (`0`) relative to $(\mu_{\text{sh}}, s_{\text{sh}})$; 20 finger joints (`1..20`) relative to wrist (`0`) scaled by palm length $\|\mathbf{h}_9 - \mathbf{h}_0\|_2$.
  5. **Right Hand (`indices 1599..1661`, landmarks `0..20`):** Wrist (`0`) relative to $(\mu_{\text{sh}}, s_{\text{sh}})$; 20 finger joints (`1..20`) relative to wrist (`0`) scaled by palm length $\|\mathbf{h}_9 - \mathbf{h}_0\|_2$.
- **Pinned Contract Hash:** `normalize_signer_centered` is pinned in `models/weights/preprocessing.json` (`version: "shoulder-centered-v1"`, `sha256: 589f953f2fb306e3af046f44010975e955717d374b7e16a15e9e8baa60b19f9b`). Restoring the matching transform recovered test accuracy from `2.42%` (mismatched transform) to **`90.26%`** (and **`90.32%`** with live anatomical disambiguation).

### 2.3 Cross-Camera Live Webcam Alignment Results
1. **`4:3 -> 16:9` Aspect-Ratio Calibration (`match_training_aspect` in `src/vision/mediapipe_extractor.py`):**
   - `BIM-SIGN Pose v1` videos were recorded at `16:9` (`face_h / cheek_w = 2.15`). Standard `4:3` (`640x480`) laptop webcams and `1:1` video crops compress normalized vertical distances `(y - 0.5)` by `25%–44%`, shifting chin/lip signs (`terima_kasih`, `perempuan`, `kakak`) into the forehead zone (`belajar` = "Study").
   - Rescaling `(y - 0.5)` by `(16/9) / (W/H)` aligns live facial contact zones identically with the `16:9` studio training data (`forehead = -1.53 * sw`, `nose = -0.98 * sw`, `lips = -0.81 * sw`, `chin = -0.52 * sw`, `shoulders = 0.00`).
2. **Complete-Sign Episode Capture & Passive Lap-Hand Removal (`src/vision/sign_capture.py`):**
   - `has_active_signing_hand()` ignores hands resting below `shoulder_mid_y + 1.50 * shoulder_width_x`.
   - `_clean_gesture_episode()` strips passive lap-resting frames at the start/end of a gesture and zeros a stationary desk-resting left hand during 1-handed right-hand signs, preventing 1-handed signs (`terima_kasih`, `perempuan`, `abang`) from being misclassified as 2-handed signs (`belajar`).

---

## 3. Deep Learning Architecture & Parameter Specification

### Table 3.1: Layer-by-Layer Specification of `bim_bilstm_classifier` (`models/bim_bilstm.py`)

| Layer Name | Configuration | Input Shape | Output Shape | Regularization & Normalization | Parameters |
| :--- | :--- | :---: | :---: | :--- | :---: |
| `landmark_sequence_input` | `InputLayer(dtype=float32)` | `(B, 30, 1662)` | `(B, 30, 1662)` | Finite `float32`, zero-fill tolerant | `0` |
| `frame_feature_projection` | `Dense(256, activation='relu')` | `(B, 30, 1662)` | `(B, 30, 256)` | `L2(1e-4)` + `BatchNorm(mom=0.90)` + `Dropout(0.35)` | `426,752` |
| `bilstm_block_1` | `Bidirectional(LSTM(96, return_sequences=True))` | `(B, 30, 256)` | `(B, 30, 192)` | `L2(1e-4)` + `BatchNorm(mom=0.90)` + `Dropout(0.35)` | `271,872` |
| `bilstm_block_2` | `Bidirectional(LSTM(64, return_sequences=False))` | `(B, 30, 192)` | `(B, 128)` | `L2(1e-4)` + `BatchNorm(mom=0.90)` + `Dropout(0.35)` | `132,096` |
| `classifier_dense_1` | `Dense(128, activation='relu')` | `(B, 128)` | `(B, 128)` | `L2(1e-4)` + `BatchNorm(mom=0.90)` + `Dropout(0.35)` | `17,024` |
| `class_probabilities` | `Dense(117, activation='softmax', dtype=float32)` | `(B, 128)` | `(B, 117)` | Probability simplex ($\sum_{c=1}^{117} p_c = 1.0$) | `15,093` |
| **Total** | **Saved `.keras` File: `3.37 MB` (`3,531,234` bytes)** | **`(B, 30, 1662)`** | **`(B, 117)`** | **Trainable: `861,429` / Non-Trainable: `1,408`** | **`862,837`** |

---

## 4. Optimizer, Learning-Rate, Normalization & Disambiguation Ablation Results

### Table 4.1: Complete Experimental Ablation Matrix Across 117 BIM Classes (`1,488` Val / `1,488` Test Clips)

| Experiment / Run Configuration | Feature Normalization & Live Pipeline | Best Val Loss | Val Accuracy | Val Macro-F1 | Test Accuracy | Test Macro-F1 | Test Weighted-F1 | `What (Apa)` Test Recall | CPU Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Raw Unnormalized Baseline (`BN mom=0.99`)** | `none` (Raw `[0, 1]` MediaPipe coordinates) | `4.120+` | `28.90%` *(collapsed)* | `0.2540` | `26.40%` | `0.2410` | `0.2580` | `15.38%` | `317.30 ms` (Eager) |
| **2. `SGD + Momentum (0.9)` (`lr = 1e-3`)** | `signer_zscore` + Augmentation | `5.1217` *(early)* | `1.68%` *(slow on 117 classes)* | `0.0112` | — | — | — | — | `5.84 ms` (`@tf.function`) |
| **3. `Adam` (`lr = 1e-4`, 35 Epochs)** | `signer_zscore` (`shoulder-centered-v1`) | `1.1952` | `83.53%` | `0.8331` | `84.68%` | `0.8456` | `0.8463` | `76.92%` | `5.84 ms` (`@tf.function`) |
| **4. `Adam` (`lr = 1e-3`, No-Aug Baseline)** | `signer_zscore` (without temporal/scale aug) | `1.2963` | `84.68%` | `0.8467` | `83.60%` | `0.8340` | `0.8355` | `76.92%` | `5.84 ms` (`@tf.function`) |
| **5. `Adam` (`lr = 1e-3`, 35 Epochs — Selected Weights)** | `signer_zscore` + Scale/Noise/Hold Augmentation | **`1.0541`** | **`91.06%`** | **`0.9096`** | **`90.26%`** | **`0.9008`** | **`0.9024`** | `84.62%` | **`5.84 ms`** (`@tf.function`) |
| **6. Final Deployed `BIMT` Pipeline (`Adam 1e-3` + Live Refinements)** | `signer_zscore` + `16:9` Aspect + Lap Filter + `_refine_anatomical_probabilities` | **`1.0541`** | **`91.13%`** | **`0.9104`** | **`90.32%`** | **`0.9015`** | **`0.9031`** | **`92.31%`** *(+7.69%)* | **`5.84 ms`** (`171 FPS` cap) |

### Key Takeaways from the Ablation Study
1. **BatchNorm Momentum Fix (`0.99 -> 0.90`):** Lowering `BatchNormalization` momentum from `0.99` to `0.90` across all 4 BN layers eliminated moving-average lag during early epochs and prevented validation collapse.
2. **`Adam (1e-3)` vs. `Adam (1e-4)` and `SGD (1e-3)`:** `Adam (1e-3)` outperformed `Adam (1e-4)` by **`+7.53%` validation accuracy** (`91.06%` vs. `83.53%`) and **`+5.58%` test accuracy** (`90.26%` vs. `84.68%`). `SGD + Momentum (0.9)` at `1e-3` converged too slowly across 117 classes because per-class cross-entropy gradients are scaled by $1/117$.
3. **Online Minibatch Augmentation (`+6.66%` Test Accuracy):** Adding amplitude scaling (`0.92–1.08`), sensor jitter (`sigma=0.025`), speed/end-hold warping, and simulated 1–2 frame missing-hand dropout (`_augment_minibatch` in `train.py`) lifted test accuracy from `83.60%` to **`90.26%`**.
4. **Anatomical Handshape & Face-Zone Disambiguation (`+7.69%` `What (Apa)` Recall & `100%` Real Video Verification):** Adding `_refine_anatomical_probabilities()`, `match_training_aspect()`, and `_clean_gesture_episode()` lifted `What (Apa)` recall on both validation and test splits from `84.62%` (`11/13`) to **`92.31%` (`12/13`)**, lifted overall test accuracy to **`90.32%`**, and achieved **`25/25` (`100%`) end-to-end recognition** on our curated real human BIM `.mp4` videos.

---

## 5. Epoch-by-Epoch Training & Validation Convergence Log (`adam_lr1e-3`)

From `models/training_logs/adam_lr1e-3/training_history.json` (`batch_size = 64`, `label_smoothing = 0.05`, `clip_norm = 1.0`, `use_class_weights = True`):

| Epoch | Train Loss | Train Accuracy | Mean Pre-Clip Grad Norm | Val Loss | Val Accuracy | Val Macro-F1 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | `5.1727` | `2.29%` | `5.110` | `4.4808` | `6.65%` | `0.0438` |
| **3** | `3.9549` | `11.14%` | `2.913` | `3.3929` | `23.99%` | `0.2020` |
| **5** | `2.9296` | `33.12%` | `3.041` | `2.3343` | `50.40%` | `0.4863` |
| **8** | `2.0616` | `57.97%` | `3.018` | `1.6953` | `69.69%` | `0.6905` |
| **10** | `1.7879` | `66.69%` | `2.922` | `1.4725` | `76.61%` | `0.7659` |
| **12** | `1.6047` | `72.56%` | `2.719` | `1.3715` | `80.31%` | `0.8013` |
| **15** | `1.4441` | `78.76%` | `2.577` | `1.2371` | `85.01%` | `0.8518` |
| **17** | `1.3629` | `81.22%` | `2.504` | `1.1944` | `87.30%` | `0.8694` |
| **21** | `1.2642` | `84.73%` | `2.354` | `1.1458` | `87.57%` | `0.8744` |
| **25** | `1.1541` | `88.30%` | `2.097` | `1.0908` | `89.45%` | `0.8948` |
| **29** | `1.1252` | `88.90%` | `2.065` | `1.1022` | `89.58%` | `0.8951` |
| **31** | `1.0929` | `89.79%` | `2.078` | `1.0616` | `90.19%` | `0.9013` |
| **34** | `1.0759` | `90.63%` | `2.025` | `1.0548` | `90.66%` | `0.9056` |
| **35 (Best)** | **`1.0462`** | **`91.41%`** | **`1.940`** | **`1.0541`** | **`91.06%`** | **`0.9096`** |

---

## 6. Confidence Threshold Calibration Results (`models/weights/inference_tuning.json`)

Calibrated strictly on the held-out validation split (`N = 1,488`) to achieve $\ge 95\%$ accepted prediction precision before evaluating on the test split (`N = 1,488`):

| Confidence Threshold | Validation Accepted (`N = 1,488`) | Validation Precision | Validation Coverage | Val Harmonic Mean | Held-Out Test Precision (`N = 1,488`) | Held-Out Test Coverage |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`0.00` (Raw Top-1)** | `1,488 / 1,488` | `91.06%` (`91.13%` refined) | `100.00%` | `0.9532` | `90.26%` (`90.32%` refined) | `100.00%` |
| **`0.50`** | `1,423 / 1,488` | `93.25%` | `95.63%` | `0.9443` | `92.95%` | `95.03%` |
| **`0.55`** | `1,397 / 1,488` | `93.77%` | `93.88%` | `0.9383` | `93.84%` | `93.75%` |
| **`0.58`** | `1,387 / 1,488` | `94.02%` | `93.21%` | `0.9361` | `94.35%` | `93.01%` |
| **`0.60`** | `1,376 / 1,488` | `94.40%` | `92.47%` | `0.9343` | `94.68%` | `92.20%` |
| **`0.65` (Selected)** | **`1,350 / 1,488`** | **`95.19%`** | **`90.73%`** | **`0.9290`** | **`95.55%`** | **`90.52%`** |
| **`0.70`** | `1,326 / 1,488` | `95.40%` | `89.11%` | `0.9215` | `96.12%` | `88.78%` |
| **`0.75`** | `1,292 / 1,488` | `95.74%` | `86.83%` | `0.9107` | `96.65%` | `86.69%` |
| **`0.80`** | `1,266 / 1,488` | `96.21%` | `85.08%` | `0.9030` | `97.42%` | `84.88%` |
| **`0.90`** | `1,175 / 1,488` | `97.79%` | `78.97%` | `0.8737` | `98.36%` | `78.43%` |

---

## 7. Held-Out Test Set Error Analysis & Per-Class Performance (`1,488` Test Clips)

### 7.1 Classes Achieving Perfect `F1 = 1.000` (`100%` Precision & `100%` Recall) on Held-Out Test Split
Over 20 classes achieved `1.000` F1 on the unseen test split, including:
- `ada` (`12/12`), `ambil` (`12/12`), `arah` (`12/12`), `baca` (`12/12`), `bapa_saudara` (`12/12`), `berjalan` (`12/12`), `boleh` (`12/12`), `emak_saudara` (`12/12`), `hospital` (`12/12`), `jam` (`12/12`), `kacau` (`12/12`), `keretapi` (`12/12`), `lupa` (`12/12`), `mari` (`12/12`), `masa` (`12/12`), `pandai` (`11/11`), `pukul` (`12/12`), `sekolah` (`11/11`), `teh_tarik` (`13/13`), `tidur` (`13/13`), `tolong` (`9/9`).

### 7.2 High-Focus Face-and-Hand & Question Signs on Held-Out Test Split
- `terima_kasih` ("Thank you"): **`92.31%` recall (`12/13`)**, `0.960` F1
- `perempuan` ("Woman"): **`92.31%` recall (`12/13`)**, `0.960` F1
- `abang` ("Older brother"): **`92.31%` recall (`12/13`)**, `0.923` F1
- `kakak` ("Older sister"): **`92.31%` recall (`12/13`)**, `0.923` F1
- `ayah` ("Father"): **`92.86%` recall (`13/14`)**, `0.897` F1 (`100%` `14/14` on validation)
- `apa` ("What"): **`92.31%` recall (`12/13`)** on both Validation and Test splits after `_refine_anatomical_probabilities()`

### 7.3 Top Off-Diagonal Confused Pairs & Honest Failure Analysis (`models/training_logs/adam_lr1e-3/error_analysis.md`)
1. **Lexical Variant Swaps of the Exact Same Word (`baik` $\leftrightarrow$ `baik_2`: 9 total swaps; `beli` $\leftrightarrow$ `beli_2`):**
   - `BIM-SIGN Pose v1` splits regional/inflectional variants of the same Malay word into separate class IDs (`baik` = "Good", `baik_2` = "Good v2"). In live practice, `canonical_class_id()` (`re.sub(r"_2$", "", class_id)`) unifies these automatically so a learner signing either valid variant of "Good" or "Buy" is graded as a match.
2. **Kinematically Similar Family / Facial-Anchor Pairs (`lelaki` $\rightarrow$ `ayah`: 3 clips; `datuk` $\rightarrow$ `nenek`: 2 clips):**
   - Both `lelaki` ("Man") and `ayah` ("Father") involve a 1-handed gesture near the forehead/chin axis; when MediaPipe's z-depth fluctuates under fast motion, their 30-frame trajectories partially overlap.
3. **Rotational Wrist-Shake Question/Weather Pairs (`cuaca` $\rightarrow$ `hujan`: 2 clips; `berapa` $\rightarrow$ `kesakitan`: 3 clips):**
   - Share similar forearm oscillation frequencies in 2D projection when finger joints experience motion blur.

---

## 8. Out-of-Domain Real Human Video Verification (`25 / 25 = 100%`)

All **25 real human BIM `.mp4` sign preview videos** in `assets/sign_previews/` (sourced from Unit PBIM — Malaysian Federation of the Deaf, Cikgu Sign Language Channel, and Linda Off BIM educational series) were tested end-to-end through `LandmarkExtractor` $\rightarrow$ `match_training_aspect` $\rightarrow$ `resample_complete_sign` $\rightarrow$ `ModelAdapter.predict_completed()`:

| # | Class ID | Bilingual Display Label (`English (Malay)`) | Verified Top-1 Prediction | Verified Confidence | Status |
| :---: | :--- | :--- | :---: | :---: | :---: |
| 1 | `abang` | `Older brother (Abang)` | `abang` | `97.9%` | **PASS** |
| 2 | `adik_lelaki` | `Younger brother (Adik lelaki)` | `adik_lelaki` | `99.9%` | **PASS** |
| 3 | `adik_perempuan` | `Younger sister (Adik perempuan)` | `adik_perempuan` | `94.0%` | **PASS** |
| 4 | `anak_lelaki` | `Son (Anak lelaki)` | `anak_lelaki` | `83.2%` | **PASS** |
| 5 | `apa` | `What (Apa)` | `apa` | `99.5%` | **PASS** |
| 6 | `ayah` | `Father (Ayah)` | `ayah` | `100.0%` | **PASS** |
| 7 | `baik` | `Good (Baik)` | `baik` | `93.3%` | **PASS** |
| 8 | `bapa_saudara` | `Uncle (Bapa saudara)` | `bapa_saudara` | `75.5%` | **PASS** |
| 9 | `bawa` | `Bring / Carry (Bawa)` | `bawa` | `92.3%` | **PASS** |
| 10 | `belajar` | `Study / Learn (Belajar)` | `belajar` | `98.8%` | **PASS** |
| 11 | `beli` | `Buy (Beli)` | `beli` | `95.0%` | **PASS** |
| 12 | `emak` | `Mother (Emak)` | `emak` | `98.7%` | **PASS** |
| 13 | `emak_saudara` | `Aunt (Emak saudara)` | `emak_saudara` | `95.0%` | **PASS** |
| 14 | `hari` | `Day (Hari)` | `hari` | `86.4%` | **PASS** |
| 15 | `hujan` | `Rain (Hujan)` | `hujan` | `99.9%` | **PASS** |
| 16 | `jangan` | `Don't (Jangan)` | `jangan` | `98.7%` | **PASS** |
| 17 | `kakak` | `Older sister (Kakak)` | `kakak` | `99.8%` | **PASS** |
| 18 | `keluarga` | `Family (Keluarga)` | `keluarga` | `100.0%` | **PASS** |
| 19 | `kereta` | `Car (Kereta)` | `kereta` | `100.0%` | **PASS** |
| 20 | `lelaki` | `Man / Male (Lelaki)` | `lelaki` | `99.3%` | **PASS** |
| 21 | `marah` | `Angry (Marah)` | `marah` | `78.5%` | **PASS** |
| 22 | `panas` | `Hot (Panas)` | `panas` | `99.8%` | **PASS** |
| 23 | `perempuan` | `Woman / Female (Perempuan)` | `perempuan` | `79.6%` | **PASS** |
| 24 | `sejuk` | `Cold (Sejuk)` | `sejuk` | `99.9%` | **PASS** |
| 25 | `terima_kasih` | `Thank you (Terima kasih)` | `terima_kasih` | `94.2%` | **PASS** |

---

## 9. Deliverable Package Audit (`<= 20 MB` Moodle Limit)

| Component | Path | Size (`MB`) | SHA-256 / Verification Status |
| :--- | :--- | :---: | :--- |
| **Trained Keras 3 Model** | `models/weights/bim_bilstm.keras` | `3.37 MB` | `544e60d84e3c870e9635acd4446ec70153bbe12123d1628a7f19a3ac320b2943` |
| **Preprocessing Contract** | `models/weights/preprocessing.json` | `0.09 MB` | `a242a6bc6940a51ef4c8b8c7e388b394ce214f2882a7c1cd1e000d73b4fd1ad6` |
| **Canonical Label Map** | `models/weights/label_map.json` | `0.02 MB` | `473728c5e63ec3312647dcb89856d94f3e3c055218463569c0ec03e0455e8ba2` |
| **25 Verified Human `.mp4` Clips** | `assets/sign_previews/*.mp4` | `1.52 MB` | `25 / 25` (`100%` model-verified) |
| **117 Skeletal `.gif` Fallbacks** | `assets/sign_previews/*.gif` | `1.28 MB` | `117 / 117` vocabulary coverage |
| **Source Code, Fonts, Logs & Docs** | `src/`, `models/`, `assets/fonts/`, `tests/` | `3.15 MB` | `95 passed` automated unit & GUI tests |
| **Total Deliverable Footprint** | **Full Repository (excluding `.venv` / raw dataset)** | **`9.43 MB`** | **Within `20.0 MB` Moodle limit (`47.2%` of budget)** |
