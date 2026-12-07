# BIMT — Bahasa Isyarat Malaysia Translator

Real-time **Bahasa Isyarat Malaysia (BIM)** sign language desktop application built with **MediaPipe Holistic**, **TensorFlow / Keras BiLSTM**, and **PyQt6**.

BIMT classifies **117 isolated sign classes** from **BIM-SIGN Pose v1**, using upper-body and hand-geometry normalization (`signer_zscore`). The repaired package scores **90.26% test accuracy** and **91.06% validation accuracy** on the original clip-level split. These results do not measure accuracy on new webcam users.

The November 28 repair restored the feature transform used to train the deployed weights. The mismatched transform scored **2.42%** on the same 1,488 test clips. At a confidence cutoff of **0.65**, selected on validation only, accepted test predictions are **95.55% correct** with **90.52% coverage**. Weights and all 117 output classes are retained. The app now checks package checksums and the feature-transform version/hash before recognizing signs.

---

## Features

- **Live Webcam Sign Translation (`Translation` tab):**
  - Real-time MediaPipe Holistic arm & hand skeleton tracking overlay.
  - The same frozen `signer_zscore` feature transform and training statistics used by the deployed model.
  - Complete-gesture capture with brief tracking-dropout tolerance and calibrated confidence rejection.
  - One **bilingual `English (Malay)`** sign result (e.g., `Thank you (Terima kasih)`) and optional offline **English text-to-speech (TTS)**. Sentence assembly has been removed.
- **Interactive Bidirectional Quiz (`Quiz` tab):**
  - **Sign → Word** and **Word → Sign** 4-option multiple-choice modes.
  - Plays **real human BIM sign video clips (`.mp4`)** alongside 117 offline skeletal `.gif` fallbacks, with live score, accuracy, and streak tracking.
- **Live Webcam Sign Practice (`Practice` tab):**
  - Practice any of the 117 BIM signs (or click **Random**), toggle **Hint** to view the reference video, and receive live model feedback on your webcam signing attempt.

---

## Quick Start — How to Run

The trained 117-class model package (`models/weights/`), bilingual dictionary (`data/`), fonts, and sign preview videos (`assets/sign_previews/`) are included directly in this repository—no dataset download is required to run the app.

### Prerequisites
- **Python 3.11 or 3.12** (`mediapipe==0.10.21` supports Python 3.9–3.12)
- Working webcam (for live Translation and Practice modes)

### 1. Clone the repository

```bash
git clone https://github.com/ayoub003184/BIM-translator.git
cd BIM-translator
```

### 2. Create a virtual environment & install dependencies

**Windows (PowerShell):**
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 3. Launch BIMT

**With virtual environment activated:**
```bash
python main.py
```

**Or directly on Windows PowerShell without activating `.venv`:**
```powershell
.\.venv\Scripts\python.exe main.py
```

### Optional browser demo for a presentation QR code

The `web/` directory contains a static TensorFlow.js version of the 117-class
model. It downloads the model on the first visit, caches it in the browser, and
keeps camera frames and inference on the visitor's device. Test it locally with:

```powershell
python -m http.server 7860 --directory web
```

For a temporary public presentation URL, run `cloudflared tunnel --url
http://localhost:7860` while the laptop remains awake. See [`web/README.md`](web/README.md)
for GitHub Pages and QR-demo instructions.

---

## Using the Application

1. **Translation:** Click **Start camera**, keep your face, shoulders and signing hands visible, and perform one complete sign. Then lower both hands **out of view** until the result appears. Each result replaces the previous sign. Very short captures, captures over 8 seconds, and low-confidence results require another attempt. Keep the original signing orientation; the preview is mirrored only for display.
2. **Quiz:** Switch between **Sign -> Word** and **Word -> Sign**, select the matching answer card, and click **Next**.
3. **Practice:** Choose a sign (or click **Random**), check **Hint** for the reference video, click **Start**, and perform the complete sign after the countdown. Lower both hands out of view to finish the attempt.

---

## Run Automated Tests

To reproduce the recorded-clip audit with the local dataset:

```powershell
.\.venv\Scripts\python.exe scripts/audit_recognition.py --compare-broken
```

Results, per-class scores, and the exact evaluation clip paths are saved in `models/training_logs/recognition_audit.json`. Confidence tuning streams validation clips through the exported statistics; it never recomputes statistics from evaluation data. The experimental face-aware transform is retained separately for future research and is not used by the deployed model. It needs its own trained weights and normalization statistics before use.

Further webcam improvement requires labeled recordings from multiple people and camera setups, with separate held-out people/sessions. Public clips are split by clip because signer IDs are unavailable; do not report this benchmark as signer-independent. `collect_data.py` now captures complete gestures using the same hand-gap boundary and 30-frame resampling as the app. Use anonymous signer/session IDs containing letters, numbers or hyphens. Prioritize low-scoring signs from the audit's `test.per_class` results. Pass `--holdout-self-signers S3 S4` to training to reserve those people's clips for test; never train or calibrate on those clips.

From the project root:

```bash
python -m pytest -p no:cacheprovider -q
```

---

## Optional: Dataset Preparation & Retraining from Scratch

If you want to rebuild the dataset splits or retrain the 117-class BiLSTM model from raw **BIM-SIGN Pose v1** landmarks (`https://doi.org/10.5281/zenodo.21631884`):

1. **Verify MD5 & slice `(30, 1662)` sequences:**
   ```bash
   python scripts/prepare_bimsign_dataset.py path/to/landmarks_full_1662.zip \
     --review-candidates path/to/review_candidates.csv
   ```
2. **Train & export the 117-class `signer_zscore` BiLSTM model:**
   ```bash
   python train_full_117.py --output-model-dir models/candidates/full117 --logs-dir models/training_logs/candidate117
   ```
   *(Or run the 4-way Adam vs. SGD learning-rate comparison via `python train.py --mode compare --normalization signer_zscore --augment`.)*
3. **Calibrate validation confidence threshold:**
   ```bash
   python scripts/tune_inference_thresholds.py --package-dir models/candidates/full117
   ```
4. **Optional preview media tools:**
   - Rebuild real human BIM `.mp4` clips (requires `pip install yt-dlp`): `python scripts/fetch_real_bim_videos.py --clean-cache`
   - Record custom webcam `.mp4` sign clips: `python scripts/record_quiz_media.py <class_id>`
   - Regenerate fallback skeletal `.gif` previews: `python scripts/generate_sign_previews.py`

---

## Project Structure

```text
├── main.py                        # Application entry point
├── train.py                       # Single-run & 4-way comparison training pipeline
├── train_full_117.py              # Recommended 117-class training launcher
├── collect_data.py                # Optional privacy-safe landmark recording tool
├── assets/
│   ├── fonts/                     # Bundled Poppins UI typography
│   └── sign_previews/             # Real human .mp4 clips + 117 skeletal .gif previews
├── data/
│   ├── bim_dictionary.json        # Official 117 BIM-SIGN glosses & categories
│   └── bim_translations.json      # English translations for bilingual UI & TTS
├── models/
│   ├── bim_bilstm.py              # Projected BiLSTM architecture
│   ├── export_package.py          # signer_zscore normalization & SHA-256 packaging
│   ├── loss_and_gradients.py      # Compiled @tf.function training & gradient norms
│   ├── evaluate.py                # Metrics, confusion matrix & latency benchmark
│   └── weights/                   # Verified deployable model bundle (bim_bilstm.keras)
├── scripts/                       # Dataset prep, threshold tuning & video preview tools
├── web/                            # Browser-local TensorFlow.js demo for QR presentations
├── src/
│   ├── audio/tts_engine.py        # Offline background English TTS engine
│   ├── quiz/                      # QuizEngine & PracticeEvaluator state machines
│   ├── ui/                        # PyQt6 AppWindow, TranslationView, QuizView, PracticeView
│   ├── utils/                     # Config, ModelAdapter, Vocabulary
│   └── vision/                    # CameraWorker, LandmarkExtractor, PredictionWorker
└── tests/                         # Unit & offscreen GUI smoke test suite
```

## Licence & Attribution

- **Dataset:** Japar, N., & Abdul Raki, M. T. (2026). *BIM-SIGN Pose: Malaysian Sign Language Skeletal Pose Dataset (v1)*. Zenodo (`CC BY-NC 4.0`).
- **Educational Sign Video Clips:** Non-commercial academic use with attribution to Unit PBIM — Malaysian Federation of the Deaf (MFD), Cikgu Sign Language Channel, and Linda Off BIM tutorials (see [`docs/dataset_summary.md`](docs/dataset_summary.md)).
