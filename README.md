# BIMT — Bahasa Isyarat Malaysia Translator

Real-time **Bahasa Isyarat Malaysia (BIM)** sign language desktop application built with **MediaPipe Holistic**, **TensorFlow / Keras BiLSTM**, and **PyQt6**.

BIMT recognizes all **117 official isolated sign classes** from the **BIM-SIGN Pose v1** dataset using camera-invariant upper-body and hand-geometry normalization (`signer_zscore`), achieving **90.26% test accuracy** (`91.06%` validation accuracy) at **~5.8 ms** compiled CPU inference latency per sequence.

---

## Features

- **Live Webcam Sign Translation (`Translation` tab):**
  - Real-time MediaPipe Holistic arm & hand skeleton tracking overlay.
  - Camera-distance and framing invariant `signer_zscore` landmark normalization (works seated at a laptop webcam or standing).
  - Motion-blur dropout resilience and 3-of-4 temporal stability filtering.
  - Large **bilingual `English (Malay)`** subtitles (e.g., `Thank you (Terima kasih)`), phrase builder (`Undo`, `Clear`, `Speak`), and offline **English text-to-speech (TTS)** voice output.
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

---

## Using the Application

1. **Translation:** Click **Start camera**, keep your upper body and hands visible in the frame, and perform one sign at a time. Hold the sign briefly (~1 second) until the subtitle locks in; lower both hands briefly (~0.25s) before signing the next word.
2. **Quiz:** Switch between **Sign -> Word** and **Word -> Sign**, select the matching answer card, and click **Next**.
3. **Practice:** Choose a sign from the dropdown (or click **Random**), optionally check **Hint** to preview the sign video, click **Start**, and perform the sign after the 3-second countdown.

---

## Run Automated Tests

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
   python train_full_117.py
   ```
   *(Or run the 4-way Adam vs. SGD learning-rate comparison via `python train.py --mode compare --normalization signer_zscore --augment`.)*
3. **Calibrate validation confidence threshold:**
   ```bash
   python scripts/tune_inference_thresholds.py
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
├── src/
│   ├── audio/tts_engine.py        # Offline background English TTS engine
│   ├── quiz/                      # QuizEngine & PracticeEvaluator state machines
│   ├── ui/                        # PyQt6 AppWindow, TranslationView, QuizView, PracticeView
│   ├── utils/                     # Config, ModelAdapter, SentenceBuilder, Vocabulary
│   └── vision/                    # CameraWorker, LandmarkExtractor, PredictionWorker
└── tests/                         # Unit & offscreen GUI smoke test suite
```

## Licence & Attribution

- **Dataset:** Japar, N., & Abdul Raki, M. T. (2026). *BIM-SIGN Pose: Malaysian Sign Language Skeletal Pose Dataset (v1)*. Zenodo (`CC BY-NC 4.0`).
- **Educational Sign Video Clips:** Non-commercial academic use with attribution to Unit PBIM — Malaysian Federation of the Deaf (MFD), Cikgu Sign Language Channel, and Linda Off BIM tutorials (see [`docs/dataset_summary.md`](docs/dataset_summary.md)).
