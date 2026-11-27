BIMT (Bahasa Isyarat Malaysia Translator) - Setup, Training & Usage
===================================================================

Scope
-----
BIMT recognizes all 117 isolated Bahasa Isyarat Malaysia (BIM-SIGN Pose v1)
sign classes in real time, displaying bilingual "English (Malay)" subtitles,
speaking English voice output, and providing interactive Quiz and live webcam
Practice modes with real human BIM sign videos.

Environment
-----------
1. Install Python 3.11 or 3.12 on Windows or macOS.
2. From the project root, create and activate a virtual environment:

       python -m venv .venv
       .\.venv\Scripts\Activate.ps1

3. Install the pinned runtime dependencies:

       python -m pip install -r requirements.txt

Run the desktop application
---------------------------
From the project root:

       python main.py

The BIMT interface provides three tabs:
1. Translation: Click "Start camera" to view the mirrored webcam feed with live
   MediaPipe arm/hand skeleton tracking. Perform one sign at a time; stable
   recognitions appear in large bilingual "English (Malay)" subtitles, append
   to the phrase bar, and speak in English when Voice is enabled. Lower both
   hands briefly (~0.25s) between signs.
2. Quiz: Bidirectional 4-option quiz ("Sign -> Word" and "Word -> Sign")
   playing real human BIM sign video clips (.mp4) with score and streak
   tracking.
3. Practice: Choose any of the 117 signs or click "Random", toggle "Hint" to
   watch the reference sign video, and click "Start" to perform a live webcam
   attempt evaluated by the shared BiLSTM model adapter.

Dataset preparation & 117-class training
----------------------------------------
1. Verify official BIM-SIGN Pose v1 archive (MD5 fc007c5473e6ea4cc7eece4b46e3964f)
   and slice fixed (30, 1662) sequences:

       python scripts/prepare_bimsign_dataset.py PATH_TO/landmarks_full_1662.zip ^
         --review-candidates PATH_TO/review_candidates.csv

2. Train and export the camera-invariant 117-class BiLSTM model (or run the
   4-way optimizer & learning-rate comparison with --mode compare):

       python train_full_117.py
       python train.py --mode compare --normalization signer_zscore --augment

3. Calibrate the validation confidence threshold and update models/weights/:

       python scripts/tune_inference_thresholds.py

Optional asset regeneration scripts
-----------------------------------
- Fetch/rebuild the 36 real human BIM sign MP4 clips (requires yt-dlp):

       python scripts/fetch_real_bim_videos.py --clean-cache

- Record custom webcam MP4 clips for any class ID:

       python scripts/record_quiz_media.py <class_id>

- Regenerate fallback skeletal GIF previews for all 117 classes:

       python scripts/generate_sign_previews.py

Tests
-----
Run the automated test suite from the project root:

       python -m pytest -p no:cacheprovider -q
