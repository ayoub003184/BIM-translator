# Shared Project Context

## Purpose of this file

This file gives every project agent and contributor the same factual and technical context. It describes the product, architecture, interfaces, constraints, expected repository layout, and assessment requirements. It intentionally does not assign work to any team or individual.

## Project identity

- Course: AIT202 - Methods and Applications of Deep Learning
- Institution: Xiamen University Malaysia
- Academic session: 202609
- Lecturer named in the coursework briefs: Rutab Marriam / Rutab Maryam
- Project title: Real-Time Bahasa Isyarat Malaysia (BIM) Video-to-Speech and Subtitle Translation System
- Internal development target: a complete working prototype within a seven-day sprint
- Formal coursework deadline: 11:30 PM on 13 December 2026

## Problem statement

Malaysian Deaf and Hard-of-Hearing people can face communication barriers when interacting with people who do not understand Bahasa Isyarat Malaysia (BIM). The proposed application uses a webcam and a deep learning sequence model to recognize a focused vocabulary of BIM signs, then presents the recognized Bahasa Malaysia phrase as an on-screen subtitle and optional synthesized speech.

The product also includes a learning and quiz area so that users can practise recognition in both directions: from a sign to its word and from a word to its sign.

## Intended outcome

The completed prototype should provide:

1. Live webcam capture inside a desktop application.
2. MediaPipe Holistic landmark extraction for hands, pose, and face.
3. Recognition of all 117 isolated BIM-SIGN Pose gloss classes from 30-frame sequences.
4. Confidence-filtered Bahasa Malaysia subtitles.
5. Non-blocking Bahasa Malaysia text-to-speech output.
6. A Sign-to-Word multiple-choice quiz.
7. A Word-to-Sign quiz with sign previews.
8. A live practice option that evaluates a performed sign with the trained model.
9. Training evidence, including loss and accuracy curves, model comparisons, and evaluation metrics.

This is a scoped academic prototype, not a production interpreter. It should never claim complete BIM coverage, perfect accuracy, or suitability for medical, legal, or emergency interpretation.

## Core user experience

### Live translation

The user opens the translation view and starts the camera. Each frame is converted to a fixed-size landmark vector. A rolling buffer retains the latest 30 frames. Once the buffer is full, the model predicts a BIM class. A prediction is displayed only when it passes the configured confidence and temporal-stability checks. Repeated speech for the same stable prediction is suppressed for a configurable cooldown period. Camera capture, inference, UI rendering, and speech must not block one another.

### Sign-to-Word quiz

The application shows a lightweight reference clip or animation of a BIM sign and four Bahasa Malaysia word or phrase options. Options are shuffled. The application gives immediate feedback and maintains the current session's score, accuracy, and streak.

### Word-to-Sign quiz

The application shows a Bahasa Malaysia word or phrase and four sign previews. The user chooses the matching sign. The same vocabulary identifiers and preview assets used by the other quiz mode must be reused so that labels cannot drift.

### Live sign practice

The application prompts a target word or phrase, collects a 30-frame webcam sequence, and compares the model's prediction with the target class. The result should show the predicted label and confidence. This is practice feedback, not a formal assessment of BIM proficiency.

## Technical baseline

The working stack is Python with TensorFlow/Keras, MediaPipe, OpenCV, NumPy, scikit-learn, a desktop GUI toolkit such as CustomTkinter or PyQt6, and a non-blocking TTS solution such as pyttsx3. One GUI toolkit must be selected and used consistently.

### Landmark and sequence representation

- Input source: RGB webcam frames.
- Extractor: MediaPipe Holistic.
- Landmark groups: pose, face, left hand, and right hand.
- Missing landmarks: represented by zero-filled values of the correct fixed length.
- Numeric type: `float32`.
- Default temporal window: 30 consecutive frames.
- Model input shape: `(batch_size, 30, feature_dim)`.
- Class label source: `data/bim_dictionary.json`.
- Saved sequence format: `.npy` files containing landmark tensors, not raw background video.
- Preprocessing used during training and inference must be identical.

If pose uses `(x, y, z, visibility)` and face and hands use `(x, y, z)`, the full MediaPipe Holistic vector is 1,662 values per frame. A smaller documented subset may be used, but `feature_dim`, landmark order, normalization, and missing-landmark handling must be fixed in one shared configuration before model training.

### Model design

The proposed sequence classifier is a Bidirectional LSTM with Batch Normalization and Dropout. The output layer contains one unit per vocabulary class and produces class probabilities. Categorical cross-entropy is the baseline loss. Label smoothing or focal loss may be evaluated only when the baseline and reason for the change are documented.

The training pipeline must make course concepts visible rather than hiding them completely behind library defaults. Evidence should include explicit sequence slicing, balanced or stratified sampling, loss calculation, gradient application, parameter tuning, and loss reduction. Optimizer experiments should compare at least Adam and SGD with momentum. Candidate learning rates include `1e-3` and `1e-4`.

### Inference stability

Confidence and stability settings belong in shared configuration rather than being hard-coded in UI files. A reasonable initial confidence threshold is `0.80`, followed by tuning on validation data. Stable output can require the same class across several recent predictions. The final values must be justified with observed results.

## Data and vocabulary contract

The vocabulary target is the complete 117-class BIM-SIGN Pose vocabulary. The official gloss order is stored in `data/bim_dictionary.json` and must remain identical in training metadata and inference. The original 25-class slice remains useful for pipeline tests, but it is not the final classifier vocabulary.

The source dataset contains isolated signs. The application recognizes one complete sign per attempt and displays its English/Malay label; it does not assemble sentences. Lowering both hands out of view ends a capture. Short tracking gaps are tolerated, the whole gesture is uniformly sampled to 30 frames, and low-confidence attempts show a retry message. The deployed feature transform is `shoulder-centered-v1`, pinned by version and source hash alongside the original training statistics. Changing feature semantics requires retraining and exporting a matching package.

`data/bim_dictionary.json` is the single source of truth. Each entry should use a stable machine identifier and may contain fields similar to:

```json
{
  "id": "terima_kasih",
  "label_ms": "Terima kasih",
  "category": "courtesy",
  "preview_asset": "assets/sign_previews/terima_kasih.gif"
}
```

Dataset splits must be stratified by class. Splitting should avoid near-duplicate sequences from the same recording leaking into both training and evaluation sets. The random seed, split ratios, number of classes, sequences per class, and participant or recording-session assumptions must be recorded. Public data and group-recorded data must be distinguishable and properly attributed.

Raw recording media should not be included in the final Moodle archive unless it is essential and consented. Compact keypoint tensors and a small set of quiz preview assets are preferred for privacy and file-size control.

## Shared software interfaces

### Extractor contract

Input: one OpenCV frame.

Output: one ordered `float32` vector of shape `(feature_dim,)`, plus any optional drawing landmarks used only for display.

### Sequence buffer contract

Input: one feature vector per frame.

Output: the newest fixed-length tensor of shape `(30, feature_dim)` when enough frames are available.

### Model contract

Input: a batch of preprocessed tensors shaped `(batch_size, 30, feature_dim)`.

Output: class probabilities shaped `(batch_size, num_classes)` whose index order exactly matches the saved label map.

### Prediction contract

A prediction record should include at least:

```text
class_id, label_ms, confidence, timestamp, is_stable
```

### Quiz contract

Quiz content reads stable vocabulary IDs from `bim_dictionary.json`. The engine returns question data and answer results without depending directly on a particular GUI widget library. Score state remains separate from media playback and model inference.

## Target repository layout

```text
DL final prject/
|-- docs/
|   |-- AIT202 Group Project Proposal (1).pdf
|   |-- Assigment description code + report.pdf
|   |-- Description Presentation.pdf
|   |-- PROJECT_CONTEXT.md
|   |-- Team_1_Description.pdf
|   `-- Team_2_Description.pdf
|-- data/
|   |-- keypoints/
|   |   |-- train/
|   |   |-- validation/
|   |   `-- test/
|   `-- bim_dictionary.json
|-- models/
|   |-- bim_bilstm.py
|   |-- loss_and_gradients.py
|   |-- weights/
|   `-- training_logs/
|-- src/
|   |-- audio/
|   |   `-- tts_engine.py
|   |-- quiz/
|   |   |-- quiz_engine.py
|   |   `-- practice_evaluator.py
|   |-- ui/
|   |   |-- app_window.py
|   |   |-- translation_view.py
|   |   `-- quiz_view.py
|   |-- utils/
|   |   |-- config.py
|   |   `-- dataset_loader.py
|   `-- vision/
|       |-- mediapipe_extractor.py
|       `-- sequence_slicer.py
|-- assets/
|   |-- icons/
|   `-- sign_previews/
|-- tests/
|-- collect_data.py
|-- train.py
|-- main.py
|-- README.txt
|-- requirements.txt
`-- .gitignore
```

The layout may evolve, but imports, data paths, model paths, and asset paths must remain centralized and portable. Code must not rely on one contributor's absolute Windows paths.

## Quality and integration rules

- `main.py` is the required runnable entry point.
- The app must fail gracefully when no camera, model file, preview asset, or TTS voice is available.
- Camera and speech resources must be released cleanly when the app closes.
- Long-running capture, inference, training, and speech operations must not freeze the GUI.
- Random behavior used in experiments must have recorded seeds.
- Model weights must be loaded with the exact preprocessing settings and label order used in training.
- File and function names should be descriptive; duplicated preprocessing logic should be avoided.
- Source-derived ideas or code must include the original URL in comments and must be adapted and understood.
- Tests should prioritize tensor shapes, missing-landmark behavior, label-map consistency, quiz scoring, option uniqueness, and model-loading failures.
- No secret keys, personal paths, raw private recordings, or unnecessary virtual-environment files should enter the repository.

## Evaluation and evidence

Model evaluation should include overall accuracy, per-class precision/recall/F1, a confusion matrix, loss and accuracy curves, and observed real-time latency. Results should identify weak or confused signs rather than presenting only the best score. A simple baseline should be retained so that the value of tuning can be demonstrated.

The application-level acceptance checks are:

- the camera view remains responsive;
- a valid 30-frame sequence reaches the model with the expected shape;
- stable predictions produce subtitles;
- TTS does not block the camera or UI;
- both quiz directions generate valid four-option questions;
- live practice compares the requested class with the model output;
- all major screens work from `main.py` on a clean setup;
- the final archive is at or below the Moodle size limit, or an approved drive link is placed in the cover file.

## Coursework deliverables and marks

The code and report component is worth 35%:

- Program functionality: 10%.
- Level of effort and code quality: 10% total.
- Report writing: 15%.

The required report is 15-25 pages and includes: abstract, introduction, literature review, dataset, implementation, results and analysis, conclusion, references, and a group-members contribution table.

The final project archive is named `YourgroupID_FinalProject.zip` and normally contains:

- `YourgroupID_Cover.pdf` with project title, names, student IDs, declaration, and marking rubric;
- `README.txt` with setup and user instructions;
- `main.py` as the tested entry point;
- all required source code and assets;
- model weights and necessary data files.

The Moodle archive limit is 20 MB. If the work exceeds the limit, the coursework brief instructs the group to use OneDrive or XMU Drive and include the related link in the cover file.

The presentation component is worth 15% and consists of a 10-minute presentation followed by 5 minutes of questions. It should cover the title and team, aim, input/output, process or method, conclusion, demo, and member duties. The presentation file is named `YourgroupID_Presentation.pptx` or is submitted in the permitted presentation format stated by the lecturer.

## Academic integrity boundary

The supplied coursework brief states that submitted assessments must be the students' own work and must not contain material generated by AI tools, including copied or paraphrased AI text. This context file is therefore an internal planning reference only. It must not be pasted into the report, slides, cover sheet, README, or other assessed submission material.

Agents may help organize requirements, inspect code, explain concepts, suggest tests, and identify risks, but every contributor is responsible for following the lecturer's current rules. Students must understand, verify, and independently author all submitted code and writing, disclose sources, and obtain lecturer clarification if the permitted use of AI is uncertain.

## Decisions that must stay consistent

The following values must have one authoritative definition shared by training, inference, UI, and quiz code:

- vocabulary IDs and class order;
- landmark selection and `feature_dim`;
- 30-frame window and any alternate experiment lengths;
- normalization method;
- missing-landmark representation;
- train/validation/test split policy and seed;
- confidence threshold and stability rule;
- model filename and serialization format;
- quiz preview paths;
- GUI toolkit and supported Python version.

When any of these decisions changes, the configuration, model metadata, documentation, and dependent tests must be updated together.

## Source documents

This context was derived from the three course documents already stored in `docs/`: the group project proposal, the code and report coursework description, and the presentation coursework description. Where this context and an official course document differ, the latest official lecturer instruction takes priority.
