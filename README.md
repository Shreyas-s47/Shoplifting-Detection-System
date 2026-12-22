# Lightweight Shoplifting-Behaviour Alert System

## Purpose

This project builds a lightweight, privacy-aware CCTV system that flags suspicious concealment-like behaviour for human review. It does not verify theft or make automatic accusations: it observes body pose and motion, not the item itself.

The Phase 2 demonstration is designed for laptop CPU execution. Raspberry Pi or Jetson deployment is a future target; any efficiency claim must be based on measured laptop CPU benchmarks.

## Finalized architecture

CCTV video at 15 FPS -> YOLOv8n-Pose -> ByteTrack -> normalized 17-joint pose sequence -> shelf-zone and body-relative interaction features -> baseline and small GRU/LSTM classifier -> smoothing/cooldown -> human-review alert -> FastAPI/WebSocket dashboard.

### Phase 2 architecture revision

The earlier dual-pose proposal (YOLOv8-Pose plus BlazePose) is revised to a single YOLOv8n-Pose pipeline. PoseLift is the primary dataset and one canonical pose representation prevents incompatible training and runtime features, reduces inference cost, and makes the pipeline easier to evaluate. BlazePose is not retained for finger detail: it is a pose model, and distant CCTV does not provide dependable hand articulation.

## System components

| Component | Method | Responsibility |
|---|---|---|
| Person pose | YOLOv8n-Pose | Detect people and obtain pose keypoints. |
| Tracking | ByteTrack | Maintain person IDs across video frames. |
| Scene interaction | Shelf polygons | Detect wrist approach to store shelf areas. |
| Body interaction | Shoulder/hip/bounding-box-relative regions | Estimate hand-to-body/waist interaction. |
| Behaviour model | Baseline then GRU/LSTM | Score a short movement sequence as normal or suspicious. |
| Alert policy | Smoothing, consecutive positives, cooldown | Control false alerts and create clips for review. |

The pose pipeline models hand-to-shelf and hand-to-body interactions. The live preview uses a separate object detector to label common visible objects.

## Dataset policy

| Dataset | Usage |
|---|---|
| PoseLift | Primary labelled pose dataset. Inspect the downloaded JSON/Pickle schema and preserve clip/camera IDs. |
| UCF-Crime | Separate external/generalization check. Do not blindly combine it with PoseLift training data. |
| Consent-based staged clips | Required calibration data for normal actions and the actual demo camera setup. |

The supplied PoseLift data belongs in `data/external/poselift/`. Do not commit raw videos, downloaded datasets, model weights, or generated artifacts. Commit manifests, source code, configs and small non-sensitive samples only.

## Data and model rules

- Standardize input to 15 FPS and use overlapping approximately two-second windows (initial setting: 32 frames).
- Normalize poses by bounding-box scale and torso/shoulder size.
- Use angles, wrist velocity and acceleration, wrist-to-hip distance, wrist-to-shelf distance, dwell time, confidence, and interaction-state flags.
- Train logistic regression or XGBoost as a baseline before the recurrent model.
- Use class weighting or focal loss for class imbalance.
- Split by clip before window generation. Windows from one clip must never appear in both train and test data.
- Tune the alert threshold only using validation data. Require smoothed/consecutive positives and apply a per-person cooldown.

## Evaluation

Report PR-AUC, ROC-AUC, precision, recall, F1, event-level recall, false alerts per person-hour, time-to-alert, CPU FPS, p95 latency, RAM, model size and ONNX INT8 results. Accuracy by itself is not sufficient.

## Intended structure

- `data/external/poselift/` — downloaded PoseLift data, not committed
- `data/raw/`, `data/keypoints/`, `data/manifests/` — source clips, generated poses and metadata
- `configs/` — camera zones, thresholds and model settings
- `detection/`, `features/`, `model/`, `pipeline/` — inference and ML code
- `backend/`, `dashboard/` — review-alert API and interface
- `docs/`, `tests/`, `artifacts/` — plans, testing and generated models

## Build order

1. Implement video ingestion, YOLOv8n-Pose and ByteTrack.
2. Implement pose normalization, feature extraction and dataset manifests.
3. Train and compare a baseline classifier and a small GRU/LSTM.
4. Add offline alert smoothing and evaluation.
5. Export and benchmark ONNX/INT8 on the laptop CPU.
6. Add the FastAPI backend and minimal dashboard.

See `PROJECT_PLAN.md` for the full project plan (architecture, datasets, storage, phases).

## Status

### Module 1 — Video ingestion and preprocessing (done)

- `pipeline/video_reader.py` validates video metadata, samples deterministically at 15 FPS, and resizes frames to 640x360.
- Dataset manifest at `data/manifests/clips.csv`: 182 usable clips (92 shoplifting, 90 normal), all sourced at 640x480 / 30 FPS.
- Tests: `tests/test_video_reader.py`.

### Module 2 — Person pose and tracking (done)

- `detection/person_pose.py` + `detection/tracker.py`: YOLOv8n-Pose (COCO-17 keypoints) + ByteTrack, restricted to the `person` class, with a per-track `track_age` field.
- `pipeline/extract_keypoints.py` writes one JSONL record per tracked person per sampled frame — camera ID, frame index, timestamp, track ID, bbox, keypoints, detection confidence, track age — plus an optional annotated debug video (box, skeleton, track ID overlay).
- `pipeline/batch_extract.py` runs extraction across the whole dataset, reusing one loaded model instead of reloading it per clip.
- `pipeline/benchmark.py` measures mean FPS, p95 frame latency, peak RAM, and active-track count.
- `pipeline/live_demo.py` opens a real-time window running the full pose+tracking pipeline on a clip or a webcam.
- `configs/default.yaml` is wired into every entry point above — detector confidence, IoU threshold, image size, tracker config, and device are read from it, not hardcoded.
- Full-dataset run: all 182 clips processed, 0 failures, 29,925 sampled frames, 41,455 person-records — one pose artifact per clip under `data/keypoints/`.
- Benchmarks (`docs/module_02_benchmark_notes.md`): ~15-24 FPS on CPU, ~34 FPS average across the full batch on GPU (RTX 4050 laptop GPU).
- Tests: `tests/test_tracker.py`.

### Module 3 — Pose normalization and feature engineering (done)

- `features/normalization.py`: Mid-hip origin anchoring and torso scale normalization.
- `features/kinematics.py`: Joint angle estimation (elbows, shoulders, hips) and 1st/2nd order wrist kinematics (velocity, acceleration).
- `features/spatial_interaction.py`: 16 spatial interactions (hand-to-hip, hand-to-head, hand-to-hand, shelf interaction distance/dwell).
- `features/sequence_builder.py` + `pipeline/extract_features.py`: 77-dimensional feature vectors assembled across 32-frame sliding windows (stride: 8 frames) with strict clip-level split isolation.
  - Train set: 2,979 windows (`[2979, 32, 77]`)
  - Validation set: 660 windows (`[660, 32, 77]`)
  - Test set: 621 windows (`[621, 32, 77]`)
- Tests: `tests/test_features.py`, `tests/test_normalization.py`, `tests/test_sequence_builder.py`.

### Module 4 — Temporal Sequence Classifier & Training (done)

- `model/network.py`: PyTorch `ShopliftingGRU` and `ShopliftingLSTM` sequence models.
- `model/train.py` + `pipeline/train_model.py`: Weighted BCE loss, Adam optimizer, `ReduceLROnPlateau` scheduler, and validation checkpointing.
- Saved best model checkpoint: `artifacts/models/best_model.pt`.
- Test metrics (threshold chosen on validation only; weak clip-level labels, single small split, so treat as a baseline, not a result):
  - ROC-AUC 0.758, PR-AUC 0.823, precision 0.739, recall 0.677, F1 0.707, clip event recall 14/14
  - A logistic/random-forest baseline scores higher on this split (test ROC-AUC ~0.81), so model complexity is unproven; see `PROJECT_PLAN.md` Phase 0.
- Early stopping (patience 8) and validation-only threshold selection are implemented.
- Tests: `tests/test_model.py`.

### Module 5 — Live review system: backend + dashboard (done)

- `backend/` (FastAPI): plays a video file in real time or reads the webcam, checks the last 5 s every 2.5 s with the
  A5 fine-tuned Qwen3-VL-2B verifier, raises alerts (threshold + cooldown), saves a 5 s clip and thumbnail, asks the model
  for a one-line description, and stores everything in SQLite. Live view (MJPEG) and events (WebSocket).
- `dashboard/` (React + Vite): full-width live view with a full-screen control, normal activity and suspected theft
  scores for each checked window, an alert timeline and threshold slider, and a review queue where staff mark
  *Confirm theft* or *False alarm*. Scores are model estimates for the scene.
- An alert outlines the scene in red. A person's box also turns red during the alert when that track was the sole
  visible person in the scored window and is still alone in view. Amber boxes show common objects such as backpacks,
  handbags, and bottles with their detection scores. The item detector uses YOLOv8n COCO weights, which download on
  first use, and runs independently of alert scoring.
- The verifier is swappable (`backend/verifier.py`: `mock`, `2b`, `cascade`), so a better model can be dropped in later.
- Measured on UCF Shoplifting005 with the 2B: alert at 30 s for a theft labelled 24–31 s, normal parts scored ≤ 0.18,
  ~650 ms per check on the RTX 4050, no windows skipped.

## How to run

Install once: `python -m pip install -r requirements.txt`

**Live review system (recommended):**

- One click: run `start_system.bat` (builds the dashboard if needed, starts the backend, opens http://127.0.0.1:8000).
- Or by hand: `cd dashboard && npm install && npm run build`, then `python -m backend.app` (add `--model mock` to try the
  UI without a GPU, `--model cascade` for the experimental 2B + 4B veto) and open http://127.0.0.1:8000.
- Dashboard development with hot reload: `python -m backend.app` in one terminal, `cd dashboard && npm run dev` in
  another, then open http://127.0.0.1:5173.
- Uses the A5 LoRA adapter in `artifacts/models/vlm_lora_hn/` with a default threshold of `0.30`. The adapter is not
  committed to git and is backed up in the private Kaggle dataset `shreyas87/shoplift-a5`; the Qwen3-VL-2B base weights
  must be in the Hugging Face cache (`HF_HOME=D:/ml-cache/huggingface`). The v3 adapter is retained only for evaluation
  in `artifacts/models/vlm_lora_v3/`; it is not selected by the live configuration.

**WhatsApp review clips:**

- Use Google Chrome and install the dependencies from `requirements.txt`. Set `SHOP_WHATSAPP_TO` to the recipient's international phone number, or put that number on one line in `artifacts/whatsapp/recipient.txt`.
- Start the backend and check **Settings → WhatsApp alerts**. If linking is required, select **Show sign-in QR** and scan it from **Linked devices → Link a device** on your phone. The Chrome window closes after linking, and the saved session resumes in the background.
- New alerts queue an MP4 review clip and its alert number for WhatsApp. Keep the backend running for delivery. The dashboard shows a confirmation when a clip is sent, and each alert keeps its delivery status on the Review page.
- Switch delivery on or off with **Settings → WhatsApp alerts → Send review clips to WhatsApp**, or from the command palette
  (Ctrl K). The top bar shows whether delivery is on. While it is off, Chrome is closed, new alerts are still raised in the
  dashboard but marked *Not sent to WhatsApp*, and clips that were waiting to send are cancelled rather than sent later.
  The choice is kept in `artifacts/whatsapp/enabled.json` across restarts; delivery is on by default.

**Pose pipeline (earlier modules):**

- Rebuild the clip manifest: `python -m pipeline.video_reader --raw-root data --manifest data/manifests/clips.csv`
- Extract pose+tracking for one clip: `python -m pipeline.extract_keypoints <video> --output <out.jsonl> [--debug-video <out.mp4>]`
- Extract for the whole dataset: `python -m pipeline.batch_extract`
- Benchmark throughput: `python -m pipeline.benchmark <clip> ...`
- Live demo window: `python -m pipeline.live_demo [--source <video-path-or-webcam-index>]`
- Build sequence features: `python -m pipeline.extract_features`
- Train/evaluate: `python -m pipeline.train_model --model-type gru|lstm|baseline`
- Run tests: `python -m pytest tests/`

All commands above read `configs/default.yaml` by default (target FPS, resize, detector/tracker settings, device); pass `--device cpu` to force CPU on a machine without a CUDA GPU.

## Responsible use

- Every output is a review alert, never a conclusion of theft.
- Save clips only on alerts and define retention/deletion rules.
- Restrict dashboard access and log reviews.
- A real deployment needs a dedicated privacy and legal assessment plus clear CCTV notices.


#DataSet we have currently 
https://www.kaggle.com/datasets/kipshidze/shoplifting-video-dataset
