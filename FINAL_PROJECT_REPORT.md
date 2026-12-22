# VISVESVARAYA TECHNOLOGICAL UNIVERSITY

### "Jnana Sangama", Belagavi : 590018

## A PROJECT REPORT ON

# AI-Assisted CCTV Shoplifting Behaviour Review System Using Vision-Language Models

Submitted in partial fulfilment of the requirements for the award of the degree of

## Bachelor of Engineering in Artificial Intelligence and Data Science

### Submitted by

- Akshay S George (1SP23AD001)
- Rohit R (1SP23AD024)
- Shreyas S (1SP23AD027)
- Navaneeth B (1SP23AD017)

### Under the guidance of

Dr. Dhivya Karunya S\
Department of Artificial Intelligence and Data Science\
S.E.A. College of Engineering & Technology, Bengaluru

Academic Year 2025-2026

---

## Certificate

This is to certify that the project titled **AI-Assisted CCTV Shoplifting Behaviour Review System Using Vision-Language Models** is a bonafide record of work carried out by Akshay S George, Rohit R, Shreyas S and Navaneeth B in partial fulfilment of the requirements for the Bachelor of Engineering degree in Artificial Intelligence and Data Science.

## Declaration

We declare that this report describes our project work. External datasets, pretrained models, software libraries and published research used in the work are acknowledged in the references. Reported results are limited to the experiments and artifacts available in this repository.

## Acknowledgement

We thank our project guide, department faculty and institution for their support. We also acknowledge the maintainers of the public datasets, open-source libraries and pretrained models that made this prototype possible.

---

## Abstract

Shoplifting is difficult to identify from CCTV because ordinary shopping actions can resemble suspicious actions. Customers inspect products, reach into bags, adjust clothing, carry items and move through crowded aisles. A useful system must therefore assist a reviewer rather than make an accusation automatically.

This project implements a CCTV review system that analyses short video windows with a fine-tuned vision-language model (VLM). The active model is Qwen3-VL-2B with an A5 LoRA adapter. It receives eight frames sampled from a five-second window and produces a suspicion score. When a score reaches the configured threshold, the system saves a short clip and thumbnail, creates an alert in SQLite, and sends the alert to a React dashboard through FastAPI and WebSocket events. A reviewer can watch the clip, read the generated description, add a note, confirm an incident, or mark it as a false alarm.

The project also implements a pose-based pipeline using YOLOv8n-Pose, ByteTrack and 77-dimensional temporal features. That path is retained for research and comparison, but it did not transfer reliably from staged clips to real CCTV and is not the live decision model.

The current A5 model was evaluated using 150 UCF-Crime normal videos, approximately six hours of footage, and 25 annotated theft events from 21 UCF-Crime Shoplifting test videos. With thresholds selected on separate normal-video splits, A5 achieved mean event recall of 0.48 at 1.9 false alerts per hour, with a 95% bootstrap interval of 0.28 to 0.68 for recall. The test set is small, contains no held-out Indian-store footage, and is insufficient for an autonomous security decision. The delivered system is therefore a human-review prototype: it raises review alerts, does not use face recognition, and does not identify or punish people.

---

## Contents

1. Introduction
2. Literature Review and Design Rationale
3. Materials, Methodology and Implementation
4. Results and Discussion
5. Conclusion and Future Work
References

---

# CHAPTER 1 — INTRODUCTION

## 1.1 Background

Retail CCTV is widely available, but reviewing every camera feed continuously is impractical. Automated video analysis can prioritize short moments for a security employee to inspect. In this project, the output is deliberately an alert for review. It is not a factual finding that a person committed theft.

Shoplifting detection is technically difficult because the decisive cue is often a small item and a subtle sequence of actions. A person may take an item from a shelf, examine it, place it in a basket, return it, pay for it, or conceal it. Low-resolution surveillance footage, occlusion, camera angle, crowding and incomplete labels make the problem harder.

## 1.2 Problem Statement

> Given a CCTV video stream, identify short periods that may contain concealment-like behaviour, save review evidence, and present it to a human operator with a manageable false-alert rate.

The system must preserve a practical review workflow. It should accept a video file or webcam input, display the live view, retain alert clips, record reviewer decisions, and provide an exportable incident log.

## 1.3 Objectives

1. Build a reproducible video ingestion, person-pose and temporal-feature pipeline.
2. Evaluate pose-based behaviour models and document their transfer limitations.
3. Fine-tune a compact vision-language model for short CCTV windows.
4. Measure event recall at a fixed false-alert budget rather than relying only on clip accuracy.
5. Deliver a local FastAPI and React dashboard for alert review.
6. Keep a human reviewer in the decision loop and avoid face recognition.

## 1.4 Scope

The implemented prototype supports one selected video file or one webcam stream at a time. It scores five-second windows every 2.5 seconds, stores only clips raised as alerts, and presents those clips to a reviewer.

The system does not provide multi-camera orchestration, identity recognition, person re-identification, point-of-sale integration, automatic sanctions, cloud deployment, access control, or production retention enforcement. These remain deployment work outside the prototype.

## 1.5 Responsible-Use Principle

An alert can be wrong. Legitimate actions such as returning goods, placing goods in a trolley, paying at a counter or adjusting clothing may resemble suspicious activity. Every alert is a suggestion for human review. The system must be operated with appropriate store policy, privacy notice, retention rules and legal review before any real deployment.

---

# CHAPTER 2 — LITERATURE REVIEW AND DESIGN RATIONALE

## 2.1 Pose-Based Analysis

Pose estimation offers a privacy-conscious representation: each person is represented by body keypoints rather than by an identity. The initial pipeline used YOLOv8n-Pose and ByteTrack to extract and track COCO-17 keypoints. From these records it built body-normalized coordinates, joint angles, wrist velocity, wrist acceleration, hand-to-body distances and shelf-interaction features.

Pose is useful for detecting gross movement and efficiently finding people in a frame. It has a key limitation for shoplifting: it cannot directly observe an item or reliably distinguish a personal bag from a basket, shelf or clothing. The project’s own cross-dataset results showed that models trained on staged clips did not transfer reliably to real CCTV.

## 2.2 Vision-Language Models for CCTV Review

A VLM can inspect visual context that is unavailable in a skeleton sequence, including shelves, products, bags, hands and the order of actions. The active model uses a binary Yes/No logit margin from Qwen3-VL-2B as a continuous suspicion score. It also generates a short, non-identifying description for the reviewer after an alert is raised.

The VLM does not prove that an item was stolen. It ranks short windows by how much they resemble the training examples and prompt definition. This is why the product is designed as a review queue.

## 2.3 Architecture Decision

| Approach | Measured observation | Decision |
|---|---|---|
| Pose GRU, logistic regression and random forest | In-domain staged-clip results were around 0.77–0.82 ROC-AUC, but RetailS real-incident results were around 0.49–0.60. | Retained as research code; not used for live alerts. |
| Pose autoencoder | ROC-AUC near 0.49 on RetailS real incidents. | Rejected for the live path. |
| Qwen3-VL-2B zero-shot | ROC-AUC 0.665 and PR-AUC 0.44 on real UCF test windows. | Promising baseline. |
| Fine-tuned Qwen3-VL-2B | Better real-CCTV ranking than the zero-shot baseline. | Selected for training and alert-budget evaluation. |
| Qwen3-VL-4B veto | Helpful offline, but impractical alongside the 2B model within the available 6 GB GPU memory. | Experimental only; not the default product path. |

## 2.4 Trained Model Versions

| Version | Training change | Status |
|---|---|---|
| v1 | Initial Qwen3-VL-2B LoRA adapter. | Superseded by A5. |
| A5 | Adds hard negatives mined from UCF-Crime training-normal footage. | Active live model. |
| v3 | A5-style data plus 74 robbery/burglary positive windows. | Experimental; not selected for live use. |

The v3 final checkpoint ranked lower than A5 on its small UCF window test. It has not received the same six-hour false-alert-budget evaluation used to select A5, so it must not replace A5.

---

# CHAPTER 3 — MATERIALS, METHODOLOGY AND IMPLEMENTATION

## 3.1 Datasets

| Dataset | Content used | Role |
|---|---|---|
| Kaggle/MNNIT shoplifting clips | 182 clips: 92 labelled shoplifting and 90 labelled normal. | Pose-pipeline development and staged-clip evaluation. |
| UCF-Crime Shoplifting | 50 real CCTV videos: 29 training and 21 testing videos. | VLM training windows and real-CCTV test events. |
| UCF-Crime Testing Normal Videos | 150 normal videos, approximately six hours. | False-alert-rate evaluation. |
| UCA annotations for UCF-Crime | Human-written event timestamps and descriptions. | Selection of additional positive training windows. |
| PoseLift and RetailS | Pose-only retail benchmarks. | Cross-dataset evaluation of pose methods. |

The UCF Shoplifting test videos were kept separate from UCF training videos. Hard negatives were mined only from UCF training-normal videos, never from the 150 normal test videos.

## 3.2 Earlier Pose Pipeline

The first pipeline consists of:

1. Deterministic video sampling at 15 FPS and resizing to 640 × 360.
2. YOLOv8n-Pose person detection and COCO-17 keypoint estimation.
3. ByteTrack association for person tracks.
4. Mid-hip anchoring and torso-scale normalization.
5. A 77-dimensional feature vector for each frame.
6. Sliding windows of 32 frames, with stride 8 frames.
7. Baseline, GRU and LSTM classifiers trained with clip-level split isolation.

The feature vector includes normalized keypoint coordinates, keypoint confidences, joint angles, spatial interactions and log-compressed wrist kinematics. This pipeline remains useful for pose visualization, person-presence gating and research baselines.

## 3.3 Active VLM Training Method

The active A5 adapter uses Qwen3-VL-2B with LoRA adaptation. For each example, the pipeline samples eight frames in temporal order at 384 × 288. A prompt describes examples of concealment-like behaviour and normal shopping. The score is derived from the difference between the model’s Yes and No token probabilities.

A5 was trained with original training windows plus hard negatives. The hard-negative process scored 7,797 windows from 800 UCF training-normal videos and selected 269 high-scoring normal windows from 173 videos. These examples teach the model that visually active but normal moments should not necessarily raise an alert.

V3 used 711 windows: 368 source windows, 269 hard negatives and 74 additional positive robbery/burglary windows identified from UCA annotations. V3 is preserved for future evaluation but is not the configured model.

## 3.4 Live Alert Pipeline

Video file or webcam → OpenCV reader and YOLO person-presence check → five-second frame buffer sampled every 2.5 seconds → Qwen3-VL-2B with A5 LoRA → score threshold and stream-level cooldown → WebM review clip, thumbnail and SQLite alert row → FastAPI REST/MJPEG/WebSocket services → React review dashboard and staff decision.

The current default alert threshold is 0.30. The runtime has a 10-second stream-level cooldown. This is a pragmatic prototype setting; it is not yet per-person or per-track cooldown logic.

## 3.5 Backend and Dashboard

The backend is written in Python with FastAPI. It provides video-source selection, upload and webcam controls; an MJPEG live preview; WebSocket events for scores and alerts; SQLite storage for metadata, review status and notes; a CSV export; and local alert clips and thumbnails.

The dashboard is implemented in React and Vite. Its Monitor page shows the live view, score chart, risk dial, source selector and recent alerts. Its Review page lets the operator watch the alert clip, read the VLM description, confirm an outcome, undo a decision and add a note. Insights and Settings pages show stored totals and control threshold, cooldown, theme and notification preferences.

## 3.6 Software and Hardware

| Area | Implementation |
|---|---|
| Language and ML | Python, PyTorch, Transformers, PEFT, NumPy, scikit-learn |
| Video and detection | OpenCV, Ultralytics YOLOv8n-Pose, ByteTrack |
| Backend | FastAPI, Uvicorn, SQLite, WebSocket |
| Front end | React, Vite, Lucide icons |
| Development GPU | NVIDIA RTX 4050 laptop GPU with 6 GB VRAM |
| Training evaluation | Kaggle T4 GPUs |

The VLM live path requires a CUDA-capable GPU. The mock verifier can be used to develop the dashboard without a GPU. The project does not claim a CPU-only VLM deployment or completed ONNX/INT8 optimization for the active VLM.

## 3.7 Evaluation Protocol

The main operational metric is event recall at a constrained false-alert rate:

1. Score 25 annotated theft events from the UCF Shoplifting test set.
2. Score the 150 UCF normal test videos.
3. Split normal videos into calibration and held-out portions.
4. Choose a threshold using only calibration normal videos to stay within a false-alert budget.
5. Report held-out false alerts per hour and theft-event recall.
6. Repeat the normal-video split 20 times and bootstrap theft events to estimate uncertainty.

This protocol is more relevant to a live review system than a single clip-level accuracy value, though it is still a small and limited benchmark.

---

# CHAPTER 4 — RESULTS AND DISCUSSION

## 4.1 Pose Pipeline Results

The pose-processing modules completed on the 182 staged clips and generated track-level JSONL artifacts and 77-dimensional sequence windows. The earlier GRU baseline achieved moderate scores on the staged split, but those scores did not transfer to real CCTV:

| Evaluation | Approximate result | Interpretation |
|---|---:|---|
| Kaggle staged clips, pose models | ROC-AUC about 0.77–0.82 | Useful in-domain baseline only. |
| RetailS real incidents, pose models | ROC-AUC about 0.49–0.60 | Near chance to weak transfer. |
| RetailS real incidents, pose autoencoder | ROC-AUC about 0.49 | Failed to detect concealment reliably. |

This result changed the architecture. The pose pipeline is not presented as the primary detector. It is retained because person detection and pose overlays are useful operational aids, and the research baseline documents why the VLM path was selected.

## 4.2 Vision-Language Model Results

| Model or experiment | Evaluation result | Interpretation |
|---|---|---|
| Qwen3-VL-2B zero-shot | UCF ROC-AUC 0.665; PR-AUC 0.44 | Above chance on real CCTV but weak. |
| Qwen3-VL-4B zero-shot | UCF ROC-AUC 0.756; PR-AUC 0.60 | Better ranking, but too heavy for the intended single-GPU live setup. |
| Initial 2B LoRA adapter | UCF ROC-AUC 0.763; PR-AUC 0.59 | Task-specific fine-tuning helped. |
| A5 hard-negative adapter | Selected by the alert-budget evaluation below. | Current live model. |
| V3 final two-epoch adapter | UCF ROC-AUC 0.644; PR-AUC 0.457 | Candidate is not promoted. |

The v3 result illustrates why a raw window-test score is not sufficient for a model switch. The adapter’s scores shifted downward after training and its final window-ranking scores were weaker than A5. It remains an experiment, not an upgrade.

## 4.3 A5 Alert-Budget Evaluation

The decisive comparison evaluated v1 and A5 with the same Kaggle scoring code and hardware:

- 150 UCF normal test videos, approximately 6.0 hours;
- 21 UCF Shoplifting test videos containing 25 annotated theft events;
- threshold selected on half of the normal videos;
- held-out false-alert rate and event recall calculated over 20 random normal-video splits.

| Model | Median threshold | Mean held-out false alerts/hour | Event recall | 95% bootstrap interval |
|---|---:|---:|---:|---:|
| v1 | 0.89 | 4.8 | 0.33 | 0.20–0.56 |
| A5 | 0.30 | 1.9 | 0.48 | 0.28–0.68 |

A5 performed better on both operational measures. It caught more labelled events while generating fewer alerts per hour, so it became the configured model.

The result must be interpreted cautiously. It is based on 25 events, so the recall interval is wide. The normal footage and theft events come from UCF-Crime, not from a held-out Indian supermarket. A threshold must therefore be re-calibrated for each real installation before operational use.

## 4.4 Demonstrated Live Behaviour

On the UCF Shoplifting005 demonstration clip, the live system raised an alert around 30 seconds for a theft annotated between 24 and 31 seconds. In an earlier test with the fine-tuned 2B path, normal portions of the clip scored at or below 0.18. The VLM checks a five-second window approximately every 2.5 seconds; it does not classify every individual frame.

The user interface delivers review evidence rather than claiming a conclusion. A reviewer can select an alert, play the stored clip, inspect the score, read the description, choose Confirm theft or False alarm, add a note, and export the record.

## 4.5 Current Limitations

1. **Small event count.** Twenty-five theft events cannot establish stable real-world recall.
2. **Domain gap.** UCF-Crime is not an Indian-store deployment dataset.
3. **Single-source runtime.** The application processes one selected file or webcam stream at a time.
4. **No authentication.** The service binds to localhost by default and has no user or role management.
5. **No automatic retention cleanup.** Alert media needs a defined retention policy before use with real CCTV.
6. **Cooldown granularity.** The runtime uses a stream-level cooldown, not a per-person cooldown.
7. **No independent v3 budget result.** V3 cannot be called operationally better or worse until it is evaluated over the same continuous footage and protocol.

These limitations define the boundary between a working review prototype and a production security system.

---

# CHAPTER 5 — CONCLUSION AND FUTURE WORK

## 5.1 Conclusion

This project delivers an AI-assisted CCTV shoplifting-behaviour review prototype. It includes data ingestion, pose and tracking research modules, VLM fine-tuning scripts, a continuous-video evaluation protocol, a FastAPI backend and a React operator dashboard.

The research outcome was not the original pose-only design. Pose-derived models performed reasonably on staged data but did not transfer reliably to real CCTV. A fine-tuned Qwen3-VL-2B model was therefore adopted as the active detector. The A5 hard-negative version is the best confirmed model so far: on the current held-out protocol it achieved 0.48 event recall at 1.9 false alerts per hour, compared with 0.33 recall at 4.8 alerts per hour for the previous adapter.

This evidence supports a human-review tool, not an autonomous enforcement system. The dashboard’s key contribution is that it provides a practical review loop: preserve evidence, present it quickly, collect staff decisions, and use those decisions as candidates for future hard-negative training.

## 5.2 Future Work

1. Run the full continuous-footage false-alert-budget evaluation for v3 versus A5 before considering a model switch.
2. Collect consented, camera-specific normal footage and calibrate the threshold per store.
3. Add per-track alert cooldown and evaluate whether it reduces duplicate alerts without hiding distinct incidents.
4. Add authentication, access logging, encrypted storage and configurable evidence-retention deletion.
5. Measure throughput and accuracy on multiple simultaneous camera streams.
6. Build a larger consented Indian-store evaluation set with precise event annotations.
7. Use staff-confirmed false alerts as carefully reviewed hard negatives for periodic retraining.

---

# References

1. UCF-Crime: Real-World Anomaly Detection in Surveillance Videos. Dataset and temporal annotations used for the Shoplifting and normal-video evaluations.
2. UCA: UCF-Crime Annotation dataset, CVPR 2024. Human event timestamps and descriptions for UCF-Crime videos.
3. PoseLift: Exploring Pose-Based Anomaly Detection for Retail Security, WACV Workshops 2025. https://arxiv.org/pdf/2501.06591
4. RetailS: retail surveillance benchmark used to examine cross-domain pose-model transfer.
5. Qwen3-VL-2B-Instruct. Vision-language base model used for LoRA adaptation.
6. Ultralytics YOLOv8 documentation. Person pose estimation used for overlays and person-presence gating.
7. FastAPI documentation. Backend framework used for REST, streaming and WebSocket services.
8. React and Vite documentation. Front-end framework and build tooling for the operator dashboard.

---

## Reproducibility Notes

The authoritative implementation is the repository code and its generated result artifacts:

- Active runtime configuration: backend/config.py
- Live engine: backend/engine.py
- VLM implementation: backend/verifier.py
- A5 versus v1 budget results: artifacts/results/budget_kaggle_A5.json and artifacts/results/budget_kaggle_v1.json
- V3 training result: artifacts/results/v3_train.json
- Training jobs: kaggle_jobs/a5_train, kaggle_jobs/a5_mine and kaggle_jobs/v3_train

The report reflects the project state on 25 October 2026. Later experiments must update both the result artifact and the corresponding report section before their claims are added here.
