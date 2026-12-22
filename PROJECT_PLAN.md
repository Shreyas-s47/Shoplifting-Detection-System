# Project Plan — Real-World Shoplifting Detection System

This is the single reference document for the project: the goal, current state, research basis, target architecture, datasets, storage budget, phases, evaluation protocol and decisions. Update the **Decision log** and **Progress tracker** as work proceeds.

---

## 1. Goal

Build a shoplifting-behaviour detection system that:
- works on **real supermarket CCTV**, including Indian stores, under varied cameras, lighting, crowding and occlusion;
- is **accurate**: high event recall with few false alerts per camera-hour;
- is **real-time**: live multi-camera inference on a single GPU, with a CPU/edge path later;
- gives an **explainable review alert** (stage and reason), never an automatic accusation;
- works **without a large Indian labelled dataset**, through cross-dataset training, augmentation, VLM pseudo-labelling and per-store adaptation.

Out of scope: face recognition, automatic punishment or blacklisting, cashier/POS integration.

---

## 2. Current state (17 October 2026)

All numbers below are measured. Unless stated otherwise, they come from the **UCF-Crime Shoplifting test set**: real CCTV, 83 five-second windows, 25 of them theft. The test set is small, so the confidence intervals are wide.

| Approach | Result | Verdict |
|---|---|---|
| Pose + GRU / logistic (77-dim features) | Kaggle in-domain ~0.77–0.82; RetailS real incidents 0.49–0.60 | does not transfer to real footage |
| Normal-behaviour GRU autoencoder | ROC 0.49 on RetailS real | failed |
| Zero-shot Qwen3-VL-2B (8 frames, 448x336) | ROC 0.665, PR 0.44 | first approach above chance on real CCTV |
| Zero-shot Qwen3-VL-4B (4-bit, 8 frames, 448x336) | ROC 0.756 [0.65–0.84], PR 0.60, EER 0.315 | strong, but slower |
| SigLIP2 fast probe (frame embeddings + logistic) | ROC 0.50–0.61 on UCF (0.96 on Kaggle) | failed the ~0.7 bar |
| Pose pre-filter gating the VLM | pre-filter alone ROC 0.70; must pass 70% of windows to keep 88% of thefts | no saving on theft-dense clips; not yet measured on normal footage |
| **LoRA fine-tuned Qwen3-VL-2B** (368 training windows, 2 epochs, 384x288) | **ROC 0.763 [0.64–0.88], PR 0.59, EER 0.295**; recall 0.52 / false-alarm 0.21 at threshold 0.5; ~0.7 s per window. Zero-shot at the same settings: 0.647. Kaggle 0.93 → 0.90 | **best model** |
| **False-alarm test** (fine-tuned 2B, 150 UCF normal videos, 6.0 h; 5 s windows; consecutive hits merged, 30 s cooldown) | recall 0.52 at **11.7 false alarms per hour**; 0.80 at 27 per hour; 0.16 at 3.7 per hour. Calibrated on half the videos, tested on the other half: a target of ≤10/h → 11.6/h held-out at recall 0.52 | **not usable as a fully automatic alarm** |
| Step-1 analysis (no new GPU runs) | Requiring ≥2 consecutive windows halves false alarms (0.5: 11.7 → 5.8/h; 0.4: 16.0 → 8.0/h). A 4B veto on 2B alerts gives fewer false positives at the same recall (recall 0.40: 9 → 4 FP out of 58 normal windows). Averaging 2B and 4B scores adds nothing (ROC 0.768); the two models' scores correlate at 0.76 | promising; needs steps 2–3 to confirm |

Offline demo: `python -m vlm.demo VIDEO --thresh 0.25` writes `artifacts/demo/*.mp4` with a P(theft) bar. Unseen clip shoplifting-3 peaks at 0.37, so it is missed at 0.5; unseen normal-12 peaks at 0.01.

Resolved earlier issues: the threshold is now chosen on validation data only, early stopping is in place, and `input_dim` is fixed. `FINAL_PROJECT_REPORT.md` was revised on 2026-10-25 to match the implemented A5 VLM review system and its measured results.

---

## 3. Research basis (why this design)

| Finding | Implication |
|---|---|
| PoseLift benchmark: best pose anomaly model (STG-NF) reaches only 67.5 AUROC | Pose alone cannot see the item, so add visual hand-region evidence |
| RetailS (2026): periodic unsupervised adaptation per camera beats offline models in 91.6% of evaluations | Add a per-store adaptation loop |
| Paza (2026): zero-shot VLM verifier reaches 89.5% precision, with 240x fewer calls via a cheap pre-filter | Use a VLM only as a gated Tier-3 verifier and explainer |
| RTMO beats YOLO11-Pose and YOLO26-Pose on COCO at similar scale | Benchmark pose models on our footage before choosing |
| Video foundation models (VideoMAE V2, V-JEPA 2) transfer to small data as frozen backbones with a small head | Use them frozen on hand/torso crops |
| No large public real shoplifting dataset exists | Combine datasets, augment, pseudo-label with a VLM, and adapt on-site |
| Shopformer (CVPR-W 2025): 69.15 AUROC on PoseLift | Real-store pose results top out at ~0.67–0.69, so our 0.76 on real CCTV is competitive |
| Paza VLM evaluated only on staged DCSASS (recall 59.3%, specificity 92.8%); no real-store false-alarm rate reported | Nobody has published a false-alarms-per-hour number on real store footage; ours is a contribution |
| Community VideoMAE repo: 98% F1 on UCF clips, but ~122 false alarms per hour estimated in continuous use | Clip accuracy does not predict live false alarms; measure false alarms per hour directly |
| Veesion (commercial) sends 5 s clips to staff, needs per-store tuning, reviewers report false positives | Ship a **review queue**, not an automatic alarm |
| Hard-negative mining: one-off isolated detections are mostly false positives (ECCV 2018); retraining on production false positives is standard | Persistence rule plus retraining on the model's own false alarms |

---

## 4. Target architecture

### 4.1 Current design (October 2026, based on measured results)

Pose-based Tier-2 models did not transfer to real footage (section 2). The VLM is therefore the main detector, and everything else exists to cut false alarms.

```
CCTV stream
   |
   v
YOLO person detection + ByteTrack + pose (every frame, cheap)
   |
   v
per-person 5 s clip buffer
   |
   v
[optional] pose pre-filter: dwell + hand-to-body / near-product   <- keep only if it skips
   |                                                              enough NORMAL footage (step 7)
   v
fine-tuned Qwen3-VL-2B (LoRA) -> P(theft) per window, overlapping windows
   |
   v  only windows above threshold
Qwen3-VL-4B 4-bit veto (second opinion)                           <- keep if step 3 confirms
   |
   v
alert policy: >=2 consecutive hits, 30 s cooldown per track
   |
   v
review queue (FastAPI + WebSocket dashboard): clip, P(theft), VLM reason, true/false buttons
   |
   v
staff feedback -> hard negatives -> periodic LoRA retraining
```

The headline metric is **recall at a fixed false-alarm budget** (target ≤5 alerts per hour per camera), not ROC-AUC.

VRAM constraint: the 2B (bf16, ~4.5 GB) and the 4B (4-bit, ~3 GB) do not fit in 6 GB together. Offline, they run as two passes. Live, either swap the models or run the 4B veto in batches.

### 4.2 Original 3-tier design (superseded, kept for reference)

```
CCTV streams
   |
   v
TIER 1  every frame (fast)
   person detection + pose (RTMO / YOLO26-Pose / YOLO11-Pose, chosen by benchmark)
   tracking (ByteTrack / BoT-SORT) + optional body Re-ID (OSNet), no faces
   object cues: bag / basket / trolley / handheld product (YOLO-World / YOLOE or fine-tuned YOLO)
   |
   v
TIER 2  every 32-frame window per person
   A  skeleton transformer / GCN  (pretrained on large skeleton action data, fine-tuned)
   B  pose-guided hand+torso crops -> frozen video foundation model -> small head
   C  normal-behaviour anomaly model (STG-NF style), adapted per camera without labels
   -> fusion head -> calibrated suspicion score + stage
      (approach, reach, pick, conceal, leave)
   |
   v  only when the score and stage logic fire
TIER 3  small VLM (Qwen3-VL-2B/4B, SmolVLM2, Gemma) checks the ~5 s clip
   -> verdict + one-line reason
   |
   v
ALERT POLICY  smoothing, stage-sequence check, per-track cooldown, clip save
   |
   v
FastAPI + WebSocket -> review dashboard (clip, stage timeline, reason, accept/reject)
   |
   v
feedback log -> threshold tuning and retraining
```

### Key innovations
1. **Pose-guided hand-region fusion.** Skeleton dynamics are combined with foundation-model features of small hand and torso crops. This lets the model see concealment cheaply.
2. **VLM teacher, small student.** A VLM pseudo-labels large unlabelled retail footage offline, and the fast Tier-2 model is distilled from it.
3. **Zero-label per-store adaptation.** Each camera's normal-behaviour model and thresholds update periodically from its own traffic.
4. **Stage-aware explainable alerts.** Each alert carries a stage sequence plus the VLM reason.
5. **Cascade efficiency.** Expensive models run only when cheap ones fire.
6. **Robustness data engine.** Skeleton and video augmentation, cross-dataset training, and a staged Indian-context test set.

---

## 5. Datasets

| Dataset | Content | Labels | Use | Est. size | Access / licence |
|---|---|---|---|---|---|
| Kaggle shoplifting (current) | 182 clips, 640x480 @30 FPS | clip-level | train/val/test | **0.73 GB** (already on disk) | Kaggle, kipshidze |
| PoseLift | 153 real-store videos, 6 cameras, 43 theft; **pose only, no video** | frame-level | pose train/test, anomaly benchmark | **~0.1–0.5 GB** (pose PKL/JSON) | Apache-2.0, Google Drive; **current download incomplete** (permissions) |
| UCF-Crime: Shoplifting class only | 50 videos (29 train / 21 test), 320x240, real CCTV | temporal labels for test | cross-dataset test, pretraining | **~1–2 GB** for the shoplifting videos; full UCF-Crime is ~96 GB (avoid) | Official site / mirrors |
| UCF-Crime: Normal videos (subset) | real CCTV normal footage | normal | anomaly-model normal pool | ~2–5 GB for a few hundred clips | same |
| DCSASS | UCF-Crime-derived short clips, incl. shoplifting | clip-level | extra training clips | **~1–3 GB** (to verify on Kaggle) | Kaggle |
| MNNIT Allahabad shoplifting (India) | normal vs concealment, 640x480 @30 FPS | clip-level | **Indian-context train/test** | unknown, est. **1–5 GB** (verify before download) | Mendeley, CC BY 4.0 |
| Simuletic CCTV sample | synthetic skeleton + video, normal/theft | sequence | augmentation / sanity | **< 1 GB** (open sample) | Kaggle; full set is paid |
| RetailS | 10 days, 6 cameras, one US store; pose only (COCO-17); ~20M normal frames, 53 real + 898 staged theft incidents in test | frame-level (test) | adaptation + best real-world benchmark | unknown (single Drive zip) | Public Drive link in https://github.com/TeCSAR-UNCC/RetailS ; paper IEEE IoT Journal / arXiv 2603.04723 |
| Own staged clips (India) | 30–100 consented clips in a shop or mock aisle | frame-level (CVAT) | **held-out Indian test** | ~2–5 GB raw | own |
| Unlabelled retail footage | public store walkthroughs / CCTV | none | VLM pseudo-labelling, anomaly pretraining | ~10–30 GB (capped) | must respect licences |

All raw data lives under `data/external/<name>/` (gitignored). Each dataset gets a converter to the unified schema (section 8).

---

## 6. Storage budget

Disk status at planning time: **D: 146 GB free**, **C: only 11 GB free**. As of 2026-10-17: **D: ~114 GB free, C: ~4.8 GB free**. UCF Testing_Normal_Videos (150 videos, 6 h) are in `data/external/ucf_normal/`. UCF Training_Normal_Videos (for hard negatives) are not downloaded yet; check their size first.

> **Important:** pip, Hugging Face, Torch and Ultralytics caches default to C:. Before downloading models, set:
> `HF_HOME=D:\ml-cache\huggingface`, `TORCH_HOME=D:\ml-cache\torch`, `PIP_CACHE_DIR=D:\ml-cache\pip`, `ULTRALYTICS` weights into the project folder.

| Item | Estimate |
|---|---|
| Datasets (Phase 1, without unlabelled pool) | 6–15 GB |
| Unlabelled footage pool (Phase 4, optional, capped) | 10–30 GB |
| Re-extracted keypoints + features (all datasets, several pose models) | 2–5 GB |
| Hand-crop clips / cached foundation-model embeddings | 5–15 GB |
| Pose models (RTMO-S/M, YOLO26/11-Pose n/s) | < 0.5 GB |
| Video foundation model (VideoMAE V2-S/B, V-JEPA 2 ViT-L) | 0.1–1.5 GB |
| VLMs (Qwen3-VL-2B + 4B, SmolVLM2-2.2B; fp16 + 4-bit) | 10–20 GB |
| Python env (torch CUDA, transformers, mmpose/rtmlib, vllm/ollama) | 8–12 GB |
| Training checkpoints, ONNX/TensorRT engines, logs | 3–8 GB |
| Alert clips / demo recordings | 1–3 GB |
| **Total, core (no unlabelled pool)** | **~35–60 GB** |
| **Total, with unlabelled pool** | **~50–90 GB** |

This fits on D:. Download order: small datasets first (PoseLift, MNNIT, DCSASS, UCF shoplifting), then models, then the unlabelled pool only when Phase 4 starts. Check each dataset's real size before downloading and record it in the Decision log.

---

## 7. Hardware and compute

- Local: **RTX 4050 Laptop GPU, 6 GB VRAM.** Good for pose extraction, Tier-2 training, frozen-backbone embedding extraction, and 4-bit 2–4B VLM inference.
- For heavier jobs (VLM pseudo-labelling at scale, larger backbones), use Colab or Kaggle GPU (T4/P100/A100) if needed.
- Deployment target: single GPU for live multi-camera inference. CPU/edge (ONNX INT8, Jetson) is a later optimisation.

---

## 8. Unified data schema

Per clip, after conversion:
```
data/unified/<dataset>/<clip_id>/
  meta.json        dataset, clip_id, camera_id, scene_id, fps, resolution, source_path, licence
  poses.jsonl      frame_idx, ts_ms, track_id, bbox_xyxy, keypoints_xyc (COCO-17), det_conf, pose_model
  labels.npy       per-frame 0/1 (clip-level datasets: all frames of a theft clip = 1, flagged weak=true)
  objects.jsonl    (Phase 2) frame_idx, class, bbox, conf
data/manifests/unified.csv   one row per clip: dataset, clip_id, scene_id, label, weak_label, split_group
```
Splits are grouped by `scene_id`/camera so that the same scene never appears in both train and test.

---

## 9. Phases

### 9.1 Current roadmap (from 2026-10-17)

Each step has a yes/no outcome that decides the next step. Big GPU jobs start only after approval.

**Phase A: cut false alarms (research core)**

| # | Step | Measures | Cost | Keep if |
|---|---|---|---|---|
| A1 | ✅ 2B/4B agreement, PR-AUC/EER, persistence rule on existing scores | see section 2 | done | — |
| A2 ✅ | Rescore the 21 UCF theft test videos with overlapping windows (5 s every 2.5 s) | event recall under "≥2 consecutive" | ~10 min GPU | recall loss is small vs the false-alarm cut |
| A3 ✅ | Run the 4B veto on every normal-footage window the 2B flags | false alarms per hour of the cascade on 6 h | ~15–25 min GPU | fewer false alarms per hour at matched recall |
| A4 ✅ | Fix a false-alarm budget (≤5/h/camera); report recall at the budget, with video-level bootstrap CIs | headline number | 5 min | — |
| A5 | Hard negatives: download UCF Training_Normal_Videos (size check first), mine the 2B's false alarms, retrain the LoRA, test on the clean 150 test videos + 83 theft windows | false alarms per hour and recall after retraining | ~2–3 h | beats the old adapter at the budget |

Rules for Phase A:
- Never train on the 150 test normal videos or the 83 theft test windows.
- Never tune prompts or thresholds on the test windows.

**Phase B: live system**

| # | Step | Cost |
|---|---|---|
| B6 ✅ (v1) | `live_demo.py`: YOLO + ByteTrack + pose → per-person 5 s buffer → optional pre-filter → 2B → 4B veto → persistence + cooldown → alert with clip and explanation | ~1 day |
| B7 | Measure the fraction of normal footage the pose pre-filter skips, and the theft recall it keeps | ~30 min |
| B8 | Task-specific compression and speed-up of the VLM (see below); measure FPS, latency and VRAM on the RTX 4050 | ~1–1.5 days |

**B8 — task-specific compression.** The model only answers "theft: Yes/No" in one forward pass and never generates text, so the parts it does not need can be removed.

The Qwen3-VL-2B has three main parts:
- a vision encoder, ~0.30 B weights (24 layers);
- a language model, ~1.41 B (28 layers);
- a tied vocabulary table, ~0.31 B (151,936 tokens × 2048).

The image input is 8 frames × 108 tokens = 864 tokens.

| Stage | Change | Accuracy effect | Expected gain (to be measured) |
|---|---|---|---|
| 0 | Profile one window: frame decoding vs vision encoder vs language model, plus peak VRAM | — | tells us where to cut |
| 1a | Merge the LoRA adapter into the base weights (today `PeftModel` is loaded unmerged in `vlm/demo.py`) | exact | ~10–30% faster |
| 1b | Vocabulary cut: keep embedding rows only for tokens of the fixed prompt/chat template, and the LM-head rows for Yes/No | exact | −0.31 B weights (~0.6 GB, ~15%) |
| 1c | Cache per-frame vision features (incl. deepstack features) between overlapping windows | exact | vision cost roughly halved at 50% overlap |
| 2a | Native resolution (UCF is 320x240; today 384x288 is upscaled) → e.g. 320x224 | must re-test | ~30–40% fewer image tokens |
| 2b | 6 or 4 frames instead of 8 | must re-test | 25–50% faster |
| 3 | 8-bit/4-bit quantization of the merged 2B, so the 2B and 4B fit in 6 GB together (only if A3 keeps the 4B veto) | small, re-test; check speed (bitsandbytes can be slower) | 4 GB → ~1.3–2 GB |
| 4 (optional) | Layer truncation: a logistic probe on each middle language-model layer; if a layer ~16–20 matches the full model, delete the layers above it | risky (368 training windows) | up to −0.5 B weights, ~35% faster language model |

Rules for B8:
- Stage 1 must reproduce the current scores on the 83 test windows (rounding only).
- Stages 2–4 report the full speed/accuracy curve on the UCF theft test **and** the 6 h false-alarm test, with no cherry-picked setting. If accuracy drops, re-fine-tune the LoRA at the new setting (~1 h).
- Skip classic unstructured weight pruning: it gives no speed-up on a normal GPU and needs retraining data we lack. Skip TensorRT/ONNX export of the VLM (hard on Windows, low gain).
- Order: after A2 + A3, because A3 decides whether the 4B veto stays and therefore whether Stage 3 is needed.

**Phase C: product and write-up**

| # | Step | Cost |
|---|---|---|
| C9 ✅ | FastAPI + WebSocket backend, review-queue dashboard (clip, P(theft), reason, true/false feedback stored as future hard negatives) | ~1 day |
| C10 | README + this plan with measured numbers only; honest framing: review tool, small test sets, literature ceiling 0.67–0.69 | ~0.5 day |
| C11 | Commit, back up the LoRA adapter (not in git), push as Shreyas-s47 | 15 min |

Optional: fusion of pose cues with the VLM score (needs a proper split), and a prompt probe on the base model (tuned on UCF train or Kaggle only).

### 9.2 Original phases (superseded by 9.1, kept for reference)

Each phase has deliverables and an exit criterion. Do not start the next phase until the exit criterion is met, except where marked parallel.

### Phase 0 — Trustworthy foundation
- Commit the merge; delete `updated project to copy/`.
- Fix `input_dim`, make the threshold validation-only, and add early stopping.
- Evaluation harness: grouped k-fold by clip/scene, bootstrap confidence intervals.
- Metrics: ROC-AUC, PR-AUC, F1, event recall, false alerts per hour, time-to-alert.
- Experiment tracking (MLflow, local) and a seed-controlled run of every baseline.
- **Exit:** one command (`python -m eval.run_all`) reproduces a results table for logistic, XGBoost, GRU and LSTM with CIs.

### Phase 1 — Data engine
- Fix the PoseLift download and fetch MNNIT, DCSASS, UCF-Crime shoplifting and the Simuletic sample (sizes checked first).
- Write converters to the unified schema; build `unified.csv`.
- Write a skeleton augmentation pack: viewpoint rotation, scale, joint dropout (occlusion), jitter, frame drop, speed change, mirror.
- Write a video augmentation pack for crops: low light, blur, JPEG/H.264 compression, noise, colour shift.
- Record and label staged Indian-context clips (CVAT); they are held out for testing.
- **Exit:** all datasets in the unified schema; cross-dataset baseline table (train on X, test on Y).

### Phase 2 — Perception upgrade (Tier 1)
- Benchmark RTMO-S/M, YOLO26-Pose and YOLO11-Pose: keypoint stability, missed people under occlusion, and FPS on the RTX 4050.
- Tracker comparison: ByteTrack vs BoT-SORT (+Re-ID), with ID switches on our clips.
- Object cues: test YOLO-World/YOLOE prompts (bag, backpack, handbag, basket, trolley, bottle, packet). Fine-tune if they are weak.
- Re-extract all datasets with the chosen pose model.
- **Exit:** chosen Tier-1 stack with measured FPS and a short justification table.

### Phase 3 — Behaviour models (Tier 2)
- Branch A: small skeleton transformer (Shopformer-style tokens) and ST-GCN/BlockGCN, optionally pretrained on public skeleton action data.
- Branch B: wrist/torso crop extraction, frozen VideoMAE V2-S / V-JEPA 2 embeddings, and a small attentive head.
- Branch C: STG-NF-style normal-behaviour model, trained on normal clips only.
- Fusion head with temperature calibration, plus a stage head (weak stage labels from rules plus a small hand-labelled set).
- Ablations: A, B, C, A+B, A+B+C, each with and without augmentation; within-dataset and cross-dataset.
- **Exit:** the best Tier-2 model beats the Phase 0 baseline with non-overlapping CIs on cross-dataset tests.

### Phase 4 — VLM tier and distillation (Tier 3)
- Zero-shot VLM verifier (Qwen3-VL-2B/4B, SmolVLM2), prompt design, structured JSON output (`verdict`, `stage`, `reason`, `confidence`).
- Measure the precision/false-alert reduction when Tier 3 is added on top of Tier 2.
- VLM pseudo-labelling of the unlabelled footage pool, retraining Tier 2 on the pseudo-labels, and measuring the gain.
- **Exit:** Tier 3 reduces false alerts per hour without losing more than a few points of event recall; distillation result recorded either way.

### Phase 5 — Real-time system
- Streaming orchestrator: multi-camera input (RTSP/files), per-track window buffers, batched Tier-2 inference, async Tier-3 queue.
- Export: ONNX/TensorRT (FP16/INT8) for pose and Tier-2.
- Alert policy: EMA smoothing, stage sequence check, cooldown, pre/post-event clip save.
- Per-camera adaptation: daily unsupervised update of Branch C and the threshold to a target false-alert rate.
- **Exit:** measured end-to-end FPS, p95 latency, GPU memory and the number of concurrent streams on the RTX 4050.

### Phase 6 — Product
- FastAPI backend: REST for alerts/clips/feedback and WebSocket for live alerts.
- Dashboard: live camera grid, alert queue, clip player with skeleton overlay, stage timeline, VLM reason, accept/reject.
- Privacy: face blur on saved clips, clips saved only on alert, retention policy, access log.
- **Exit:** end-to-end demo from video or webcam to an alert on the dashboard within a few seconds.

### Phase 7 — Final evaluation and write-up
- Final tables: within-dataset, cross-dataset, leave-one-scene-out, staged Indian test, false alerts per camera-hour on long normal footage, time-to-alert, throughput, ablations.
- Error analysis with example clips (true positives, false positives, misses).
- Write the report only from measured numbers.

Dependency order: 0 → 1 → 2 → 3 → 4 → 5 → 6 → 7 (Phase 5 export work can start in parallel once the Tier-2 architecture is fixed).

---

## 10. Evaluation protocol

- **Splits:** grouped by scene/camera and clip, never by window. k-fold (k=5) for small datasets; fixed held-out test sets for cross-dataset and staged Indian data.
- **Threshold and calibration:** tuned on validation only.
- **Window metrics:** ROC-AUC, PR-AUC, precision, recall, F1.
- **Event metrics:** event recall (a theft clip/segment is detected if any alert overlaps it), false alerts per camera-hour, time-to-alert.
- **System metrics:** FPS, p95 latency, GPU/CPU memory, streams per GPU, model sizes.
- **Uncertainty:** bootstrap 95% CIs on every reported number.
- **Ablation rule:** a component stays only if it improves the cross-dataset or Indian-test result.
- **Headline metric (from 2026-10-17):** recall at a fixed false-alarm budget (≤5 alerts per hour per camera) on the 6 h UCF normal footage plus the UCF theft test set. Report ROC-AUC, PR-AUC and EER alongside.
- **Persistence rules** must be evaluated with overlapping windows on whole theft videos, because the 83-window set has only one theft window per clip for 17 of the 21 clips.
- **Thresholds for false alarms** are calibrated on half the normal videos and reported on the other half, split by video.

---

## 11. Tooling

| Purpose | Tool |
|---|---|
| Core | Python 3.12, PyTorch (CUDA), NumPy, pandas, scikit-learn, XGBoost |
| Pose / detection / tracking | Ultralytics (YOLO11/26-Pose, YOLO-World/YOLOE), rtmlib or MMPose (RTMO), BoxMOT (BoT-SORT, OSNet Re-ID) |
| Video foundation models / VLMs | Hugging Face transformers, bitsandbytes (4-bit); Ollama or vLLM for serving |
| Experiments | MLflow (local), Optuna for tuning |
| Labelling | CVAT or Label Studio |
| Export / runtime | ONNX Runtime, TensorRT |
| Serving / UI | FastAPI, WebSocket, a lightweight web dashboard |
| Testing | pytest; every module gets unit tests plus a small end-to-end smoke test |

---

## 12. Target repository layout

```
configs/              default.yaml, cameras/<cam>.yaml (zones), experiments/*.yaml
data/                 external/, unified/, manifests/, keypoints/, features/   (gitignored except manifests)
datasets/             converters per dataset -> unified schema
detection/            pose, tracking, re-id, object cues
features/             skeleton features, augmentation, crop extraction
model/                skeleton (A), visual (B), anomaly (C), fusion, stage head, training
vlm/                  verifier, prompts, pseudo-labelling
eval/                 metrics, grouped CV, run_all, reports
pipeline/             ingestion, extraction, streaming orchestrator, live demo
backend/              FastAPI app
dashboard/            web UI
artifacts/            models, exports, results (small files committed, large ones ignored)
docs/                 design notes, benchmark notes
tests/
```

---

## 13. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Datasets are small and staged | Cross-dataset training, augmentation, VLM pseudo-labels, per-store adaptation |
| PoseLift Drive pose files blocked | Download manually in a browser or email nrashvan@charlotte.edu; proceed with other sets meanwhile |
| 6 GB VRAM limits | Frozen backbones, cached embeddings, 4-bit VLMs, small batches, Colab/Kaggle for big jobs |
| VLM hallucination | VLM is a verifier only; structured output; measured precision; a human always reviews |
| False alerts in crowded stores | Stage-sequence logic, smoothing, cooldown, per-camera thresholds by target alerts/hour |
| Domain shift to Indian stores | Staged Indian test set, MNNIT data, adaptation loop |
| Privacy / legal | No face recognition, face blur, alert-only clip storage, retention rules, CCTV notices |
| C: drive almost full | All caches redirected to D: |

---

## 14. Responsible use

- Every output is a **review alert** for a human, never proof of theft.
- No face recognition or identity databases. Re-ID is body-appearance only, within a session.
- Store clips only on alert, with defined retention, deletion and access logging.
- A real deployment needs a privacy and legal assessment plus clear CCTV notices.

---

## 15. Progress tracker

| Phase | Status | Date | Notes |
|---|---|---|---|
| Merge friend's Modules 3–4 | Done | 2026-10-14 | 18/18 tests pass; checkpoint reproduces ROC-AUC 0.765 |
| 0 Foundation | In progress | 2026-10-14 | Done: dedupe + label-stratified grouped split, validation-only threshold, early stopping. Left: grouped k-fold CV, CIs, results harness. MNNIT == Kaggle set (182/182 identical); 3 duplicate clips found. Datasets downloaded: PoseLift (full), RetailS, Simuletic in data/external/ |
| 1 Data engine | Partly done | 2026-10-15 | UCF Shoplifting (50 videos) and UCF Testing_Normal (150 videos) fetched; augmentation packs not built |
| 2 Perception | Partly done | 2026-10-14 | YOLOv8n-Pose + ByteTrack in use; pose-model benchmark skipped |
| 3 Behaviour models | Stopped | 2026-10-14 | pose models and autoencoder do not transfer to real footage |
| 4 VLM tier | Done | 2026-10-16 | zero-shot 2B/4B, fast probe (failed), cascade, LoRA fine-tune (best, 0.763) |
| A False-alarm reduction | In progress | 2026-10-25 | A1–A5 done; A5 is live. V3 completed, but its final checkpoint needs the same alert-budget evaluation before it can replace A5. |
| B Live system | In progress | 2026-10-22 | B6 v1 done (backend/), B7–B8 next |
| C Product + write-up | In progress | 2026-10-22 | C9 dashboard done; C10–C11 next |

## 16. Decision log

- 2026-10-14: Friend's Modules 3–4 merged into the main repo.
- 2026-10-25: `FINAL_PROJECT_REPORT.md` was rewritten to remove unsupported pose-only, CPU/INT8 and accuracy claims and to document the implemented A5 VLM review system, its measured limitations and the pending A5-versus-v3 evaluation.
- 2026-10-14: Logistic/RF baseline beats the GRU on the current split, so model complexity is treated as unproven until Phase 0 CV.
- 2026-10-14: Architecture changed from pose-only GRU to a 3-tier cascade (pose + hand-region visual + anomaly, gated VLM verifier).
- 2026-10-14: MNNIT is a byte-identical copy of the Kaggle set; Kaggle manifest had 3 duplicate clips, now grouped by MD5 in splits. Honest single-split baseline (test, val-chosen threshold): logistic ROC-AUC 0.80, GRU 0.77, LSTM 0.77.
- 2026-10-14: PoseLift test set (47 clips) == RetailS real-world test set (32/47 byte-identical, rest smoothed variants); treat as ONE held-out real-world set, never train on one and test on the other.
- 2026-10-14: First cross-dataset results (logistic / random forest on aggregated windows, cluster-bootstrap 95% CI): RetailS staged+normals -> RetailS real ROC 0.51 / 0.60; Kaggle -> RetailS real 0.49 / 0.57; Kaggle -> Kaggle test 0.79 / 0.82; leave-one-camera-out (staged+normals) 0.53-0.90. Conclusion: the current features/models do NOT transfer across domains; within-Kaggle scores overstate real-world ability.
- 2026-10-14: Fixed feature bugs: NaN joints in PoseLift handled as missing; wrist acceleration (max ~3e4) is now log1p-compressed.
- 2026-10-14: Normal-behaviour GRU autoencoder (trained on 22.8k normal windows, 25 epochs, GPU ~40 s) is at chance on real incidents: ROC 0.49 [0.34-0.65] raw, 0.49 camera-calibrated; staged+held-out normals ROC 0.56. Reconstruction error does not capture concealment. Published STG-NF reaches ~67 AUROC (frame-level) on PoseLift, so pose-only anomaly scoring is a hard ceiling, not just a tuning gap.
- 2026-10-14: Constraint: RetailS/PoseLift ship pose only (no pixels). Visual hand-region and VLM tiers cannot be trained or tested on them; they must be validated on video datasets (Kaggle/MNNIT clips, UCF-Crime Shoplifting real CCTV, Simuletic).
- 2026-10-15: UCF-Crime Shoplifting (50 videos, 2.7 GB) fetched via ranged reads from Part 4 only. Zero-shot Qwen3-VL-2B-Instruct (fp16, 8 frames @448x336, score = logit Yes - logit No, ~1.1 s/sample on RTX 4050): UCF test windows (event vs non-event, 21 videos, 83 windows) ROC 0.66 [0.56-0.76], PR 0.44; Kaggle clips (182) ROC 0.81 [0.74-0.88], PR 0.84. At the raw threshold 0 it almost never says Yes (recall 0.04 on UCF), so it needs score calibration/threshold. Takeaway: a 2B VLM with no training matches the trained pose models on staged clips and is the only approach so far above chance on real CCTV, but is weak on real footage.
- 2026-10-14: Hardware is no longer restricted to CPU; real-time on a single GPU is the target.
- 2026-10-15: Zero-shot Qwen3-VL-4B (4-bit, 8 frames, 448x336) on UCF test: ROC 0.756 [0.65–0.84], PR 0.60. A person-crop variant gave 0.73, so full frames are kept.
- 2026-10-15: SigLIP2 fast probe failed: Kaggle → UCF ROC 0.50, UCF teacher pseudo-labels → UCF 0.60, combined 0.60 (Kaggle in-domain 0.96). Frame embeddings do not capture concealment.
- 2026-10-15: Pose pre-filter + VLM cascade on UCF test: the pre-filter alone has ROC 0.70, ~0.49 s per window. To keep 68% of thefts it must pass 50% of windows, so gating saves little on theft-dense clips.
- 2026-10-16: LoRA fine-tune of Qwen3-VL-2B (368 windows, 2 epochs, lr 1e-4, 384x288): UCF ROC 0.763 [0.64–0.88], PR 0.59 (zero-shot at the same settings 0.647); Kaggle 0.93 → 0.90. Adapter at `artifacts/models/vlm_lora/` (67 MB, not in git). Becomes the main detector.
- 2026-10-16: Offline demo `vlm/demo.py`. Unseen theft clip shoplifting-3 peaks at P=0.37, missed at 0.5. The threshold is not chosen from single clips.
- 2026-10-17: False-alarm test on 150 UCF normal videos (6.0 h): recall 0.52 at 11.7 FA/h, 0.80 at 27 FA/h. Store-like scenes (71 videos, 4.1 h) behave the same. Held-out calibration confirms these rates. Conclusion: not usable as an automatic alarm; the product becomes a staff review queue, and Phase A targets false alarms.
- 2026-10-17: Step A1 (existing scores only): ≥2 consecutive windows halves false alarms; a 4B veto beats raising the 2B threshold at matched recall on 58 normal windows (small sample); score averaging adds nothing. Next: A2 (theft recall under persistence) and A3 (cascade false alarms per hour).
- 2026-10-17: External research reviewed (own search plus ChatGPT/Kimi summaries). Adopted: recall at a false-alarm budget as the headline metric, a review-queue product, hard negatives from UCF *training* normals (never from test normals), and Paza-style tracked person buffers. Rejected: 3–5 window persistence (would discard short concealments), per-video score pooling presented as an improvement (it changes the task), and unsourced percentage claims in the report.
- 2026-10-17: Added B8, task-specific compression. The model only reads Yes/No logits, so the 311 M-weight vocabulary table can be cut to the used tokens with identical outputs. Plan: merge the LoRA, cut the vocabulary and cache frame features (exact); then native resolution and fewer frames (re-tested); 4-bit quantization only if the 4B veto stays; optional layer truncation. Classic weight pruning rejected (no GPU speed-up, needs retraining data).

- 2026-10-19: A2 done (`vlm/persistence.py`, 5 s windows every 2.5 s on 21 theft videos / 25 events and on the 6.0 h normal footage; in-between normal windows scored only next to a window >= 0.2, valid for thresholds >= 0.3). Event recall (any qualifying run overlapping the event, no cooldown) / false alarms per hour: thr 0.3: k=1 0.92 / 24.0, k=2 0.88 / 17.3, k=3 0.76 / 12.1; thr 0.5: 0.84 / 13.8, 0.68 / 8.5, 0.52 / 6.3; thr 0.7: 0.64 / 9.5, 0.44 / 5.3, 0.36 / 3.2. "2 in a row" at 0.3 costs 4 points of recall for -28% false alarms, but no setting reaches <=5 FA/h at useful recall. With the live 30 s cooldown, recall drops to 0.16-0.32 because theft videos also contain false alerts that silence the real event shortly after; the alert policy must not let one alert hide the next distinct event (fix in B6: per-track cooldown, not per-camera).

- 2026-10-22: A3 done (4B zero-shot, 4-bit, re-checks every 2B window >= 0.25; 1,976 windows). The 4B veto is the biggest gain so far. At a ~5 false alarms/hour budget, raw event recall goes from 0.40–0.44 (2B alone, best k/thr: k=2 thr 0.7 5.3/h 0.44; k=3 thr 0.6 5.2/h 0.40) to 0.64 (veto p_yes >= 0.1, k=1, thr 0.6: 5.0/h). At ~3.5/h: 0.36 (2B, k=3 thr 0.7, 3.2/h) vs 0.56 (veto >= 0.3, k=1, thr 0.7, 3.5/h). With the veto, "2 in a row" no longer helps (k=2 lowers recall more than false alarms), so use the veto with k=1. Caveats: 25 events; the veto thresholds (0.1/0.3) and the operating point were read off the same data with no calibration split; in-between normal windows are approximated. Decision: keep the 2B -> 4B cascade; the 2B and 4B must both be available live (VRAM: swap or quantize the 2B, see B8 stage 3). Results in `artifacts/results/persistence.json`.

- 2026-10-22: A4 done (`python -m vlm.persistence budget`, `artifacts/results/budget.json`). Budget <= 5 false alarms/hour; the 2B threshold is chosen only on half the normal videos, repeated over 20 random video splits; recall from the 25 theft events (never used for choosing), bootstrap CI over events. Mean event recall over splits / held-out FA/h: 2B alone k=1 0.43 / 4.7 (CI at median thr 0.24–0.64); 2B + 4B veto>=0.1 k=1 0.51 / 4.4 (0.64 at the median thr 0.55, CI 0.44–0.80); veto>=0.3 0.48 / 3.5. At <= 2/h every config falls to 0.19–0.30. Held-out FA/h varies 0–12 between splits, so per-store calibration matters. Honest headline: at ~4–5 false alarms per camera-hour the cascade catches about half of real thefts (0.51, vs 0.43 for the 2B alone); the A3 figure of 0.64 was optimistic, and the 2B-vs-cascade CIs overlap with only 25 events.

- 2026-10-22: Live review system v1 committed (7d74027). `backend/` (FastAPI) + `dashboard/` (React + Vite): video files paced to real time and the webcam; full-frame 5 s windows every 2.5 s (same as the evaluated pipeline; person crops were not used because crops scored lower for the 4B); YOLO person boxes only for the overlay and for skipping empty scenes; alert = P >= threshold (+ optional 4B veto) with a 10 s cooldown; 5 s VP8 WebM clip + thumbnail + one-line description from the base 2B (adapter disabled) per alert; SQLite review store; MJPEG live view; WebSocket events. The verifier is swappable (mock / 2b / cascade). Verified: UCF Shoplifting005 alert at 30 s for a theft labelled 24-31 s, normal parts <= 0.18, ~650 ms per check, 0 skipped windows; webcam works (30 fps, person detected). Still to do: per-track cooldown (B6 v2), pre-filter measurement (B7), compression so the cascade fits in 6 GB (B8).

- 2026-10-22/24: A5 hard-negative retrain (Kaggle, `kaggle_jobs/a5_*`): 800 UCF training-normal videos mined (7,797 windows; 298 >= 0.5 in 173 videos), 269 used as hard negatives. Same test clips, same T4: UCF ROC 0.749 -> 0.759, PR 0.566 -> 0.623; at 0.5 recall 0.52 -> 0.36 and false alarms 0.21 -> 0.14 (scores shifted down); Kaggle staged ROC 0.934 -> 0.901. Adapter `artifacts/models/vlm_lora_hn/` (not in git). Not evaluated on the 6 h footage on its own; folded into v2.
- 2026-10-24: Decision: drop the 4B second opinion from the product (too heavy to run with the 2B on 6 GB); focus on improving the 2B. Research (own web search): (1) NVIDIA Cosmos-Reason2-2B is post-trained from Qwen3-VL-2B (same architecture, drop-in), "Smart Spaces" 64.1 vs 36.6 for Qwen3-VL-2B on NVIDIA's table, NVIDIA Open Model License (commercial use OK), gated on Hugging Face; (2) UCA (CVPR 2024) gives human event timestamps + sentences for all 1,854 UCF-Crime videos, including our 29 training shoplifting videos (UCA's own split differs from UCF's; only our training videos are used); (3) ICLR 2025 "MLLMs know where to look": small-detail errors are mostly caused by subject size, cropping helps. Rejected: V-JEPA 2 probe (frame-feature probe already failed), Vad-R1-style RL (too complex for 25 test thefts), synthetic video generation (no evidence), NVIDIA TAO retail detector (checkout-counter products, DeepStream), Cosmos 3 (32B). Object boxes (YOLOE-26 / RF-DETR) only for overlay and crops, not for the decision.
- 2026-10-24: v2 training set (`kaggle_jobs/build_v2_manifest.py`): theft events picked by hand from UCA sentences for 20 of the 29 training videos (9 excluded: theft not clearly described); 736 windows = 91 UCA theft + 71 same-video normal + 155 staged (79 theft) + 269 hard negatives + 150 easy normals; test sets unchanged; assertions guard against train/test overlap. v2 Kaggle job (`kaggle_jobs/v2_train/train_v2.py`) trains in parallel A = new data with v1 input (8 frames 384x288) and B = new data + 16 frames 256x192 + 4 person close-ups 256x256 + LoRA on the vision blocks (96 modules). Smoke test passed; full run started.

- 2026-10-25: v1 vs A5 budget test (both scored on Kaggle with the same code, `kaggle_jobs/eval_budget/eval_budget.py`; 6.0 h UCF normal footage + 25 theft events; threshold chosen on half the normal videos, 20 splits). At <= 5 false alarms/hour: v1 event recall 0.33 [0.20-0.56] at 4.8 FA/h (thr 0.89); A5 0.48 [0.28-0.68] at 1.9 FA/h (thr 0.30, the lowest the test allows). A5 is better on both axes, so the live system now uses the A5 adapter with a default threshold of 0.30. (v1 scored 0.43 on the laptop earlier; the laptop seeks each frame, the Kaggle job decodes front to back, which shifts scores slightly, hence both models were re-scored with one code path.) The first Kaggle attempt was lost (ERROR, no outputs, most likely the 5 h watchdog killing a job slowed by per-frame seeking in hour-long videos); fixed with sequential decoding, one process per GPU, saves after every video and a non-killing watchdog.
- 2026-10-25: v3 training completed on Kaggle (`kaggle_jobs/v3_train/train_v3.py`): 711 windows = 368 A5-source windows + 269 hard negatives from UCF training-normal videos + 74 real-CCTV robbery/burglary positives from UCA-annotated UCF training videos. The final two-epoch checkpoint is stored locally as `artifacts/models/vlm_lora_v3/`, with metrics in `artifacts/results/v3_train.json`. On the small UCF window test it ranked lower than A5 (ROC-AUC 0.644 vs 0.749; PR-AUC 0.457 vs 0.566). Its scores also shifted strongly downward, so the 0.5 operating point is not comparable without recalibration. Keep A5 live; run the same 6 h normal-footage / 25-event alert-budget evaluation before any switch.

---

## 17. References

- PoseLift (WACV-W 2025): https://arxiv.org/pdf/2501.06591 · https://github.com/TeCSAR-UNCC/PoseLift
- Shopformer (2025): https://arxiv.org/pdf/2504.19970 · code https://github.com/TeCSAR-UNCC/Shopformer
- Paza code: https://github.com/xHaileab/Paza-AI
- AI-CCTV-Retail-Security (VideoMAE + YOLO + ByteTrack, ~122 FA/h estimate): https://github.com/ShashankInData/AI-CCTV-Retail-Security
- VERA, training-free explainable VAD (2024): https://arxiv.org/pdf/2412.01095 · Holmes-VAD: https://arxiv.org/pdf/2406.12235
- Unsupervised hard-negative mining from video (ECCV 2018): https://openaccess.thecvf.com/content_ECCV_2018/papers/SouYoung_Jin_Unsupervised_Hard-Negative_Mining_ECCV_2018_paper.pdf
- RetailS / periodic adaptation (2026): https://arxiv.org/pdf/2603.04723
- Paza zero-shot VLM theft detection (2026): https://arxiv.org/pdf/2604.14846
- RTMO (CVPR 2024): https://arxiv.org/pdf/2312.07526 · GTR pose comparison: https://arxiv.org/pdf/2609.26590
- VideoMAE V2: https://arxiv.org/pdf/2303.16727 · InternVideo-Next: https://arxiv.org/pdf/2512.01342
- LAVAD (CVPR 2024): https://lucazanella.github.io/lavad/ · Vad-R1: https://arxiv.org/pdf/2505.19877 · TRACES: https://arxiv.org/pdf/2511.00580
- MoCoDAD (ICCV 2023): https://arxiv.org/pdf/2307.07205 · Action Hints (2025): https://arxiv.org/pdf/2509.11058
- ProtoGCN (CVPR 2025): https://arxiv.org/html/2411.18941v1 · BlockGCN: https://arxiv.org/html/2305.11468v3
- Real-time hand-object interaction cascade (2025): https://arxiv.org/pdf/2507.13326
- MNNIT shoplifting dataset: https://data.mendeley.com/datasets/r3yjf35hzr/1
- Simuletic CCTV dataset: https://www.kaggle.com/datasets/simuletic/cctv-shoplifting-detection-dataset-yolo-and-vlm
- Current dataset: https://www.kaggle.com/datasets/kipshidze/shoplifting-video-dataset
