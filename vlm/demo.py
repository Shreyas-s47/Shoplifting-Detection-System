"""Offline demo: run the fine-tuned VLM verifier over a video and write an annotated copy.

Sliding windows (default 4 s, stride 1 s) are scored causally: each frame shows the score of the
latest window that ended at or before it, as a live system would. Pose skeletons are drawn with
YOLOv8n-pose for context only; they do not feed the score.

Usage: python -m vlm.demo VIDEO [--out artifacts/demo/NAME_demo.mp4] [--thresh 0.5]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from vlm.finetune import inputs_for, margin
from vlm.zero_shot import PROMPTS, load_model, read_frames

ADAPTER = "artifacts/models/vlm_lora"
SIZE = (384, 288)


def load_finetuned(base: str = "Qwen/Qwen3-VL-2B-Instruct", adapter: str = ADAPTER):
    from peft import PeftModel

    processor, model, yes, no = load_model(base, "fp16")
    model = PeftModel.from_pretrained(model, adapter).eval()
    return processor, model, yes, no


def score_windows(path: str, win_s: float, stride_s: float, processor, model, yes, no) -> tuple[list[dict], float]:
    cap = cv2.VideoCapture(path)
    fps, total = cap.get(cv2.CAP_PROP_FPS) or 30.0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    win, stride = int(win_s * fps), int(stride_s * fps)
    starts = list(range(0, max(1, total - win + 1), stride)) or [0]
    out = []
    for s in starts:
        t0 = time.time()
        frames = read_frames(path, s, min(s + win, total - 1), 8, SIZE)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            m = margin(model, inputs_for(processor, frames, PROMPTS["stages"], "cuda"), yes, no).item()
        p = float(1 / (1 + np.exp(-m)))
        out.append({"start": s, "end": min(s + win, total - 1), "p_theft": p, "ms": (time.time() - t0) * 1000})
        print(f"  {s / fps:5.1f}-{min(s + win, total - 1) / fps:5.1f}s  P(theft) {p:.2f}  ({out[-1]['ms']:.0f} ms)", flush=True)
    return out, fps


def render(path: str, windows: list[dict], fps: float, thresh: float, out_path: Path) -> None:
    from ultralytics import YOLO

    pose = YOLO("yolov8n-pose.pt")
    cap = cv2.VideoCapture(path)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = pose.predict(frame, verbose=False)[0].plot(boxes=True, labels=False)
        done = [w for w in windows if w["end"] <= i]
        p = done[-1]["p_theft"] if done else None
        alert = p is not None and p >= thresh
        bar_w = int((W - 40) * (p or 0))
        cv2.rectangle(frame, (0, 0), (W, 62), (0, 0, 0), -1)
        cv2.rectangle(frame, (20, 40), (W - 20, 54), (80, 80, 80), -1)
        cv2.rectangle(frame, (20, 40), (20 + bar_w, 54), (0, 0, 255) if alert else (0, 200, 0), -1)
        tx = (int(20 + (W - 40) * thresh), 36)
        cv2.line(frame, (tx[0], 36), (tx[0], 58), (255, 255, 255), 1)
        label = "warming up..." if p is None else f"P(theft) {p:.2f}" + ("   ALERT: possible shoplifting" if alert else "   normal")
        cv2.putText(frame, label, (20, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255) if alert else (255, 255, 255), 2)
        if alert:
            cv2.rectangle(frame, (2, 64), (W - 3, H - 3), (0, 0, 255), 4)
        vw.write(frame)
        i += 1
    cap.release()
    vw.release()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--win", type=float, default=4.0)
    ap.add_argument("--stride", type=float, default=1.0)
    ap.add_argument("--thresh", type=float, default=0.5, help="uncalibrated until Step 5")
    a = ap.parse_args()
    processor, model, yes, no = load_finetuned()
    for v in a.videos:
        print(f"{v}:", flush=True)
        windows, fps = score_windows(v, a.win, a.stride, processor, model, yes, no)
        out = Path("artifacts/demo") / f"{Path(v).stem}_demo.mp4"
        render(v, windows, fps, a.thresh, out)
        out.with_suffix(".json").write_text(json.dumps(windows, indent=1), encoding="utf-8")
        print(f"  -> {out}  (max P(theft) {max(w['p_theft'] for w in windows):.2f})", flush=True)


if __name__ == "__main__":
    main()
