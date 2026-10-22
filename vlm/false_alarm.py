"""Step 5: false alarms per hour on normal CCTV + threshold calibration.

1. Score every non-overlapping 5 s window of the 150 UCF-Crime *Testing_Normal_Videos* with the
   fine-tuned verifier (resumable, cached per video). Each video also gets a scene tag from the
   base model with the adapter disabled ("is this inside a shop?").
2. Score the 83 UCF Shoplifting test windows (25 theft) with the same model -> recall.
3. Alert policy: consecutive windows above threshold merge into one alert; 30 s cooldown.
4. Calibrate: normal videos are split by video in half. Thresholds are picked on the calibration
   half for target alert rates; false alerts/hour are then reported on the other half.

Usage: python -m vlm.false_alarm score      # GPU, ~1 h, resumable
       python -m vlm.false_alarm report
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from vlm.demo import SIZE, load_finetuned
from vlm.finetune import inputs_for, margin
from vlm.zero_shot import PROMPTS, read_frames, ucf_samples

NORMAL_DIR = Path("data/external/ucf_normal")
SCORES = Path("data/features_vlm/ucf_normal_scores.json")
THEFT = Path("data/features_vlm/ucf_test_finetuned_scores.json")
OUT = Path("artifacts/results/false_alarm.json")
WIN_S = 5.0
COOLDOWN_S = 30.0
SCENE_PROMPT = ("This frame comes from a CCTV camera. Is the camera inside a shop, store, supermarket, "
                "mall or other retail space? Answer with only Yes or No.")


def p_of(processor, model, yes, no, frames, prompt) -> float:
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        m = margin(model, inputs_for(processor, frames, prompt, "cuda"), yes, no).item()
    return float(1 / (1 + np.exp(-m)))


def cmd_score() -> None:
    processor, model, yes, no = load_finetuned()
    done = json.loads(SCORES.read_text()) if SCORES.exists() else {}
    vids = sorted(NORMAL_DIR.glob("*.mp4"))
    t0, n_win = time.time(), 0
    for k, v in enumerate(vids, 1):
        if v.name in done:
            continue
        cap = cv2.VideoCapture(str(v))
        fps, total = cap.get(cv2.CAP_PROP_FPS) or 30.0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        win = int(WIN_S * fps)
        mid = read_frames(str(v), total // 2, total // 2, 1, SIZE)
        with model.disable_adapter():
            scene = p_of(processor, model, yes, no, mid, SCENE_PROMPT) if mid else None
        ps = []
        for s in range(0, max(1, total - win + 1), win):
            fr = read_frames(str(v), s, s + win, 8, SIZE)
            if len(fr) >= 4:
                ps.append(p_of(processor, model, yes, no, fr, PROMPTS["stages"]))
        n_win += len(ps)
        done[v.name] = {"fps": fps, "seconds": total / fps, "p_store": scene, "p_theft": ps}
        SCORES.parent.mkdir(parents=True, exist_ok=True)
        SCORES.write_text(json.dumps(done), encoding="utf-8")
        el = time.time() - t0
        print(f"  {k}/{len(vids)} {v.name}: {len(ps)} windows, max P(theft) {max(ps, default=0):.2f}, "
              f"store {scene:.2f}  [{el / 60:.1f} min, {el / max(1, n_win):.2f}s/window]", flush=True)

    if not THEFT.exists():
        rows = []
        for s in ucf_samples(Path("data/external/ucf_shoplifting"), Path("data/Temporal_Anomaly_Annotation_for_Testing_Videos.txt")):
            fr = read_frames(s["path"], s["start"], s["end"], 8, SIZE)
            if len(fr) >= 4:
                rows.append({"clip": s["clip"], "start": s["start"], "label": s["label"],
                             "p_theft": p_of(processor, model, yes, no, fr, PROMPTS["stages"])})
        THEFT.write_text(json.dumps(rows), encoding="utf-8")
        print(f"theft test windows scored: {len(rows)}", flush=True)


def alerts(ps: list[float], thr: float) -> int:
    """Number of alert events: runs of windows >= thr, with a cooldown after each alert."""
    n, quiet_until = 0, -1.0
    for i, p in enumerate(ps):
        t = i * WIN_S
        if p >= thr and t >= quiet_until:
            n += 1
            quiet_until = t + WIN_S + COOLDOWN_S
        elif p >= thr:
            quiet_until = t + WIN_S + COOLDOWN_S  # still the same event: extend
    return n


def rate(videos: dict, names: list[str], thr: float) -> float:
    hours = sum(videos[n]["seconds"] for n in names) / 3600
    return sum(alerts(videos[n]["p_theft"], thr) for n in names) / hours


def cmd_report() -> None:
    videos = json.loads(SCORES.read_text())
    theft = json.loads(THEFT.read_text())
    y = np.array([r["label"] for r in theft])
    pt = np.array([r["p_theft"] for r in theft])
    names = sorted(videos)
    rng = np.random.RandomState(0)
    perm = rng.permutation(len(names))
    calib = [names[i] for i in perm[: len(names) // 2]]
    test = [names[i] for i in perm[len(names) // 2:]]
    store = [n for n in names if (videos[n]["p_store"] or 0) >= 0.5]
    hours = lambda ns: sum(videos[n]["seconds"] for n in ns) / 3600  # noqa: E731

    res = {"hours_total": hours(names), "hours_calib": hours(calib), "hours_test": hours(test),
           "n_store_videos": len(store), "hours_store": hours(store), "cooldown_s": COOLDOWN_S, "window_s": WIN_S,
           "fixed_thresholds": [], "calibrated": []}
    print(f"normal footage: {res['hours_total']:.2f} h ({len(names)} videos); store-like: {len(store)} videos, {res['hours_store']:.2f} h")
    print(f"theft test windows: {int(y.sum())} theft / {int((y == 0).sum())} normal\n")
    print(f"{'thr':>5} {'recall':>7} {'FA/h all':>9} {'FA/h store':>11} {'window FA%':>10}")
    allp = np.concatenate([videos[n]["p_theft"] for n in names])
    for thr in (0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        r = {"thr": thr, "recall": float((pt[y == 1] >= thr).mean()), "fa_per_hour": rate(videos, names, thr),
             "fa_per_hour_store": rate(videos, store, thr) if store else None, "window_fa": float((allp >= thr).mean())}
        res["fixed_thresholds"].append(r)
        print(f"{thr:5.2f} {r['recall']:7.2f} {r['fa_per_hour']:9.1f} {r['fa_per_hour_store'] or 0:11.1f} {100 * r['window_fa']:9.1f}%")

    print("\ncalibrated on half the normal videos, reported on the other half:")
    grid = np.unique(np.concatenate([[0.0], allp, [1.0]]))
    for target in (1.0, 2.0, 5.0, 10.0):
        ok = [t for t in grid if rate(videos, calib, t) <= target]
        thr = float(min(ok)) if ok else 1.0
        r = {"target_fa_per_hour": target, "thr": thr, "fa_per_hour_test": rate(videos, test, thr),
             "recall": float((pt[y == 1] >= thr).mean())}
        res["calibrated"].append(r)
        print(f"  target <= {target:4.1f}/h -> thr {thr:.3f}: held-out {r['fa_per_hour_test']:.1f} FA/h, recall {r['recall']:.2f}")
    OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=["score", "report"])
    a = ap.parse_args()
    cmd_score() if a.cmd == "score" else cmd_report()


if __name__ == "__main__":
    main()
