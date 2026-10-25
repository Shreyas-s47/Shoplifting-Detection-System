"""A2/A3: persistence rule + 4B veto, measured with overlapping windows.

Most UCF thefts last only 2-9 s, so a "k consecutive windows" rule must use overlapping windows
(5 s windows every 2.5 s) on BOTH the theft videos and the normal footage.

  dense2b   2B (fine-tuned): theft videos at 2.5 s stride; normal videos only the in-between windows next
            to a window already scored >= NEIGHBOUR (approximation: in-between windows whose neighbours
            are both below NEIGHBOUR are assumed to stay below the alert thresholds used, >= 0.3).
  veto4b    4B (zero-shot, 4-bit): every dense window where the 2B scores >= VETO_MIN.
  report    recall / false alarms per hour for k in {1,2,3} with and without the veto.

Usage: python -m vlm.persistence dense2b | veto4b | report      (GPU for the first two, resumable)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from vlm.zero_shot import PROMPTS, read_frames

ANN = Path("data/Temporal_Anomaly_Annotation_for_Testing_Videos.txt")
THEFT_DIR = Path("data/external/ucf_shoplifting")
NORMAL_DIR = Path("data/external/ucf_normal")
NORMAL_SCORES = Path("data/features_vlm/ucf_normal_scores.json")
DENSE = Path("data/features_vlm/persistence_dense_2b.json")
VETO = Path("data/features_vlm/persistence_veto_4b.json")
OUT = Path("artifacts/results/persistence.json")
WIN_S, STRIDE_S, COOLDOWN_S = 5.0, 2.5, 30.0
NEIGHBOUR, VETO_MIN = 0.2, 0.25


def theft_events() -> dict[str, dict]:
    ev = {}
    for line in ANN.read_text().splitlines():
        p = line.split()
        if len(p) < 6 or p[1] != "Shoplifting" or not (THEFT_DIR / p[0]).exists():
            continue
        a = [int(x) for x in p[2:6]]
        ev[p[0]] = {"path": str(THEFT_DIR / p[0]), "events": [(a[0], a[1])] + ([(a[2], a[3])] if a[2] >= 0 else [])}
    return ev


def video_info(path: str) -> tuple[float, int]:
    cap = cv2.VideoCapture(path)
    fps, total = cap.get(cv2.CAP_PROP_FPS) or 30.0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return fps, total


def starts_for(fps: float, total: int) -> list[int]:
    win, stride = int(WIN_S * fps), int(STRIDE_S * fps)
    return list(range(0, max(1, total - win + 1), stride)) or [0]


def cmd_dense2b(adapter: str | None = None, out: Path = DENSE) -> None:
    """adapter=None: the v1 adapter, reusing its grid scores from false_alarm.py. Any other adapter also
    re-scores the 5 s grid itself, so its in-between windows follow its own scores (same procedure)."""
    from vlm.demo import SIZE, load_finetuned
    from vlm.false_alarm import p_of

    processor, model, yes, no = load_finetuned(adapter=adapter) if adapter else load_finetuned()
    DENSE_OUT = out
    dense = json.loads(DENSE_OUT.read_text()) if DENSE_OUT.exists() else {"theft": {}, "normal": {}}
    t0, n = time.time(), 0

    def save() -> None:
        DENSE_OUT.write_text(json.dumps(dense), encoding="utf-8")

    for name, info in theft_events().items():
        if name in dense["theft"]:
            continue
        fps, total = video_info(info["path"])
        win, ps, st = int(WIN_S * fps), [], starts_for(*video_info(info["path"]))
        for s in st:
            fr = read_frames(info["path"], s, min(s + win, total - 1), 8, SIZE)
            ps.append(p_of(processor, model, yes, no, fr, PROMPTS["stages"]) if len(fr) >= 4 else None)
        n += len(ps)
        dense["theft"][name] = {"fps": fps, "starts": st, "p": ps, "events": info["events"]}
        save()
        print(f"theft {name}: {len(ps)} windows  [{(time.time() - t0) / 60:.1f} min]", flush=True)

    normal = json.loads(NORMAL_SCORES.read_text())
    for name, v in sorted(normal.items()):
        if name in dense["normal"]:
            continue
        path = str(NORMAL_DIR / name)
        fps, total = video_info(path)
        win, grid = int(WIN_S * fps), v["p_theft"]
        if adapter:  # re-score the grid with this adapter (same windows as false_alarm.py)
            grid = []
            for g in range(0, max(1, total - win + 1), win):
                fr = read_frames(path, g, g + win, 8, SIZE)
                if len(fr) >= 4:
                    grid.append(p_of(processor, model, yes, no, fr, PROMPTS["stages"]))
            n += len(grid)
        off = {}
        for i in range(len(grid) - 1):
            if max(grid[i], grid[i + 1]) >= NEIGHBOUR:
                s = int(i * WIN_S * fps + STRIDE_S * fps)
                fr = read_frames(path, s, min(s + win, total - 1), 8, SIZE)
                if len(fr) >= 4:
                    off[i] = p_of(processor, model, yes, no, fr, PROMPTS["stages"])
        n += len(off)
        dense["normal"][name] = {"fps": fps, "seconds": v["seconds"], "grid": grid, "offset": off}
        save()
        print(f"normal {name}: {len(off)} in-between windows  [{(time.time() - t0) / 60:.1f} min]", flush=True)


def normal_sequence(v: dict) -> list[float]:
    """Interleave grid (5 s stride) and in-between windows -> 2.5 s stride; unscored in-betweens = 0."""
    seq = []
    for i, p in enumerate(v["grid"]):
        seq.append(p)
        if i < len(v["grid"]) - 1:
            seq.append(v["offset"].get(str(i), 0.0))
    return seq


def all_windows(dense: dict):
    """Yield (kind, name, window_index, start_s, p2b) for every dense window."""
    for name, v in dense["theft"].items():
        for j, (s, p) in enumerate(zip(v["starts"], v["p"])):
            if p is not None:
                yield "theft", name, j, s / v["fps"], p
    for name, v in dense["normal"].items():
        for j, p in enumerate(normal_sequence(v)):
            yield "normal", name, j, j * STRIDE_S, p


def cmd_veto4b() -> None:
    from vlm.zero_shot import load_model, vlm_score

    dense = json.loads(DENSE.read_text())
    done = json.loads(VETO.read_text()) if VETO.exists() else {}
    todo = [w for w in all_windows(dense) if w[4] >= VETO_MIN and f"{w[0]}|{w[1]}|{w[2]}" not in done]
    print(f"{len(todo)} windows for the 4B veto", flush=True)
    processor, model, yes, no = load_model("Qwen/Qwen3-VL-4B-Instruct", "4bit")
    t0 = time.time()
    for k, (kind, name, j, start_s, _) in enumerate(todo, 1):
        path = str((THEFT_DIR if kind == "theft" else NORMAL_DIR) / name)
        fps = dense[kind][name]["fps"]
        s, e = int(start_s * fps), int((start_s + WIN_S) * fps)
        fr = read_frames(path, s, e, 8, (448, 336))
        done[f"{kind}|{name}|{j}"] = vlm_score(processor, model, yes, no, fr, PROMPTS["stages"])["p_yes"] if len(fr) >= 4 else 0.0
        if k % 25 == 0 or k == len(todo):
            VETO.write_text(json.dumps(done), encoding="utf-8")
            print(f"  {k}/{len(todo)}  [{(time.time() - t0) / 60:.1f} min]", flush=True)


def alert_times(p: list[float], thr: float, k: int, step: float = STRIDE_S, cooldown: float = COOLDOWN_S) -> list[tuple[float, float]]:
    """Alert spans (start of the first window of the k-run, end of the last): k consecutive windows >= thr,
    then `cooldown` seconds of silence (cooldown=0 -> every qualifying run, used for raw recall)."""
    out, run, quiet = [], 0, -1.0
    for i, x in enumerate(p):
        t = i * step
        run = run + 1 if x >= thr else 0
        if run >= k:
            if t >= quiet:
                out.append((t - (k - 1) * step, t + WIN_S))
            quiet = t + WIN_S + cooldown if cooldown > 0 else -1.0
    return out


def cmd_report() -> None:
    dense = json.loads(DENSE.read_text())
    veto = json.loads(VETO.read_text()) if VETO.exists() else {}
    hours = sum(v["seconds"] for v in dense["normal"].values()) / 3600

    def seq_for(kind, name, p_list, t4):
        """Apply the veto: a window survives only if 4B p_yes >= t4 (None = no veto)."""
        if t4 is None:
            return p_list
        return [p if (p < VETO_MIN or veto.get(f"{kind}|{name}|{j}", 0.0) >= t4) else 0.0 for j, p in enumerate(p_list)]

    rows = []
    for t4 in (None, 0.1, 0.3):
        if t4 is not None and not veto:
            continue
        for k in (1, 2, 3):
            for thr in (0.3, 0.4, 0.5, 0.6, 0.7):
                fa = sum(len(alert_times(seq_for("normal", n, normal_sequence(v), t4), thr, k))
                         for n, v in dense["normal"].items()) / hours
                hit = hit_raw = tot = 0
                for n, v in dense["theft"].items():
                    p = seq_for("theft", n, [x if x is not None else 0.0 for x in v["p"]], t4)
                    al, al_raw = alert_times(p, thr, k), alert_times(p, thr, k, cooldown=0.0)
                    for s, e in v["events"]:
                        tot += 1
                        ov = lambda spans: any(a <= e / v["fps"] and b >= s / v["fps"] for a, b in spans)  # noqa: E731
                        hit += ov(al)
                        hit_raw += ov(al_raw)
                rows.append({"veto_4b_min": t4, "k": k, "thr": thr, "fa_per_hour": fa, "event_recall": hit / tot,
                             "event_recall_no_cooldown": hit_raw / tot, "events": tot})
    OUT.write_text(json.dumps({"hours_normal": hours, "rows": rows}, indent=2), encoding="utf-8")
    print(f"normal footage {hours:.2f} h, theft events {rows[0]['events']}")
    print(f"{'veto':>6} {'k':>2} {'thr':>5} {'FA/h':>6} {'recall(policy)':>15} {'recall(no cooldown)':>20}")
    for r in rows:
        print(f"{str(r['veto_4b_min']):>6} {r['k']:>2} {r['thr']:5.2f} {r['fa_per_hour']:6.1f} "
              f"{r['event_recall']:15.2f} {r['event_recall_no_cooldown']:20.2f}")


def cmd_budget(budget: float = 5.0, n_splits: int = 20, dense_path: Path = DENSE) -> None:
    """A4: pick the 2B threshold on half the normal videos so false alarms <= budget, report the other half.

    The configuration families (2B alone vs 2B + 4B veto, k) are fixed in advance; only the 2B threshold is
    chosen, and only from normal footage. Recall comes from the 25 theft events, never used for choosing.
    Repeated over random video splits; event-recall CI by bootstrap over events."""
    dense = json.loads(dense_path.read_text())
    has_veto = dense_path == DENSE  # 4B veto scores exist only for the v1 windows
    veto = json.loads(VETO.read_text()) if has_veto else {}
    names = sorted(dense["normal"])
    secs = {n: dense["normal"][n]["seconds"] for n in names}

    def apply(kind, name, p, t4):
        if t4 is None:
            return p
        return [x if (x < VETO_MIN or veto.get(f"{kind}|{name}|{j}", 0.0) >= t4) else 0.0 for j, x in enumerate(p)]

    t4s = (None, 0.1, 0.3) if has_veto else (None,)
    seqs = {t4: {n: apply("normal", n, normal_sequence(dense["normal"][n]), t4) for n in names} for t4 in t4s}
    theft = {t4: {n: apply("theft", n, [x if x is not None else 0.0 for x in v["p"]], t4) for n, v in dense["theft"].items()}
             for t4 in t4s}
    grid = [round(x, 2) for x in np.arange(0.30, 0.96, 0.01)]

    def fa_rate(t4, k, thr, vids):
        return sum(len(alert_times(seqs[t4][n], thr, k)) for n in vids) / (sum(secs[n] for n in vids) / 3600)

    def event_hits(t4, k, thr):
        hits = []
        for n, v in dense["theft"].items():
            al = alert_times(theft[t4][n], thr, k, cooldown=0.0)
            for s, e in v["events"]:
                hits.append(any(a <= e / v["fps"] and b >= s / v["fps"] for a, b in al))
        return np.array(hits, dtype=float)

    rng = np.random.RandomState(0)
    splits = [rng.permutation(len(names)) for _ in range(n_splits)]
    out = []
    print(f"budget <= {budget} false alarms/hour; threshold chosen on half the normal videos, {n_splits} random splits")
    print(f"{'config':24s} {'thr (median)':>12} {'held-out FA/h':>18} {'event recall':>22}")
    for t4, k, label in [(None, 1, "2B alone, k=1"), (None, 2, "2B alone, k=2"), (None, 3, "2B alone, k=3"),
                         (0.1, 1, "2B + 4B veto>=0.1, k=1"), (0.3, 1, "2B + 4B veto>=0.3, k=1"),
                         (0.1, 2, "2B + 4B veto>=0.1, k=2")]:
        if t4 not in t4s:
            continue
        thrs, fas, recs = [], [], []
        for perm in splits:
            cal, test = [names[i] for i in perm[: len(names) // 2]], [names[i] for i in perm[len(names) // 2:]]
            ok = [t for t in grid if fa_rate(t4, k, t, cal) <= budget]
            thr = min(ok) if ok else 0.95
            thrs.append(thr)
            fas.append(fa_rate(t4, k, thr, test))
            recs.append(event_hits(t4, k, thr).mean())
        thr_med = float(np.median(thrs))
        hits = event_hits(t4, k, thr_med)
        boot = [rng.choice(hits, len(hits)).mean() for _ in range(2000)]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        r = {"config": label, "veto_4b_min": t4, "k": k, "thr_median": thr_med,
             "fa_test_mean": float(np.mean(fas)), "fa_test_range": [float(np.min(fas)), float(np.max(fas))],
             "recall_mean": float(np.mean(recs)), "recall_at_median_thr": float(hits.mean()), "recall_ci": [float(lo), float(hi)]}
        out.append(r)
        print(f"{label:24s} {thr_med:12.2f} {r['fa_test_mean']:8.1f} [{r['fa_test_range'][0]:.1f}-{r['fa_test_range'][1]:.1f}]"
              f" {r['recall_mean']:10.2f} [CI {lo:.2f}-{hi:.2f}]")
    (Path("artifacts/results/budget.json") if has_veto else Path(f"artifacts/results/budget_{dense_path.stem}.json")).write_text(json.dumps({"budget": budget, "n_splits": n_splits, "rows": out}, indent=2),
                                                    encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=["dense2b", "veto4b", "report", "budget"])
    ap.add_argument("--budget", type=float, default=5.0)
    ap.add_argument("--adapter", default=None, help="dense2b: score with this LoRA adapter instead of v1")
    ap.add_argument("--dense", type=Path, default=DENSE, help="dense2b output / budget input")
    a = ap.parse_args()
    if a.cmd == "budget":
        cmd_budget(a.budget, dense_path=a.dense)
    elif a.cmd == "dense2b":
        cmd_dense2b(a.adapter, a.dense)
    else:
        {"veto4b": cmd_veto4b, "report": cmd_report}[a.cmd]()


if __name__ == "__main__":
    main()
