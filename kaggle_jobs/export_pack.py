"""Build the private Kaggle dataset for A5 (hard-negative retraining).

Re-creates the exact training/test windows used by vlm/finetune.py and saves their 8 frames as JPEG,
so the Kaggle run trains and evaluates on identical data. Also copies the current LoRA adapter.

Output: D:/kaggle_pack/shoplift-a5/   (frames/<set>/<idx>_<k>.jpg, windows.json, vlm_lora/, dataset-metadata.json)
Usage : python -m kaggle_jobs.export_pack
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from vlm.fast_probe import kaggle_split, kaggle_windows, teacher_labels
from vlm.pseudo_label import train_windows
from vlm.zero_shot import read_frames, ucf_samples

OUT = Path("D:/kaggle_pack/shoplift-a5")
SIZE = (384, 288)


def main() -> None:
    rng = np.random.RandomState(0)  # same draws as vlm/finetune.py
    ucf_root = Path("data/external/ucf_shoplifting")
    tw = train_windows(ucf_root, Path("data/Anomaly_Train.txt"), 20)
    yt = teacher_labels([{"clip": w["clip"], "start": w["start"]} for w in tw], 0.5, 0.15)
    pos = [i for i in range(len(tw)) if yt[i] == 1]
    neg = [i for i in range(len(tw)) if yt[i] == 0]
    neg = list(rng.choice(neg, min(len(neg), 2 * len(pos)), replace=False))
    sp = kaggle_split()
    kag = [s for s in kaggle_windows() if s["start"] == 0]

    sets = {
        "train": [{**tw[i], "label": int(yt[i]), "source": "ucf_train"} for i in pos + neg]
        + [{**s, "source": "kaggle"} for s in kag if sp.get(s["clip"], "train") != "test"],
        "test_ucf": [{**s, "source": "ucf_test"} for s in ucf_samples(ucf_root, Path("data/Temporal_Anomaly_Annotation_for_Testing_Videos.txt"))],
        "test_kaggle": [{**s, "source": "kaggle"} for s in kag if sp.get(s["clip"], "train") == "test"],
    }
    if OUT.exists():
        shutil.rmtree(OUT)
    meta = {}
    for name, samples in sets.items():
        d = OUT / "frames" / name
        d.mkdir(parents=True)
        rows = []
        for s in samples:
            fr = read_frames(s["path"], s["start"], s["end"], 8, SIZE)
            if len(fr) < 4:  # same filter as finetune.py
                continue
            idx = len(rows)
            for k, im in enumerate(fr):
                im.save(d / f"{idx:04d}_{k}.jpg", quality=92)
            rows.append({"idx": idx, "n_frames": len(fr), "clip": s["clip"], "start": int(s["start"]),
                         "end": int(s["end"]), "label": int(s["label"]), "source": s["source"]})
        meta[name] = rows
        print(f"{name}: {len(rows)} windows ({sum(r['label'] for r in rows)} theft)", flush=True)
    (OUT / "windows.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    shutil.copytree("artifacts/models/vlm_lora", OUT / "vlm_lora")
    (OUT / "dataset-metadata.json").write_text(json.dumps(
        {"title": "shoplift-a5", "id": "shreyas87/shoplift-a5", "licenses": [{"name": "other"}]}, indent=2), encoding="utf-8")
    print("pack written to", OUT)


if __name__ == "__main__":
    main()
