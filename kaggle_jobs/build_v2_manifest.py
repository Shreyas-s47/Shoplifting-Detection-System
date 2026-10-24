"""Build the v2 training/test window manifest (no frames; the Kaggle job decodes the videos).

Changes from v1 (vlm/finetune.py):
- UCF train positives come from human UCA annotations (CVPR 2024, timestamps to 0.1 s) instead of
  zero-shot 4B pseudo-labels. Theft events were picked by hand from the UCA sentences (THEFT below);
  videos whose sentences never clearly describe the theft are excluded entirely (EXCLUDED).
- Negatives from the same theft videos: windows >= MARGIN_S away from every theft/ambiguous event.
- Hard negatives: the 269 training-normal windows the v1 model scored >= 0.5 (A5 mining), plus a sample
  of easy training-normal windows. The 150 test normal videos are never used.
- Test sets are unchanged: the 83 UCF test windows and the 27 Kaggle test clips from v1.

Output: D:/kaggle_pack/shoplift-v2/manifest.json + dataset-metadata.json
Usage : python -m kaggle_jobs.build_v2_manifest
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

FPS, WIN_S, MARGIN_S = 30.0, 5.0, 3.0
UCA_DIR = Path("D:/kaggle_pack/uca")
V1_WINDOWS = Path("D:/kaggle_pack/shoplift-a5/windows.json")
MINED = Path("D:/kaggle_pack/a5_mine_out/mined.json")
OUT = Path("D:/kaggle_pack/shoplift-v2")
UCF_SHOP = "Anomaly-Videos/Shoplifting/{}.mp4"
UCF_NORMAL = "Training-Normal-Videos/{}"

# UCA sentence indices that describe the theft, per UCF *train* video (read by hand)
THEFT = {
    "Shoplifting006_x264": [3],                  # escapes the store with the necklace
    "Shoplifting008_x264": [15],                 # puts the phone from the table in his pocket
    "Shoplifting009_x264": [8],                  # takes a boxed phone from the cabinet, hides it behind him
    "Shoplifting014_x264": [23, 25],             # places trousers under her top (twice)
    "Shoplifting018_x264": [4],                  # takes two bags from the shelf, hides them in her clothes
    "Shoplifting019_x264": [0, 1],               # snatches boxes from the counter and runs
    "Shoplifting024_x264": [2],                  # takes something from the table, puts it in her clothes
    "Shoplifting025_x264": [1],                  # rolls up clothes and clamps them under her crotch
    "Shoplifting026_x264": [1, 2],               # rolls fabric, stuffs it into his bag
    "Shoplifting032_x264": [4],                  # takes something and runs out
    "Shoplifting036_x264": [14],                 # puts a pile of clothes into her skirt
    "Shoplifting038_x264": [7],                  # reaches over the counter and runs away
    "Shoplifting040_x264": [5, 9],               # puts clothes into an accomplice's bag (twice)
    "Shoplifting041_x264": [20, 22],             # hands a bag out of the door / puts items in the bag
    "Shoplifting047_x264": [4],                  # takes something from the shelf, hides it in her clothes
    "Shoplifting048_x264": [0, 3, 4],            # clothes sandwiched between legs, hidden under skirt
    "Shoplifting051_x264": [5],                  # secretly puts items into his clothes, walks out
    "Shoplifting052_x264": [2, 4, 6, 8, 9, 10],  # stuffs glasses into his cuffs (six times)
    "Shoplifting054_x264": [1],                  # puts the small phone into his pocket
    "Shoplifting055_x264": [4],                  # holds the wine behind her back, slips away
}
# events that might be part of the theft: never used as negatives
AMBIGUOUS = {
    "Shoplifting006_x264": [1], "Shoplifting014_x264": [27, 42], "Shoplifting032_x264": [3],
    "Shoplifting041_x264": [16, 19], "Shoplifting040_x264": [8],
}
# theft is not clearly described in UCA: no positives and no negatives from these videos
EXCLUDED = ["Shoplifting003_x264", "Shoplifting012_x264", "Shoplifting013_x264", "Shoplifting030_x264",
            "Shoplifting042_x264", "Shoplifting043_x264", "Shoplifting045_x264", "Shoplifting050_x264",
            "Shoplifting053_x264"]
NEG_PER_VIDEO, EASY_NORMALS, HN_MIN, HN_PER_VIDEO, HN_MAX = 4, 150, 0.5, 3, 300


def win(video: str, ds: str, s: float, label: int, source: str, group: str) -> dict:
    f0 = int(round(s * FPS))
    return {"video": video, "ds": ds, "start": f0, "end": f0 + int(WIN_S * FPS), "label": label,
            "source": source, "group": group}


def positive_starts(s: float, e: float, dur: float) -> list[float]:
    """Window starts covering a theft event: centred +-1.25 s for short events, <=4 tiles for long ones."""
    if e - s <= WIN_S:
        mid = (s + e) / 2
        starts = [mid - WIN_S / 2 + d for d in (-1.25, 0.0, 1.25)]
    else:
        starts = list(np.linspace(s, e - WIN_S, min(4, int((e - s - WIN_S) / 2.5) + 1)))
    return sorted({round(min(max(0.0, x), max(0.0, dur - WIN_S)), 1) for x in starts})


def main() -> None:
    rng = np.random.RandomState(0)
    uca = {}
    for s in ("Train", "Val", "Test"):
        uca.update(json.load(open(UCA_DIR / f"UCFCrime_{s}.json", encoding="utf-8")))
    train_videos = [l.strip().split("/")[-1][:-4] for l in open("data/Anomaly_Train.txt") if l.startswith("Shoplifting/")]
    assert set(THEFT) | set(EXCLUDED) == set(train_videos), "every train video must be labelled or excluded"
    test_videos = {l.split()[0][:-4] for l in open("data/Temporal_Anomaly_Annotation_for_Testing_Videos.txt") if " Shoplifting " in l}
    assert not (set(THEFT) & test_videos), "test videos must never be used for training"

    train = []
    for v, idx in THEFT.items():
        a = uca[v]
        ev = [a["timestamps"][i] for i in idx]
        block = ev + [a["timestamps"][i] for i in AMBIGUOUS.get(v, [])]
        for s, e in ev:
            for st in positive_starts(s, e, a["duration"]):
                train.append(win(UCF_SHOP.format(v), "ucf", st, 1, "uca_theft", v))
        # negatives: 5 s grid, far from every theft/ambiguous event, prefer moments with a described event
        cands = [t for t in np.arange(0, a["duration"] - WIN_S, WIN_S)
                 if all(t + WIN_S < s - MARGIN_S or t > e + MARGIN_S for s, e in block)]
        busy = [t for t in cands if any(s < t + WIN_S and e > t for s, e in a["timestamps"])]
        pool = busy if len(busy) >= NEG_PER_VIDEO else cands
        for j in np.linspace(0, len(pool) - 1, min(NEG_PER_VIDEO, len(pool))).astype(int) if pool else []:
            train.append(win(UCF_SHOP.format(v), "ucf", float(pool[j]), 0, "uca_normal", v))

    v1 = json.load(open(V1_WINDOWS, encoding="utf-8"))

    def kag(r: dict, source: str) -> dict:
        folder = "shoplifting" if r["label"] == 1 else "normal"
        return {"video": f"{folder}/{r['clip']}.mp4", "ds": "kag", "start": r["start"], "end": r["end"],
                "label": r["label"], "source": source, "group": r["clip"]}

    train += [kag(r, "kaggle_staged") for r in v1["train"] if r["source"] == "kaggle"]

    mined = json.load(open(MINED, encoding="utf-8"))
    hard = []
    for name, v in mined.items():
        top = sorted([w for w in v["windows"] if w["p"] >= HN_MIN], key=lambda w: -w["p"])[:HN_PER_VIDEO]
        hard += [(w["p"], name, w) for w in top]
    hard = sorted(hard, key=lambda h: -h[0])[:HN_MAX]
    hard_keys = {(n, w["start"]) for _, n, w in hard}
    train += [{"video": UCF_NORMAL.format(n), "ds": "ucf", "start": w["start"], "end": w["end"], "label": 0,
               "source": "hard_negative", "group": n, "v1_p": round(p, 3)} for p, n, w in hard]
    easy_pool = [(n, w) for n, v in mined.items() for w in v["windows"] if w["p"] < 0.2 and (n, w["start"]) not in hard_keys]
    one_per_video = {}
    for i in rng.permutation(len(easy_pool)):
        n, w = easy_pool[i]
        one_per_video.setdefault(n, w)
    for n in sorted(one_per_video, key=lambda _: rng.rand())[:EASY_NORMALS]:
        w = one_per_video[n]
        train.append({"video": UCF_NORMAL.format(n), "ds": "ucf", "start": w["start"], "end": w["end"], "label": 0,
                      "source": "easy_normal", "group": n})

    test_ucf = [{"video": UCF_SHOP.format(r["clip"][:-4]), "ds": "ucf", "start": r["start"], "end": r["end"],
                 "label": r["label"], "source": "ucf_test", "group": r["clip"][:-4]} for r in v1["test_ucf"]]
    test_kag = [kag(r, "kaggle_test") for r in v1["test_kaggle"]]
    assert not ({w["group"] for w in train} & {w["group"] for w in test_ucf + test_kag}), "train/test overlap"

    OUT.mkdir(parents=True, exist_ok=True)
    man = {"fps_assumed": FPS, "window_s": WIN_S, "train": train, "test_ucf": test_ucf, "test_kaggle": test_kag,
           "theft_events": THEFT, "excluded_videos": EXCLUDED}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    (OUT / "dataset-metadata.json").write_text(json.dumps(
        {"title": "shoplift-v2", "id": "shreyas87/shoplift-v2", "licenses": [{"name": "other"}]}, indent=2), encoding="utf-8")
    from collections import Counter
    c = Counter((w["source"], w["label"]) for w in train)
    print("train:", len(train), dict(c))
    print("train positives:", sum(w["label"] for w in train), "| test_ucf:", len(test_ucf), "| test_kaggle:", len(test_kag))


if __name__ == "__main__":
    main()
