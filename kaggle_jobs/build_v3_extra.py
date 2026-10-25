"""Extra real-CCTV positives for v3: shop robberies/burglaries where goods or cash go into a bag or pocket.

Events were picked by hand from the UCA sentences (CVPR 2024) of UCF-Crime *training-split* Robbery and
Burglary videos filmed inside shops. Robbery/burglary is not quiet shoplifting, but the hand-to-bag/pocket
action is the same, and a store system should flag it too. One 5 s window centred on each event (two for
events longer than 10 s), so these ~70 clips do not outweigh the 150 shoplifting positives.

Output: D:/kaggle_pack/shoplift-v3/extra.json (windows in the shoplift-v2 manifest format)
"""

from __future__ import annotations

import json
from pathlib import Path

FPS, WIN_S = 30.0, 5.0
UCA_DIR = Path("D:/kaggle_pack/uca")
OUT = Path("D:/kaggle_pack/shoplift-v3")

EVENTS = {  # UCA sentence indices: items/cash put into a bag, pocket or box inside a shop
    "Burglary027_x264": [4, 13], "Burglary031_x264": [11, 12], "Burglary041_x264": [3, 7], "Burglary049_x264": [9, 12],
    "Burglary050_x264": [5], "Burglary064_x264": [43], "Burglary071_x264": [5], "Burglary077_x264": [4, 8],
    "Burglary090_x264": [5], "Burglary091_x264": [5],
    "Robbery002_x264": [1, 3, 4], "Robbery003_x264": [4], "Robbery008_x264": [9], "Robbery009_x264": [5],
    "Robbery011_x264": [4, 6], "Robbery013_x264": [6], "Robbery014_x264": [18], "Robbery015_x264": [9],
    "Robbery017_x264": [9], "Robbery018_x264": [6], "Robbery019_x264": [6, 13], "Robbery021_x264": [14],
    "Robbery023_x264": [2, 4], "Robbery033_x264": [4], "Robbery040_x264": [1], "Robbery049_x264": [2],
    "Robbery051_x264": [4], "Robbery052_x264": [1], "Robbery058_x264": [2], "Robbery067_x264": [1, 3],
    "Robbery081_x264": [5, 8], "Robbery111_x264": [4], "Robbery118_x264": [2], "Robbery119_x264": [2],
    "Robbery124_x264": [9], "Robbery125_x264": [10], "Robbery141_x264": [1],
}
# not used: Burglary058 (sentence/timestamps duplicate Burglary049), and non-theft sentences such as
# "put his hands down", "held up a piece of paper", "money displayed on the table"


def main() -> None:
    uca = {}
    for s in ("Train", "Val", "Test"):
        uca.update(json.load(open(UCA_DIR / f"UCFCrime_{s}.json", encoding="utf-8")))
    train = {l.strip().split("/")[-1][:-4] for l in open("data/Anomaly_Train.txt")}
    assert set(EVENTS) <= train, sorted(set(EVENTS) - train)
    out = []
    for v, idx in EVENTS.items():
        cat = "Robbery" if v.startswith("Robbery") else "Burglary"
        a = uca[v]
        for i in idx:
            s, e = a["timestamps"][i]
            mids = [(s + e) / 2] if e - s <= 10 else [s + (e - s) / 3, s + 2 * (e - s) / 3]
            for m in mids:
                st = min(max(0.0, m - WIN_S / 2), max(0.0, a["duration"] - WIN_S))
                f0 = int(round(st * FPS))
                out.append({"video": f"Anomaly-Videos/{cat}/{v}.mp4", "ds": "ucf", "start": f0, "end": f0 + int(WIN_S * FPS),
                            "label": 1, "source": f"uca_{cat.lower()}", "group": v})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "extra.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"{len(out)} extra positive windows from {len(EVENTS)} videos")


if __name__ == "__main__":
    main()
