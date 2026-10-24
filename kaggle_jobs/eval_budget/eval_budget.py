"""Kaggle (2x T4): score the 6 h false-alarm footage + the 21 UCF theft test videos with two adapters.

Same windows as vlm/persistence.py (dense2b), one adapter per GPU in parallel:
  normal: the 150 UCF Testing_Normal_Videos, 5 s windows on a 5 s grid, plus the in-between windows
          (2.5 s offset) next to a grid window scoring >= NEIGHBOUR
  theft : the 21 UCF Shoplifting test videos, 5 s windows every 2.5 s (event frames from the official file)
Frames: 8 per window at 384x288, prompt "stages" -- identical to the evaluated v1 pipeline.
Output: /kaggle/working/dense_<name>.json in the persistence_dense_2b.json format -> `python -m vlm.persistence budget`.
"""

import glob
import json
import os
import subprocess
import sys
import threading
import time

ADAPTERS = {"v1": "shoplift-a5/vlm_lora/adapter_config.json", "A5": "vlm_lora_hn/adapter_config.json"}
WIN_S, STRIDE_S, NEIGHBOUR, SIZE = 5.0, 2.5, 0.2, (384, 288)
WORK = "/kaggle/working"
LIMIT = None  # videos per set for a smoke test
LOAD_LOCK = threading.Lock()  # transformers model loading is not thread-safe (lm_head ended up on "meta")
PROMPT = ("These {n} frames, in time order, come from a store CCTV camera. Look carefully at the customers' hands. "
          "Shoplifting looks like: a person picks up a product from a shelf or display, then puts it into their own bag, "
          "pocket, jacket or waistband instead of a basket or trolley, often glancing around. Normal shopping looks like: "
          "browsing, looking at products, putting items back, or placing them in a store basket or cart. Does the footage "
          "show shoplifting? Answer with only Yes or No.")
EVENTS = {"Shoplifting001_x264.mp4": [[1550, 2000]], "Shoplifting004_x264.mp4": [[2200, 4900]],
          "Shoplifting005_x264.mp4": [[720, 930]], "Shoplifting007_x264.mp4": [[550, 760], [4630, 4920]],
          "Shoplifting010_x264.mp4": [[750, 920], [1550, 1970]], "Shoplifting015_x264.mp4": [[2010, 2160]],
          "Shoplifting016_x264.mp4": [[630, 720]], "Shoplifting017_x264.mp4": [[50, 110]],
          "Shoplifting020_x264.mp4": [[570, 690]], "Shoplifting021_x264.mp4": [[2010, 2160]],
          "Shoplifting022_x264.mp4": [[690, 840], [1260, 1380]], "Shoplifting027_x264.mp4": [[1290, 1370], [1630, 1870]],
          "Shoplifting028_x264.mp4": [[150, 420]], "Shoplifting029_x264.mp4": [[1050, 1500]],
          "Shoplifting031_x264.mp4": [[30, 240]], "Shoplifting033_x264.mp4": [[480, 600]],
          "Shoplifting034_x264.mp4": [[9420, 9540]], "Shoplifting037_x264.mp4": [[870, 930]],
          "Shoplifting039_x264.mp4": [[600, 750]], "Shoplifting044_x264.mp4": [[11070, 11250]],
          "Shoplifting049_x264.mp4": [[480, 810]]}


class _Tee:
    def __init__(self, stream, fh):
        self.stream, self.fh = stream, fh

    def write(self, s):
        self.stream.write(s)
        self.fh.write(s)
        self.fh.flush()

    def flush(self):
        self.stream.flush()

    def isatty(self):
        return False

    def __getattr__(self, name):  # anything else (fileno, encoding, ...) from the real stream
        return getattr(self.stream, name)


def one(pattern):
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    if not hits:
        raise SystemExit(f"not found: {pattern}")
    return hits[0]


def worker(name, shard, results):
    import cv2
    import numpy as np
    import torch
    from peft import PeftModel
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    dev = f"cuda:{shard}"
    mid = "Qwen/Qwen3-VL-2B-Instruct"
    with LOAD_LOCK:
        processor = AutoProcessor.from_pretrained(mid)
        model = Qwen3VLForConditionalGeneration.from_pretrained(mid, torch_dtype=torch.float16, device_map={"": dev}).eval()
        model = PeftModel.from_pretrained(model, os.path.dirname(one(ADAPTERS[name]))).eval()
    meta = [n for n, t in list(model.named_parameters()) + list(model.named_buffers()) if t.is_meta]
    if meta:
        raise RuntimeError(f"weights not loaded (meta): {meta[:5]}")
    tok = processor.tokenizer
    yes = sorted({tok.encode(t, add_special_tokens=False)[0] for t in ("Yes", "yes", " Yes")})
    no = sorted({tok.encode(t, add_special_tokens=False)[0] for t in ("No", "no", " No")})

    def frames(path, s, e):
        cap = cv2.VideoCapture(path)
        out = []
        for i in np.linspace(s, max(s, e), 8).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, bgr = cap.read()
            if ok:
                out.append(Image.fromarray(cv2.cvtColor(cv2.resize(bgr, SIZE, interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)))
        cap.release()
        return out

    @torch.no_grad()
    def p_theft(path, s, e):
        fr = frames(path, s, e)
        if len(fr) < 4:
            return None
        content = [{"type": "image"} for _ in fr] + [{"type": "text", "text": PROMPT.format(n=len(fr))}]
        chat = processor.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True, tokenize=False)
        inp = processor(text=[chat], images=fr, return_tensors="pt").to(dev)
        with torch.autocast("cuda", dtype=torch.float16):
            lg = model(**inp, logits_to_keep=1).logits[0, -1].float()
        lp = torch.log_softmax(lg, -1)
        m = (torch.logsumexp(lp[yes], 0) - torch.logsumexp(lp[no], 0)).item()
        return float(1 / (1 + np.exp(-m)))

    def info(path):
        cap = cv2.VideoCapture(path)
        fps, total = cap.get(cv2.CAP_PROP_FPS) or 30.0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        return fps, total

    out = {"theft": {}, "normal": {}}
    t0, n = time.time(), 0
    theft_paths = {os.path.basename(p): p for p in glob.glob("/kaggle/input/**/Anomaly-Videos/Shoplifting/*.mp4", recursive=True)}
    for name_v, evs in list(EVENTS.items())[:LIMIT]:
        path = theft_paths[name_v]
        fps, total = info(path)
        win, stride = int(WIN_S * fps), int(STRIDE_S * fps)
        starts = list(range(0, max(1, total - win + 1), stride)) or [0]
        ps = [p_theft(path, s, min(s + win, total - 1)) for s in starts]
        n += len(ps)
        out["theft"][name_v] = {"fps": fps, "starts": starts, "p": ps, "events": evs}
        print(f"[{name}] theft {name_v}: {len(ps)} windows [{(time.time() - t0) / 60:.1f} min, {(time.time() - t0) / max(1, n):.2f}s/w]", flush=True)
    normals = sorted(glob.glob("/kaggle/input/**/Testing_Normal_Videos_Anomaly/*.mp4", recursive=True))[:LIMIT]
    for k, path in enumerate(normals, 1):
        fps, total = info(path)
        win = int(WIN_S * fps)
        grid = []
        for s in range(0, max(1, total - win + 1), win):
            p = p_theft(path, s, min(s + win, total - 1))
            if p is not None:
                grid.append(p)
        off = {}
        for i in range(len(grid) - 1):
            if max(grid[i], grid[i + 1]) >= NEIGHBOUR:
                s = int(i * WIN_S * fps + STRIDE_S * fps)
                p = p_theft(path, s, min(s + win, total - 1))
                if p is not None:
                    off[str(i)] = p
        n += len(grid) + len(off)
        out["normal"][os.path.basename(path)] = {"fps": fps, "seconds": total / fps, "grid": grid, "offset": off}
        if k % 10 == 0 or k == len(normals):
            print(f"[{name}] normal {k}/{len(normals)} [{(time.time() - t0) / 60:.1f} min, {(time.time() - t0) / max(1, n):.2f}s/w]", flush=True)
            json.dump(out, open(f"{WORK}/dense_{name}.json", "w"))
    json.dump(out, open(f"{WORK}/dense_{name}.json", "w"))
    results[name] = True


def main():
    os.makedirs(WORK, exist_ok=True)
    fh = open(f"{WORK}/run.log", "a", encoding="utf-8")
    sys.stdout, sys.stderr = _Tee(sys.stdout, fh), _Tee(sys.stderr, fh)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.19.0", "peft==0.21.2"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
    os.environ.update(TQDM_DISABLE="1", HF_HUB_DISABLE_PROGRESS_BARS="1")
    for name, pat in ADAPTERS.items():
        print(name, "adapter:", os.path.dirname(one(pat)), flush=True)
    results, errors = {}, []

    def guarded(name, shard):
        try:
            worker(name, shard, results)
        except Exception as e:
            import traceback
            errors.append(f"{name}: {e!r}")
            traceback.print_exc()

    threads = [threading.Thread(target=guarded, args=(n, i)) for i, n in enumerate(ADAPTERS)]
    for t in threads:
        t.start()
        time.sleep(45)
    for t in threads:
        t.join()
    print(f"done: {sorted(results)}; errors: {errors}", flush=True)


if __name__ == "__main__":
    main()
