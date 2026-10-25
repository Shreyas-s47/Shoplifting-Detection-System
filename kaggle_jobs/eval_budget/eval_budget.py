"""Kaggle (2x T4): score the 6 h false-alarm footage + the 21 UCF theft test videos with each adapter.

Same windows as vlm/persistence.py (dense2b):
  normal: the 150 UCF Testing_Normal_Videos, 5 s windows on a 5 s grid, plus the in-between windows
          (2.5 s offset) next to a grid window scoring >= NEIGHBOUR
  theft : the 21 UCF Shoplifting test videos, 5 s windows every 2.5 s (event frames from the official file)
Frames: 8 per window at 384x288, prompt "stages" -- identical to the evaluated v1 pipeline.

Robustness (the first full run was lost): each GPU is a separate process with half of the videos; every video
is decoded once, front to back (no per-frame seeking, which is very slow in hour-long videos); results are
written after every video; the watchdog only dumps stacks, it never kills the job.
Both adapters are scored with this same code on the same hardware, so the comparison is like for like.
Output: /kaggle/working/dense_<name>.json (persistence_dense_2b.json format).
"""

import faulthandler
import glob
import json
import os
import subprocess
import sys
import time

ADAPTERS = [("v1", "shoplift-a5/vlm_lora/adapter_config.json"), ("A5", "vlm_lora_hn/adapter_config.json")]
WIN_S, STRIDE_S, NEIGHBOUR, SIZE = 5.0, 2.5, 0.2, (384, 288)
WORK = "/kaggle/working"
LIMIT = None  # videos per set for a smoke test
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
T0 = time.time()


def stage(tag, msg):
    print(f"[{(time.time() - T0) / 60:6.1f} min] [{tag}] {msg}", flush=True)


def one(pattern):
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    if not hits:
        raise SystemExit(f"not found: {pattern}")
    return hits[0]


def worker(shard, n_shards):
    import cv2
    import numpy as np
    import torch
    from peft import PeftModel
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    tag = f"gpu{shard}"
    faulthandler.dump_traceback_later(20 * 60, repeat=True)  # stack dump to the log every 20 min, never exits
    mid = "Qwen/Qwen3-VL-2B-Instruct"
    stage(tag, "loading base model")
    processor = AutoProcessor.from_pretrained(mid)
    base = Qwen3VLForConditionalGeneration.from_pretrained(mid, torch_dtype=torch.float16, device_map={"": "cuda:0"}).eval()
    tok = processor.tokenizer
    yes = sorted({tok.encode(t, add_special_tokens=False)[0] for t in ("Yes", "yes", " Yes")})
    no = sorted({tok.encode(t, add_special_tokens=False)[0] for t in ("No", "no", " No")})

    def info(path):
        cap = cv2.VideoCapture(path)
        fps, total = cap.get(cv2.CAP_PROP_FPS) or 30.0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        return fps, total

    def window_frames(path, windows):
        """windows: list of (start, end) frame ranges -> list of 8 PIL frames each, decoding the video once."""
        want = [np.linspace(s, max(s, e), 8).astype(int).tolist() for s, e in windows]
        need = sorted({i for w in want for i in w})
        got, cap, pos = {}, cv2.VideoCapture(path), 0
        for i in need:
            while pos < i:  # skip without converting
                if not cap.grab():
                    break
                pos += 1
            if pos != i:
                break
            ok, bgr = cap.read()
            pos += 1
            if ok:
                got[i] = Image.fromarray(cv2.cvtColor(cv2.resize(bgr, SIZE, interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB))
        cap.release()
        return [[got[i] for i in w if i in got] for w in want]

    @torch.no_grad()
    def p_theft(fr, model):
        if len(fr) < 4:
            return None
        content = [{"type": "image"} for _ in fr] + [{"type": "text", "text": PROMPT.format(n=len(fr))}]
        chat = processor.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True, tokenize=False)
        inp = processor(text=[chat], images=fr, return_tensors="pt").to("cuda:0")
        with torch.autocast("cuda", dtype=torch.float16):
            lg = model(**inp, logits_to_keep=1).logits[0, -1].float()
        lp = torch.log_softmax(lg, -1)
        m = (torch.logsumexp(lp[yes], 0) - torch.logsumexp(lp[no], 0)).item()
        return float(1 / (1 + np.exp(-m)))

    def score_all(name, model):
        out_path = f"{WORK}/dense_{name}_s{shard}.json"
        out = {"theft": {}, "normal": {}}
        save = lambda: json.dump(out, open(out_path, "w"))  # noqa: E731
        t0, n = time.time(), 0
        theft_paths = {os.path.basename(p): p for p in glob.glob("/kaggle/input/**/Anomaly-Videos/Shoplifting/*.mp4", recursive=True)}
        thefts = list(EVENTS.items())[:LIMIT][shard::n_shards]
        for name_v, evs in thefts:
            path = theft_paths[name_v]
            fps, total = info(path)
            win, stride = int(WIN_S * fps), int(STRIDE_S * fps)
            starts = list(range(0, max(1, total - win + 1), stride)) or [0]
            frs = window_frames(path, [(s, min(s + win, total - 1)) for s in starts])
            ps = [p_theft(fr, model) for fr in frs]
            n += len(ps)
            out["theft"][name_v] = {"fps": fps, "starts": starts, "p": ps, "events": evs}
            save()
            stage(tag, f"{name} theft {name_v}: {len(ps)} windows [{(time.time() - t0) / 60:.1f} min, {(time.time() - t0) / max(1, n):.2f}s/w]")
        normals = sorted(glob.glob("/kaggle/input/**/Testing_Normal_Videos_Anomaly/*.mp4", recursive=True))[:LIMIT][shard::n_shards]
        for k, path in enumerate(normals, 1):
            fps, total = info(path)
            win = int(WIN_S * fps)
            grid = [p for p in (p_theft(fr, model) for fr in window_frames(path, [(s, min(s + win, total - 1))
                                                                          for s in range(0, max(1, total - win + 1), win)])) if p is not None]
            idx = [i for i in range(len(grid) - 1) if max(grid[i], grid[i + 1]) >= NEIGHBOUR]
            off = {}
            if idx:
                starts = [int(i * WIN_S * fps + STRIDE_S * fps) for i in idx]
                for i, fr in zip(idx, window_frames(path, [(s, min(s + win, total - 1)) for s in starts])):
                    p = p_theft(fr, model)
                    if p is not None:
                        off[str(i)] = p
            n += len(grid) + len(off)
            out["normal"][os.path.basename(path)] = {"fps": fps, "seconds": total / fps, "grid": grid, "offset": off}
            save()
            if k % 5 == 0 or k == len(normals):
                stage(tag, f"{name} normal {k}/{len(normals)} [{(time.time() - t0) / 60:.1f} min, {(time.time() - t0) / max(1, n):.2f}s/w]")

    model = None
    for name, pattern in ADAPTERS:
        adir = os.path.dirname(one(pattern))
        if model is None:
            model = PeftModel.from_pretrained(base, adir, adapter_name=name).eval()
        else:
            model.load_adapter(adir, adapter_name=name)
        model.set_adapter(name)
        meta = [k for k, t in list(model.named_parameters()) + list(model.named_buffers()) if t.is_meta]
        if meta:
            raise RuntimeError(f"weights not loaded (meta): {meta[:5]}")
        stage(tag, f"{name}: adapter ready")
        score_all(name, model)
    stage(tag, "finished")


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--shard":
        worker(int(sys.argv[2]), int(sys.argv[3]))
        return
    os.makedirs(WORK, exist_ok=True)
    stage("main", "installing packages")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.19.0", "peft==0.21.2"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
    import torch
    n = max(1, torch.cuda.device_count())
    stage("main", f"{n} GPU(s); adapters " + ", ".join(f"{a}={os.path.dirname(one(g))}" for a, g in ADAPTERS))
    env = {**os.environ, "TQDM_DISABLE": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1", "PYTHONUNBUFFERED": "1"}
    logs = [open(f"{WORK}/run_gpu{i}.log", "w") for i in range(n)]
    procs = []
    for i in range(n):
        procs.append(subprocess.Popen([sys.executable, os.path.abspath(__file__), "--shard", str(i), str(n)],
                                      env={**env, "CUDA_VISIBLE_DEVICES": str(i)}, stdout=logs[i], stderr=subprocess.STDOUT))
        time.sleep(60)  # stagger the model downloads
    codes = [p.wait() for p in procs]
    for name, _ in ADAPTERS:
        merged = {"theft": {}, "normal": {}}
        for i in range(n):
            p = f"{WORK}/dense_{name}_s{i}.json"
            if os.path.exists(p):
                part = json.load(open(p))
                merged["theft"].update(part["theft"])
                merged["normal"].update(part["normal"])
        json.dump(merged, open(f"{WORK}/dense_{name}.json", "w"))
        stage("main", f"{name}: theft videos {len(merged['theft'])}, normal videos {len(merged['normal'])}")
    stage("main", f"exit codes {codes}")


if __name__ == "__main__":
    main()
