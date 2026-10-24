"""A5 step 1 (Kaggle, 2x T4): mine hard negatives from the 800 UCF-Crime Training-Normal-Videos.

Each video gets PER_VIDEO evenly spaced 5 s windows (8 frames, 384x288) scored by the current
fine-tuned 2B (base Qwen3-VL-2B + LoRA from the shoplift-a5 dataset). Two shards run in parallel,
one per GPU. Frames of windows scoring >= SAVE_MIN are saved as JPEG so the training job can reuse
them without re-decoding video. The 150 test normal videos are a different folder and never read.

Outputs (/kaggle/working): mined_<shard>.json, frames/<video>_<start>_<k>.jpg
"""

import glob
import json
import os
import subprocess
import sys
import threading
import time

PER_VIDEO, WIN_S, SIZE, SAVE_MIN = 12, 5.0, (384, 288), 0.25
LIMIT = None  # videos per shard; set small for a smoke test
LOAD_LOCK = threading.Lock()  # one model download/load at a time
WORK = "/kaggle/working"
PROMPT = ("These {n} frames, in time order, come from a store CCTV camera. Look carefully at the customers' hands. "
          "Shoplifting looks like: a person picks up a product from a shelf or display, then puts it into their own bag, "
          "pocket, jacket or waistband instead of a basket or trolley, often glancing around. Normal shopping looks like: "
          "browsing, looking at products, putting items back, or placing them in a store basket or cart. Does the footage "
          "show shoplifting? Answer with only Yes or No.")


class _Tee:
    """Mirror stdout/stderr into WORK/run.log (Kaggle's own log can come back empty)."""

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


def _start_log():
    os.makedirs(WORK, exist_ok=True)
    fh = open(f"{WORK}/run.log", "a", encoding="utf-8")
    sys.stdout, sys.stderr = _Tee(sys.stdout, fh), _Tee(sys.stderr, fh)


def find_input(pattern):
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    if not hits:
        raise SystemExit(f"not found: {pattern}")
    return hits


def adapter_dir():
    cfg = find_input("adapter_config.json")[0]
    return os.path.dirname(cfg)


def read_frames(cv2, Image, np, path, start, end, n=8):
    cap = cv2.VideoCapture(path)
    out = []
    for i in np.linspace(start, max(start, end), n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, bgr = cap.read()
        if ok:
            out.append(Image.fromarray(cv2.cvtColor(cv2.resize(bgr, SIZE, interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)))
    cap.release()
    return out


def worker(shard, n_shards):
    dev = f"cuda:{shard}"
    import cv2
    import numpy as np
    import torch
    from PIL import Image
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    mid = "Qwen/Qwen3-VL-2B-Instruct"
    with LOAD_LOCK:
        processor = AutoProcessor.from_pretrained(mid)
        model = Qwen3VLForConditionalGeneration.from_pretrained(mid, torch_dtype=torch.float16, device_map={"": dev}).eval()
        model = PeftModel.from_pretrained(model, adapter_dir()).eval()
    tok = processor.tokenizer
    yes = sorted({tok.encode(t, add_special_tokens=False)[0] for t in ("Yes", "yes", " Yes")})
    no = sorted({tok.encode(t, add_special_tokens=False)[0] for t in ("No", "no", " No")})

    @torch.no_grad()
    def p_theft(frames):
        content = [{"type": "image"} for _ in frames] + [{"type": "text", "text": PROMPT.format(n=len(frames))}]
        text = processor.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True, tokenize=False)
        inp = processor(text=[text], images=frames, return_tensors="pt").to(dev)
        with torch.autocast("cuda", dtype=torch.float16):
            lg = model(**inp, logits_to_keep=1).logits[0, -1].float()
        lp = torch.log_softmax(lg, -1)
        m = (torch.logsumexp(lp[yes], 0) - torch.logsumexp(lp[no], 0)).item()
        return float(1 / (1 + np.exp(-m)))

    vids = [v for v in find_input("Training-Normal-Videos/*.mp4")][shard::n_shards][:LIMIT]
    out_path = f"{WORK}/mined_{shard}.json"
    done = json.load(open(out_path)) if os.path.exists(out_path) else {}
    os.makedirs(f"{WORK}/frames", exist_ok=True)
    t0, nw = time.time(), 0
    for k, v in enumerate(vids, 1):
        name = os.path.basename(v)
        if name in done:
            continue
        cap = cv2.VideoCapture(v)
        fps, total = cap.get(cv2.CAP_PROP_FPS) or 30.0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        win = int(WIN_S * fps)
        starts = np.linspace(0, max(0, total - win - 1), min(PER_VIDEO, max(1, total // win))).astype(int)
        rows = []
        for s in starts:
            fr = read_frames(cv2, Image, np, v, int(s), int(s) + win)
            if len(fr) < 4:
                continue
            p = p_theft(fr)
            rows.append({"start": int(s), "end": int(s) + win, "p": p, "n_frames": len(fr)})
            if p >= SAVE_MIN:
                for j, im in enumerate(fr):
                    im.save(f"{WORK}/frames/{name[:-4]}_{int(s)}_{j}.jpg", quality=92)
        nw += len(rows)
        done[name] = {"fps": fps, "total": total, "windows": rows}
        json.dump(done, open(out_path, "w"))
        el = time.time() - t0
        print(f"[gpu{shard}] {k}/{len(vids)} {name}: {len(rows)} windows, max p {max([r['p'] for r in rows], default=0):.2f} "
              f"[{el / 60:.1f} min, {el / max(1, nw):.2f}s/window]", flush=True)


def main():
    _start_log()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.19.0", "peft==0.21.2"], check=True)
    # Kaggle ships torchao 0.10, which peft 0.21 rejects at import; we do not use torchao
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
    os.environ.update(TQDM_DISABLE="1", HF_HUB_DISABLE_PROGRESS_BARS="1")
    import torch
    n = max(1, torch.cuda.device_count())
    print(f"{n} GPU(s); adapter at {adapter_dir()}; "
          f"{len(find_input('Training-Normal-Videos/*.mp4'))} training normal videos", flush=True)
    errors = []

    def run(i):
        try:
            worker(i, n)
        except Exception as e:  # keep the other shard alive, report at the end
            import traceback
            errors.append(f"gpu{i}: {e!r}")
            traceback.print_exc()

    threads = [threading.Thread(target=run, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    merged = {}
    for i in range(n):
        if os.path.exists(f"{WORK}/mined_{i}.json"):
            merged.update(json.load(open(f"{WORK}/mined_{i}.json")))
    json.dump(merged, open(f"{WORK}/mined.json", "w"))
    allp = [w["p"] for v in merged.values() for w in v["windows"]]
    print(f"errors {errors}; {len(merged)} videos, {len(allp)} windows; "
          f">=0.5: {sum(p >= 0.5 for p in allp)}, >=0.25: {sum(p >= 0.25 for p in allp)}", flush=True)


if __name__ == "__main__":
    main()
