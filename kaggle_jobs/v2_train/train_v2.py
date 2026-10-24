"""v2 retrain (Kaggle, 2x T4): human-labelled data, and zoom-in close-ups + vision LoRA.

Stage 1  decode 16 frames for every window in the shoplift-v2 manifest straight from the attached videos
         (bypktt/ucf-crimes, kipshidze/shoplifting-video-dataset), and find the people with YOLOv8n
         (union box over the window -> close-up crop).
Stage 2  train two LoRA variants in parallel, one per GPU, from the same base model:
           A  "data"     8 full frames 384x288, language-model LoRA        (v1 input, new data)
           B  "zoom"    16 full frames 256x192 + 4 close-ups 256x256, LoRA on language model + vision blocks
         Same recipe as v1 otherwise (Yes/No logit BCE, 2 epochs, lr 1e-4, accum 8, fp16 + GradScaler).
         Both are scored after every epoch on the unchanged UCF test (83 windows) and Kaggle test (27 clips).

Outputs (/kaggle/working): lora_A/, lora_B/, results_v2.json, run.log
"""

import glob
import json
import os
import subprocess
import sys
import threading
import time

BASE = "Qwen/Qwen3-VL-2B-Instruct"   # or a local folder with Cosmos-Reason2-2B weights
N_FRAMES, CROP_FRAMES = 16, (1, 5, 9, 13)
WORK = "/kaggle/working"
CACHE = "/tmp/v2cache"
EPOCHS, LR, ACCUM, WARMUP_STEPS = 2, 1e-4, 8, 15
SMOKE = False  # True: a few windows and 1 epoch, to test the pipeline
STAGES = ("These {n} frames, in time order, come from a store CCTV camera. Look carefully at the customers' hands. "
          "Shoplifting looks like: a person picks up a product from a shelf or display, then puts it into their own bag, "
          "pocket, jacket or waistband instead of a basket or trolley, often glancing around. Normal shopping looks like: "
          "browsing, looking at products, putting items back, or placing them in a store basket or cart. Does the footage "
          "show shoplifting? Answer with only Yes or No.")
ZOOM = ("The first {n} images are frames, in time order, from 5 seconds of store CCTV. The last {m} images are close-ups "
        "of the people in the same clip. Look carefully at the customers' hands. Shoplifting looks like: a person picks up "
        "a product from a shelf or display, then puts it into their own bag, pocket, jacket or waistband instead of a "
        "basket or trolley, often glancing around. Normal shopping looks like: browsing, looking at products, putting "
        "items back, or placing them in a store basket or cart. Does the footage show shoplifting? Answer with only Yes or No.")
VARIANTS = {
    "A": {"frames": 8, "size": (384, 288), "crops": 0, "vision_lora": False, "prompt": STAGES},
    "B": {"frames": 16, "size": (256, 192), "crops": len(CROP_FRAMES), "crop_size": (256, 256), "vision_lora": True,
          "prompt": ZOOM},
}
LOAD_LOCK = threading.Lock()  # transformers model loading is not thread-safe
LANG = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
VIS = r".*visual\.blocks\.\d+\.(attn\.qkv|attn\.proj|mlp\.linear_fc1|mlp\.linear_fc2)"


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


def _start_log():
    os.makedirs(WORK, exist_ok=True)
    fh = open(f"{WORK}/run.log", "a", encoding="utf-8")
    sys.stdout, sys.stderr = _Tee(sys.stdout, fh), _Tee(sys.stderr, fh)


def one(pattern):
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    if not hits:
        raise SystemExit(f"not found: {pattern}")
    return hits[0]


# ------------------------------------------------------------------ stage 1: frames + people
def build_cache(man):
    import cv2
    import numpy as np
    from ultralytics import YOLO

    videos = glob.glob("/kaggle/input/**/*.mp4", recursive=True)
    by_suffix = {}
    for p in videos:
        parts = p.replace("\\", "/").split("/")
        by_suffix["/".join(parts[-2:])] = p
        by_suffix["/".join(parts[-3:])] = p

    def path_of(w):
        key = "/".join(w["video"].split("/")[-3:]) if w["ds"] == "ucf" else w["video"]
        p = by_suffix.get(key) or by_suffix.get("/".join(w["video"].split("/")[-2:]))
        if p is None:
            raise SystemExit(f"video not found: {w['video']}")
        return p

    det = YOLO("yolov8n.pt")
    os.makedirs(CACHE, exist_ok=True)
    meta, t0 = {}, time.time()
    allw = [(s, i, w) for s in ("train", "test_ucf", "test_kaggle") for i, w in enumerate(man[s])]
    for k, (s, i, w) in enumerate(allw, 1):
        cap = cv2.VideoCapture(path_of(w))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        end = min(w["end"], total - 1)
        want = np.linspace(w["start"], max(w["start"], end), N_FRAMES).astype(int)
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(want[0]))
        frames, pos, wanted = {}, int(want[0]), set(want.tolist())
        while pos <= want[-1]:
            ok, bgr = cap.read()
            if not ok:
                break
            if pos in wanted:
                frames[pos] = bgr
            pos += 1
        cap.release()
        got = [frames[f] for f in want if f in frames]
        if len(got) < 8:
            meta[f"{s}/{i}"] = None
            continue
        while len(got) < N_FRAMES:
            got.append(got[-1])
        h, wd = got[0].shape[:2]
        boxes = []
        for r in det.predict(got, imgsz=480, conf=0.35, classes=[0], verbose=False):
            boxes += r.boxes.xyxy.cpu().numpy().tolist() if r.boxes is not None else []
        if boxes:
            b = np.array(boxes)
            x1, y1, x2, y2 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
            cx, cy, bw, bh = (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) * 1.2, (y2 - y1) * 1.2
            side = max(bw, bh, 96)
            box = [max(0, cx - side / 2), max(0, cy - side / 2), min(wd, cx + side / 2), min(h, cy + side / 2)]
        else:
            box = [0, 0, wd, h]
        for j, f in enumerate(got):
            cv2.imwrite(f"{CACHE}/{s}_{i}_{j}.jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 92])
        meta[f"{s}/{i}"] = {"box": [int(v) for v in box], "people": len(boxes) > 0}
        if k % 100 == 0:
            print(f"cache {k}/{len(allw)} [{(time.time() - t0) / 60:.1f} min]", flush=True)
    return meta


def load_inputs(Image, s, i, box, cfg):
    full = [Image.open(f"{CACHE}/{s}_{i}_{j}.jpg").convert("RGB") for j in range(N_FRAMES)]
    step = N_FRAMES // cfg["frames"]
    imgs = [f.resize(cfg["size"], Image.BICUBIC) for f in full[::step][: cfg["frames"]]]
    if cfg["crops"]:
        imgs += [full[j].crop(tuple(box)).resize(cfg["crop_size"], Image.BICUBIC) for j in CROP_FRAMES]
    return imgs


# ------------------------------------------------------------------ stage 2: one variant per GPU
def run_variant(name, man, meta, results):
    import numpy as np
    import torch
    from PIL import Image
    from peft import LoraConfig, get_peft_model
    from sklearn.metrics import average_precision_score, roc_auc_score
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    cfg, dev = VARIANTS[name], f"cuda:{list(VARIANTS).index(name)}"
    torch.cuda.set_device(dev)
    rng = np.random.RandomState(0)
    processor = AutoProcessor.from_pretrained(BASE)
    tok = processor.tokenizer
    yes = sorted({tok.encode(t, add_special_tokens=False)[0] for t in ("Yes", "yes", " Yes")})
    no = sorted({tok.encode(t, add_special_tokens=False)[0] for t in ("No", "no", " No")})

    def data(split):
        out = []
        for i, w in enumerate(man[split]):
            m = meta.get(f"{split}/{i}")
            if m:
                out.append((split, i, m["box"], w["label"], w["group"]))
        return out

    train, test_ucf, test_kag = data("train"), data("test_ucf"), data("test_kaggle")

    def margin(model, s, i, box):
        imgs = load_inputs(Image, s, i, box, cfg)
        n, mm = cfg["frames"], cfg["crops"]
        text = cfg["prompt"].format(n=n, m=mm)
        content = [{"type": "image"} for _ in imgs] + [{"type": "text", "text": text}]
        chat = processor.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True, tokenize=False)
        inp = processor(text=[chat], images=imgs, return_tensors="pt").to(dev)
        lg = model(**inp, logits_to_keep=1).logits[0, -1].float()
        lp = torch.log_softmax(lg, -1)
        return torch.logsumexp(lp[yes], 0) - torch.logsumexp(lp[no], 0)

    @torch.no_grad()
    def evaluate(model, d, tag):
        model.eval()
        sc = []
        for s, i, box, _, _ in d:
            with torch.autocast("cuda", dtype=torch.float16):
                sc.append(margin(model, s, i, box).item())
        sc, y = np.array(sc), np.array([x[3] for x in d])
        pred = sc > 0
        r = {"n": len(y), "pos": int(y.sum()), "roc_auc": float(roc_auc_score(y, sc)),
             "pr_auc": float(average_precision_score(y, sc)), "recall_at_0": float(pred[y == 1].mean()),
             "false_alarm_at_0": float(pred[y == 0].mean()), "scores": sc.tolist()}
        print(f"[{name}] {tag}: ROC {r['roc_auc']:.3f} PR {r['pr_auc']:.3f} recall@0.5 {r['recall_at_0']:.2f} "
              f"FA@0.5 {r['false_alarm_at_0']:.2f}", flush=True)
        return r

    with LOAD_LOCK:
        model = Qwen3VLForConditionalGeneration.from_pretrained(BASE, torch_dtype=torch.float16, device_map={"": dev})
    res = {"variant": name, "base": BASE, "cfg": {k: v for k, v in cfg.items() if k != "prompt"},
           "n_train": len(train), "n_train_pos": int(sum(x[3] for x in train))}
    res["zero_shot_ucf"] = evaluate(model, test_ucf, "zero-shot UCF test")
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    target = f"({LANG})|({VIS})" if cfg["vision_lora"] else LANG
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=target))
    n_vis = sum(1 for n, _ in model.named_modules() if ".visual." in n and n.endswith("lora_A"))
    print(f"[{name}] train {len(train)} windows ({res['n_train_pos']} theft); vision LoRA modules: {n_vis}", flush=True)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.01)
    warm = WARMUP_STEPS  # linear warm-up over the first optimizer steps
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min(1.0, (k + 1) / warm))
    scaler = torch.amp.GradScaler("cuda")
    n_pos = res["n_train_pos"]
    pw = torch.tensor(max(1.0, (len(train) - n_pos) / max(1, n_pos)) ** 0.5, device=dev)
    total, step, t0, run, margins = EPOCHS * len(train), 0, time.time(), [], []
    for ep in range(EPOCHS):
        model.train()
        for k in rng.permutation(len(train)):
            s, i, box, y, _ = train[k]
            with torch.autocast("cuda", dtype=torch.float16):
                m = margin(model, s, i, box)
            # no clamp: a clamp zeroes the gradient once the margin saturates, and the run never recovers
            # (v2 run 1 collapsed to "always No" at step ~100); BCE-with-logits is numerically stable as is
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                m, torch.tensor(float(y), device=dev), pos_weight=pw)
            scaler.scale(loss / ACCUM).backward()
            run.append(loss.item())
            step += 1
            if step % ACCUM == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad(set_to_none=True)
            margins.append((float(m.detach()), y))
            if step % 50 == 0:
                mp = [v for v, t in margins[-50:] if t == 1]
                mn = [v for v, t in margins[-50:] if t == 0]
                print(f"  [{name}] ep{ep} {step}/{total} loss {np.mean(run[-50:]):.3f} "
                      f"margin theft {np.mean(mp) if mp else float('nan'):+.2f} normal {np.mean(mn) if mn else float('nan'):+.2f} "
                      f"{(time.time() - t0) / step:.1f}s/step", flush=True)
        res[f"ucf_ep{ep + 1}"] = evaluate(model, test_ucf, f"ep{ep + 1} UCF test")
        res[f"kaggle_ep{ep + 1}"] = evaluate(model, test_kag, f"ep{ep + 1} Kaggle test")
        results[name] = res
    model.save_pretrained(f"{WORK}/lora_{name}")
    print(f"[{name}] saved {WORK}/lora_{name}", flush=True)


def main():
    _start_log()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.19.0", "peft==0.21.2", "ultralytics"],
                   check=True)
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
    os.environ.update(TQDM_DISABLE="1", HF_HUB_DISABLE_PROGRESS_BARS="1")
    import torch

    man = json.load(open(one("shoplift-v2/manifest.json")))
    if SMOKE:
        global EPOCHS
        EPOCHS = 1
        man = {**man, "train": man["train"][::46], "test_ucf": man["test_ucf"][::10], "test_kaggle": man["test_kaggle"][::9]}
    print(f"{torch.cuda.device_count()} GPU(s); train {len(man['train'])}, test_ucf {len(man['test_ucf'])}, "
          f"test_kaggle {len(man['test_kaggle'])}", flush=True)
    t0 = time.time()
    meta = build_cache(man)
    print(f"cache done in {(time.time() - t0) / 60:.1f} min; skipped windows: "
          f"{sum(v is None for v in meta.values())}; with people: {sum(bool(v and v['people']) for v in meta.values())}", flush=True)
    json.dump(meta, open(f"{WORK}/cache_meta.json", "w"))

    results, errors = {}, []

    def guarded(name):
        try:
            run_variant(name, man, meta, results)
        except Exception as e:
            import traceback
            errors.append(f"{name}: {e!r}")
            traceback.print_exc()
        finally:
            json.dump(results, open(f"{WORK}/results_v2.json", "w"), indent=1)

    names = list(VARIANTS)[: max(1, torch.cuda.device_count())]
    threads = [threading.Thread(target=guarded, args=(n,)) for n in names]
    for t in threads:
        t.start()
        time.sleep(60)  # stagger the two model downloads/loads
    for t in threads:
        t.join()
    json.dump(results, open(f"{WORK}/results_v2.json", "w"), indent=1)
    print(f"done; errors: {errors}", flush=True)


if __name__ == "__main__":
    main()
