"""v3 retrain (Kaggle, T4): the winning recipe plus 74 real-CCTV shop robbery/burglary positives.

Same recipe as A5 (LoRA r=16 on the language model, Yes/No logit BCE without clamp, 2 epochs, lr 1e-4,
accum 8, fp16 + GradScaler) and the same 368 training windows. USE_HARD_NEG adds the 269 mined hard negatives
(set it to the result of the v1-vs-A5 budget test). EXTRA adds the shop robbery/burglary windows from
kaggle_jobs/build_v3_extra.py, decoded from the attached UCF-Crime videos (training split only).

Inputs : shoplift-a5 (frames/, windows.json, vlm_lora/), a5-mine output (mined.json, frames/),
         shoplift-v3 (extra.json), bypktt/ucf-crimes (videos)
Outputs: /kaggle/working/vlm_lora_v3/, results.json
"""

import glob
import json
import os
import subprocess
import sys
import time

HN_MIN, HN_PER_VIDEO, HN_MAX = 0.5, 3, 300
USE_HARD_NEG = True
EXTRA = True
SIZE = (384, 288)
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


def one(pattern):
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    if not hits:
        raise SystemExit(f"not found: {pattern}")
    return hits[0]


def main():
    _start_log()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.19.0", "peft==0.21.2"], check=True)
    # Kaggle ships torchao 0.10, which peft 0.21 rejects at import; we do not use torchao
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
    os.environ.update(TQDM_DISABLE="1", HF_HUB_DISABLE_PROGRESS_BARS="1")
    import numpy as np
    import torch
    from PIL import Image
    from peft import LoraConfig, PeftModel, get_peft_model
    from sklearn.metrics import average_precision_score, roc_auc_score
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    rng = np.random.RandomState(0)
    pack = os.path.dirname(one("windows.json"))
    windows = json.load(open(f"{pack}/windows.json"))
    mined_path = one("mined.json")
    mined_frames = os.path.join(os.path.dirname(mined_path), "frames")
    mined = json.load(open(mined_path))

    def pack_frames(set_name, r):
        return [Image.open(f"{pack}/frames/{set_name}/{r['idx']:04d}_{k}.jpg").convert("RGB") for k in range(r["n_frames"])]

    def load_set(name):
        return [(pack_frames(name, r), r["label"], r["clip"]) for r in windows[name]]

    train, test_ucf, test_kag = load_set("train"), load_set("test_ucf"), load_set("test_kaggle")

    # ---- hard negatives: top windows per training-normal video with p >= HN_MIN ----
    cands = []
    for name, v in mined.items():
        top = sorted([w for w in v["windows"] if w["p"] >= HN_MIN], key=lambda w: -w["p"])[:HN_PER_VIDEO]
        cands += [(w["p"], name, w) for w in top]
    cands.sort(key=lambda c: -c[0])
    hard = []
    for p, name, w in cands[:HN_MAX]:
        fr = [f"{mined_frames}/{name[:-4]}_{w['start']}_{k}.jpg" for k in range(w["n_frames"])]
        if all(os.path.exists(f) for f in fr):
            hard.append(([Image.open(f).convert("RGB") for f in fr], 0, name))
    if not USE_HARD_NEG:
        hard = []
    n_videos = len({h[2] for h in hard})

    # ---- extra positives: shop robberies/burglaries (UCF training split), 8 frames at 384x288 ----
    extra = []
    if EXTRA:
        import cv2
        vids = {"/".join(p.replace("\\", "/").split("/")[-3:]): p for p in glob.glob("/kaggle/input/**/Anomaly-Videos/*/*.mp4", recursive=True)}
        for w in json.load(open(one("shoplift-v3/extra.json"))):
            cap = cv2.VideoCapture(vids[w["video"]])
            fr = []
            for i in np.linspace(w["start"], w["end"], 8).astype(int):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
                ok, bgr = cap.read()
                if ok:
                    fr.append(Image.fromarray(cv2.cvtColor(cv2.resize(bgr, (384, 288), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)))
            cap.release()
            if len(fr) >= 4:
                extra.append((fr, 1, w["group"]))
        print(f"extra positives: {len(extra)} windows from {len({e[2] for e in extra})} robbery/burglary videos", flush=True)
    print(f"train: {len(train)} original + {len(hard)} hard negatives from {n_videos} training-normal videos "
          f"(candidates >= {HN_MIN}: {len(cands)})", flush=True)

    mid = "Qwen/Qwen3-VL-2B-Instruct"
    processor = AutoProcessor.from_pretrained(mid)
    tok = processor.tokenizer
    yes = sorted({tok.encode(t, add_special_tokens=False)[0] for t in ("Yes", "yes", " Yes")})
    no = sorted({tok.encode(t, add_special_tokens=False)[0] for t in ("No", "no", " No")})

    def inputs(frames):
        content = [{"type": "image"} for _ in frames] + [{"type": "text", "text": PROMPT.format(n=len(frames))}]
        text = processor.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True, tokenize=False)
        return processor(text=[text], images=frames, return_tensors="pt").to("cuda")

    def margin(model, frames):
        lg = model(**inputs(frames), logits_to_keep=1).logits[0, -1].float()
        lp = torch.log_softmax(lg, -1)
        return torch.logsumexp(lp[yes], 0) - torch.logsumexp(lp[no], 0)

    @torch.no_grad()
    def evaluate(model, data, name):
        model.eval()
        sc = []
        for fr, _, _ in data:
            with torch.autocast("cuda", dtype=torch.float16):
                sc.append(margin(model, fr).item())
        sc, y = np.array(sc), np.array([d[1] for d in data])
        pred = sc > 0
        r = {"n": len(y), "pos": int(y.sum()), "roc_auc": float(roc_auc_score(y, sc)),
             "pr_auc": float(average_precision_score(y, sc)),
             "recall_at_0": float(pred[y == 1].mean()), "false_alarm_at_0": float(pred[y == 0].mean()),
             "scores": sc.tolist()}
        print(f"{name}: ROC {r['roc_auc']:.3f} PR {r['pr_auc']:.3f} recall@0.5 {r['recall_at_0']:.2f} "
              f"FA@0.5 {r['false_alarm_at_0']:.2f}", flush=True)
        return r

    res = {"use_hard_neg": USE_HARD_NEG, "n_extra": len(extra), "hn_min": HN_MIN, "hn_per_video": HN_PER_VIDEO, "hn_max": HN_MAX, "n_hard": len(hard),
           "n_hard_videos": n_videos, "n_train": len(train) + len(hard) + len(extra)}

    # ---- old adapter, same GPU and numerics, for a like-for-like baseline ----
    base = Qwen3VLForConditionalGeneration.from_pretrained(mid, torch_dtype=torch.float16, device_map="cuda").eval()
    old = PeftModel.from_pretrained(base, os.path.dirname(one("vlm_lora/adapter_config.json"))).eval()
    res["old_ucf"] = evaluate(old, test_ucf, "old adapter  UCF test")
    res["old_kaggle"] = evaluate(old, test_kag, "old adapter  Kaggle test")
    del old, base
    torch.cuda.empty_cache()

    # ---- retrain from the base model ----
    model = Qwen3VLForConditionalGeneration.from_pretrained(mid, torch_dtype=torch.float16, device_map="cuda")
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                     target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)")
    model = get_peft_model(model, cfg)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda")
    data = train + hard + extra
    n_pos = sum(d[1] for d in data)
    pw = torch.tensor(max(1.0, (len(data) - n_pos) / max(1, n_pos)) ** 0.5, device="cuda")
    epochs, accum = 2, 8
    total, step, t0, run = epochs * len(data), 0, time.time(), []
    for ep in range(epochs):
        model.train()
        for i in rng.permutation(len(data)):
            fr, y, _ = data[i]
            with torch.autocast("cuda", dtype=torch.float16):
                m = margin(model, fr)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                m, torch.tensor(float(y), device="cuda"), pos_weight=pw)
            scaler.scale(loss / accum).backward()
            run.append(loss.item())
            step += 1
            if step % accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
            if step % 40 == 0:
                print(f"  ep{ep} {step}/{total} loss {np.mean(run[-40:]):.3f} {(time.time() - t0) / step:.1f}s/step", flush=True)
        res[f"new_ucf_ep{ep + 1}"] = evaluate(model, test_ucf, f"new ep{ep + 1}  UCF test")
        res[f"new_kaggle_ep{ep + 1}"] = evaluate(model, test_kag, f"new ep{ep + 1}  Kaggle test")
        json.dump(res, open(f"{WORK}/results.json", "w"), indent=1)
    model.save_pretrained(f"{WORK}/vlm_lora_v3")
    print("saved", f"{WORK}/vlm_lora_v3", flush=True)


if __name__ == "__main__":
    main()
