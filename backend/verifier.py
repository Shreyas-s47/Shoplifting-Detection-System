"""Swappable verifiers: a window of frames in, P(theft) (+ optional veto score, reason) out.

To plug in a better model later, add a class with the same three methods and register it in
`make_verifier`. Nothing else in the backend or dashboard needs to change.
"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
from PIL import Image

from backend.config import Settings

EXPLAIN_PROMPT = ("These {n} frames, in time order, come from a store CCTV camera. In one short sentence, describe "
                  "what the most active person does with their hands and any product (for example: picks up an item, "
                  "puts it in a bag or pocket, puts it back, pays). Do not guess identity.")


class Verifier:
    name = "base"
    has_veto = False

    def score(self, frames: list[Image.Image]) -> dict:
        """Return {"p": P(theft) in [0, 1], "veto": second-opinion P(theft) or None}."""
        raise NotImplementedError

    def explain(self, frames: list[Image.Image]) -> str:
        return ""


class MockVerifier(Verifier):
    """No GPU: scores motion between frames. Only for developing and testing the UI."""

    name = "mock (motion, not a real detector)"

    def score(self, frames):
        a = [np.asarray(f.convert("L").resize((96, 72)), dtype=np.float32) for f in frames]
        motion = float(np.mean([np.abs(a[i + 1] - a[i]).mean() for i in range(len(a) - 1)])) if len(a) > 1 else 0.0
        return {"p": float(np.clip(motion / 25.0, 0, 1)), "veto": None}

    def explain(self, frames):
        return "mock verifier: high motion in the scene (no real model loaded)"


class VLMVerifier(Verifier):
    """Fine-tuned Qwen3-VL-2B (LoRA), optionally with a zero-shot Qwen3-VL-4B veto."""

    def __init__(self, cfg: Settings, cascade: bool = False):
        import torch
        from peft import PeftModel

        from vlm.finetune import inputs_for, margin
        from vlm.zero_shot import PROMPTS, load_model

        self._torch, self._inputs_for, self._margin, self._prompt = torch, inputs_for, margin, PROMPTS["stages"]
        quant = "4bit" if cascade else "fp16"  # 2B fp16 + 4B 4-bit do not fit in 6 GB together
        self.processor, base, self.yes, self.no = load_model("Qwen/Qwen3-VL-2B-Instruct", quant)
        self.model = PeftModel.from_pretrained(base, cfg.adapter).eval()
        self.veto_model = None
        if cascade:
            self.veto_processor, self.veto_model, self.veto_yes, self.veto_no = load_model("Qwen/Qwen3-VL-4B-Instruct", "4bit")
        self.has_veto = cascade
        tag = {"vlm_lora": "v1", "vlm_lora_hn": "A5"}.get(Path(cfg.adapter).name, Path(cfg.adapter).name)
        self.name = f"Qwen3-VL-2B {tag} (4-bit) + 4B veto" if cascade else f"Qwen3-VL-2B {tag} LoRA"
        self._lock = threading.Lock()  # one GPU call at a time

    def _p(self, processor, model, yes, no, frames) -> float:
        torch = self._torch
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            m = self._margin(model, self._inputs_for(processor, frames, self._prompt, "cuda"), yes, no).item()
        return float(1 / (1 + np.exp(-m)))

    def score(self, frames):
        with self._lock:
            p = self._p(self.processor, self.model, self.yes, self.no, frames)
            veto = None
            if self.veto_model is not None:
                # the 4B sees larger frames, as in the A3 evaluation
                big = [f.resize((448, 336)) for f in frames]
                veto = self._p(self.veto_processor, self.veto_model, self.veto_yes, self.veto_no, big)
        return {"p": p, "veto": veto}

    def explain(self, frames):
        torch = self._torch
        with self._lock, torch.no_grad(), self.model.disable_adapter():
            content = [{"type": "image"} for _ in frames] + [{"type": "text", "text": EXPLAIN_PROMPT.format(n=len(frames))}]
            text = self.processor.apply_chat_template([{"role": "user", "content": content}],
                                                      add_generation_prompt=True, tokenize=False)
            inp = self.processor(text=[text], images=frames, return_tensors="pt").to("cuda")
            out = self.model.generate(**inp, max_new_tokens=48, do_sample=False)
            return self.processor.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()


def make_verifier(cfg: Settings) -> Verifier:
    if cfg.model == "mock":
        return MockVerifier()
    if cfg.model in ("2b", "cascade"):
        return VLMVerifier(cfg, cascade=cfg.model == "cascade")
    raise ValueError(f"unknown model {cfg.model!r} (use mock, 2b or cascade)")
