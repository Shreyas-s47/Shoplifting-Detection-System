"""Runtime settings for the live system. Override with environment variables (SHOP_*)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env(name: str, default):
    v = os.environ.get(f"SHOP_{name}")
    if v is None:
        return default
    return type(default)(v) if not isinstance(default, bool) else v.lower() in ("1", "true", "yes")


@dataclass
class Settings:
    # verifier: "mock" (no GPU, for UI work), "2b" (fine-tuned Qwen3-VL-2B), "cascade" (2B + 4B veto, both 4-bit)
    model: str = field(default_factory=lambda: _env("MODEL", "2b"))
    adapter: str = field(default_factory=lambda: _env("ADAPTER", "artifacts/models/vlm_lora_hn"))  # A5: won the 2026-10-25 budget test
    # alert policy: with the A5 adapter, 0.30 kept held-out UCF normal footage at ~1.9 false alarms/hour (48% of thefts)
    threshold: float = field(default_factory=lambda: _env("THRESHOLD", 0.3))
    veto_min: float = field(default_factory=lambda: _env("VETO_MIN", 0.1))
    cooldown_s: float = field(default_factory=lambda: _env("COOLDOWN_S", 10.0))
    # windows: same as the evaluated pipeline (5 s windows every 2.5 s, 8 frames at 384x288)
    window_s: float = 5.0
    stride_s: float = 2.5
    n_frames: int = 8
    frame_size: tuple[int, int] = (384, 288)
    preview_width: int = 640
    explain: bool = field(default_factory=lambda: _env("EXPLAIN", True))
    require_person: bool = field(default_factory=lambda: _env("REQUIRE_PERSON", True))
    pose_model: str = "yolov8n-pose.pt"
    item_model: str = field(default_factory=lambda: _env("ITEM_MODEL", "yolov8n.pt"))
    # storage
    alerts_dir: Path = Path("artifacts/alerts")
    uploads_dir: Path = Path("artifacts/uploads")
    db_path: Path = Path("artifacts/alerts/alerts.db")
    whatsapp_dir: Path = Path("artifacts/whatsapp")
    # quick picks on the Monitor page (label, path, expected): checked with the 2B model
    demo_videos: tuple[tuple[str, str, str], ...] = (
        ("Real CCTV: theft", "data/external/ucf_shoplifting/Shoplifting005_x264.mp4", "theft"),
        ("Real CCTV: normal shopping", "data/external/ucf_normal/Normal_Videos_758_x264.mp4", "normal"),
        ("Staged: theft", "data/shoplifting/shoplifting-4.mp4", "theft"),
        ("Staged: normal", "data/normal/normal-12.mp4", "normal"),
    )
    video_dirs: tuple[str, ...] = ("data/external/ucf_shoplifting", "data/shoplifting", "data/normal",
                                   "data/external/ucf_normal", "artifacts/uploads")

    def whatsapp_recipient(self) -> str | None:
        value = os.getenv("SHOP_WHATSAPP_TO")
        local = self.whatsapp_dir / "recipient.txt"
        if value is None and local.is_file():
            value = local.read_text(encoding="utf-8")
        return (value or "").strip() or None


settings = Settings()
