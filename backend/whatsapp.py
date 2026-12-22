"""Deliver review clips through a locally linked WhatsApp Web session."""

from __future__ import annotations

import json
import logging
import re
import subprocess
import threading
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlencode, urlsplit

from backend.config import Settings
from backend.engine import EventBus
from backend.store import AlertStore

WEB = "https://web.whatsapp.com/"
CHAT_LIST = "#pane-side"
QR = '[data-ref] canvas, canvas[aria-label*="QR"]'
log = logging.getLogger(__name__)


class WhatsAppChatError(Exception):
    pass


def normalize_recipient(value: str) -> str:
    number = re.sub(r"[\s()-]", "", value).removeprefix("+")
    if not re.fullmatch(r"[1-9][0-9]{7,14}", number):
        raise ValueError("Use a WhatsApp number with country code, such as +91 followed by the mobile number.")
    return number


def convert_clip(clip: Path, output: Path) -> None:
    from imageio_ffmpeg import get_ffmpeg_exe

    subprocess.run(
        [get_ffmpeg_exe(), "-nostdin", "-loglevel", "error", "-y", "-i", str(clip),
         "-map", "0:v:0", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-preset", "fast", "-movflags", "+faststart", "-an", str(output)],
        check=True, capture_output=True, timeout=30, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


class WhatsAppDelivery:
    """Sends alert clips in the background. Staff can switch delivery off and on; the choice survives restarts.

    While off, Chrome is closed, new alerts are stored as "skipped", and nothing queued is sent.
    """

    def __init__(self, cfg: Settings, store: AlertStore, bus: EventBus):
        self.cfg, self.store, self.bus = cfg, store, bus
        self.recipient = None
        self._status = {"state": "not_configured", "detail": None}
        self._stop = threading.Event()
        self._wake = threading.Event()  # a connection retry or an on/off change
        self._toggle_lock = threading.Lock()
        self._thread = None
        self._enabled_file = cfg.whatsapp_dir / "enabled.json"
        self._enabled = self._load_enabled()
        try:
            configured = cfg.whatsapp_recipient()
            if configured:
                self.recipient = normalize_recipient(configured)
        except (OSError, ValueError) as exc:
            self._status = {"state": "error", "detail": str(exc)}

    @property
    def enabled(self) -> bool:
        return self._enabled

    def status(self) -> dict:
        return {**self._status, "enabled": self._enabled,
                "recipient": f"+{self.recipient}" if self.recipient else None}

    def alert_fields(self) -> dict:
        """WhatsApp columns for a new alert row: queued while delivery is on, skipped while it is off."""
        if not self.recipient:
            return {}
        return {"whatsapp_to": self.recipient, "whatsapp_status": "queued" if self._enabled else "skipped"}

    def set_enabled(self, enabled: bool) -> dict:
        if not self.recipient:
            raise ValueError("Configure a WhatsApp recipient and restart the backend.")
        with self._toggle_lock:
            if enabled != self._enabled:
                self._save_enabled(enabled)
                self._enabled = enabled
            # Clips queued while delivery was off (or just before it went off) are stale: never send them later.
            for alert in self.store.skip_queued_whatsapp():
                self.bus.publish({"type": "alert_update", "alert": alert, "whatsapp_status": "skipped"})
        self._wake.set()
        if not enabled:
            self._set("off")
        return self.status()

    def start(self) -> None:
        if self.recipient:
            if not self._enabled:
                self.store.skip_queued_whatsapp()
            self._thread = threading.Thread(target=self._run, name="whatsapp-delivery", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread:
            self._thread.join(timeout=3)

    def request_connection(self) -> None:
        if self._enabled and self._status["state"] in ("link_required", "closed", "error"):
            self._wake.set()

    def _load_enabled(self) -> bool:
        try:
            return bool(json.loads(self._enabled_file.read_text(encoding="utf-8"))["enabled"])
        except FileNotFoundError:
            return True  # delivery is on once a recipient is configured, as before the switch existed
        except (OSError, ValueError, KeyError, TypeError):
            log.warning("Ignoring unreadable %s; WhatsApp delivery stays on", self._enabled_file)
            return True

    def _save_enabled(self, enabled: bool) -> None:
        self._enabled_file.parent.mkdir(parents=True, exist_ok=True)
        self._enabled_file.write_text(json.dumps({"enabled": enabled}), encoding="utf-8")

    def _set(self, state: str, detail: str | None = None) -> None:
        status = {"state": state, "detail": detail}
        if status != self._status:
            self._status = status
            self.bus.publish({"type": "whatsapp", "whatsapp": self.status()})

    def _run(self) -> None:
        while not self._stop.is_set():
            self._wake.clear()  # cleared before reading the switch, so a change made now still wakes the wait below
            if not self._enabled:
                self._set("off")
                self._wake.wait()
                continue
            show_qr = self._status["state"] == "link_required"
            self._set("pairing" if show_qr else "opening")
            try:
                outcome = self._browser_session(headless=not show_qr)
                if outcome in ("resume", "off"):
                    continue
                self._set(outcome)
            except ImportError:
                self._set("error", "Install the WhatsApp dependencies from requirements.txt.")
            except Exception:
                log.exception("WhatsApp Web session stopped")
                self._set("error", "Could not connect to WhatsApp Web in Chrome.")
            self._wake.wait()

    def _browser_session(self, *, headless: bool) -> str:
        from playwright.sync_api import sync_playwright

        with sync_playwright() as playwright:
            context = playwright.chromium.launch_persistent_context(
                self.cfg.whatsapp_dir / "chrome-profile", channel="chrome", headless=headless,
                locale="en-US", no_viewport=True,
            )
            try:
                if headless:
                    self.store.recover_whatsapp()
                page = context.pages[0] if context.pages else context.new_page()
                page.set_default_timeout(15_000)
                page.goto(WEB, wait_until="domcontentloaded")
                deadline = time.monotonic() + 60
                while not self._stop.is_set() and self._enabled and not page.is_closed():
                    if page.locator(CHAT_LIST).is_visible():
                        if not headless:
                            return "resume"
                        self._set("linked")
                        alert = self.store.next_whatsapp_alert(self.recipient)
                        if alert:
                            self._deliver(page, alert)
                        deadline = time.monotonic() + 60
                    elif headless:
                        if page.locator(QR).first.is_visible():
                            return "link_required"
                        if time.monotonic() >= deadline:
                            return "closed"
                        self._set("opening")
                    self._stop.wait(1)
            finally:
                context.close()
        if not self._enabled:
            return "off"
        return "closed" if headless else "link_required"

    def _progress(self, alert_id: int, before: str, after: str, error: str | None = None) -> bool:
        alert = self.store.whatsapp_progress(alert_id, before, after, error)
        if alert:
            self.bus.publish({"type": "alert_update", "alert": alert, "whatsapp_status": after})
        return alert is not None

    def _deliver(self, page, alert: dict) -> None:
        alert_id = alert["id"]
        step = "queued"
        failure = "Could not prepare the review clip for WhatsApp."
        try:
            source = (self.cfg.alerts_dir / alert["clip"]).resolve()
            if source.parent != self.cfg.alerts_dir.resolve() or not source.is_file():
                raise ValueError("Missing review clip")
            with TemporaryDirectory(prefix="shoplift-whatsapp-") as temp:
                video = Path(temp) / f"review-alert-{alert_id}.mp4"
                convert_clip(source, video)
                failure = "WhatsApp Web could not open the recipient's chat or attach the video."
                caption = f"Shoplifting alert #{alert_id} · Review requested"
                send = self._prepare_message(page, video, caption)
                # Switching delivery off skips this alert in the store, so the queued -> sending step then fails.
                if self._stop.is_set() or not self._enabled or not self._progress(alert_id, "queued", "sending"):
                    return
                step = "sending"
                send.click()
                self._confirm_sent(page, alert_id)
                self._progress(alert_id, "sending", "sent")
        except Exception as exc:
            log.exception("WhatsApp delivery failed for alert %s", alert_id)
            if step == "sending":
                self._progress(alert_id, "sending", "uncertain", "Check the WhatsApp chat for this clip.")
            elif page.is_closed() or page.locator(QR).first.is_visible():
                return  # A signed-out session can resume the queued alert after pairing.
            elif not self._stop.is_set():
                self._progress(alert_id, "queued", "failed", str(exc) if isinstance(exc, WhatsAppChatError) else failure)

    def _prepare_message(self, page, video: Path, caption: str):
        link = f"{WEB}send?{urlencode({'phone': self.recipient})}"
        page.goto(link, wait_until="domcontentloaded")
        current = urlsplit(page.url)
        if (current.scheme, current.netloc) != ("https", "web.whatsapp.com"):
            raise WhatsAppChatError("The recipient link did not open on WhatsApp Web.")
        attach = page.get_by_role("button", name="Attach", exact=True).or_(
            page.locator('footer [title="Attach"], footer [data-icon="plus-rounded"], [data-testid="clip"]')
        ).filter(visible=True)
        unavailable = page.get_by_text(re.compile(r"phone number shared via url is invalid|not on whatsapp", re.I))
        attach.or_(unavailable).first.wait_for(timeout=25_000)
        if unavailable.first.is_visible():
            raise WhatsAppChatError("WhatsApp did not find an account at the configured number.")
        attach.first.click()
        media_input = page.locator('input[type="file"][accept*="video" i]')
        if media_input.count():
            media_input.first.set_input_files(video)
        else:
            media_label = re.compile(r"^photos\s*(?:&|and)\s*videos$", re.I)
            media_menu = page.get_by_role("menuitem", name=media_label).or_(page.get_by_text(media_label)).first
            with page.expect_file_chooser() as chooser:
                media_menu.press("Enter")
            chooser.value.set_files(video)
        preview = page.locator(
            '#app [contenteditable="true"][aria-label*="caption" i], '
            '#app [contenteditable="true"][aria-placeholder*="caption" i], '
            '#app [contenteditable="true"][aria-label="Type a message"]:not(#main footer *)'
        ).filter(visible=True)
        preview.fill(caption)
        send_label = re.compile(r"^send\b", re.I)
        send = page.get_by_role("button", name=send_label).or_(
            page.locator('button[title^="Send" i], [role="button"][data-testid*="send" i]')
        ).filter(visible=True)
        send.click(trial=True)
        return send

    @staticmethod
    def _confirm_sent(page, alert_id: int) -> None:
        page.wait_for_function(
            r"""alertId => {
                const caption = new RegExp(`Shoplifting alert.{0,4}#${alertId}\\b`);
                const messages = document.querySelectorAll('#main [data-id], #main .message-out');
                return Array.from(messages).some(message => {
                    if (!caption.test(message.innerText) ||
                        !message.querySelector('video, [aria-label*="video" i], [data-testid*="video" i]')) return false;
                    const indicators = message.querySelectorAll('svg title, [aria-label], [title], [data-icon], [data-testid]');
                    return Array.from(indicators).some(node => {
                        const values = ['aria-label', 'title', 'data-icon', 'data-testid'].map(name => node.getAttribute(name));
                        if (node.localName === 'title') values.push(node.textContent);
                        return values.some(value => value && /^(sent|delivered|read|msg-check|msg-dblcheck|msg-dblcheck-ack|wds-ic-status-checkmarks?)$/i.test(value.trim()));
                    });
                });
            }""",
            arg=alert_id, polling=500, timeout=30_000,
        )
