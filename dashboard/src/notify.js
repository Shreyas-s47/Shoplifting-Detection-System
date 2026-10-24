// Alert sound (Web Audio, no file needed) and desktop notifications for new alerts.

let ctx;

export function beep() {
  try {
    ctx = ctx || new (window.AudioContext || window.webkitAudioContext)();
    const t = ctx.currentTime;
    [0, 0.18].forEach((dt) => {
      const o = ctx.createOscillator();
      const g = ctx.createGain();
      o.type = "sine";
      o.frequency.value = 880;
      g.gain.setValueAtTime(0.0001, t + dt);
      g.gain.exponentialRampToValueAtTime(0.25, t + dt + 0.02);
      g.gain.exponentialRampToValueAtTime(0.0001, t + dt + 0.15);
      o.connect(g).connect(ctx.destination);
      o.start(t + dt);
      o.stop(t + dt + 0.16);
    });
  } catch { /* audio blocked until the user interacts with the page */ }
}

export const notifySupported = () => typeof window !== "undefined" && "Notification" in window;

export async function askNotifyPermission() {
  if (!notifySupported()) return "unsupported";
  if (Notification.permission === "default") return Notification.requestPermission();
  return Notification.permission;
}

export function desktopNotify(alert, onClick) {
  if (!notifySupported() || Notification.permission !== "granted") return;
  const n = new Notification("Review alert: possible shoplifting", {
    body: `${alert.source} at ${Math.round(alert.video_time)} s, P(theft) ${alert.score.toFixed(2)}`,
    tag: `alert-${alert.id}`,
    icon: `/media/${alert.thumb}`,
  });
  n.onclick = () => { window.focus(); onClick(); n.close(); };
}
