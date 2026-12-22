import { useEffect, useRef, useState } from "react";

async function call(method, url, body) {
  const res = await fetch(url, {
    method,
    headers: body ? { "Content-Type": "application/json" } : undefined,
    body: body ? JSON.stringify(body) : undefined,
  });
  if (!res.ok) {
    let msg = await res.text();
    try { msg = JSON.parse(msg).detail || msg; } catch { /* plain text */ }
    throw new Error(msg);
  }
  return res.json();
}

export const api = {
  status: () => call("GET", "/api/status"),
  videos: () => call("GET", "/api/videos"),
  demos: () => call("GET", "/api/demos"),
  alerts: () => call("GET", "/api/alerts"),
  scores: () => call("GET", "/api/scores"),
  start: (body) => call("POST", "/api/start", body),
  stop: () => call("POST", "/api/stop"),
  review: (id, status) => call("POST", `/api/alerts/${id}/review`, { status }),
  note: (id, note) => call("POST", `/api/alerts/${id}/note`, { note }),
  clearAlerts: () => call("DELETE", "/api/alerts"),
  patchSettings: (body) => call("PATCH", "/api/settings", body),
  whatsappStatus: () => call("GET", "/api/whatsapp"),
  setWhatsApp: (enabled) => call("PATCH", "/api/whatsapp", { enabled }),
  openWhatsApp: () => call("POST", "/api/whatsapp/open"),
  upload: async (file) => {
    const fd = new FormData();
    fd.append("file", file);
    const res = await fetch("/api/upload", { method: "POST", body: fd });
    if (!res.ok) throw new Error(await res.text());
    return res.json();
  },
  csvUrl: "/api/alerts.csv",
};

/** WebSocket event stream with automatic reconnect. Calls onEvent(event) for every message. */
export function useEvents(onEvent) {
  const [connected, setConnected] = useState(false);
  const handler = useRef(onEvent);
  handler.current = onEvent;

  useEffect(() => {
    let ws;
    let closed = false;
    let retry;
    const connect = () => {
      const proto = location.protocol === "https:" ? "wss" : "ws";
      ws = new WebSocket(`${proto}://${location.host}/ws`);
      ws.onopen = () => setConnected(true);
      ws.onmessage = (m) => handler.current(JSON.parse(m.data));
      ws.onclose = () => {
        setConnected(false);
        if (!closed) retry = setTimeout(connect, 1500);
      };
    };
    connect();
    return () => {
      closed = true;
      clearTimeout(retry);
      ws && ws.close();
    };
  }, []);
  return connected;
}

/** Hash routing: "#/review/12" -> { page: "review", id: "12" }. Deep links and the back button work. */
export function useRoute() {
  const parse = () => {
    const [, page = "monitor", id = null] = location.hash.replace(/^#/, "").split("/");
    return { page, id };
  };
  const [route, setRoute] = useState(parse);
  useEffect(() => {
    const on = () => setRoute(parse());
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  return route;
}

export const go = (page, id) => { location.hash = id != null ? `/${page}/${id}` : `/${page}`; };

export const fmtTime = (s) => {
  if (s == null) return "--";
  const m = Math.floor(s / 60);
  return `${m}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
};

export const fmtClock = (unix) =>
  new Date(unix * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });

export const fmtAgo = (unix) => {
  const s = Math.max(0, Date.now() / 1000 - unix);
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)} min ago`;
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`;
  return new Date(unix * 1000).toLocaleDateString();
};

export const fmtDuration = (s) => {
  if (s == null || !isFinite(s)) return "--";
  if (s < 60) return `${Math.round(s)} s`;
  if (s < 3600) return `${Math.round(s / 60)} min`;
  return `${(s / 3600).toFixed(1)} h`;
};

/** Small persisted preferences (theme, sound, notifications). Storage can be unavailable: fall back to defaults. */
export function usePref(key, initial) {
  const [value, setValue] = useState(() => {
    try {
      const v = localStorage.getItem(`shoplift.${key}`);
      return v == null ? initial : JSON.parse(v);
    } catch { return initial; }
  });
  useEffect(() => {
    try { localStorage.setItem(`shoplift.${key}`, JSON.stringify(value)); } catch { /* not persisted */ }
  }, [key, value]);
  return [value, setValue];
}

const reducedMotion = () => typeof window !== "undefined" && window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;

/** Animate a number from its previous value to `target` (ease-out, ~0.7 s); instant with reduced motion. */
export function useCountUp(target, ms = 700) {
  const [shown, setShown] = useState(target);
  const from = useRef(target);
  useEffect(() => {
    if (typeof target !== "number" || reducedMotion()) { setShown(target); from.current = target; return undefined; }
    const start = performance.now(), a = typeof from.current === "number" ? from.current : 0;
    let raf;
    const step = (now) => {
      const k = Math.min(1, (now - start) / ms);
      const eased = 1 - (1 - k) ** 3;
      setShown(a + (target - a) * eased);
      if (k < 1) raf = requestAnimationFrame(step); else from.current = target;
    };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [target, ms]);
  return shown;
}
