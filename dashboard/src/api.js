import { useEffect, useRef, useState } from "react";

async function call(method, url, body) {
  const res = await fetch(url, {
    method,
    headers: body ? { "Content-Type": "application/json" } : undefined,
    body: body ? JSON.stringify(body) : undefined,
  });
  if (!res.ok) {
    const msg = await res.text();
    throw new Error(`${res.status}: ${msg}`);
  }
  return res.json();
}

export const api = {
  status: () => call("GET", "/api/status"),
  videos: () => call("GET", "/api/videos"),
  alerts: () => call("GET", "/api/alerts"),
  scores: () => call("GET", "/api/scores"),
  start: (body) => call("POST", "/api/start", body),
  stop: () => call("POST", "/api/stop"),
  review: (id, status) => call("POST", `/api/alerts/${id}/review`, { status }),
  clearAlerts: () => call("DELETE", "/api/alerts"),
  patchSettings: (body) => call("PATCH", "/api/settings", body),
  upload: async (file) => {
    const fd = new FormData();
    fd.append("file", file);
    const res = await fetch("/api/upload", { method: "POST", body: fd });
    if (!res.ok) throw new Error(await res.text());
    return res.json();
  },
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

export const fmtTime = (s) => {
  if (s == null) return "--";
  const m = Math.floor(s / 60);
  return `${m}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
};

export const fmtClock = (unix) =>
  new Date(unix * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
