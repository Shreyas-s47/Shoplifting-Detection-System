import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  BarChart3, Bell, BellOff, Camera, Command, Download, Keyboard, ListChecks, Moon, MonitorPlay, Play,
  Settings as Cog, ShieldAlert, Square, Sun,
} from "lucide-react";
import CommandPalette from "./components/CommandPalette";
import Toasts from "./components/Toasts";
import Monitor from "./pages/Monitor";
import Review from "./pages/Review";
import Insights from "./pages/Insights";
import Settings from "./pages/Settings";
import { api, go, useEvents, usePref, useRoute } from "./api";
import { beep, desktopNotify } from "./notify";

const NAV = [
  { page: "monitor", label: "Monitor", icon: MonitorPlay },
  { page: "review", label: "Review", icon: ListChecks },
  { page: "insights", label: "Insights", icon: BarChart3 },
  { page: "settings", label: "Settings", icon: Cog },
];
const EMPTY_STATS = { pending: 0, theft: 0, false_alarm: 0, total: 0 };
const STATUS_WORD = { theft: "confirmed as theft", false_alarm: "marked false alarm", pending: "sent back to review" };
const PAGE_META = {
  monitor: { label: "Live operations", detail: "Real-time A5 review signals from the selected camera source" },
  review: { label: "Review queue", detail: "Inspect evidence and record the staff decision for every alert" },
  insights: { label: "Operational insights", detail: "Track alert outcomes, review activity and system behaviour" },
  settings: { label: "System settings", detail: "Configure the review workflow and local notification preferences" },
};

export default function App() {
  const route = useRoute();
  const [status, setStatus] = useState(null);
  const [settings, setSettings] = useState(null);
  const [stats, setStats] = useState(EMPTY_STATS);
  const [alerts, setAlerts] = useState([]);
  const [points, setPoints] = useState([]);
  const [streamKey, setStreamKey] = useState(0);
  const [toasts, setToasts] = useState([]);
  const [activity, setActivity] = useState([]);
  const [flash, setFlash] = useState(false);
  const [palette, setPalette] = useState(false);
  const [demos, setDemos] = useState([]);
  // first visit follows the OS theme; a choice made in the app is remembered
  const [theme, setTheme] = usePref("theme", window.matchMedia?.("(prefers-color-scheme: light)").matches ? "light" : "dark");
  const [sound, setSound] = usePref("sound", true);
  const [desktop, setDesktop] = usePref("desktop", false);
  const prefs = useRef({ sound, desktop });
  prefs.current = { sound, desktop };
  const known = useRef({}); // last seen review status per alert, to log decisions once

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    document.querySelector('meta[name="theme-color"]')?.setAttribute("content", theme === "dark" ? "#070a12" : "#eef2f8");
  }, [theme]);

  const toast = useCallback((t) => {
    const id = Math.random().toString(36).slice(2);
    const ms = t.ms ?? 5000;
    setToasts((list) => [...list.slice(-3), { id, ...t, ms }]);
    setTimeout(() => setToasts((list) => list.filter((x) => x.id !== id)), ms);
  }, []);
  const dismiss = (id) => setToasts((list) => list.filter((x) => x.id !== id));
  const fail = useCallback((e) => toast({ kind: "error", title: "Something went wrong", body: String(e.message || e) }), [toast]);
  const log = (kind, text) => setActivity((list) => [{ id: Math.random().toString(36).slice(2), t: Date.now() / 1000, kind, text }, ...list].slice(0, 40));

  const refreshStats = () => api.status().then((d) => { setStats(d.stats); setSettings(d.settings); }).catch(() => {});

  useEffect(() => {
    api.status().then((d) => { setStatus(d.status); setSettings(d.settings); setStats(d.stats); }).catch(() => {});
    api.alerts().then((list) => { setAlerts(list); list.forEach((a) => { known.current[a.id] = a.status; }); }).catch(() => {});
    api.scores().then((s) => setPoints(s.map(({ t, p }) => ({ t, p })))).catch(() => {});
    api.demos().then(setDemos).catch(() => {});
  }, []);

  const connected = useEvents((ev) => {
    if (ev.type === "status") {
      setStatus((prev) => {
        if (ev.status.running && (!prev || !prev.running || prev.source !== ev.status.source)) {
          setPoints([]);
          setStreamKey((k) => k + 1);
          log("run", `Started ${ev.status.source}`);
        } else if (prev?.running && !ev.status.running) {
          log("stop", `Stopped ${prev.source}`);
        }
        return ev.status;
      });
    } else if (ev.type === "score") {
      setPoints((p) => [...p.slice(-400), { t: ev.t, p: ev.p }]);
    } else if (ev.type === "alert" || ev.type === "alert_update") {
      const a = ev.alert;
      setAlerts((list) => {
        const i = list.findIndex((x) => x.id === a.id);
        if (i < 0) return [a, ...list];
        const next = list.slice();
        next[i] = a;
        return next;
      });
      refreshStats();
      if (ev.type === "alert") {
        known.current[a.id] = a.status;
        log("alert", `Alert #${a.id} · P(theft) ${a.score.toFixed(2)} · ${a.source} at ${Math.round(a.video_time)} s`);
        setFlash(true);
        setTimeout(() => setFlash(false), 4000);
        if (prefs.current.sound) beep();
        if (prefs.current.desktop && document.hidden) desktopNotify(a, () => go("review", a.id));
        toast({ kind: "alert", title: "New review alert", ms: 8000,
                body: `${a.source} at ${Math.round(a.video_time)} s · P(theft) ${a.score.toFixed(2)}`,
                action: { label: "Review", run: () => go("review", a.id) } });
      } else if (known.current[a.id] !== undefined && known.current[a.id] !== a.status) {
        known.current[a.id] = a.status;
        log(a.status === "theft" ? "theft" : a.status === "false_alarm" ? "false" : "undo", `Alert #${a.id} ${STATUS_WORD[a.status]}`);
      }
    } else if (ev.type === "cleared") {
      setAlerts([]);
      setStats(EMPTY_STATS);
      known.current = {};
      log("stop", "All alerts deleted");
    }
  });

  // Ctrl/Cmd+K (or "/") opens the command palette from anywhere
  useEffect(() => {
    const onKey = (e) => {
      const typing = e.target.closest?.("input, textarea, select");
      if ((e.key.toLowerCase() === "k" && (e.ctrlKey || e.metaKey)) || (e.key === "/" && !typing)) {
        e.preventDefault();
        setPalette((o) => !o);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const firstPending = alerts.find((a) => a.status === "pending");
  const actions = useMemo(() => [
    ...NAV.map((n) => ({ id: `go-${n.page}`, group: "Go to", label: n.label, icon: n.icon, run: () => go(n.page) })),
    ...(firstPending ? [{ id: "next", group: "Go to", label: "Next alert to review", hint: `#${firstPending.id}`, icon: ListChecks,
                          keywords: "pending queue", run: () => go("review", firstPending.id) }] : []),
    ...demos.map((d, i) => ({ id: `demo-${i}`, group: "Run", label: `Start demo: ${d.label}`, icon: Play, keywords: `video ${d.expected}`,
                              run: () => { go("monitor"); api.start({ kind: "file", path: d.path }).catch(fail); } })),
    { id: "webcam", group: "Run", label: "Start webcam", icon: Camera, keywords: "camera live",
      run: () => { go("monitor"); api.start({ kind: "webcam", index: 0 }).catch(fail); } },
    ...(status?.running ? [{ id: "stop", group: "Run", label: "Stop camera", icon: Square, run: () => api.stop().catch(fail) }] : []),
    { id: "theme", group: "Preferences", label: `Switch to ${theme === "dark" ? "light" : "dark"} theme`, icon: theme === "dark" ? Sun : Moon,
      keywords: "appearance mode", run: () => setTheme(theme === "dark" ? "light" : "dark") },
    { id: "sound", group: "Preferences", label: sound ? "Mute alert sound" : "Turn alert sound on", icon: sound ? BellOff : Bell,
      run: () => setSound(!sound) },
    { id: "csv", group: "Data", label: "Export incident log (CSV)", icon: Download, keywords: "download report",
      run: () => { window.location.href = api.csvUrl; } },
    { id: "keys", group: "Help", label: "Keyboard shortcuts", icon: Keyboard, hint: "on Review: ?", run: () => go("review") },
  ], [demos, firstPending?.id, status?.running, theme, sound]);

  const page = NAV.some((n) => n.page === route.page) ? route.page : "monitor";
  const running = status?.running;
  const pageMeta = PAGE_META[page];
  const modelLabel = status?.model?.includes("mock") ? "Mock verifier" : "A5 review model";
  const shared = { status, settings, setSettings, stats, alerts, points, streamKey, toast, fail, activity, flash };

  return (
    <div className="shell">
      <a className="skip" href="#main">Skip to content</a>
      <aside className="sidebar" aria-label="Main navigation">
        <div className="brand">
          <span className="brand-mark" aria-hidden><ShieldAlert size={20} /></span>
          <div>
            <div className="brand-name">Shoplift Review</div>
            <div className="brand-sub">AI flags · staff decide</div>
          </div>
        </div>
        <button className="cmd-btn" onClick={() => setPalette(true)}>
          <Command size={15} aria-hidden /> <span>Search or run…</span> <kbd>Ctrl K</kbd>
        </button>
        <nav>
          {NAV.map(({ page: p, label, icon: Icon }) => (
            <a key={p} href={`#/${p}`} className={`nav-item ${page === p ? "on" : ""}`} aria-current={page === p ? "page" : undefined}>
              <Icon size={18} aria-hidden />
              <span>{label}</span>
              {p === "review" && stats.pending > 0 && <span className="badge" aria-label={`${stats.pending} to review`}>{stats.pending}</span>}
            </a>
          ))}
        </nav>
        <div className="sidebar-foot">
          <div className="model-line">
            <span className={`dot ${connected ? "ok" : ""}`} aria-hidden />
            {connected ? "Connected" : "Reconnecting…"}
          </div>
          <div className="muted tiny">{status?.model ?? "loading model…"}</div>
        </div>
      </aside>

      <div className="main">
        <header className="topbar">
          <div className="topbar-title">
            <span className="eyebrow">Shoplift review console</span>
            <h1 className="page-title">{pageMeta.label}</h1>
            <p className="page-subtitle">{pageMeta.detail}</p>
          </div>
          <div className="topbar-right">
            <span className={"system-pill " + (connected ? "ok" : "")}>
              <span className="dot" aria-hidden />
              {connected ? "API online" : "Reconnecting"}
            </span>
            <span className="model-pill">{modelLabel}</span>
            <span className={`live-pill ${running ? "on" : ""}`}>
              <span className="pulse" aria-hidden />
              {running ? `LIVE · ${status.source}` : "Idle"}
            </span>
            <button className="icon-btn mobile-only" onClick={() => setPalette(true)} aria-label="Open command palette"><Command size={18} /></button>
            <button className="icon-btn" onClick={() => setSound(!sound)} aria-pressed={sound}
                    aria-label={sound ? "Mute alert sound" : "Turn alert sound on"} title={sound ? "Alert sound on" : "Alert sound off"}>
              {sound ? <Bell size={18} /> : <BellOff size={18} />}
            </button>
            <button className="icon-btn" onClick={() => setTheme(theme === "dark" ? "light" : "dark")}
                    aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} theme`} title="Theme">
              {theme === "dark" ? <Sun size={18} /> : <Moon size={18} />}
            </button>
          </div>
        </header>
        {status?.error && <div className="banner warn" role="status">{status.error}</div>}

        <main id="main" className="content" tabIndex={-1}>
          <div key={page} className="page">
            {page === "monitor" && <Monitor {...shared} />}
            {page === "review" && <Review {...shared} selectedId={route.id} />}
            {page === "insights" && <Insights {...shared} />}
            {page === "settings" && (
              <Settings {...shared} theme={theme} setTheme={setTheme} sound={sound} setSound={setSound}
                        desktop={desktop} setDesktop={setDesktop} />
            )}
          </div>
        </main>
        <footer className="foot muted tiny">
          Alerts are suggestions for human review, never proof of theft. No face recognition is used.
        </footer>
      </div>

      <nav className="bottom-nav" aria-label="Main navigation">
        {NAV.map(({ page: p, label, icon: Icon }) => (
          <a key={p} href={`#/${p}`} className={page === p ? "on" : ""} aria-current={page === p ? "page" : undefined}>
            <span className="bn-icon"><Icon size={20} aria-hidden />{p === "review" && stats.pending > 0 && <span className="badge">{stats.pending}</span>}</span>
            <span>{label}</span>
          </a>
        ))}
      </nav>

      <CommandPalette open={palette} onClose={() => setPalette(false)} actions={actions} />
      <Toasts toasts={toasts} dismiss={dismiss} />
    </div>
  );
}
