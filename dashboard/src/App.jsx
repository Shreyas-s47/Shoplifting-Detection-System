import { useCallback, useEffect, useRef, useState } from "react";
import { BarChart3, Bell, BellOff, ListChecks, Moon, MonitorPlay, Settings as Cog, ShieldAlert, Sun } from "lucide-react";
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

export default function App() {
  const route = useRoute();
  const [status, setStatus] = useState(null);
  const [settings, setSettings] = useState(null);
  const [stats, setStats] = useState(EMPTY_STATS);
  const [alerts, setAlerts] = useState([]);
  const [points, setPoints] = useState([]);
  const [streamKey, setStreamKey] = useState(0);
  const [toasts, setToasts] = useState([]);
  // first visit follows the OS theme; a choice made in the app is remembered
  const [theme, setTheme] = usePref("theme", window.matchMedia?.("(prefers-color-scheme: light)").matches ? "light" : "dark");
  const [sound, setSound] = usePref("sound", true);
  const [desktop, setDesktop] = usePref("desktop", false);
  const prefs = useRef({ sound, desktop });
  prefs.current = { sound, desktop };

  useEffect(() => { document.documentElement.dataset.theme = theme; }, [theme]);

  const toast = useCallback((t) => {
    const id = Math.random().toString(36).slice(2);
    setToasts((list) => [...list.slice(-3), { id, ...t }]);
    setTimeout(() => setToasts((list) => list.filter((x) => x.id !== id)), t.ms ?? 5000);
  }, []);
  const dismiss = (id) => setToasts((list) => list.filter((x) => x.id !== id));
  const fail = useCallback((e) => toast({ kind: "error", title: "Something went wrong", body: String(e.message || e) }), [toast]);

  const refreshStats = () => api.status().then((d) => { setStats(d.stats); setSettings(d.settings); }).catch(() => {});

  useEffect(() => {
    api.status().then((d) => { setStatus(d.status); setSettings(d.settings); setStats(d.stats); }).catch(() => {});
    api.alerts().then(setAlerts).catch(() => {});
    api.scores().then((s) => setPoints(s.map(({ t, p }) => ({ t, p })))).catch(() => {});
  }, []);

  const connected = useEvents((ev) => {
    if (ev.type === "status") {
      setStatus((prev) => {
        if (ev.status.running && (!prev || !prev.running || prev.source !== ev.status.source)) {
          setPoints([]);
          setStreamKey((k) => k + 1);
        }
        return ev.status;
      });
    } else if (ev.type === "score") {
      setPoints((p) => [...p.slice(-400), { t: ev.t, p: ev.p }]);
    } else if (ev.type === "alert" || ev.type === "alert_update") {
      setAlerts((list) => {
        const i = list.findIndex((a) => a.id === ev.alert.id);
        if (i < 0) return [ev.alert, ...list];
        const next = list.slice();
        next[i] = ev.alert;
        return next;
      });
      refreshStats();
      if (ev.type === "alert") {
        const a = ev.alert;
        if (prefs.current.sound) beep();
        if (prefs.current.desktop && document.hidden) desktopNotify(a, () => go("review", a.id));
        toast({ kind: "alert", title: "New review alert", ms: 8000,
                body: `${a.source} at ${Math.round(a.video_time)} s · P(theft) ${a.score.toFixed(2)}`,
                action: { label: "Review", run: () => go("review", a.id) } });
      }
    } else if (ev.type === "cleared") {
      setAlerts([]);
      setStats(EMPTY_STATS);
    }
  });

  const page = NAV.some((n) => n.page === route.page) ? route.page : "monitor";
  const running = status?.running;
  const shared = { status, settings, setSettings, stats, alerts, points, streamKey, toast, fail };

  return (
    <div className="shell">
      <a className="skip" href="#main">Skip to content</a>
      <aside className="sidebar" aria-label="Main navigation">
        <div className="brand">
          <ShieldAlert className="brand-icon" aria-hidden />
          <div>
            <div className="brand-name">Shoplift Review</div>
            <div className="brand-sub">AI flags · staff decide</div>
          </div>
        </div>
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
          <div className="model-line" title="Verifier model">
            <span className={`dot ${connected ? "ok" : ""}`} aria-hidden />
            {connected ? "Connected" : "Reconnecting…"}
          </div>
          <div className="muted tiny">{status?.model ?? "loading model…"}</div>
        </div>
      </aside>

      <div className="main">
        <header className="topbar">
          <h1 className="page-title">{NAV.find((n) => n.page === page).label}</h1>
          <div className="topbar-right">
            <span className={`live-pill ${running ? "on" : ""}`}>
              <span className="pulse" aria-hidden />
              {running ? `LIVE · ${status.source}` : "Idle"}
            </span>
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
          {page === "monitor" && <Monitor {...shared} />}
          {page === "review" && <Review {...shared} selectedId={route.id} />}
          {page === "insights" && <Insights {...shared} />}
          {page === "settings" && (
            <Settings {...shared} theme={theme} setTheme={setTheme} sound={sound} setSound={setSound}
                      desktop={desktop} setDesktop={setDesktop} />
          )}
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

      <Toasts toasts={toasts} dismiss={dismiss} />
    </div>
  );
}
