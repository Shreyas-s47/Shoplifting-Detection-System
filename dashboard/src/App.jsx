import { useCallback, useEffect, useState } from "react";
import AlertQueue, { AlertCard } from "./AlertQueue";
import Controls from "./Controls";
import ScoreChart from "./ScoreChart";
import { api, fmtTime, useEvents } from "./api";

export default function App() {
  const [status, setStatus] = useState(null);
  const [settings, setSettings] = useState(null);
  const [stats, setStats] = useState({ pending: 0, theft: 0, false_alarm: 0, total: 0 });
  const [alerts, setAlerts] = useState([]);
  const [points, setPoints] = useState([]);
  const [open, setOpen] = useState(null);
  const [error, setError] = useState(null);
  const [streamKey, setStreamKey] = useState(0);

  const refresh = useCallback(() => {
    api.status().then((d) => { setStatus(d.status); setSettings(d.settings); setStats(d.stats); }).catch(() => {});
    api.alerts().then(setAlerts).catch(() => {});
    api.scores().then((s) => setPoints(s.map(({ t, p, veto }) => ({ t, p, veto })))).catch(() => {});
  }, []);
  useEffect(refresh, [refresh]);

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
      setPoints((p) => [...p.slice(-400), { t: ev.t, p: ev.p, veto: ev.veto }]);
    } else if (ev.type === "alert" || ev.type === "alert_update") {
      setAlerts((list) => {
        const i = list.findIndex((a) => a.id === ev.alert.id);
        if (i < 0) return [ev.alert, ...list];
        const next = list.slice();
        next[i] = ev.alert;
        return next;
      });
      setOpen((o) => (o && o.id === ev.alert.id ? ev.alert : o));
      api.status().then((d) => setStats(d.stats)).catch(() => {});
    } else if (ev.type === "cleared") {
      setAlerts([]);
      setStats({ pending: 0, theft: 0, false_alarm: 0, total: 0 });
    }
  });

  const live = alerts
    .filter((a) => status && a.source === status.source)
    .map((a) => ({ id: a.id, t: a.video_time, p: a.score }));

  return (
    <div className="app">
      <header className="top">
        <div className="brand">
          <span className="logo" aria-hidden>◉</span>
          <div>
            <h1>Shoplift Review</h1>
            <p className="muted small">AI flags suspicious moments · staff decide</p>
          </div>
        </div>
        <div className="top-right">
          <span className="model-badge" title="Verifier model">{status?.model ?? "connecting…"}</span>
          <span className={`conn ${connected ? "ok" : ""}`}>{connected ? "Live" : "Offline"}</span>
        </div>
      </header>

      {error && <div className="banner error" role="alert">{error} <button className="link" onClick={() => setError(null)}>dismiss</button></div>}
      {status?.error && <div className="banner warn">{status.error}</div>}

      <main className="grid">
        <section className="left">
          <Controls status={status} settings={settings} onError={setError} />
          <div className="card live">
            <div className="card-head">
              <h2>{status?.running ? status.source : "Live view"}</h2>
              <div className="kpis small">
                <span><span className="muted">time</span> {fmtTime(status?.video_time)}</span>
                <span><span className="muted">people</span> {status?.people ?? 0}</span>
                <span><span className="muted">windows</span> {status?.windows_scored ?? 0}</span>
                <span><span className="muted">model latency</span> {status?.avg_latency_ms != null ? `${status.avg_latency_ms} ms` : "--"}</span>
                {status?.windows_dropped > 0 && <span className="warn-text">skipped {status.windows_dropped}</span>}
              </div>
            </div>
            <div className="stage">
              {status?.running || points.length ? (
                <img key={streamKey} src={`/api/stream?k=${streamKey}`} alt="Live camera with detection overlay" />
              ) : (
                <div className="placeholder">
                  <p>Choose a video or the webcam, then press <strong>Start</strong>.</p>
                  <p className="muted small">Every 2.5 s the last 5 s is checked by the model.</p>
                </div>
              )}
            </div>
          </div>
          <ScoreChart points={points} alerts={live} threshold={settings?.threshold ?? 0.5} />
        </section>

        <aside className="right">
          <div className="stats">
            <div className="stat"><span className="num">{stats.pending}</span><span className="muted small">to review</span></div>
            <div className="stat"><span className="num">{stats.theft}</span><span className="muted small">confirmed</span></div>
            <div className="stat"><span className="num">{stats.false_alarm}</span><span className="muted small">false alarms</span></div>
          </div>
          <AlertQueue alerts={alerts} stats={stats} onOpen={setOpen} />
        </aside>
      </main>

      <footer className="muted small foot">
        Alerts are suggestions for human review, never proof of theft. No face recognition is used.
      </footer>

      {open && (
        <div className="modal" onClick={() => setOpen(null)}>
          <div className="modal-body" onClick={(e) => e.stopPropagation()}>
            <button className="close" onClick={() => setOpen(null)} aria-label="Close">×</button>
            <AlertCard a={open} big />
          </div>
        </div>
      )}
    </div>
  );
}
