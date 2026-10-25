import { useState } from "react";
import { Activity, AlertTriangle, CheckCircle2, Clock, Gauge, Play, RotateCcw, Square, Trash2, Users, XCircle } from "lucide-react";
import RiskDial from "../components/RiskDial";
import ScoreChart from "../components/ScoreChart";
import SourcePanel from "../components/SourcePanel";
import { fmtAgo, fmtTime, go } from "../api";

const FEED_ICON = { run: Play, stop: Square, alert: AlertTriangle, theft: CheckCircle2, false: XCircle, undo: RotateCcw, clear: Trash2 };

export default function Monitor({ status, settings, setSettings, alerts, points, streamKey, toast, fail, activity, flash }) {
  const [tab, setTab] = useState("alerts");
  const running = status?.running;
  // only this run's alerts on the timeline (earlier runs of the same video are in the review queue)
  const live = alerts.filter((a) => status?.started && a.source === status.source && a.created >= status.started - 1)
    .map((a) => ({ id: a.id, t: a.video_time, p: a.score }));
  const latest = alerts.slice(0, 5);
  const threshold = settings?.threshold ?? 0.5;
  const lastP = running || points.length ? status?.last_p ?? null : null;

  return (
    <div className="monitor">
      <div className="monitor-main">
        <section className="stage-card card" aria-label="Live camera">
          <div className={`stage ${running ? "running" : ""} ${flash ? "alerting" : ""}`}>
            {running || points.length ? (
              <img key={streamKey} src={`/api/stream?k=${streamKey}`} alt="Live camera with person boxes and theft score" />
            ) : (
              <div className="stage-empty">
                <span className="stage-empty-icon"><Activity size={30} aria-hidden /></span>
                <p><strong>No camera running</strong></p>
                <p className="muted">Pick a quick demo or a video on the right, or switch to the webcam, then press Start.
                  Tip: press <kbd>Ctrl K</kbd> to run anything from the keyboard.</p>
              </div>
            )}
            <span className="vf vf-tl" aria-hidden /><span className="vf vf-tr" aria-hidden />
            <span className="vf vf-bl" aria-hidden /><span className="vf vf-br" aria-hidden />
            <span className="stage-label">Live camera feed</span>
            {running && <span className="scanline" aria-hidden />}
            {running && (
              <div className="stage-chips">
                <span className="chip live"><span className="pulse" aria-hidden />LIVE</span>
                <span className="chip">{status.source}</span>
                <span className="chip model">A5 VLM</span>
              </div>
            )}
            {flash && <div className="alert-banner" role="alert"><AlertTriangle size={16} aria-hidden /> Review alert raised</div>}
          </div>
          <div className="stage-stats">
            <Stat icon={Clock} label="Video time" value={fmtTime(status?.video_time)} />
            <Stat icon={Users} label="People in view" value={status?.people ?? 0} />
            <Stat icon={Activity} label="Windows checked" value={status?.windows_scored ?? 0}
                  hint={status?.windows_dropped ? `${status.windows_dropped} skipped` : null} />
            <Stat icon={Gauge} label="Model time per check" value={status?.avg_latency_ms != null ? `${status.avg_latency_ms} ms` : "--"} />
          </div>
        </section>

        <div className="insight-row">
          <RiskDial value={lastP} threshold={threshold} running={running} />
          <div className="monitor-chart">
            <ScoreChart points={points} alerts={live} threshold={threshold} />
          </div>
        </div>
      </div>

      <aside className="monitor-side">
        <SourcePanel status={status} settings={settings} setSettings={setSettings} toast={toast} fail={fail} />
        <div className="card feed-card">
          <div className="segmented small" role="tablist" aria-label="Side panel">
            <button role="tab" aria-selected={tab === "alerts"} className={tab === "alerts" ? "on" : ""} onClick={() => setTab("alerts")}>
              Latest alerts
            </button>
            <button role="tab" aria-selected={tab === "activity"} className={tab === "activity" ? "on" : ""} onClick={() => setTab("activity")}>
              Activity {activity.length > 0 && <span className="count">{activity.length}</span>}
            </button>
          </div>
          {tab === "alerts" ? (
            latest.length ? (
              <ul className="mini-list">
                {latest.map((a) => (
                  <li key={a.id}>
                    <button className="mini-alert" onClick={() => go("review", a.id)}>
                      <img src={`/media/${a.thumb}`} alt="" />
                      <span className="mini-text">
                        <span className="mini-top"><StatusDot status={a.status} /> P(theft) <strong className="mono">{a.score.toFixed(2)}</strong></span>
                        <span className="muted tiny">{a.source} · {fmtTime(a.video_time)} · {fmtAgo(a.created)}</span>
                      </span>
                    </button>
                  </li>
                ))}
                <li><a className="link small all-link" href="#/review">Open the review queue →</a></li>
              </ul>
            ) : (
              <p className="muted small empty">No alerts yet. Suspicious 5-second clips will appear here.</p>
            )
          ) : activity.length ? (
            <ol className="feed">
              {activity.slice(0, 12).map((e) => {
                const Icon = FEED_ICON[e.kind] || Activity;
                return (
                  <li key={e.id} className={`feed-item ${e.kind}`}>
                    <span className="feed-icon"><Icon size={14} aria-hidden /></span>
                    <span className="feed-text">{e.text}</span>
                    <time className="muted tiny">{fmtAgo(e.t)}</time>
                  </li>
                );
              })}
            </ol>
          ) : (
            <p className="muted small empty">Runs, alerts and staff decisions from this session will be logged here.</p>
          )}
        </div>
      </aside>
    </div>
  );
}

function Stat({ icon: Icon, label, value, hint }) {
  return (
    <div className="stat-inline">
      <Icon size={16} aria-hidden className="stat-icon" />
      <div>
        <div className="stat-value mono">{value}</div>
        <div className="muted tiny">{label}{hint ? ` · ${hint}` : ""}</div>
      </div>
    </div>
  );
}

export function StatusDot({ status }) {
  const label = { pending: "Needs review", theft: "Confirmed theft", false_alarm: "False alarm" }[status];
  return <span className={`status-dot ${status}`} role="img" aria-label={label} title={label} />;
}
