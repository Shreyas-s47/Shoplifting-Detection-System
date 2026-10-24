import { Activity, Clock, Gauge, Users } from "lucide-react";
import ScoreChart from "../components/ScoreChart";
import SourcePanel from "../components/SourcePanel";
import { fmtAgo, fmtTime, go } from "../api";

export default function Monitor({ status, settings, setSettings, alerts, points, streamKey, toast, fail }) {
  const running = status?.running;
  // only this run's alerts on the timeline (earlier runs of the same video are in the review queue)
  const live = alerts.filter((a) => status?.started && a.source === status.source && a.created >= status.started - 1)
    .map((a) => ({ id: a.id, t: a.video_time, p: a.score }));
  const latest = alerts.slice(0, 4);

  return (
    <div className="monitor">
      <div className="monitor-main">
      <section className="stage-card card" aria-label="Live camera">
        <div className="stage">
          {running || points.length ? (
            <img key={streamKey} src={`/api/stream?k=${streamKey}`} alt="Live camera with person boxes and theft score" />
          ) : (
            <div className="stage-empty">
              <Activity size={40} aria-hidden />
              <p><strong>No camera running</strong></p>
              <p className="muted">Pick a quick demo or a video on the right, or switch to the webcam, then press Start.</p>
            </div>
          )}
          {running && (
            <div className="stage-chips">
              <span className="chip live"><span className="pulse" aria-hidden />LIVE</span>
              <span className="chip">{status.source}</span>
            </div>
          )}
        </div>
        <div className="stage-stats">
          <Stat icon={Clock} label="Video time" value={fmtTime(status?.video_time)} />
          <Stat icon={Users} label="People in view" value={status?.people ?? 0} />
          <Stat icon={Activity} label="Windows checked" value={status?.windows_scored ?? 0}
                hint={status?.windows_dropped ? `${status.windows_dropped} skipped` : null} />
          <Stat icon={Gauge} label="Model time per check" value={status?.avg_latency_ms != null ? `${status.avg_latency_ms} ms` : "--"} />
        </div>
      </section>

      <section className="monitor-chart">
        <ScoreChart points={points} alerts={live} threshold={settings?.threshold ?? 0.5} />
      </section>
      </div>

      <aside className="monitor-side">
        <SourcePanel status={status} settings={settings} setSettings={setSettings} toast={toast} fail={fail} />
        <div className="card">
          <div className="card-head">
            <h2>Latest alerts</h2>
            <a className="link small" href="#/review">Open queue</a>
          </div>
          {latest.length ? (
            <ul className="mini-list">
              {latest.map((a) => (
                <li key={a.id}>
                  <button className="mini-alert" onClick={() => go("review", a.id)}>
                    <img src={`/media/${a.thumb}`} alt="" />
                    <span className="mini-text">
                      <span className="mini-top"><StatusDot status={a.status} /> P(theft) <strong>{a.score.toFixed(2)}</strong></span>
                      <span className="muted tiny">{a.source} · {fmtTime(a.video_time)} · {fmtAgo(a.created)}</span>
                    </span>
                  </button>
                </li>
              ))}
            </ul>
          ) : (
            <p className="muted small empty">No alerts yet. Suspicious 5-second clips will appear here.</p>
          )}
        </div>
      </aside>

    </div>
  );
}

function Stat({ icon: Icon, label, value, hint }) {
  return (
    <div className="stat-inline">
      <Icon size={16} aria-hidden className="muted" />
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
