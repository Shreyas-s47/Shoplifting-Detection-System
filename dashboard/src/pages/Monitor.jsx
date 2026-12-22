import { useEffect, useRef, useState } from "react";
import { Activity, AlertTriangle, ArrowUpRight, Camera, CheckCircle2, Clock, Gauge, Maximize, Minimize, Package, Play, RotateCcw, ShieldCheck, Square, Trash2, Users, XCircle } from "lucide-react";
import RiskDial from "../components/RiskDial";
import ScoreChart from "../components/ScoreChart";
import SourcePanel from "../components/SourcePanel";
import ConsoleFrame from "../components/ConsoleFrame";
import { api, fmtAgo, fmtTime, go } from "../api";

const FEED_ICON = { run: Play, stop: Square, alert: AlertTriangle, theft: CheckCircle2, false: XCircle, undo: RotateCcw, clear: Trash2 };

export default function Monitor({ status, settings, setSettings, stats, alerts, points, streamKey, toast, fail, activity, flash }) {
  const [tab, setTab] = useState("alerts");
  const [fullscreen, setFullscreen] = useState(false);
  const cameraFrame = useRef(null);
  const running = status?.running;
  const started = status?.started;
  const showFeed = running || status?.video_time > 0;
  // only this run's alerts on the timeline (earlier runs of the same video are in the review queue)
  const live = alerts.filter((a) => status?.started && a.source === status.source && a.created >= status.started - 1)
    .map((a) => ({ id: a.id, t: a.video_time, p: a.score }));
  const latest = alerts.slice(0, 5);
  const threshold = settings?.threshold ?? 0.5;
  const lastP = status?.last_p ?? null;

  useEffect(() => {
    const syncFullscreen = () => setFullscreen(document.fullscreenElement === cameraFrame.current);
    document.addEventListener("fullscreenchange", syncFullscreen);
    return () => document.removeEventListener("fullscreenchange", syncFullscreen);
  }, []);

  useEffect(() => {
    if (started) cameraFrame.current?.scrollIntoView({ block: "start" });
  }, [started]);

  const toggleFullscreen = async () => {
    try {
      if (document.fullscreenElement === cameraFrame.current) await document.exitFullscreen();
      else await cameraFrame.current.requestFullscreen();
    } catch (e) { fail(e); }
  };
  const chooseSource = () => (document.getElementById("video-search") || document.getElementById("cam"))?.focus();

  return (
    <div className="monitor">
        <section ref={cameraFrame} className="stage-card card console-framed camera-frame" aria-label="Live camera">
          <ConsoleFrame />
          <div className="camera-toolbar">
            <span className="camera-name"><Camera size={16} /> {status?.source || "Live camera"}</span>
            <div className="camera-actions">
              <span className={running ? "camera-live" : "camera-standby"}><span className="pulse" />{running ? "LIVE" : showFeed ? "STOPPED" : "STANDBY"}</span>
              <button type="button" className="camera-button camera-source-link" onClick={chooseSource}>Camera source <ArrowUpRight size={15} /></button>
              {document.fullscreenEnabled && (
                <button type="button" className="camera-button" onClick={toggleFullscreen}
                        aria-label={fullscreen ? "Exit full screen" : "Full screen"}>
                  {fullscreen ? <Minimize size={16} /> : <Maximize size={16} />}
                  <span>{fullscreen ? "Exit full screen" : "Full screen"}</span>
                </button>
              )}
            </div>
          </div>
          <div className={`stage ${showFeed ? "has-feed" : ""} ${running ? "running" : ""} ${flash ? "alerting" : ""}`}>
            {showFeed ? (
              <img key={streamKey} src={`/api/stream?k=${streamKey}`} alt="Camera feed with tracked people, detected items, and review alerts" />
            ) : (
              <div className="stage-empty">
                <span className="stage-empty-icon"><Camera size={30} aria-hidden /></span>
                <p><strong>Choose a video or webcam</strong></p>
                <button className="btn small standby-action" onClick={chooseSource}>Select a source <ArrowUpRight size={14} /></button>
              </div>
            )}
            <span className="vf vf-tl" aria-hidden /><span className="vf vf-tr" aria-hidden />
            <span className="vf vf-bl" aria-hidden /><span className="vf vf-br" aria-hidden />
            {flash && <div className="alert-banner" role="alert"><AlertTriangle size={16} aria-hidden /> Review alert raised</div>}
          </div>
          <SceneScores status={status} settings={settings} threshold={threshold} score={lastP} />
          <div className="stage-stats">
            <Stat icon={Clock} label="Video time" value={fmtTime(status?.video_time)} />
            <Stat icon={Users} label="People in view" value={status?.people ?? 0} />
            <Stat icon={Package} label="Items in view" value={status?.item_status === "ready" ? status.items : "—"}
                  hint={{ loading: "Loading", unavailable: "Detector unavailable", off: "Off" }[status?.item_status]} />
            <Stat icon={Activity} label="Windows checked" value={status?.windows_scored ?? 0}
                  hint={status?.windows_dropped ? `${status.windows_dropped} skipped` : null} />
            <Stat icon={Gauge} label="Model time per check" value={status?.avg_latency_ms != null ? `${status.avg_latency_ms} ms` : "--"} />
          </div>
        </section>
      <div className="monitor-main">
        <LiveReview alert={alerts.find((a) => a.status === "pending")} fail={fail} toast={toast} />

        <div className="operations-metrics" aria-label="Alert summary">
          {[{ label: "Total alerts", value: stats.total, icon: ShieldCheck, tone: "total" },
            { label: "Pending review", value: stats.pending, icon: Clock, tone: "pending" },
            { label: "Confirmed incidents", value: stats.theft, icon: CheckCircle2, tone: "confirmed" },
            { label: "False alarms", value: stats.false_alarm, icon: XCircle, tone: "false" }].map(({ label, value, icon: Icon, tone }) => (
              <div key={label} className={`card operation-metric ${tone}`}>
                <span className="metric-symbol"><Icon size={21} /></span>
                <div><strong key={value} className="metric-number">{value}</strong><span>{label}</span></div>
                <div className="metric-bars" aria-hidden="true">{Array.from({ length: 15 }, (_, i) => <i key={i} style={{ height: `${5 + ((i * 7 + 3) % 19)}px` }} />)}</div>
              </div>
            ))}
        </div>

        <div className="insight-row">
          <RiskDial value={lastP} threshold={threshold} running={running} />
          <div className="monitor-chart">
            <ScoreChart points={points} alerts={live} threshold={threshold} />
          </div>
        </div>
      </div>

      <aside className="monitor-side">
        <SourcePanel status={status} settings={settings} setSettings={setSettings} toast={toast} fail={fail} />
        <div className="card feed-card console-framed frame-quiet">
          <ConsoleFrame />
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

function SceneScores({ status, settings, threshold, score }) {
  const review = score != null && score >= threshold;
  const vetoed = review && status?.last_veto != null && status.last_veto < (settings?.veto_min ?? 0.1);
  const signal = score == null
    ? status?.running ? "Waiting for first check" : "No scored window"
    : vetoed ? "Filtered by second model" : review ? "Above review threshold" : "Normal activity";
  const theft = score == null ? null : Math.round(score * 1000) / 10;
  const normal = theft == null ? null : 100 - theft;
  const mock = settings?.model === "mock";

  return (
    <section className="scene-scores" aria-label="Latest scene model scores">
      <div className="scene-score-heading">
        <span className="scene-state" data-tone={score == null ? "waiting" : review && !vetoed ? "review" : "normal"}>
          {mock && score != null ? "Motion test" : signal}
        </span>
        <small>{status?.last_score_t == null ? "5-second scene check" : `Window ends at ${fmtTime(status.last_score_t)}`}</small>
      </div>
      <SceneScore label="Normal activity score" value={normal} tone="normal" />
      <SceneScore label="Suspected theft score" value={theft} tone="review" />
      <div className="scene-score-meta">
        <span>Review threshold <strong>{Math.round(threshold * 100)}%</strong></span>
        <span>{mock ? "Mock motion scores" : "Scene model estimates"}</span>
      </div>
    </section>
  );
}

function SceneScore({ label, value, tone }) {
  return (
    <div className="scene-score" data-tone={tone}>
      <span>{label}</span><strong>{value == null ? "—" : `${Number(value.toFixed(1))}%`}</strong>
      <div className="scene-score-track" aria-hidden="true"><span style={{ width: `${value ?? 0}%` }} /></div>
    </div>
  );
}

function LiveReview({ alert: a, fail, toast }) {
  const [busy, setBusy] = useState(false);
  const decide = async (decision) => {
    setBusy(true);
    try {
      await api.review(a.id, decision);
      toast({ kind: "info", title: "Decision saved", body: `Alert #${a.id} ${decision === "theft" ? "confirmed" : "marked as a false alarm"}.` });
    } catch (e) { fail(e); } finally { setBusy(false); }
  };
  return <section className={`card live-review console-framed ${a ? "requires-review" : "clear"}`} aria-label="Priority human review">
    <ConsoleFrame />
    <header className="review-ribbon"><AlertTriangle size={16} /><span>HUMAN REVIEW / {a ? "REQUIRED" : "STANDBY"}</span><span>//</span></header>
    {a ? <div className="live-review-body" key={a.id}>
      <div className="review-preview"><img src={`/media/${a.thumb}`} alt={`Evidence for alert ${a.id}`} /><div><strong>{Math.round(a.score * 100)}<small>%</small></strong><span>Theft probability</span><div className="hazard-stripe" aria-hidden="true" /></div></div>
      <dl className="review-facts"><div><dt>Source</dt><dd>{a.source}</dd></div><div><dt>Video time</dt><dd>{fmtTime(a.video_time)}</dd></div></dl>
      <span className="eyebrow">AI evidence</span><p className="evidence-copy">{a.reason || "Evidence description is being prepared. Open the clip to review the event."}</p>
      <button className="link review-clip" onClick={() => go("review", a.id)}><Play size={13} /> View full clip <ArrowUpRight size={13} /></button>
      <div className="quick-decisions"><button className="btn primary" disabled={busy} onClick={() => decide("theft")}><CheckCircle2 size={14} /> Confirm incident</button><button className="btn" disabled={busy} onClick={() => decide("false_alarm")}><XCircle size={14} /> False alarm</button></div>
    </div> : <div className="review-clear"><span className="review-clear-icon"><ShieldCheck size={34} /></span><span className="eyebrow">Review station ready</span><h2>All caught up.</h2><p>Flagged moments appear here for your review. Every decision stays in your hands.</p><a href="#/review" className="btn small">Open review queue <ArrowUpRight size={14} /></a><div className="hazard-stripe" aria-hidden="true" /></div>}
  </section>;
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
