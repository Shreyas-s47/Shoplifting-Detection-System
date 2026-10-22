import { useState } from "react";
import { api, fmtClock, fmtTime } from "./api";

const FILTERS = [
  ["pending", "To review"],
  ["theft", "Confirmed"],
  ["false_alarm", "False alarms"],
  ["all", "All"],
];

const STATUS_LABEL = { pending: "Needs review", theft: "Confirmed theft", false_alarm: "False alarm" };

export default function AlertQueue({ alerts, stats, onOpen }) {
  const [filter, setFilter] = useState("pending");
  const shown = filter === "all" ? alerts : alerts.filter((a) => a.status === filter);
  const count = (k) => (k === "all" ? stats.total : stats[k]) ?? 0;

  return (
    <div className="card queue">
      <div className="card-head">
        <h2>Review queue</h2>
        {alerts.length > 0 && (
          <button className="link small" onClick={() => confirm("Delete all alerts?") && api.clearAlerts()}>
            Clear all
          </button>
        )}
      </div>
      <div className="tabs" role="tablist">
        {FILTERS.map(([k, label]) => (
          <button key={k} role="tab" aria-selected={filter === k} className={filter === k ? "tab on" : "tab"}
                  onClick={() => setFilter(k)}>
            {label} <span className="count">{count(k)}</span>
          </button>
        ))}
      </div>
      <div className="queue-list">
        {!shown.length && (
          <p className="muted empty">
            {filter === "pending" ? "No alerts waiting. Clips the model finds suspicious appear here." : "Nothing here yet."}
          </p>
        )}
        {shown.map((a) => (
          <AlertCard key={a.id} a={a} onOpen={() => onOpen(a)} />
        ))}
      </div>
    </div>
  );
}

export function AlertCard({ a, onOpen, big = false }) {
  const review = (s) => api.review(a.id, s).catch((e) => alert(e.message));
  return (
    <div className={`alert-card ${a.status} ${big ? "big" : ""}`}>
      {big ? (
        <video src={`/media/${a.clip}`} controls autoPlay loop muted className="clip" />
      ) : (
        <button className="thumb" onClick={onOpen} aria-label="Play clip">
          <img src={`/media/${a.thumb}`} alt="" />
          <span className="play">▶</span>
        </button>
      )}
      <div className="alert-body">
        <div className="alert-top">
          <span className={`pill ${a.status}`}>{STATUS_LABEL[a.status]}</span>
          <span className="muted small">#{a.id} · {fmtClock(a.created)}</span>
        </div>
        <div className="alert-meta">
          <span><strong>{a.score.toFixed(2)}</strong> <span className="muted">P(theft)</span></span>
          {a.veto_score != null && <span><strong>{a.veto_score.toFixed(2)}</strong> <span className="muted">2nd opinion</span></span>}
          <span className="muted">{a.source} @ {fmtTime(a.video_time)}</span>
        </div>
        <p className="reason">{a.reason || <span className="muted">Describing the clip…</span>}</p>
        <div className="actions">
          <button className={`btn danger ${a.status === "theft" ? "active" : ""}`} onClick={() => review("theft")}>
            Confirm theft
          </button>
          <button className={`btn ${a.status === "false_alarm" ? "active" : ""}`} onClick={() => review("false_alarm")}>
            False alarm
          </button>
          {a.status !== "pending" && (
            <button className="link small" onClick={() => review("pending")}>Undo</button>
          )}
        </div>
      </div>
    </div>
  );
}
