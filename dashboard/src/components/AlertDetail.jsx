import { useState } from "react";
import { AlertTriangle, Check, CheckCircle2, ChevronLeft, ChevronRight, MessageSquare, RotateCcw, Sparkles, X, XCircle } from "lucide-react";
import { api, fmtClock, fmtTime } from "../api";
import ConsoleFrame from "./ConsoleFrame";

const STATUS = {
  pending: { label: "Needs review", cls: "pending", icon: AlertTriangle },
  theft: { label: "Confirmed theft", cls: "theft", icon: CheckCircle2 },
  false_alarm: { label: "False alarm", cls: "false_alarm", icon: XCircle },
};

const WHATSAPP_STATUS = {
  queued: "Queued for WhatsApp",
  sending: "Sending to WhatsApp…",
  sent: "Sent to WhatsApp",
  failed: "WhatsApp send failed",
  uncertain: "Check the WhatsApp chat",
  skipped: "Not sent to WhatsApp · alerts were off",
};

export default function AlertDetail({ alert: a, decide, noteRef, fail, position, prev, next }) {
  const [note, setNote] = useState(a.note || "");
  const [saved, setSaved] = useState(true);
  const saveNote = () => {
    if (saved) return;
    api.note(a.id, note).then(() => setSaved(true)).catch(fail);
  };
  const s = STATUS[a.status];

  return (
    <article className="card detail console-framed evidence-frame">
      <ConsoleFrame />
      <header className="detail-head">
        <div>
          <span className={`pill ${s.cls}`}><s.icon size={13} aria-hidden />{s.label}</span>
          <h2>Alert #{a.id}</h2>
          <p className="muted small">{a.source} at {fmtTime(a.video_time)} · raised {fmtClock(a.created)}
            {a.reviewed ? ` · reviewed ${fmtClock(a.reviewed)}` : ""}</p>
        </div>
        <div className="pager">
          {position && <span className="muted tiny">{position}</span>}
          <button className="icon-btn" onClick={prev} disabled={!prev} aria-label="Previous alert"><ChevronLeft size={18} /></button>
          <button className="icon-btn" onClick={next} disabled={!next} aria-label="Next alert"><ChevronRight size={18} /></button>
        </div>
      </header>

      <video className="clip" src={`/media/${a.clip}`} poster={`/media/${a.thumb}`} controls autoPlay loop muted playsInline />
      {a.whatsapp_status && (
        <p className="muted small" aria-live="polite">
          {WHATSAPP_STATUS[a.whatsapp_status]}{a.whatsapp_error && ` · ${a.whatsapp_error}`}
        </p>
      )}

      <div className="score-row">
        <ScoreMeter label="P(theft)" value={a.score} />
        {a.veto_score != null && <ScoreMeter label="Second opinion" value={a.veto_score} />}
      </div>

      <section className="ai-box" aria-label="AI description">
        <Sparkles size={16} aria-hidden />
        <p>{a.reason || <span className="muted">The model is describing the clip…</span>}</p>
      </section>

      <div className="decide">
        <button className={`btn danger big ${a.status === "theft" ? "active" : ""}`} onClick={() => decide("theft")}>
          <Check size={18} aria-hidden /> Confirm theft <kbd>T</kbd>
        </button>
        <button className={`btn big ${a.status === "false_alarm" ? "active" : ""}`} onClick={() => decide("false_alarm")}>
          <X size={18} aria-hidden /> False alarm <kbd>F</kbd>
        </button>
        {a.status !== "pending" && (
          <button className="btn ghost" onClick={() => decide("pending")}><RotateCcw size={16} aria-hidden /> Undo <kbd>U</kbd></button>
        )}
      </div>

      <label className="label" htmlFor={`note-${a.id}`}><MessageSquare size={14} aria-hidden /> Staff note <kbd>N</kbd></label>
      <textarea id={`note-${a.id}`} ref={noteRef} className="input note" rows={2} value={note}
                placeholder="e.g. customer paid at the counter; item put back on shelf…"
                onChange={(e) => { setNote(e.target.value); setSaved(false); }} onBlur={saveNote}
                onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); saveNote(); e.currentTarget.blur(); }
                                    if (e.key === "Escape") e.currentTarget.blur(); }} />
      <p className="muted tiny">{saved ? (a.note ? "Note saved." : "Notes are saved with the alert and in the CSV export.") : "Press Enter to save."}</p>
    </article>
  );
}

function ScoreMeter({ label, value }) {
  const level = value >= 0.8 ? "high" : value >= 0.5 ? "mid" : "low";
  return (
    <div className="meter">
      <div className="meter-top"><span className="muted small">{label}</span><strong className="mono">{value.toFixed(2)}</strong></div>
      <div className="meter-track" role="meter" aria-valuemin={0} aria-valuemax={1} aria-valuenow={value} aria-label={label}>
        <div className={`meter-fill ${level}`} style={{ width: `${Math.round(value * 100)}%` }} />
      </div>
    </div>
  );
}
