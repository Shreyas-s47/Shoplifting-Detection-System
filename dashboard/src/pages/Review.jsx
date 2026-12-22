import { useEffect, useMemo, useRef, useState } from "react";
import { ArrowLeft, Download, Inbox, Keyboard, Search } from "lucide-react";
import AlertDetail from "../components/AlertDetail";
import ConsoleFrame from "../components/ConsoleFrame";
import { StatusDot } from "./Monitor";
import { api, fmtAgo, fmtTime, go } from "../api";

const FILTERS = [["pending", "To review"], ["theft", "Theft"], ["false_alarm", "False alarm"], ["all", "All"]];
const SORTS = { newest: (a, b) => b.created - a.created, score: (a, b) => b.score - a.score };

export default function Review({ alerts, stats, selectedId, fail }) {
  const [filter, setFilter] = useState("pending");
  const [query, setQuery] = useState("");
  const [sort, setSort] = useState("newest");
  const [help, setHelp] = useState(false);
  const noteRef = useRef(null);
  const listRef = useRef(null);

  const shown = useMemo(() => {
    const q = query.toLowerCase();
    return alerts
      .filter((a) => (filter === "all" || a.status === filter) && (!q || a.source.toLowerCase().includes(q)
              || (a.reason || "").toLowerCase().includes(q) || (a.note || "").toLowerCase().includes(q)))
      .sort(SORTS[sort]);
  }, [alerts, filter, query, sort]);

  const selected = alerts.find((a) => String(a.id) === String(selectedId)) || null;
  const idx = selected ? shown.findIndex((a) => a.id === selected.id) : -1;
  const select = (a) => go("review", a.id);

  // keep the selected row visible when moving with the keyboard
  useEffect(() => {
    listRef.current?.querySelector(`[data-id="${selectedId}"]`)?.scrollIntoView({ block: "nearest" });
  }, [selectedId]);

  const decide = async (status) => {
    if (!selected) return;
    const wasPending = selected.status === "pending";
    try {
      await api.review(selected.id, status);
      // auto-advance to the next alert that still needs review
      if (wasPending && status !== "pending") {
        const next = shown.slice(idx + 1).find((a) => a.status === "pending" && a.id !== selected.id)
                  || shown.find((a) => a.status === "pending" && a.id !== selected.id);
        if (next) select(next);
      }
    } catch (e) { fail(e); }
  };

  useEffect(() => {
    const onKey = (e) => {
      if (e.target.closest("input, textarea, select") || e.metaKey || e.ctrlKey || e.altKey) return;
      const k = e.key.toLowerCase();
      if (k === "j" || e.key === "ArrowDown") { e.preventDefault(); const n = shown[Math.min(shown.length - 1, idx + 1)]; n && select(n); }
      else if (k === "k" || e.key === "ArrowUp") { e.preventDefault(); const p = shown[Math.max(0, idx - 1)]; p && select(p); }
      else if (k === "t") decide("theft");
      else if (k === "f") decide("false_alarm");
      else if (k === "u") decide("pending");
      else if (k === "n") { e.preventDefault(); noteRef.current?.focus(); }
      else if (k === "?") setHelp((h) => !h);
      else if (e.key === "Escape") setHelp(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  const count = (k) => (k === "all" ? stats.total : stats[k]) ?? 0;

  return (
    <div className={`review ${selected ? "has-selection" : ""}`}>
      <section className="card review-list console-framed frame-quiet" aria-label="Alert list">
        <ConsoleFrame />
        <div className="segmented small" role="tablist" aria-label="Filter alerts">
          {FILTERS.map(([k, label]) => (
            <button key={k} role="tab" aria-selected={filter === k} className={filter === k ? "on" : ""} onClick={() => setFilter(k)}>
              {label} <span className="count">{count(k)}</span>
            </button>
          ))}
        </div>
        <div className="row">
          <div className="input-icon grow">
            <Search size={16} aria-hidden />
            <input className="input" placeholder="Search source, description, note…" value={query}
                   onChange={(e) => setQuery(e.target.value)} aria-label="Search alerts" />
          </div>
          <select className="input fit" value={sort} onChange={(e) => setSort(e.target.value)} aria-label="Sort alerts">
            <option value="newest">Newest</option>
            <option value="score">Highest score</option>
          </select>
        </div>
        <ul className="alert-rows" ref={listRef}>
          {shown.map((a) => (
            <li key={a.id}>
              <button data-id={a.id} className={`alert-row ${selected?.id === a.id ? "on" : ""}`} onClick={() => select(a)}
                      aria-current={selected?.id === a.id ? "true" : undefined}>
                <img src={`/media/${a.thumb}`} alt="" loading="lazy" />
                <span className="row-text">
                  <span className="row-top">
                    <StatusDot status={a.status} />
                    <span className={`score-tag ${a.score >= 0.8 ? "high" : a.score >= 0.5 ? "mid" : ""}`}>{a.score.toFixed(2)}</span>
                    <span className="muted tiny">#{a.id} · {fmtAgo(a.created)}</span>
                  </span>
                  <span className="row-src">{a.source} @ {fmtTime(a.video_time)}</span>
                  <span className="row-reason muted tiny">{a.reason || "Describing the clip…"}</span>
                </span>
              </button>
            </li>
          ))}
        </ul>
        {!shown.length && (
          <div className="empty">
            <Inbox size={28} aria-hidden />
            <p>{filter === "pending" ? "All caught up. New alerts will appear here." : "No alerts match."}</p>
          </div>
        )}
        <div className="list-foot">
          <a className="btn small ghost" href={api.csvUrl} download><Download size={14} aria-hidden /> Export CSV</a>
          <button className="btn small ghost" onClick={() => setHelp(true)}><Keyboard size={14} aria-hidden /> Shortcuts</button>
        </div>
      </section>

      <section className="review-detail" aria-label="Selected alert">
        {selected ? (
          <>
            <button className="btn ghost small back" onClick={() => go("review")}><ArrowLeft size={16} aria-hidden /> All alerts</button>
            <AlertDetail key={selected.id} alert={selected} decide={decide} noteRef={noteRef} fail={fail}
                         position={idx >= 0 ? `${idx + 1} of ${shown.length}` : null}
                         prev={idx > 0 ? () => select(shown[idx - 1]) : null}
                         next={idx >= 0 && idx < shown.length - 1 ? () => select(shown[idx + 1]) : null} />
          </>
        ) : (
          <div className="card empty big">
            <Inbox size={36} aria-hidden />
            <p><strong>Select an alert to review it</strong></p>
            <p className="muted small">Watch the 5-second clip, read the AI description, then press
              <kbd>T</kbd> for theft or <kbd>F</kbd> for a false alarm.</p>
          </div>
        )}
      </section>

      {help && (
        <div className="modal" onClick={() => setHelp(false)}>
          <div className="modal-body small-modal" onClick={(e) => e.stopPropagation()} role="dialog" aria-label="Keyboard shortcuts">
            <h2>Keyboard shortcuts</h2>
            <dl className="shortcuts">
              <dt><kbd>J</kbd> / <kbd>↓</kbd></dt><dd>Next alert</dd>
              <dt><kbd>K</kbd> / <kbd>↑</kbd></dt><dd>Previous alert</dd>
              <dt><kbd>T</kbd></dt><dd>Confirm theft (moves to the next alert to review)</dd>
              <dt><kbd>F</kbd></dt><dd>Mark false alarm (moves to the next alert to review)</dd>
              <dt><kbd>U</kbd></dt><dd>Undo the decision</dd>
              <dt><kbd>N</kbd></dt><dd>Write a note</dd>
              <dt><kbd>?</kbd></dt><dd>Show or hide this help</dd>
            </dl>
            <button className="btn primary" onClick={() => setHelp(false)}>Got it</button>
          </div>
        </div>
      )}
    </div>
  );
}
