import { useEffect, useRef, useState } from "react";
import { fmtTime } from "../api";

const H = 170;
const PAD = { l: 34, r: 12, t: 12, b: 24 };
const SPAN = 120; // seconds of history shown

/** P(theft) per scored window over the last SPAN seconds, with the alert threshold and alert markers. */
export default function ScoreChart({ points, alerts, threshold }) {
  const wrap = useRef(null);
  const [w, setW] = useState(600);
  const [hover, setHover] = useState(null);

  useEffect(() => {
    const ro = new ResizeObserver(([e]) => setW(Math.max(260, e.contentRect.width)));
    ro.observe(wrap.current);
    return () => ro.disconnect();
  }, []);

  const tMax = points.length ? Math.max(SPAN, points[points.length - 1].t) : SPAN;
  const tMin = tMax - SPAN;
  const visible = points.filter((p) => p.t >= tMin);
  const x = (t) => PAD.l + ((t - tMin) / SPAN) * (w - PAD.l - PAD.r);
  const y = (p) => PAD.t + (1 - p) * (H - PAD.t - PAD.b);
  const path = visible.map((p, i) => `${i ? "L" : "M"}${x(p.t).toFixed(1)},${y(p.p).toFixed(1)}`).join("");
  const area = visible.length > 1
    ? `${path}L${x(visible[visible.length - 1].t).toFixed(1)},${y(0)}L${x(visible[0].t).toFixed(1)},${y(0)}Z` : "";
  const marks = alerts.filter((a) => a.t >= tMin);
  const ticks = [];
  for (let t = Math.ceil(tMin / 20) * 20; t <= tMax; t += 20) if (t >= 0) ticks.push(t);

  const onMove = (e) => {
    if (!visible.length) return;
    const r = e.currentTarget.getBoundingClientRect();
    const t = tMin + ((e.clientX - r.left - PAD.l) / (w - PAD.l - PAD.r)) * SPAN;
    let best = visible[0];
    for (const p of visible) if (Math.abs(p.t - t) < Math.abs(best.t - t)) best = p;
    setHover(best);
  };

  return (
    <div className="card chart-card">
      <div className="card-head">
        <h2>P(theft) per 5-second window</h2>
        <span className="muted small">last {SPAN} s of video</span>
      </div>
      <div ref={wrap} className="chart-wrap">
        <svg width={w} height={H} onMouseMove={onMove} onMouseLeave={() => setHover(null)} role="img"
             aria-label="Theft probability over time">
          {[0, 0.5, 1].map((g) => (
            <g key={g}>
              <line x1={PAD.l} x2={w - PAD.r} y1={y(g)} y2={y(g)} className={g === 0 ? "axis" : "grid"} />
              <text x={PAD.l - 6} y={y(g) + 4} className="tick" textAnchor="end">{g.toFixed(1)}</text>
            </g>
          ))}
          {ticks.map((t) => (
            <text key={t} x={x(t)} y={H - 6} className="tick" textAnchor="middle">{fmtTime(t)}</text>
          ))}
          <line x1={PAD.l} x2={w - PAD.r} y1={y(threshold)} y2={y(threshold)} className="threshold" />
          <text x={w - PAD.r} y={y(threshold) - 5} className="tick" textAnchor="end">alert threshold {threshold.toFixed(2)}</text>
          <defs>
            <linearGradient id="score-area" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" className="area-stop-a" /><stop offset="100%" className="area-stop-b" />
            </linearGradient>
          </defs>
          {area && <path d={area} className="series-area" fill="url(#score-area)" />}
          {path && <path d={path} className="series" />}
          {marks.map((a) => (
            <g key={a.id}>
              <circle cx={x(a.t)} cy={y(a.p)} r={5} className="alert-mark" />
              <text x={x(a.t)} y={y(a.p) - 9} className="tick alert-label" textAnchor="middle">alert</text>
            </g>
          ))}
          {hover && (
            <g>
              <line x1={x(hover.t)} x2={x(hover.t)} y1={PAD.t} y2={H - PAD.b} className="crosshair" />
              <circle cx={x(hover.t)} cy={y(hover.p)} r={4} className="hover-dot" />
            </g>
          )}
          {!visible.length && (
            <text x={w / 2} y={PAD.t + 26} className="tick" textAnchor="middle">Start a video or the webcam to see scores</text>
          )}
        </svg>
        {hover && (
          <div className="tooltip" style={{ left: Math.min(x(hover.t) + 10, w - 150), top: 8 }}>
            <div className="muted small">at {fmtTime(hover.t)}</div>
            <div><strong>{hover.p.toFixed(2)}</strong> P(theft)</div>
            {hover.veto != null && <div className="small">second opinion {hover.veto.toFixed(2)}</div>}
          </div>
        )}
      </div>
    </div>
  );
}
