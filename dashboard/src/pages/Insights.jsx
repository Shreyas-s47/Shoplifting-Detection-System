import { useEffect, useMemo, useRef, useState } from "react";
import { CheckCircle2, Clock, Hourglass, ShieldAlert, Sparkles, Target, XCircle } from "lucide-react";
import { fmtDuration, useCountUp } from "../api";
import ConsoleFrame from "../components/ConsoleFrame";

const BUCKETS = [[60, "minute"], [300, "5 minutes"], [900, "15 minutes"], [3600, "hour"], [86400, "day"]];

export default function Insights({ alerts }) {
  const m = useMemo(() => {
    const reviewed = alerts.filter((a) => a.status !== "pending");
    const theft = alerts.filter((a) => a.status === "theft").length;
    const fa = alerts.filter((a) => a.status === "false_alarm").length;
    const waits = reviewed.filter((a) => a.reviewed).map((a) => a.reviewed - a.created).sort((x, y) => x - y);
    const median = waits.length ? waits[Math.floor(waits.length / 2)] : null;
    const bySource = {};
    for (const a of alerts) {
      const s = (bySource[a.source] ||= { source: a.source, total: 0, theft: 0, false_alarm: 0, pending: 0 });
      s.total += 1;
      s[a.status] += 1;
    }
    return { theft, fa, pending: alerts.length - reviewed.length, reviewed: reviewed.length,
             precision: theft + fa ? theft / (theft + fa) : null, median,
             sources: Object.values(bySource).sort((x, y) => y.total - x.total) };
  }, [alerts]);

  if (!alerts.length) {
    return (
      <div className="card empty big">
        <ShieldAlert size={36} aria-hidden />
        <p><strong>No alerts yet</strong></p>
        <p className="muted small">Run a video or the webcam from Monitor. Numbers here update as staff review alerts.</p>
      </div>
    );
  }

  return (
    <div className="insights">
      <Summary alerts={alerts} m={m} />
      <div className="kpis">
        <Kpi icon={ShieldAlert} label="Alerts raised" num={alerts.length} />
        <Kpi icon={Hourglass} label="Waiting for review" num={m.pending} tone={m.pending ? "warn" : ""} />
        <Kpi icon={CheckCircle2} label="Confirmed thefts" num={m.theft} />
        <Kpi icon={XCircle} label="False alarms" num={m.fa} />
        <Kpi icon={Target} label="Staff-measured precision" num={m.precision == null ? null : m.precision * 100}
             fmt={(v) => `${Math.round(v)}%`} hint="confirmed ÷ reviewed" />
        <Kpi icon={Clock} label="Median time to review" num={m.median} fmt={fmtDuration} />
      </div>
      <AlertsOverTime alerts={alerts} />
      <div className="card">
        <div className="card-head"><h2>By source</h2><span className="muted tiny">{m.sources.length} sources</span></div>
        <div className="table-wrap">
          <table className="table">
            <thead><tr><th>Source</th><th className="num">Alerts</th><th className="num">Confirmed</th>
              <th className="num">False alarms</th><th className="num">To review</th><th className="num">Precision</th></tr></thead>
            <tbody>
              {m.sources.map((s) => (
                <tr key={s.source}>
                  <td>{s.source}</td><td className="num">{s.total}</td><td className="num">{s.theft}</td>
                  <td className="num">{s.false_alarm}</td><td className="num">{s.pending}</td>
                  <td className="num">{s.theft + s.false_alarm ? `${Math.round((100 * s.theft) / (s.theft + s.false_alarm))}%` : "--"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
      <p className="muted tiny">Precision here is measured from staff decisions on this machine, so it reflects your cameras,
        not the offline test set.</p>
    </div>
  );
}

function Kpi({ icon: Icon, label, num, fmt = (v) => Math.round(v), hint, tone = "" }) {
  const shown = useCountUp(num ?? 0);
  return (
    <div className={`card kpi ${tone}`}>
      <span className="kpi-icon"><Icon size={18} aria-hidden /></span>
      <div className="kpi-value mono">{num == null ? "--" : fmt(shown)}</div>
      <div className="muted small">{label}</div>
      {hint && <div className="muted tiny">{hint}</div>}
    </div>
  );
}

/** One plain-English sentence about the session, built only from the stored alerts. */
function Summary({ alerts, m }) {
  const first = Math.min(...alerts.map((a) => a.created));
  const since = new Date(first * 1000).toLocaleString([], { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
  const top = m.sources[0];
  return (
    <div className="card summary console-framed frame-quiet">
      <ConsoleFrame />
      <Sparkles size={18} aria-hidden className="summary-icon" />
      <p>
        Since <strong>{since}</strong>: <strong>{alerts.length}</strong> alert{alerts.length === 1 ? "" : "s"} from{" "}
        {m.sources.length} source{m.sources.length === 1 ? "" : "s"}.{" "}
        {m.reviewed ? <>Staff reviewed <strong>{m.reviewed}</strong>: {m.theft} confirmed, {m.fa} false alarm{m.fa === 1 ? "" : "s"}
          {m.precision != null && <> (precision <strong>{Math.round(m.precision * 100)}%</strong>)</>}. </> : "None reviewed yet. "}
        {m.pending > 0 && <><strong>{m.pending}</strong> still waiting. </>}
        Busiest source: <strong>{top.source}</strong> ({top.total}).
      </p>
    </div>
  );
}

/** Single-series bar chart: alerts per time bucket, with a hover tooltip and a table view. */
function AlertsOverTime({ alerts }) {
  const wrap = useRef(null);
  const [w, setW] = useState(640);
  const [hover, setHover] = useState(null);
  useEffect(() => {
    const ro = new ResizeObserver(([e]) => setW(Math.max(280, e.contentRect.width)));
    ro.observe(wrap.current);
    return () => ro.disconnect();
  }, []);

  const { bars, unit } = useMemo(() => {
    const ts = alerts.map((a) => a.created);
    const lo = Math.min(...ts), hi = Math.max(...ts);
    const [size, unitName] = BUCKETS.find(([s]) => (hi - lo) / s <= 24) || BUCKETS[BUCKETS.length - 1];
    const tz = -new Date().getTimezoneOffset() * 60; // seconds east of UTC (IST is +5:30)
    const start = Math.floor((lo + tz) / size) * size - tz;
    const n = Math.max(1, Math.floor((hi - start) / size) + 1);
    const b = Array.from({ length: n }, (_, i) => ({ t: start + i * size, total: 0, theft: 0, false_alarm: 0, pending: 0 }));
    for (const a of alerts) {
      const x = b[Math.floor((a.created - start) / size)];
      x.total += 1;
      x[a.status] += 1;
    }
    return { bars: b, unit: unitName };
  }, [alerts]);

  const H = 210, P = { l: 38, r: 16, t: 16, b: 32 };
  const maxY = Math.max(1, ...bars.map((b) => b.total));
  const yTicks = [...new Set([0, Math.ceil(maxY / 2), maxY])];
  const slot = (w - P.l - P.r) / bars.length;
  const bw = Math.max(2, Math.min(28, slot - 2));
  const y = (v) => P.t + (1 - v / maxY) * (H - P.t - P.b);
  const label = (t) => unit === "day"
    ? new Date(t * 1000).toLocaleDateString([], { month: "short", day: "numeric" })
    : new Date(t * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  const every = Math.ceil(bars.length / Math.max(1, Math.floor((w - P.l) / 70)));

  return (
    <div className="card">
      <div className="card-head"><h2>Alerts per {unit}</h2><span className="muted tiny">hover a bar for the review outcome</span></div>
      <div ref={wrap} className="chart-wrap">
        <svg width={w} height={H} role="img" aria-label={`Alerts per ${unit}`} onMouseLeave={() => setHover(null)}>
          {yTicks.map((g) => (
            <g key={g}>
              <line x1={P.l} x2={w - P.r} y1={y(g)} y2={y(g)} className={g === 0 ? "axis" : "grid"} />
              <text x={P.l - 6} y={y(g) + 4} className="tick" textAnchor="end">{g}</text>
            </g>
          ))}
          {bars.map((b, i) => {
            const x = P.l + i * slot + (slot - bw) / 2;
            const h = y(0) - y(b.total);
            const r = Math.min(4, h, bw / 2);
            return (
              <g key={b.t} onMouseEnter={() => setHover({ ...b, x: x + bw / 2 })}>
                <rect x={P.l + i * slot} y={P.t} width={slot} height={H - P.t - P.b} fill="transparent" />
                {b.total > 0 && <path className={`bar ${hover && hover.t === b.t ? "on" : ""}`}
                  d={`M${x},${y(0)} v${-(h - r)} q0,${-r} ${r},${-r} h${bw - 2 * r} q${r},0 ${r},${r} v${h - r} z`} />}
                {i % every === 0 && <text x={x + bw / 2} y={H - 8} className="tick" textAnchor="middle">{label(b.t)}</text>}
              </g>
            );
          })}
        </svg>
        {hover && (
          <div className="tooltip" style={{ left: Math.min(Math.max(0, hover.x - 70), w - 170), top: 6 }}>
            <div className="muted tiny">{label(hover.t)}</div>
            <div><strong>{hover.total}</strong> alerts</div>
            <div className="tiny">{hover.theft} confirmed · {hover.false_alarm} false · {hover.pending} to review</div>
          </div>
        )}
      </div>
      <details className="table-toggle">
        <summary className="small">Show as table</summary>
        <div className="table-wrap">
          <table className="table">
            <thead><tr><th>Time</th><th className="num">Alerts</th><th className="num">Confirmed</th><th className="num">False alarms</th><th className="num">To review</th></tr></thead>
            <tbody>{bars.filter((b) => b.total).map((b) => (
              <tr key={b.t}><td>{label(b.t)}</td><td className="num">{b.total}</td><td className="num">{b.theft}</td>
                <td className="num">{b.false_alarm}</td><td className="num">{b.pending}</td></tr>))}</tbody>
          </table>
        </div>
      </details>
    </div>
  );
}
