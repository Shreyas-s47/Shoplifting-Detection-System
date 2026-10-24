/** Live risk gauge: 270° arc of the latest P(theft), the alert threshold as a tick, level-coloured. */
const R = 78, CX = 100, CY = 100, START = 135, SWEEP = 270;

const polar = (deg, r = R) => {
  const a = (deg * Math.PI) / 180;
  return [CX + r * Math.cos(a), CY + r * Math.sin(a)];
};
const arc = (from, to) => {
  const [x1, y1] = polar(from), [x2, y2] = polar(to);
  return `M${x1.toFixed(2)},${y1.toFixed(2)} A${R},${R} 0 ${to - from > 180 ? 1 : 0} 1 ${x2.toFixed(2)},${y2.toFixed(2)}`;
};

export default function RiskDial({ value, threshold, running }) {
  const v = value == null ? 0 : Math.max(0, Math.min(1, value));
  const level = value == null ? "idle" : v >= threshold ? "high" : v >= threshold / 2 ? "mid" : "low";
  const label = { idle: running ? "Waiting for first check" : "No signal", low: "Low risk", mid: "Elevated", high: "Above threshold" }[level];
  const tick = START + SWEEP * threshold;
  const [tx1, ty1] = polar(tick, R - 14), [tx2, ty2] = polar(tick, R + 10);

  return (
    <div className="card dial-card">
      <div className="card-head"><h2>Live risk</h2><span className="muted tiny">latest 5-second check</span></div>
      <div className={`dial ${level}`}>
        <svg viewBox="0 0 200 172" role="meter" aria-valuemin={0} aria-valuemax={1} aria-valuenow={value ?? undefined}
             aria-label={`Theft probability ${value == null ? "unknown" : v.toFixed(2)}, ${label}`}>
          <defs>
            <linearGradient id="dial-grad" x1="0" y1="1" x2="1" y2="0">
              <stop offset="0%" className="dial-stop-a" />
              <stop offset="100%" className="dial-stop-b" />
            </linearGradient>
          </defs>
          <path d={arc(START, START + SWEEP)} className="dial-track" pathLength="100" />
          <path d={arc(START, START + SWEEP)} className="dial-value" pathLength="100"
                style={{ strokeDasharray: 100, strokeDashoffset: 100 - v * 100 }} />
          <line x1={tx1} y1={ty1} x2={tx2} y2={ty2} className="dial-tick" />
          <text x={CX} y={CY + 2} className="dial-number" textAnchor="middle">{value == null ? "--" : v.toFixed(2)}</text>
          <text x={CX} y={CY + 24} className="dial-caption" textAnchor="middle">P(theft)</text>
          <text x={CX} y={166} className="dial-tick-label" textAnchor="middle">threshold {threshold.toFixed(2)}</text>
        </svg>
        <div className="dial-level"><span className="dial-dot" aria-hidden />{label}</div>
      </div>
    </div>
  );
}
