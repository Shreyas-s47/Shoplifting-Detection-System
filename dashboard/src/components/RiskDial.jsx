/** Instrument-style risk gauge; the needle and arc follow the actual score. */
const R = 78, CX = 100, CY = 100, START = 180, SWEEP = 180;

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
          <path d="M12 100 A88 88 0 0 1 188 100 L188 112 L12 112 Z" className="dial-face" />
          <path d={arc(START, START + SWEEP)} className="dial-track" pathLength="100" />
          <path d={arc(START, START + SWEEP)} className="dial-value" pathLength="100"
                style={{ strokeDasharray: 100, strokeDashoffset: 100 - v * 100 }} />
          {Array.from({ length: 31 }, (_, i) => {
            const angle = START + i * SWEEP / 30;
            const [x1, y1] = polar(angle, R - 11);
            const [x2, y2] = polar(angle, R - (i % 5 === 0 ? 20 : 16));
            return <line key={i} x1={x1} y1={y1} x2={x2} y2={y2} className="dial-graduation" />;
          })}
          <line x1={tx1} y1={ty1} x2={tx2} y2={ty2} className="dial-tick" />
          <circle cx="100" cy="66" r="14" className="dial-emblem" />
          <path d="M100 56 L108 60 L106 69 L100 75 L94 69 L92 60 Z" className="dial-shield" />
          <line x1="100" y1="100" x2="45" y2="100" className="dial-needle" style={{ transform: `rotate(${v * 180}deg)` }} />
          <circle cx="100" cy="100" r="5" className="dial-hub" />
          <text x={CX} y="143" className="dial-number" textAnchor="middle">{value == null ? "--" : v.toFixed(2)}</text>
          <text x={CX} y="162" className="dial-caption" textAnchor="middle">threshold {threshold.toFixed(2)}</text>
        </svg>
        <div className="dial-level"><span className="dial-dot" aria-hidden />{label}</div>
      </div>
    </div>
  );
}
