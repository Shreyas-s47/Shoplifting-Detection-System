import { useEffect, useMemo, useRef, useState } from "react";
import { api } from "./api";

/** Source picker (video file or webcam), start/stop, and the live alert threshold. */
export default function Controls({ status, settings, onError }) {
  const [kind, setKind] = useState("file");
  const [videos, setVideos] = useState([]);
  const [query, setQuery] = useState("");
  const [path, setPath] = useState("");
  const [cam, setCam] = useState(0);
  const [busy, setBusy] = useState(false);
  const [thr, setThr] = useState(settings?.threshold ?? 0.5);
  const fileInput = useRef(null);

  const loadVideos = () => api.videos().then(setVideos).catch((e) => onError(e.message));
  useEffect(() => { loadVideos(); }, []);
  useEffect(() => { if (settings) setThr(settings.threshold); }, [settings?.threshold]);

  const groups = useMemo(() => {
    const q = query.toLowerCase();
    const g = {};
    for (const v of videos) if (!q || v.name.toLowerCase().includes(q)) (g[v.folder] ||= []).push(v);
    return g;
  }, [videos, query]);

  const run = async (fn) => {
    setBusy(true);
    try { await fn(); onError(null); } catch (e) { onError(e.message); } finally { setBusy(false); }
  };
  const start = () => run(() => api.start(kind === "file" ? { kind, path } : { kind, index: Number(cam) }));
  const upload = (f) => run(async () => {
    const r = await api.upload(f);
    await loadVideos();
    setPath(r.path);
    setKind("file");
  });

  return (
    <div className="card controls">
      <div className="tabs" role="tablist">
        <button className={kind === "file" ? "tab on" : "tab"} onClick={() => setKind("file")}>Video file</button>
        <button className={kind === "webcam" ? "tab on" : "tab"} onClick={() => setKind("webcam")}>Webcam</button>
      </div>

      {kind === "file" ? (
        <div className="row wrap">
          <input className="input grow" placeholder="Search videos…" value={query} onChange={(e) => setQuery(e.target.value)} />
          <select className="input grow2" value={path} onChange={(e) => setPath(e.target.value)} aria-label="Video">
            <option value="">Choose a video ({videos.length})</option>
            {Object.entries(groups).map(([folder, vs]) => (
              <optgroup key={folder} label={folder}>
                {vs.map((v) => <option key={v.path} value={v.path}>{v.name} · {v.mb} MB</option>)}
              </optgroup>
            ))}
          </select>
          <button className="btn" onClick={() => fileInput.current.click()} disabled={busy}>Upload…</button>
          <input ref={fileInput} type="file" accept="video/*" hidden
                 onChange={(e) => e.target.files[0] && upload(e.target.files[0])} />
        </div>
      ) : (
        <div className="row">
          <label className="muted small" htmlFor="cam">Camera</label>
          <select id="cam" className="input" value={cam} onChange={(e) => setCam(e.target.value)}>
            {[0, 1, 2].map((i) => <option key={i} value={i}>Camera {i}{i === 0 ? " (built-in)" : ""}</option>)}
          </select>
          <span className="muted small">Act out browsing / pocketing in front of the laptop camera.</span>
        </div>
      )}

      <div className="row">
        {status?.running ? (
          <button className="btn danger" onClick={() => run(api.stop)} disabled={busy}>■ Stop</button>
        ) : (
          <button className="btn primary" onClick={start} disabled={busy || (kind === "file" && !path)}>▶ Start</button>
        )}
        <label className="thr">
          <span className="muted small">Alert threshold</span>
          <input type="range" min="0.05" max="0.95" step="0.05" value={thr}
                 onChange={(e) => setThr(Number(e.target.value))}
                 onMouseUp={() => api.patchSettings({ threshold: thr })}
                 onKeyUp={() => api.patchSettings({ threshold: thr })} />
          <strong>{thr.toFixed(2)}</strong>
        </label>
      </div>
      <p className="muted small hint">
        Lower = catches more, more false alarms. On held-out UCF footage, ~0.9 kept the 2B model under 5 false alarms per hour.
      </p>
    </div>
  );
}
