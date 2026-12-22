import { useEffect, useMemo, useRef, useState } from "react";
import { Camera, Film, Play, Search, Square, Upload } from "lucide-react";
import { api } from "../api";
import ConsoleFrame from "./ConsoleFrame";

/** Choose what to watch (quick demo, any video, upload, webcam), start/stop, and the alert threshold. */
export default function SourcePanel({ status, settings, setSettings, toast, fail }) {
  const [kind, setKind] = useState("file");
  const [videos, setVideos] = useState([]);
  const [demos, setDemos] = useState([]);
  const [query, setQuery] = useState("");
  const [path, setPath] = useState("");
  const [cam, setCam] = useState(0);
  const [busy, setBusy] = useState(false);
  const [drag, setDrag] = useState(false);
  const [thr, setThr] = useState(settings?.threshold ?? 0.5);
  const fileInput = useRef(null);
  const running = status?.running;

  const loadVideos = () => api.videos().then(setVideos).catch(fail);
  useEffect(() => { loadVideos(); api.demos().then(setDemos).catch(() => {}); }, []);
  useEffect(() => { if (settings) setThr(settings.threshold); }, [settings?.threshold]);

  const groups = useMemo(() => {
    const q = query.toLowerCase();
    const g = {};
    for (const v of videos) if (!q || v.name.toLowerCase().includes(q)) (g[v.folder] ||= []).push(v);
    return g;
  }, [videos, query]);

  const run = async (fn) => {
    setBusy(true);
    try { await fn(); } catch (e) { fail(e); } finally { setBusy(false); }
  };
  const start = (body) => run(() => api.start(body));
  const startDemo = (d) => { setKind("file"); setPath(d.path); start({ kind: "file", path: d.path }); };
  const upload = (f) => run(async () => {
    const r = await api.upload(f);
    await loadVideos();
    setKind("file");
    setPath(r.path);
    toast({ kind: "info", title: "Video uploaded", body: `${r.name} is ready. Press Start.` });
  });
  const saveThr = () => api.patchSettings({ threshold: thr }).then((d) => setSettings(d.settings)).catch(fail);

  return (
    <div className="card source console-framed frame-quiet">
      <ConsoleFrame />
      <div className="source-head">
        <div>
          <span className="eyebrow">Input control</span>
          <h2>Camera source</h2>
        </div>
        <span className={"source-state " + (running ? "live" : "")}>
          <span className="pulse" aria-hidden />{running ? "Monitoring" : "Ready"}
        </span>
      </div>
      <div className="segmented" role="tablist" aria-label="Video source">
        <button role="tab" aria-selected={kind === "file"} className={kind === "file" ? "on" : ""} onClick={() => setKind("file")}>
          <Film size={16} aria-hidden /> Video file
        </button>
        <button role="tab" aria-selected={kind === "webcam"} className={kind === "webcam" ? "on" : ""} onClick={() => setKind("webcam")}>
          <Camera size={16} aria-hidden /> Webcam
        </button>
      </div>

      {kind === "file" ? (
        <>
          {demos.length > 0 && (
            <div className="demos">
              <span className="label">Quick demo</span>
              <div className="demo-chips">
                {demos.map((d) => (
                  <button key={d.path} className={`demo-chip ${d.expected}`} disabled={busy} onClick={() => startDemo(d)}
                          title={d.path}>
                    <Play size={14} aria-hidden /> {d.label}
                  </button>
                ))}
              </div>
            </div>
          )}
          <label className="label" htmlFor="video-search">Any video</label>
          <div className="input-icon">
            <Search size={16} aria-hidden />
            <input id="video-search" className="input" placeholder="Search by name…" value={query}
                   onChange={(e) => setQuery(e.target.value)} />
          </div>
          <select className="input" value={path} onChange={(e) => setPath(e.target.value)} aria-label="Video">
            <option value="">Choose a video ({videos.length})</option>
            {Object.entries(groups).map(([folder, vs]) => (
              <optgroup key={folder} label={folder}>
                {vs.map((v) => <option key={v.path} value={v.path}>{v.name} · {v.mb} MB</option>)}
              </optgroup>
            ))}
          </select>
          <div className={`dropzone ${drag ? "drag" : ""}`}
               onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
               onDragLeave={() => setDrag(false)}
               onDrop={(e) => { e.preventDefault(); setDrag(false); e.dataTransfer.files[0] && upload(e.dataTransfer.files[0]); }}>
            <Upload size={16} aria-hidden />
            <span>Drop a video here or</span>
            <button className="link" onClick={() => fileInput.current.click()} disabled={busy}>browse</button>
            <input ref={fileInput} type="file" accept="video/*" hidden onChange={(e) => e.target.files[0] && upload(e.target.files[0])} />
          </div>
        </>
      ) : (
        <div className="webcam">
          <label className="label" htmlFor="cam">Camera</label>
          <select id="cam" className="input" value={cam} onChange={(e) => setCam(e.target.value)}>
            {[0, 1, 2].map((i) => <option key={i} value={i}>Camera {i}{i === 0 ? " (built-in)" : ""}</option>)}
          </select>
          <p className="muted small">Act out browsing, or pocketing an item, in front of the camera.</p>
        </div>
      )}

      {running ? (
        <button className="btn danger block" onClick={() => run(api.stop)} disabled={busy}><Square size={16} aria-hidden /> Stop</button>
      ) : (
        <button className="btn primary block" disabled={busy || (kind === "file" && !path)}
                onClick={() => start(kind === "file" ? { kind, path } : { kind, index: Number(cam) })}>
          <Play size={16} aria-hidden /> Start {kind === "webcam" ? "webcam" : "video"}
        </button>
      )}

      <div className="thr">
        <label className="label" htmlFor="thr">Alert threshold <strong className="mono">{thr.toFixed(2)}</strong></label>
        <input id="thr" type="range" min="0.05" max="0.95" step="0.05" value={thr}
               onChange={(e) => setThr(Number(e.target.value))} onMouseUp={saveThr} onTouchEnd={saveThr} onKeyUp={saveThr} />
        <div className="thr-scale muted tiny"><span>catch more</span><span>fewer false alarms</span></div>
      </div>
    </div>
  );
}
