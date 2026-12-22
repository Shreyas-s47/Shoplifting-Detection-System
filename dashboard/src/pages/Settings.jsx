import { useEffect, useState } from "react";
import { Bell, Cpu, Download, MessageCircle, Moon, SlidersHorizontal, Sun, Trash2 } from "lucide-react";
import { api } from "../api";
import { askNotifyPermission, beep, notifySupported } from "../notify";

export default function Settings({ status, settings, setSettings, stats, toast, fail, theme, setTheme, sound, setSound, desktop, setDesktop,
                                   whatsapp, setWhatsApp }) {
  const [thr, setThr] = useState(settings?.threshold ?? 0.5);
  const [cool, setCool] = useState(settings?.cooldown_s ?? 10);
  useEffect(() => { if (settings) { setThr(settings.threshold); setCool(settings.cooldown_s); } }, [settings]);

  const save = (body, msg) => api.patchSettings(body).then((d) => { setSettings(d.settings); toast({ kind: "info", title: msg, ms: 2500 }); }).catch(fail);
  const toggleDesktop = async () => {
    if (desktop) return setDesktop(false);
    const p = await askNotifyPermission();
    if (p === "granted") setDesktop(true);
    else toast({ kind: "error", title: "Desktop notifications blocked", body: "Allow notifications for this site in the browser settings." });
  };
  const clear = () => {
    if (!confirm(`Delete all ${stats.total} alerts and their review decisions? This cannot be undone.`)) return;
    api.clearAlerts().then(() => toast({ kind: "info", title: "All alerts deleted" })).catch(fail);
  };

  return (
    <div className="settings">
      <section className="card">
        <div className="card-head"><h2><SlidersHorizontal size={16} aria-hidden /> Detection</h2></div>
        <Field label="Alert threshold" value={thr.toFixed(2)}
               help="An alert is raised when P(theft) reaches this value. Lower catches more thefts but raises more false alarms. On held-out UCF footage, 0.30 gave about 2 false alarms per hour while catching about half of real thefts.">
          <input type="range" min="0.05" max="0.95" step="0.05" value={thr} onChange={(e) => setThr(Number(e.target.value))}
                 onMouseUp={() => save({ threshold: thr }, "Threshold saved")} onKeyUp={() => save({ threshold: thr }, "Threshold saved")}
                 onTouchEnd={() => save({ threshold: thr }, "Threshold saved")} aria-label="Alert threshold" />
        </Field>
        <Field label="Cooldown after an alert" value={`${cool} s`} help="No new alert from the same camera for this many seconds, so one incident is not reported many times.">
          <input type="range" min="0" max="60" step="5" value={cool} onChange={(e) => setCool(Number(e.target.value))}
                 onMouseUp={() => save({ cooldown_s: cool }, "Cooldown saved")} onKeyUp={() => save({ cooldown_s: cool }, "Cooldown saved")}
                 onTouchEnd={() => save({ cooldown_s: cool }, "Cooldown saved")} aria-label="Cooldown" />
        </Field>
        <Toggle label="Only check when a person is in view" checked={settings?.require_person ?? true}
                help="Skips empty scenes, which saves GPU time and avoids false alarms on shelves alone."
                onChange={(v) => save({ require_person: v }, v ? "Person filter on" : "Person filter off")} />
      </section>

      <section className="card">
        <div className="card-head"><h2><Bell size={16} aria-hidden /> Notifications</h2></div>
        <Toggle label="Alert sound" checked={sound} onChange={(v) => { setSound(v); if (v) beep(); }}
                help="Two short beeps when a new alert arrives." />
        <Toggle label="Desktop notifications" checked={desktop} onChange={toggleDesktop} disabled={!notifySupported()}
                help={notifySupported() ? "Shows a system notification when the dashboard is in the background." : "Not supported by this browser."} />
      </section>

      <WhatsAppSettings whatsapp={whatsapp} setWhatsApp={setWhatsApp} fail={fail} />

      <section className="card">
        <div className="card-head"><h2>{theme === "dark" ? <Moon size={16} aria-hidden /> : <Sun size={16} aria-hidden />} Appearance</h2></div>
        <div className="segmented" role="radiogroup" aria-label="Theme">
          {["dark", "light"].map((t) => (
            <button key={t} role="radio" aria-checked={theme === t} className={theme === t ? "on" : ""} onClick={() => setTheme(t)}>
              {t === "dark" ? <Moon size={16} aria-hidden /> : <Sun size={16} aria-hidden />} {t === "dark" ? "Dark" : "Light"}
            </button>
          ))}
        </div>
      </section>

      <section className="card">
        <div className="card-head"><h2><Download size={16} aria-hidden /> Data</h2></div>
        <p className="muted small">{stats.total} alerts stored: {stats.pending} to review, {stats.theft} confirmed, {stats.false_alarm} false alarms.</p>
        <div className="row wrap">
          <a className="btn" href={api.csvUrl} download><Download size={16} aria-hidden /> Export incident log (CSV)</a>
          <button className="btn danger" onClick={clear} disabled={!stats.total}><Trash2 size={16} aria-hidden /> Delete all alerts</button>
        </div>
      </section>

      <section className="card">
        <div className="card-head"><h2><Cpu size={16} aria-hidden /> Model and system</h2></div>
        <dl className="facts">
          <dt>Verifier</dt><dd>{status?.model ?? "--"}</dd>
          <dt>Time per check</dt><dd className="mono">{status?.avg_latency_ms != null ? `${status.avg_latency_ms} ms` : "--"}</dd>
          <dt>Window</dt><dd>{settings ? `${settings.window_s} s, checked every ${settings.stride_s} s` : "--"}</dd>
          <dt>Shortcuts (Review page)</dt><dd><kbd>J</kbd>/<kbd>K</kbd> move · <kbd>T</kbd> theft · <kbd>F</kbd> false alarm · <kbd>U</kbd> undo · <kbd>N</kbd> note · <kbd>?</kbd> help</dd>
        </dl>
      </section>
    </div>
  );
}

const WHATSAPP_STATUS = {
  not_configured: "Not set up. Set SHOP_WHATSAPP_TO (or artifacts/whatsapp/recipient.txt) on the backend and restart it.",
  off: "Off. New alerts stay in the dashboard and are not sent.",
  opening: "Connecting to WhatsApp in the background…",
  link_required: "Link your WhatsApp account to send queued review clips.",
  pairing: "On your phone, open WhatsApp → Linked devices → Link a device, then scan the QR in Chrome.",
  linked: "Account linked. New review clips send in the background.",
  closed: "WhatsApp disconnected. Retry to resume delivery.",
};

const WHATSAPP_ACTION = {
  link_required: "Show sign-in QR",
  closed: "Retry connection",
  error: "Retry connection",
};

function WhatsAppSettings({ whatsapp, setWhatsApp, fail }) {
  const [busy, setBusy] = useState(false);
  const configured = Boolean(whatsapp?.recipient);
  const enabled = configured && whatsapp.enabled;
  const toggle = (on) => {
    if (busy) return;
    setBusy(true);
    Promise.resolve(setWhatsApp(on)).finally(() => setBusy(false));
  };

  return (
    <section className="card">
      <div className="card-head"><h2><MessageCircle size={16} aria-hidden /> WhatsApp alerts</h2></div>
      <Toggle label="Send review clips to WhatsApp" checked={enabled} disabled={!configured || busy} onChange={toggle}
              help={configured
                ? <>Each new alert is sent to <strong className="mono">{whatsapp.recipient}</strong>. Turning this off cancels clips still waiting to send; alerts keep appearing here.</>
                : "Needs a recipient number on the backend first."} />
      <p className="muted small" aria-live="polite">
        {whatsapp ? (whatsapp.detail || WHATSAPP_STATUS[whatsapp.state]) : "Checking WhatsApp connection…"}
      </p>
      {enabled && WHATSAPP_ACTION[whatsapp.state] && (
        <button className="btn" onClick={() => api.openWhatsApp().catch(fail)}>
          {WHATSAPP_ACTION[whatsapp.state]}
        </button>
      )}
    </section>
  );
}

function Field({ label, value, help, children }) {
  return (
    <div className="field">
      <div className="field-top"><span className="label">{label}</span><strong className="mono">{value}</strong></div>
      {children}
      <p className="muted tiny">{help}</p>
    </div>
  );
}

function Toggle({ label, checked, onChange, help, disabled }) {
  return (
    <div className="field toggle-field">
      <div className="field-top">
        <span className="label">{label}</span>
        <button role="switch" aria-checked={checked} aria-label={label} className={`switch ${checked ? "on" : ""}`}
                disabled={disabled} onClick={() => onChange(!checked)}><span /></button>
      </div>
      {help && <p className="muted tiny">{help}</p>}
    </div>
  );
}
