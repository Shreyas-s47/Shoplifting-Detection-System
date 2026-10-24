import { AlertTriangle, Info, X, XCircle } from "lucide-react";

const ICON = { alert: AlertTriangle, error: XCircle, info: Info };

/** Bottom-right stack; each toast auto-dismisses (the bar shows the time left). Polite live region for screen readers. */
export default function Toasts({ toasts, dismiss }) {
  return (
    <div className="toasts" role="status" aria-live="polite">
      {toasts.map((t) => {
        const Icon = ICON[t.kind] || Info;
        return (
          <div key={t.id} className={`toast ${t.kind}`}>
            <Icon size={18} className="toast-icon" aria-hidden />
            <div className="toast-text">
              <strong>{t.title}</strong>
              {t.body && <span>{t.body}</span>}
            </div>
            {t.action && (
              <button className="btn small primary" onClick={() => { t.action.run(); dismiss(t.id); }}>{t.action.label}</button>
            )}
            <button className="icon-btn small" onClick={() => dismiss(t.id)} aria-label="Dismiss"><X size={16} /></button>
            <span className="toast-bar" style={{ animationDuration: `${t.ms}ms` }} aria-hidden />
          </div>
        );
      })}
    </div>
  );
}
