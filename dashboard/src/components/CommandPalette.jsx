import { useEffect, useMemo, useRef, useState } from "react";
import { CornerDownLeft, Search } from "lucide-react";

/** Ctrl/Cmd+K launcher: type to filter, arrows to move, Enter to run, Esc to close. */
export default function CommandPalette({ open, onClose, actions }) {
  const [query, setQuery] = useState("");
  const [active, setActive] = useState(0);
  const input = useRef(null);
  const list = useRef(null);

  useEffect(() => {
    if (open) { setQuery(""); setActive(0); setTimeout(() => input.current?.focus(), 0); }
  }, [open]);

  const shown = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return actions;
    const score = (a) => {
      const text = `${a.label} ${a.group} ${a.keywords || ""}`.toLowerCase();
      if (text.includes(q)) return 2 + (a.label.toLowerCase().startsWith(q) ? 1 : 0);
      let i = 0; // subsequence match, e.g. "thd" -> "theft demo"
      for (const ch of text) if (ch === q[i]) i += 1;
      return i === q.length ? 1 : 0;
    };
    return actions.map((a) => [score(a), a]).filter(([s]) => s > 0).sort((x, y) => y[0] - x[0]).map(([, a]) => a);
  }, [actions, query]);

  useEffect(() => { setActive(0); }, [query]);
  useEffect(() => { list.current?.querySelector(`[data-i="${active}"]`)?.scrollIntoView({ block: "nearest" }); }, [active]);

  if (!open) return null;
  const run = (a) => { onClose(); a.run(); };
  const onKey = (e) => {
    if (e.key === "ArrowDown") { e.preventDefault(); setActive((i) => Math.min(shown.length - 1, i + 1)); }
    else if (e.key === "ArrowUp") { e.preventDefault(); setActive((i) => Math.max(0, i - 1)); }
    else if (e.key === "Enter" && shown[active]) { e.preventDefault(); run(shown[active]); }
    else if (e.key === "Escape") { e.preventDefault(); onClose(); }
  };

  let lastGroup = null;
  return (
    <div className="palette-backdrop" onMouseDown={onClose}>
      <div className="palette" role="dialog" aria-label="Command palette" onMouseDown={(e) => e.stopPropagation()}>
        <div className="palette-input">
          <Search size={18} aria-hidden />
          <input ref={input} value={query} onChange={(e) => setQuery(e.target.value)} onKeyDown={onKey}
                 placeholder="Type a command or search…" role="combobox" aria-expanded="true" aria-controls="palette-list"
                 aria-activedescendant={shown[active] ? `cmd-${shown[active].id}` : undefined} />
          <kbd>Esc</kbd>
        </div>
        <ul className="palette-list" id="palette-list" role="listbox" ref={list}>
          {shown.map((a, i) => {
            const header = a.group !== lastGroup ? (lastGroup = a.group) : null;
            const Icon = a.icon;
            return (
              <li key={a.id} role="presentation">
                {header && <div className="palette-group">{header}</div>}
                <button id={`cmd-${a.id}`} data-i={i} role="option" aria-selected={i === active}
                        className={`palette-item ${i === active ? "on" : ""}`} onMouseEnter={() => setActive(i)} onClick={() => run(a)}>
                  {Icon && <Icon size={16} aria-hidden />}
                  <span className="palette-label">{a.label}</span>
                  {a.hint && <span className="palette-hint">{a.hint}</span>}
                  {i === active && <CornerDownLeft size={14} aria-hidden className="palette-enter" />}
                </button>
              </li>
            );
          })}
          {!shown.length && <li className="palette-empty">No matching command</li>}
        </ul>
      </div>
    </div>
  );
}
