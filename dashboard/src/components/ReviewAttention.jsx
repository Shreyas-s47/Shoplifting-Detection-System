import { useEffect, useState } from "react";
import { createPortal } from "react-dom";

export default function ReviewAttention() {
  const [surface, setSurface] = useState(() => document.fullscreenElement || document.body);

  useEffect(() => {
    const syncSurface = () => setSurface(document.fullscreenElement || document.body);
    document.addEventListener("fullscreenchange", syncSurface);
    syncSurface();
    return () => document.removeEventListener("fullscreenchange", syncSurface);
  }, []);

  return createPortal(<div className="review-attention" aria-hidden="true" />, surface);
}
