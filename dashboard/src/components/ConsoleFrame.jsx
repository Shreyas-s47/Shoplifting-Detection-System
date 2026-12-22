/** Decorative shell shared by operation panels; never intercepts input. */
export default function ConsoleFrame() {
  return (
    <div className="review-chassis" aria-hidden="true">
      <span className="chassis-inner" />
      <i className="chassis-rail chassis-rail-left" />
      <i className="chassis-rail chassis-rail-right" />
      <i className="chassis-cap" />
      <i className="chassis-base" />
    </div>
  );
}
