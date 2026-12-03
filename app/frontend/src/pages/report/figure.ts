// Splits an already-formatted figure ("143.8 mL", "89.4%", "1") into the number
// it starts with and the rest, so the hero can count up TO it. The text shown
// when the count ends is the original string, so the animation can never end
// on a different number than the report's formatter produced.

export interface Figure {
  /** The value the count rises to. */
  value: number;
  /** Digits after the decimal point in the original. */
  decimals: number;
  /** Everything after the number: " mL", "%", "". */
  suffix: string;
}

const FIGURE = /^(\d+)(?:\.(\d+))?(.*)$/;

/** null for anything that is not a plain unsigned number with a suffix ("left", "—", "−2.0 mm"): those are shown as they are. */
export function parseFigure(text: string): Figure | null {
  const m = FIGURE.exec(text.trim());
  if (!m) return null;
  const decimals = m[2]?.length ?? 0;
  const value = Number(m[2] ? `${m[1]}.${m[2]}` : m[1]);
  return Number.isFinite(value) ? { value, decimals, suffix: m[3] } : null;
}

/** The text at a point on the way up: the same decimals and suffix as the final one. */
export function figureAt(figure: Figure, progress: number): string {
  return `${(figure.value * progress).toFixed(figure.decimals)}${figure.suffix}`;
}
