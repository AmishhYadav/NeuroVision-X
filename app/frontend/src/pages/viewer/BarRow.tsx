import { GrowIn } from "../../components/workspace/motionKit";

interface BarRowProps {
  /** Visible name on the left, e.g. "Whole tumour". */
  label: string;
  /** The short code beside it, set in mono ("WT"). */
  code?: string;
  /** The number as text, exactly as formatted by `fmt` (or "—"). */
  value: string;
  /** Bar length as a 0..1 share of the scale, or null for no bar (a missing value). */
  fraction: number | null;
  /** Seconds before the bar starts drawing, so rows arrive one after another. */
  delay: number;
  fill: string;
  title?: string;
}

/**
 * One measurement: name and number on one line, a bar under it that draws in
 * from the left. The bar is decoration for the eye (hidden from assistive
 * tech); the number is the data and is always printed.
 */
export function BarRow({ label, code, value, fraction, delay, fill, title }: BarRowProps) {
  return (
    <li className="flex flex-col gap-1.5">
      <div className="flex items-baseline justify-between gap-3">
        <span className="text-[13px] text-text-secondary">
          {label}
          {code && <span className="ml-1.5 font-mono text-xs text-text-dim">{code}</span>}
        </span>
        <span title={title} className="font-mono text-[13px] text-text-primary tabular">
          {value}
        </span>
      </div>
      <div aria-hidden="true" className="h-1.5 rounded-full bg-surface-seam">
        {fraction !== null && (
          <GrowIn
            delay={delay}
            className={`h-full rounded-full ${fill}`}
            style={{ width: `${fraction * 100}%`, minWidth: fraction > 0 ? "0.25rem" : undefined }}
          />
        )}
      </div>
    </li>
  );
}

/** Rows shaped like the real ones while a case is still loading (no layout shift when the numbers arrive). */
export function BarRowsSkeleton({ count = 3 }: { count?: number }) {
  return (
    <ul aria-hidden="true" className="flex flex-col gap-3.5">
      {Array.from({ length: count }, (_, i) => (
        <li key={i} className="flex flex-col gap-2">
          <span className="h-3.5 w-2/3 animate-pulse rounded bg-surface-raised motion-reduce:animate-none" />
          <span className="h-1.5 w-full animate-pulse rounded-full bg-surface-raised motion-reduce:animate-none" />
        </li>
      ))}
    </ul>
  );
}
