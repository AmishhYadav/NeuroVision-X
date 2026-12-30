import type { ReactNode } from "react";

/** From this length up, a wrapping table gives a value its own full line. */
const OWN_LINE_FROM = 36;

/**
 * A titled list of label / value rows, for raw values and provenance.
 * `wrap` is for values that are words or whole sentences: they break between
 * words, and a long one goes under its label instead of into a narrow column.
 */
export function KvTable({ title, rows, wrap = false }: { title: string; rows: [string, ReactNode][]; wrap?: boolean }) {
  return (
    <div className="min-w-0 break-inside-avoid">
      <h3 className="text-xs font-medium text-text-dim">{title}</h3>
      <dl className="mt-2 text-xs">
        {rows.map(([k, v]) => {
          const ownLine = wrap && typeof v === "string" && v.length >= OWN_LINE_FROM;
          const value = !wrap
            ? "max-w-[60%] text-right break-all"
            : ownLine
              ? "text-left [overflow-wrap:anywhere]"
              : "max-w-[60%] text-right";
          return (
            <div
              key={k}
              className={`border-t border-surface-seam/70 py-1.5 ${
                ownLine ? "flex flex-col gap-0.5" : "flex items-baseline justify-between gap-4"
              }`}
            >
              <dt className="min-w-0 text-text-secondary">{k}</dt>
              <dd className={`font-mono tabular text-text-primary ${value}`}>{v}</dd>
            </div>
          );
        })}
      </dl>
    </div>
  );
}
