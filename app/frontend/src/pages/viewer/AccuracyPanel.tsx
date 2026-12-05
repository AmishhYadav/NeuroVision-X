import type { CaseMetrics } from "../../api";
import { BarRow, BarRowsSkeleton } from "./BarRow";
import { REGION_NAME, REGION_ORDER, barFraction, fmt, hd95Scale } from "./metrics";

interface AccuracyPanelProps {
  /** null while the case is loading or when it has no ground truth; `loading` tells them apart. */
  metrics: CaseMetrics | null;
  loading: boolean;
}

const STEP = 0.07;

/**
 * Dice and HD95 for the three regions, as bars that draw in with the number
 * beside them. Dice is drawn on its natural 0 to 1 scale. HD95 is a distance
 * where shorter is better, so its bars run to a stated end (see hd95Scale)
 * rather than to the largest value. Numbers are formatted exactly as the old
 * table did (3 and 2 decimals), and the footnotes explain the two marks that
 * change how a number must be read.
 */
export function AccuracyPanel({ metrics, loading }: AccuracyPanelProps) {
  if (loading) {
    return (
      <div className="flex flex-col gap-6" role="status" aria-label="Loading accuracy">
        <BarRowsSkeleton />
        <BarRowsSkeleton />
      </div>
    );
  }
  if (!metrics) {
    return (
      <p className="text-[13px] leading-relaxed text-text-secondary">
        No ground truth for this case, so there is nothing to score the prediction against.
      </p>
    );
  }

  const anyGtEmpty = REGION_ORDER.some((r) => metrics.gt_empty[r]);
  const anyHd95Missing = REGION_ORDER.some((r) => metrics.hd95[r] === null || metrics.hd95[r] === undefined);
  const scale = hd95Scale(REGION_ORDER.map((r) => metrics.hd95[r]));

  return (
    <div className="flex flex-col gap-6">
      <section aria-labelledby="accuracy-dice">
        <h3 id="accuracy-dice" className="text-[13px] font-semibold text-text-primary">
          Dice
        </h3>
        <p className="mt-0.5 mb-3 text-xs text-text-dim">How well the prediction overlaps the truth. 1 is a perfect match.</p>
        <ul className="flex flex-col gap-3.5">
          {REGION_ORDER.map((region, i) => {
            const empty = metrics.gt_empty[region];
            return (
              <BarRow
                key={region}
                label={REGION_NAME[region]}
                code={region}
                value={`${fmt(metrics.dice[region], 3)}${empty ? "*" : ""}`}
                title={
                  empty ? "Ground truth is empty for this region; Dice is scored empty-vs-empty." : undefined
                }
                fraction={barFraction(metrics.dice[region], 1)}
                delay={0.1 + i * STEP}
                fill="bg-text-secondary"
              />
            );
          })}
        </ul>
      </section>

      <section aria-labelledby="accuracy-hd95">
        <h3 id="accuracy-hd95" className="text-[13px] font-semibold text-text-primary">
          HD95, in millimetres
        </h3>
        <p className="mt-0.5 mb-3 text-xs text-text-dim">
          The 95th-percentile gap between the two surfaces. Shorter is better; bars run from 0 to {scale} mm.
        </p>
        <ul className="flex flex-col gap-3.5">
          {REGION_ORDER.map((region, i) => (
            <BarRow
              key={region}
              label={REGION_NAME[region]}
              code={region}
              value={fmt(metrics.hd95[region], 2)}
              fraction={barFraction(metrics.hd95[region], scale)}
              delay={0.3 + i * STEP}
              fill="bg-text-secondary"
            />
          ))}
        </ul>
      </section>

      {/* Footnotes, not tooltips: a tooltip is invisible in a screenshot and
          unreachable on a projector, and both marks change how a number must
          be read. */}
      <div className="flex flex-col gap-1 border-t border-surface-seam pt-3 text-xs leading-snug text-text-dim">
        <p>Dice and HD95 come from scripts/evaluate.py at overlap 0.5. HD95 is in millimetres.</p>
        {anyGtEmpty && (
          <p>
            <span className="text-text-secondary">*</span> ground truth is empty for this region, so Dice is scored
            empty-vs-empty rather than by real overlap.
          </p>
        )}
        {anyHd95Missing && (
          <p>
            <span className="text-text-secondary">—</span> HD95 is undefined when exactly one of prediction and ground
            truth is empty; there is no surface to measure against.
          </p>
        )}
      </div>
    </div>
  );
}
