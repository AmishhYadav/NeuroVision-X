import { CAVITY_LABEL, NO_CAVITY_SENTENCE, cavityState, modelName } from "../../../lib/afterTreatment";
import { formatMl } from "../../../lib/clinicalFormat";
import type { CavityComparison, ComparedExtra } from "./useCavityComparison";

function Scan({ title, extra }: { title: string; extra: ComparedExtra }) {
  const cavity = cavityState(extra.cavityMm3, null);
  return (
    <div className="flex min-w-0 flex-col gap-1">
      <dt className="text-xs text-text-dim">{title}</dt>
      <dd className="text-sm text-text-primary">
        {cavity?.kind === "volume" ? (
          <span className="font-mono text-base">{formatMl(cavity.mm3)}</span>
        ) : cavity ? (
          NO_CAVITY_SENTENCE
        ) : (
          "Not measured for this scan."
        )}
      </dd>
      {extra.model !== null && <dd className="text-xs text-text-secondary">Model: {modelName(extra.model)}</dd>}
    </div>
  );
}

/** The cavity of each scan, outside the tumour table: no change and no range are worked out for it. */
export function CavitySection({ comparison }: { comparison: CavityComparison }) {
  return (
    <section
      aria-labelledby="cavity-heading"
      data-testid="compare-cavity"
      className="mt-6 border-t border-dashed border-text-dim/50 pt-4 break-inside-avoid"
    >
      <h2 id="cavity-heading" className="text-base">
        {CAVITY_LABEL}
      </h2>
      <dl className="mt-3 grid gap-x-8 gap-y-4 sm:grid-cols-2 print:grid-cols-2">
        <Scan title="Earlier scan" extra={comparison.earlier} />
        <Scan title="Later scan" extra={comparison.later} />
      </dl>
    </section>
  );
}
