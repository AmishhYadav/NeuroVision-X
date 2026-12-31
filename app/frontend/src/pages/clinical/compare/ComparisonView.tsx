import type { VisitChange } from "../../../api";
import { comparisonSentence } from "../../../lib/visitChange";
import { CavitySection } from "./CavitySection";
import { ChangeTable } from "./ChangeTable";
import { ScanSummary } from "./ScanSummary";
import { useCavityComparison } from "./useCavityComparison";

/** The loaded comparison, in reading order: who and when, the two scans, what to watch, the numbers. */
export function ComparisonView({ change }: { change: VisitChange }) {
  const { earlier, later, error, cautions } = change;
  const cavity = useCavityComparison(change);
  return (
    <>
      <p className="eyebrow">Comparison of two scans</p>
      <h1 className="mt-1 text-2xl break-words">ID {later.patient_id}</h1>
      <p className="mt-1 text-base text-text-secondary">{comparisonSentence(change)}</p>

      <ul className="mt-6 grid gap-x-8 border-t border-surface-seam sm:grid-cols-2 print:grid-cols-2">
        <ScanSummary title="Earlier scan" study={earlier} />
        <ScanSummary title="Later scan" study={later} />
      </ul>

      {cautions.length > 0 && (
        <section aria-labelledby="cautions-heading" className="mt-6">
          <h2 id="cautions-heading" className="text-base">
            Before reading the numbers
          </h2>
          <ul className="mt-2 flex max-w-[70ch] list-disc flex-col gap-1.5 pl-5 text-sm leading-relaxed text-text-primary marker:text-text-dim">
            {cautions.map((caution, i) => (
              <li key={`${i} ${caution}`}>{caution}</li>
            ))}
          </ul>
        </section>
      )}

      <section aria-labelledby="volumes-heading" className="mt-8">
        <h2 id="volumes-heading" className="text-base">
          Tumour volumes
        </h2>
        <ChangeTable change={change} />
        <div className="mt-4 flex max-w-[70ch] flex-col gap-2 leading-relaxed">
          {error ? (
            <>
              <p className="text-sm text-text-secondary">{error.statement}</p>
              <p className="text-xs text-text-dim">{error.caveat}</p>
            </>
          ) : (
            <p className="text-sm text-text-primary">{change.no_error_reason}</p>
          )}
          <p className="text-xs text-text-dim">{change.scale_note}</p>
        </div>
      </section>

      {cavity && <CavitySection comparison={cavity} />}
    </>
  );
}

const BAR = "rounded bg-surface-raised motion-safe:animate-pulse";

/** Shaped like the page, so nothing jumps when the numbers arrive. */
export function ComparisonSkeleton() {
  return (
    <div aria-busy="true">
      <p role="status" className="sr-only">
        Loading the comparison…
      </p>
      <div aria-hidden="true">
        <div className={`h-3 w-36 ${BAR}`} />
        <div className={`mt-3 h-7 w-48 ${BAR}`} />
        <div className={`mt-3 h-4 w-72 max-w-full ${BAR}`} />
        <div className="mt-6 grid gap-x-8 border-t border-surface-seam sm:grid-cols-2">
          {[0, 1].map((i) => (
            <div key={i} className="flex flex-col gap-2.5 py-4">
              <div className={`h-3.5 w-40 ${BAR}`} />
              <div className={`h-6 w-28 ${BAR}`} />
              <div className={`h-3.5 w-52 max-w-full ${BAR}`} />
            </div>
          ))}
        </div>
        <div className={`mt-8 h-4 w-32 ${BAR}`} />
        {[0, 1, 2].map((i) => (
          <div key={i} className="mt-3 flex items-center justify-between gap-4 border-t border-surface-seam py-4">
            <div className={`h-4 w-32 ${BAR}`} />
            <div className={`h-4 w-1/2 ${BAR}`} />
          </div>
        ))}
      </div>
    </div>
  );
}
