import type { ClinicalJob, GatekeeperSignalVerdict } from "../../../api";
import { NOT_AVAILABLE_MESSAGE } from "../../../lib/afterTreatment";
import { SIGNAL_LABEL } from "../GatekeeperPanel";
import { Rise } from "../../../components/workspace/motionKit";
import { groupVerdicts, thresholdRows } from "./signals";
import { ThresholdBar } from "./ThresholdBar";
import { VerdictTag, type TagTone } from "./VerdictTag";

const TONE = { proceed: "proceed", proceed_with_caution: "caution", refuse: "refuse" } as const satisfies Record<
  GatekeeperSignalVerdict["decision"],
  TagTone
>;
const WORD = { proceed: "PROCEED", proceed_with_caution: "CAUTION", refuse: "REFUSE" } as const;

function labelOf(v: GatekeeperSignalVerdict): string {
  return SIGNAL_LABEL[v.signal] ?? v.signal;
}

/**
 * What the gate measured, as rows: a signal with numbers is a value-against-
 * threshold bar; one without is a label, its outcome and its own message.
 * The signals that decided the outcome come first. Signals the gate computed
 * but did not consult are one quiet line at the end, never a row, so nothing
 * implies they counted.
 */
export function SignalList({ job }: { job: ClinicalJob }) {
  const verdicts = job.gatekeeper_decision?.verdicts ?? [];
  const { used, unavailable, informational } = groupVerdicts(verdicts);
  // Signals this model does not have are named apart from ones that were computed and left out.
  const absent = informational.filter((v) => v.message === NOT_AVAILABLE_MESSAGE);
  const unused = informational.filter((v) => v.message !== NOT_AVAILABLE_MESSAGE);
  if (verdicts.length === 0) return null;

  return (
    <section aria-labelledby="signals-heading">
      <h2 id="signals-heading" className="font-heading text-base font-semibold">
        What the gate measured
      </h2>
      <ul className="mt-4 flex flex-col">
        {used.map((v, i) => {
          const rows = thresholdRows(v);
          return (
            <li key={v.signal} className="border-t border-surface-seam py-4 first:border-t-0 first:pt-0">
              <Rise delay={0.12 + i * 0.07}>
                {rows.length > 0 ? (
                  <div className="flex flex-col gap-4">
                    {rows.map((r) => (
                      <ThresholdBar key={r.id} row={r} delay={i * 0.07} />
                    ))}
                  </div>
                ) : (
                  <div className="flex flex-col gap-1">
                    <div className="flex items-baseline justify-between gap-3">
                      <span className="text-sm text-text-primary">{labelOf(v)}</span>
                      <VerdictTag tone={TONE[v.decision]} label={WORD[v.decision]} />
                    </div>
                    <p className="text-xs leading-relaxed text-text-secondary">{v.message}</p>
                  </div>
                )}
              </Rise>
            </li>
          );
        })}
      </ul>
      {(unavailable.length > 0 || informational.length > 0) && (
        <p className="mt-1 border-t border-surface-seam pt-3 text-xs leading-relaxed text-text-dim">
          {unavailable.length > 0 && <>Not available for this study: {unavailable.map(labelOf).join(", ")}. </>}
          {absent.length > 0 && (
            <>
              {NOT_AVAILABLE_MESSAGE} {absent.map(labelOf).join(", ")}.{" "}
            </>
          )}
          {unused.length > 0 && (
            // Backend wording is "not enabled; not consulted". A disabled signal may never have
            // been computed (ood_score arrives with available:false), so do not claim "measured".
            <>Not consulted for this decision: {unused.map(labelOf).join(", ")}.</>
          )}
        </p>
      )}
    </section>
  );
}
