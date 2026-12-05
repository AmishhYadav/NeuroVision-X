import { Check, Minus, X } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import type { ClinicalJob } from "../../api";
import { tween, useReduce } from "../../components/workspace/motionKit";

// Backend ROLES = ("t1", "t1ce", "t2", "flair") in app/backend/clinical_jobs.py.
const ROLES: { key: string; label: string }[] = [
  { key: "t1", label: "T1" },
  { key: "t1ce", label: "T1CE" },
  { key: "t2", label: "T2" },
  { key: "flair", label: "FLAIR" },
];

type RoleState = "unknown" | "missing" | "assigned";

/**
 * The four required series. Everything shown comes from `job.ingest_result`.
 *
 * - With a job, each chip shows "—" until ingest has run, then flips to
 *   "assigned" (or "missing") with a short slide, so a running job visibly
 *   fills in as series are placed.
 * - Without a job (the upload page) it is only a listing of what is needed,
 *   with no status line, because there is nothing to report yet.
 *
 * "Missing" is amber, not a fault colour: a study without a required series is
 * an input problem the gate reports, not something that broke.
 */
export function SeriesMatrix({ job }: { job: ClinicalJob | null }) {
  const reduce = useReduce();
  const ingest = job?.ingest_result ?? null;

  function roleState(key: string): RoleState {
    if (!ingest) return "unknown";
    if (ingest.missing_roles.includes(key)) return "missing";
    if (Object.values(ingest.assignments).some((a) => a.role === key)) return "assigned";
    return "unknown";
  }

  // The first reason the matcher gave for each role, kept as a tooltip: useful
  // detail, but too technical to put on the face of the chip.
  function reasonFor(key: string): string | undefined {
    const hit = ingest && Object.values(ingest.assignments).find((a) => a.role === key);
    return hit?.reasons.join("; ");
  }

  const summary = !job ? null : !ingest ? "awaiting ingest" : `${4 - ingest.missing_roles.length}/4 assigned`;

  return (
    <section aria-label="Required series">
      <div className="flex items-center justify-between gap-3">
        <h2 className="font-heading text-base font-semibold">Required series</h2>
        {summary && <span className="chip">{summary}</span>}
      </div>

      <ul className="mt-4 grid grid-cols-2 gap-2.5 sm:grid-cols-4">
        {ROLES.map(({ key, label }) => {
          const s = roleState(key);
          return (
            <li
              key={key}
              title={reasonFor(key)}
              className={`flex min-h-16 flex-col justify-between gap-1.5 rounded-lg border px-3 py-2.5 transition-colors duration-300 ${
                s === "assigned" ? "border-brand-teal/40 bg-brand-teal/5" : "border-surface-seam"
              }`}
            >
              <span className="font-mono text-sm text-text-primary">{label}</span>
              {job && (
                <span className="relative flex h-5 items-center overflow-hidden text-xs">
                  <AnimatePresence initial={false} mode="wait">
                    <motion.span
                      key={s}
                      initial={reduce ? false : { opacity: 0, y: 8 }}
                      animate={{ opacity: 1, y: 0 }}
                      exit={{ opacity: 0, y: -8 }}
                      transition={tween(reduce, 0.2)}
                      className={`flex items-center gap-1.5 ${
                        s === "assigned" ? "text-brand-teal" : s === "missing" ? "text-gate-caution" : "text-text-dim"
                      }`}
                    >
                      {s === "assigned" && (
                        <>
                          <Check size={14} aria-hidden="true" /> assigned
                        </>
                      )}
                      {s === "missing" && (
                        <>
                          <X size={14} aria-hidden="true" /> missing
                        </>
                      )}
                      {s === "unknown" && (
                        <>
                          <Minus size={14} aria-hidden="true" />
                          <span className="sr-only">not yet known</span>
                        </>
                      )}
                    </motion.span>
                  </AnimatePresence>
                </span>
              )}
            </li>
          );
        })}
      </ul>

      {ingest && ingest.rejected.length > 0 && (
        <details className="mt-3">
          <summary className="cursor-pointer text-xs text-text-secondary select-none pointer-coarse:leading-(--spacing-touch)">
            {ingest.rejected.length} series not used
          </summary>
          <ul className="mt-2 flex flex-col gap-1">
            {ingest.rejected.map((r, i) => (
              <li key={`${r.series_uid}-${i}`} className="text-xs text-text-dim">
                <span className="font-mono text-text-secondary">…{r.series_uid.slice(-12)}</span>: {r.reason}
              </li>
            ))}
          </ul>
        </details>
      )}

      {ingest && ingest.warnings.length > 0 && (
        <ul className="mt-3 flex flex-col gap-1">
          {ingest.warnings.map((w, i) => (
            <li key={i} className="text-xs text-gate-caution">
              {w}
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
