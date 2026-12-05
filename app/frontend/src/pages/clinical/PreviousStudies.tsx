import { ArrowRight } from "lucide-react";
import { useEffect, useState } from "react";
import { ApiUnreachableError, listClinicalJobs, type ClinicalJob } from "../../api";
import { formatRelativeTime } from "../../lib/relativeTime";
import { VerdictTag, type TagTone } from "./intake/VerdictTag";
import { GHOST_BUTTON } from "./intake/ui";
import { Rise } from "../../components/workspace/motionKit";

interface PreviousStudiesProps {
  onOpen: (jobId: string) => void;
}

/**
 * What to call a job in the list. A job that reached the gate shows the gate's
 * own word (PROCEED / CAUTION / REFUSE); one refused earlier, by input QC, has
 * no decision but is still a REFUSE; the rest show their plain state. Refuse is
 * amber, never the fault colour: it is a correct outcome.
 */
function tagFor(job: ClinicalJob): { tone: TagTone; label: string } {
  const decision = job.gatekeeper_decision?.decision;
  if (decision === "proceed") return { tone: "proceed", label: "PROCEED" };
  if (decision === "proceed_with_caution") return { tone: "caution", label: "CAUTION" };
  if (decision === "refuse" || job.state === "refused") return { tone: "refuse", label: "REFUSE" };
  if (job.state === "failed") return { tone: "fault", label: "Failed" };
  if (job.state === "running") return { tone: "running", label: "Running" };
  if (job.state === "queued") return { tone: "neutral", label: "Queued" };
  return { tone: "neutral", label: "Done" };
}

/** Rows past this index appear together; staggering a long list would only make it slow. */
const MAX_STAGGER = 8;

/**
 * Lists every clinical job the backend still has on disk, so a study that
 * finished (or was declined) in an earlier session can be reopened without
 * its job id - see `listClinicalJobs` in `api.ts` for why this exists.
 *
 * Fetches once per mount, on an `AbortController` cleaned up on unmount.
 * `ClinicalPage` re-mounts this component whenever the upload screen comes
 * back into view, which is enough to keep it fresh - no shared state needed.
 * "Try again" after an error just bumps a counter that re-runs the fetch.
 */
export function PreviousStudies({ onOpen }: PreviousStudiesProps) {
  const [jobs, setJobs] = useState<ClinicalJob[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    listClinicalJobs(controller.signal)
      .then((res) => {
        setError(null);
        setJobs(res.jobs);
      })
      .catch((err) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        setError(
          err instanceof ApiUnreachableError ? "No response from the API." : "Could not load previous studies.",
        );
      });
    return () => controller.abort();
  }, [attempt]);

  return (
    <section aria-labelledby="previous-heading">
      <h2 id="previous-heading" className="font-heading text-base font-semibold">
        Previous studies
      </h2>

      {error && (
        <div className="mt-3 flex flex-wrap items-center gap-2">
          <p className="text-sm text-text-secondary">{error}</p>
          <button
            type="button"
            className={`${GHOST_BUTTON} -ml-1`}
            onClick={() => {
              setError(null);
              setAttempt((n) => n + 1);
            }}
          >
            Try again
          </button>
        </div>
      )}

      {!error && jobs === null && (
        // Rows shaped like the real ones, so nothing shifts when they arrive.
        <ul className="mt-3 flex flex-col gap-1" aria-busy="true" aria-label="Loading previous studies">
          {[0, 1].map((i) => (
            <li key={i} className="flex h-12 items-center gap-3 px-3">
              <span className="h-2.5 w-16 rounded bg-surface-raised motion-safe:animate-pulse" />
              <span className="h-2.5 w-14 rounded bg-surface-raised motion-safe:animate-pulse" />
            </li>
          ))}
        </ul>
      )}

      {!error && jobs !== null && jobs.length === 0 && (
        <p className="mt-3 text-sm text-text-dim">No previous studies on this server.</p>
      )}

      {jobs && jobs.length > 0 && (
        <ul className="mt-2 flex flex-col">
          {jobs.map((job, i) => {
            const tag = tagFor(job);
            return (
              <li key={job.job_id} className="border-t border-surface-seam first:border-t-0">
                <Rise delay={Math.min(i, MAX_STAGGER) * 0.05}>
                  <button
                    type="button"
                    data-testid="previous-study-row"
                    onClick={() => onOpen(job.job_id)}
                    className="group grid min-h-12 w-full touch-manipulation grid-cols-[1fr_auto] items-center gap-x-3 gap-y-1.5 rounded-lg px-3 py-3 text-left transition-colors duration-150 hover:bg-surface-raised/60"
                  >
                    <VerdictTag tone={tag.tone} label={tag.label} />
                    <span className="tabular text-xs text-text-dim">{formatRelativeTime(job.created_at)}</span>
                    <span className="flex min-w-0 items-center gap-2">
                      <span className="font-mono text-sm text-text-secondary" title={`Study ${job.job_id}`}>
                        {job.job_id.slice(0, 8)}
                      </span>
                      {job.training_overlap && (
                        <span
                          data-testid="training-overlap-tag"
                          className="chip border-gate-caution/50 font-sans text-gate-caution"
                        >
                          training patient
                        </span>
                      )}
                    </span>
                    {/* Revealed on hover/focus; always shown on touch, where there is no hover. */}
                    <span className="flex items-center gap-1 text-xs text-text-secondary opacity-0 transition-opacity duration-150 group-hover:opacity-100 group-focus-visible:opacity-100 pointer-coarse:opacity-100">
                      Open
                      <ArrowRight size={13} aria-hidden="true" />
                    </span>
                  </button>
                </Rise>
              </li>
            );
          })}
        </ul>
      )}
    </section>
  );
}
