import { useEffect, useRef, useState } from "react";
import { ApiUnreachableError, listClinicalJobs, type ClinicalJob } from "../../api";
import { GHOST_BUTTON } from "./intake/ui";
import { Rise } from "../../components/workspace/motionKit";
import { PreviousStudyRow } from "./PreviousStudyRow";

interface PreviousStudiesProps {
  onOpen: (jobId: string) => void;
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
 * "Try again" after an error just bumps a counter that re-runs the fetch, and
 * so does a deletion. One delete confirmation is open at a time.
 */
export function PreviousStudies({ onOpen }: PreviousStudiesProps) {
  const [jobs, setJobs] = useState<ClinicalJob[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);
  const [confirmingId, setConfirmingId] = useState<string | null>(null);
  const [notice, setNotice] = useState("");
  const headingRef = useRef<HTMLHeadingElement>(null);

  // The row goes at once, then the server is asked again. Focus would fall to
  // the page with the row gone, so it moves to the list's heading.
  function removed(jobId: string) {
    setJobs((list) => list?.filter((j) => j.job_id !== jobId) ?? null);
    setConfirmingId(null);
    setNotice("Study deleted.");
    setAttempt((n) => n + 1);
    headingRef.current?.focus();
  }

  useEffect(() => {
    const controller = new AbortController();
    listClinicalJobs(controller.signal)
      .then((res) => {
        setError(null);
        setJobs(res.jobs);
      })
      .catch((err) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        setError(err instanceof ApiUnreachableError ? "No response from the API." : "Could not load previous studies.");
      });
    return () => controller.abort();
  }, [attempt]);

  return (
    <section aria-labelledby="previous-heading">
      <h2 id="previous-heading" ref={headingRef} tabIndex={-1} className="font-heading text-base font-semibold">
        Previous studies
      </h2>
      <p role="status" className="mt-1 text-xs text-text-secondary empty:hidden">
        {notice}
      </p>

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
          {jobs.map((job, i) => (
            <li key={job.job_id} className="border-t border-surface-seam first:border-t-0">
              <Rise delay={Math.min(i, MAX_STAGGER) * 0.05}>
                <PreviousStudyRow
                  job={job}
                  confirming={confirmingId === job.job_id}
                  onOpen={() => onOpen(job.job_id)}
                  onAskDelete={() => {
                    setNotice("");
                    setConfirmingId(job.job_id);
                  }}
                  onCancelDelete={() => setConfirmingId(null)}
                  onDeleted={() => removed(job.job_id)}
                />
              </Rise>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
