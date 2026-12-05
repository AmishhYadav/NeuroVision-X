import { useEffect, useState } from "react";
import { AppShell } from "../../components/AppShell";
import { useClinicalJob } from "../../hooks/useClinicalJob";
import { ClinicalStudyViewer } from "./ClinicalStudyViewer";
import { IntakeView } from "./intake/IntakeView";
import { PipelineDetails } from "./intake/PipelineDetails";

/**
 * Reads `?job=<id>` off the current URL, once, for the initial `jobId`
 * state - so a link to a finished study (copied from the address bar,
 * shared in the moments before a demo) reopens straight into it rather than
 * the upload panel. Read directly from `window.location.search` rather than
 * a router, so there is only one source of truth for the URL.
 */
function jobIdFromUrl(): string | null {
  return new URLSearchParams(window.location.search).get("job");
}

/**
 * Top-level clinical page: pick a file, watch the job move through the
 * pipeline, then either a refusal explanation, a failure, or the segmented
 * study. A finished job is the study workspace; every other state (upload,
 * processing, refused, failed) is `IntakeView`.
 *
 * Tracks only the active `job_id` in local state; `useClinicalJob` does all
 * the polling. Going back to the upload screen simply drops that id,
 * discarding this component's view of the old job - it does not call
 * `deleteClinicalJob`, so a job a user has moved on from still exists
 * server-side (and can be revisited from "Previous studies", or by its id)
 * until whatever housekeeping the backend does for `NVX_JOB_DIR` reclaims it.
 */
export function ClinicalPage() {
  const [jobId, setJobId] = useState<string | null>(jobIdFromUrl);
  const { job, error } = useClinicalJob(jobId);

  const isDone = job?.state === "done";

  // replaceState, not pushState: switching jobs (including back to null) is
  // not a navigation the user expects "back" to step through - it just keeps
  // the address bar's ?job= in sync with whatever is on screen.
  useEffect(() => {
    window.history.replaceState(
      {},
      "",
      jobId ? `?job=${encodeURIComponent(jobId)}` : window.location.pathname,
    );
  }, [jobId]);

  if (isDone && job) {
    // The finished-study workspace owns its header (back link, id, verdict), so
    // the shell gets no toolbar here. The pipeline / gate / QC panels are
    // handed over as the content of its "Pipeline & QC" sheet.
    return (
      <AppShell fullHeight>
        <div className="flex h-full min-h-0 flex-col overflow-y-auto xl:overflow-hidden">
          <ClinicalStudyViewer job={job} onBack={() => setJobId(null)} details={<PipelineDetails job={job} />} />
        </div>
      </AppShell>
    );
  }

  return (
    <AppShell>
      <IntakeView jobId={jobId} job={job} error={error} onOpen={setJobId} onReset={() => setJobId(null)} />
    </AppShell>
  );
}
