import { useEffect, useState } from "react";
import { AppShell } from "../../components/AppShell";
import { useClinicalJob } from "../../hooks/useClinicalJob";
import { ClinicalJobStatus } from "./ClinicalJobStatus";
import { ClinicalStudyViewer } from "./ClinicalStudyViewer";
import { ClinicalUploadPanel } from "./ClinicalUploadPanel";
import { GatekeeperPanel } from "./GatekeeperPanel";
import { InputQCPanel } from "./InputQCPanel";
import { PipelineStepper } from "./PipelineStepper";
import { PreviousStudies } from "./PreviousStudies";
import { RefusalBanner } from "./RefusalBanner";
import { SeriesMatrix } from "./SeriesMatrix";
import { TrainingOverlapBanner } from "./TrainingOverlapBanner";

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

// What each gate outcome means, as fixed text (no data).
const GATE_RULES = [
  { dot: "bg-gate-proceed", name: "PROCEED", text: "All enabled signals within range." },
  {
    dot: "bg-gate-caution",
    name: "PROCEED WITH CAUTION",
    text: "A signal is borderline; the mask is shown with a warning.",
  },
  {
    // Hollow ring: refusal is amber but must not look identical to CAUTION.
    dot: "border-2 border-gate-caution",
    name: "REFUSE",
    text: "The study is declined — this is a correct outcome, not an error.",
  },
];

function HowTheGateDecides() {
  return (
    <section className="glass-panel p-5">
      <h2 className="font-heading text-base font-semibold">How the gate decides</h2>
      <ul className="mt-3 flex flex-col gap-3">
        {GATE_RULES.map((r) => (
          <li key={r.name} className="flex items-start gap-3">
            <span className={`mt-1.5 h-2 w-2 shrink-0 rounded-full ${r.dot}`} aria-hidden="true" />
            <div>
              <p className="text-xs text-text-primary">{r.name}</p>
              <p className="text-xs text-text-secondary">{r.text}</p>
            </div>
          </li>
        ))}
      </ul>
    </section>
  );
}

/**
 * Top-level clinical-upload page: pick a file, watch the job move through
 * the pipeline, then either a refusal explanation or the segmented study.
 *
 * Tracks only the active `job_id` in local state; `useClinicalJob` does all
 * the polling. "New upload" simply drops that id, discarding this component's
 * view of the old job - it does not call `deleteClinicalJob`, so a job a
 * user has moved on from still exists server-side (and can be revisited by
 * its id) until whatever housekeeping the backend does for `NVX_JOB_DIR`
 * reclaims it.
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

  const toolbar = job ? (
    <>
      <button type="button" className="btn-secondary !px-3 !py-1 text-xs" onClick={() => setJobId(null)}>
        New upload
      </button>
      <span className="chip">job {job.job_id.slice(0, 8)}</span>
    </>
  ) : undefined;

  // The decision-bearing cards: refusal banner / failure card / gatekeeper
  // panel (also for refused jobs, so every signal is visible).
  const verdictCards = job && (
    <>
      {job.state === "refused" && <RefusalBanner job={job} hideInputQc />}
      {job.state === "failed" && (
        <div className="glass-panel border-gate-refuse/40 p-5">
          <p className="eyebrow">Failed</p>
          <p className="mt-2 text-xs leading-relaxed text-text-primary">
            {job.error ?? "The job failed for an unspecified reason."}
          </p>
        </div>
      )}
      {(job.state === "done" || job.state === "refused") && job.gatekeeper_decision && (
        <GatekeeperPanel job={job} />
      )}
    </>
  );

  // Everything else that explains the outcome of a job. Shared by both layouts.
  const outcome = job && (
    <>
      {error && <p className="text-xs text-text-secondary">{error}</p>}
      {job.input_qc_pre && (
        <InputQCPanel title="Input QC — before registration" report={job.input_qc_pre} />
      )}
      {job.input_qc_post && (
        <InputQCPanel title="Input QC — after registration" report={job.input_qc_post} />
      )}
    </>
  );

  if (isDone && job) {
    // The finished-study workspace owns its header (back link, id, verdict), so
    // the shell gets no toolbar here. The pipeline / gate / QC panels are
    // handed over as the content of its "Pipeline & QC" sheet.
    return (
      <AppShell fullHeight>
        <div className="flex h-full min-h-0 flex-col overflow-y-auto xl:overflow-hidden">
          <ClinicalStudyViewer
            job={job}
            onBack={() => setJobId(null)}
            details={
              <>
                <ClinicalJobStatus job={job} />
                <PipelineStepper job={job} />
                {verdictCards}
                {outcome}
              </>
            }
          />
        </div>
      </AppShell>
    );
  }

  return (
    <AppShell toolbar={toolbar}>
      <div className="bg-grid">
        <div className="mx-auto flex max-w-7xl flex-col gap-6 px-4 py-8 sm:px-6">
          <div className="flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between">
            <div className="max-w-2xl">
              <p className="eyebrow">Clinical study</p>
              <h1 className="mt-2 font-heading text-3xl font-semibold sm:text-4xl">DICOM study ingest</h1>
              <p className="mt-3 text-sm leading-relaxed text-text-secondary">
                Upload one patient's DICOM study as a .zip. It is checked, registered to the SRI24
                atlas, segmented, and then judged by a gate that can refuse it.
              </p>
            </div>
            <div className="glass-panel flex shrink-0 gap-6 px-5 py-3">
              <div>
                <p className="eyebrow">Required series</p>
                <p className="mt-1 font-mono text-sm">T1 · T1CE · T2 · FLAIR</p>
              </div>
              <div>
                <p className="eyebrow">Atlas space</p>
                <p className="mt-1 font-mono text-sm">SRI24</p>
              </div>
            </div>
          </div>

          <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_380px]">
            <div className="flex min-w-0 flex-col gap-6">
              {job && <TrainingOverlapBanner job={job} />}
              {job ? <ClinicalJobStatus job={job} /> : <ClinicalUploadPanel onJobCreated={setJobId} />}
              {verdictCards}
              {!job && error && <p className="text-xs text-text-secondary">{error}</p>}
            </div>
            <div className="flex flex-col gap-6">
              <SeriesMatrix job={job ?? null} />
              <HowTheGateDecides />
            </div>
          </div>

          <PipelineStepper job={job ?? null} />

          {outcome}

          {/* Mounts only while jobId === null, so "New upload" remounts it and refetches. */}
          {!jobId && <PreviousStudies onOpen={setJobId} />}
        </div>
      </div>
    </AppShell>
  );
}
