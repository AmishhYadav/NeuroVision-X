import { AnimatePresence, motion } from "motion/react";
import { useState } from "react";
import type { ClinicalJob } from "../../../api";
import { Sheet } from "../../../components/workspace/Sheet";
import { tween, useReduce } from "../../../components/workspace/motionKit";
import { FailedView } from "./FailedView";
import { OpeningView } from "./OpeningView";
import { PipelineDetails } from "./PipelineDetails";
import { ProcessingView } from "./ProcessingView";
import { RefusedView } from "./RefusedView";
import { UploadView } from "./UploadView";
import { useStudyUpload } from "./useStudyUpload";
import type { StudyUpload } from "../../../lib/uploadQuestions";

interface IntakeViewProps {
  /** The job id on screen, or null for the upload screen. */
  jobId: string | null;
  /** Latest polled job, if any. May lag behind `jobId` by a render, so it is checked against it. */
  job: ClinicalJob | null;
  /** The polling hook's error text, if its last request failed. */
  error: string | null;
  /** Show this job (an upload just created it, or a row was opened). */
  onOpen: (jobId: string) => void;
  /** Drop the job and return to the upload screen. */
  onReset: () => void;
}

type ViewKey = "upload" | "opening" | "processing" | "refused" | "failed";

/**
 * Everything on `/clinical` except a finished study: upload, processing,
 * refused and failed. Picks the screen from the job's state and cross-fades
 * between them (the old one leaves in 140 ms, the new one arrives in 200 ms,
 * ease-out-quart), so a state change is never a hard jump. Switching only on
 * the screen's kind, not on every poll, keeps the processing screen mounted
 * while its numbers update.
 */
export function IntakeView({ jobId, job, error, onOpen, onReset }: IntakeViewProps) {
  const reduce = useReduce();
  const [detailsOpen, setDetailsOpen] = useState(false);
  // What was sent (file, age, treatment answer) for a job THIS session uploaded, so a failed run can be
  // retried as it was. Tied to the job id: a failed study opened from the list has no file to retry with.
  const [lastUpload, setLastUpload] = useState<{ jobId: string; upload: StudyUpload } | null>(null);

  function handleCreated(id: string, upload: StudyUpload) {
    setLastUpload({ jobId: id, upload });
    onOpen(id);
  }
  const retry = useStudyUpload(handleCreated);

  const current = job && jobId && job.job_id === jobId ? job : null;
  const view: ViewKey = !jobId
    ? "upload"
    : !current
      ? "opening"
      : current.state === "queued" || current.state === "running"
        ? "processing"
        : current.state === "refused"
          ? "refused"
          : current.state === "failed"
            ? "failed"
            : "opening";

  const toRetry = current && lastUpload?.jobId === current.job_id ? lastUpload : null;

  return (
    <>
      <AnimatePresence mode="wait" initial={false}>
        <motion.div
          key={view}
          initial={{ opacity: 0 }}
          animate={{ opacity: 1, transition: tween(reduce, 0.2) }}
          exit={{ opacity: 0, transition: tween(reduce, 0.14) }}
        >
          {view === "upload" && <UploadView onCreated={handleCreated} onOpen={onOpen} />}
          {view === "opening" && <OpeningView error={jobId ? error : null} onBack={onReset} />}
          {view === "processing" && current && <ProcessingView job={current} pollError={error} onBack={onReset} />}
          {view === "refused" && current && (
            <RefusedView job={current} onBack={onReset} onOpenDetails={() => setDetailsOpen(true)} />
          )}
          {view === "failed" && current && (
            <FailedView
              job={current}
              onBack={onReset}
              onOpenDetails={() => setDetailsOpen(true)}
              onRetry={toRetry ? () => void retry.submit(toRetry.upload) : null}
              retrying={retry.submitting}
              retryError={retry.error}
            />
          )}
        </motion.div>
      </AnimatePresence>

      <Sheet open={detailsOpen && current !== null} onClose={() => setDetailsOpen(false)} title="Pipeline & QC">
        {current && <PipelineDetails job={current} />}
      </Sheet>
    </>
  );
}
