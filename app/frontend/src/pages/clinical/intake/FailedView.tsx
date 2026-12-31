import { TriangleAlert } from "lucide-react";
import type { ClinicalJob } from "../../../api";
import { PIPELINE_STEPS, stepIndexForStage, stepStatuses } from "../../../lib/pipelineSteps";
import { TrainingOverlapBanner } from "../TrainingOverlapBanner";
import { Entrance } from "../../../components/workspace/motionKit";
import { DrawnRing } from "./DrawnRing";
import { IntakeNav } from "./IntakeNav";
import { PipelineTrack } from "./PipelineTrack";
import { GHOST_BUTTON, PRIMARY_BUTTON, SECONDARY_BUTTON } from "./ui";

interface FailedViewProps {
  job: ClinicalJob;
  onBack: () => void;
  onOpenDetails: () => void;
  /** Re-upload the same file. Only offered when this session uploaded the study; null otherwise. */
  onRetry: (() => void) | null;
  retrying: boolean;
  retryError: string | null;
}

/**
 * Screen (d): a failed job, a genuine pipeline fault (a bad checkpoint, a bug,
 * a tool that did not run). Unlike a refusal this is not a decision about the
 * study, and it is the one place the fault colour (brand-pink) is used. It
 * shows the error text as the server gave it, where the pipeline stopped, and
 * what to do next: try the same file again when this session still has it,
 * otherwise upload another.
 */
export function FailedView({ job, onBack, onOpenDetails, onRetry, retrying, retryError }: FailedViewProps) {
  const stepIndex = stepIndexForStage(job.stage);
  return (
    <div className="mx-auto flex max-w-6xl flex-col gap-8 px-4 py-6 sm:px-6 sm:py-8">
      <Entrance order={0} className="flex flex-col gap-4">
        <IntakeNav job={job} onBack={onBack} />
        <TrainingOverlapBanner job={job} compact />
      </Entrance>

      <Entrance order={1} className="flex max-w-3xl flex-col gap-5">
        <div role="alert" className="flex flex-col gap-5">
          <div className="flex items-center gap-4">
            <DrawnRing tone="fault">
              <TriangleAlert size={20} strokeWidth={1.8} />
            </DrawnRing>
            <div>
              <p className="text-sm font-semibold text-brand-pink">Failed</p>
              {stepIndex >= 0 && (
                <p className="text-xs text-text-dim">
                  Stopped at step {stepIndex + 1} of {PIPELINE_STEPS.length}: {PIPELINE_STEPS[stepIndex].label}
                </p>
              )}
            </div>
          </div>
          <h1 className="font-heading text-3xl leading-tight font-semibold sm:text-4xl">
            The study could not be processed
          </h1>
          <p className="max-w-prose text-base leading-relaxed text-text-secondary">
            Something failed inside the pipeline. This is a fault in the system, not a decision about the study.
          </p>
          <p className="rounded-lg border border-surface-seam bg-surface-panel px-4 py-3 font-mono text-xs leading-relaxed break-words text-text-primary">
            {job.error ?? "The job failed for an unspecified reason."}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 pt-1">
          {onRetry ? (
            <>
              <button type="button" className={PRIMARY_BUTTON} disabled={retrying} onClick={onRetry}>
                {retrying ? "Uploading…" : "Try again"}
              </button>
              <button type="button" className={SECONDARY_BUTTON} onClick={onBack}>
                Upload another study
              </button>
            </>
          ) : (
            <button type="button" className={PRIMARY_BUTTON} onClick={onBack}>
              Upload another study
            </button>
          )}
          <button type="button" className={GHOST_BUTTON} onClick={onOpenDetails}>
            See pipeline details
          </button>
        </div>
        {retryError && (
          <p role="alert" className="text-sm text-gate-caution">
            {retryError}
          </p>
        )}
      </Entrance>

      <Entrance order={2} className="border-t border-surface-seam pt-8">
        <PipelineTrack statuses={stepStatuses(job)} model={job.segmentation_model} />
      </Entrance>
    </div>
  );
}
