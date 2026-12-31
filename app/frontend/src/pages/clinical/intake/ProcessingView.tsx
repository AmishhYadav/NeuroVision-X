import type { ClinicalJob } from "../../../api";
import { PIPELINE_STEPS, queueHeadline, stepIndexForStage, stepStatuses } from "../../../lib/pipelineSteps";
import { InputQCPanel } from "../InputQCPanel";
import { SeriesMatrix } from "../SeriesMatrix";
import { TrainingOverlapBanner } from "../TrainingOverlapBanner";
import { Entrance, Rise } from "../../../components/workspace/motionKit";
import { IntakeNav } from "./IntakeNav";
import { LiveProgress } from "./LiveProgress";
import { PipelineTrack } from "./PipelineTrack";
import { ScanGlyph } from "./ScanGlyph";
import { stepExplainer } from "./stepCopy";
import { VerdictTag } from "./VerdictTag";

interface ProcessingViewProps {
  job: ClinicalJob;
  /** A polling failure: the page has stopped updating, so say so instead of pretending it is live. */
  pollError: string | null;
  onBack: () => void;
}

/**
 * Screen (b): a queued or running job. Waiting is made legible, not
 * entertaining: the current step is named with a plain sentence about what it
 * is doing, the track shows what is finished and what is left, the bar shows
 * the real `job.progress` (never an ETA, never faked), the four series fill in
 * as ingest assigns them, and input-QC reports appear when they exist.
 *
 * Everything here is derived from `job` on each poll; there is no local state.
 */
export function ProcessingView({ job, pollError, onBack }: ProcessingViewProps) {
  const queued = job.state === "queued";
  const index = stepIndexForStage(job.stage);
  const step = index >= 0 ? PIPELINE_STEPS[index] : null;
  const headline = queued ? queueHeadline(job.queue_position) : (step?.label ?? "Running");
  const explainer = queued
    ? "The study is uploaded. Studies run one at a time, in the order they arrive."
    : step
      ? stepExplainer(step.key, job.segmentation_model)
      : null;
  const position = step ? `Step ${index + 1} of ${PIPELINE_STEPS.length}` : null;

  return (
    <div className="mx-auto flex max-w-6xl flex-col gap-10 px-4 py-6 sm:px-6 sm:py-8">
      <Entrance order={0} className="flex flex-col gap-4">
        <IntakeNav job={job} onBack={onBack}>
          <VerdictTag tone={queued ? "neutral" : "running"} label={queued ? "Queued" : "Running"} />
        </IntakeNav>
        <TrainingOverlapBanner job={job} compact />
      </Entrance>

      <Entrance order={1} className="flex flex-col gap-6">
        <div className="flex items-center gap-5 sm:gap-6">
          <ScanGlyph scanning={!queued} />
          <div className="min-w-0">
            {/* Announces each step change politely; the per-poll progress number is deliberately not live. */}
            <p className="sr-only" role="status" aria-live="polite">
              {position ? `${position}: ${headline}.` : `${headline}.`}
            </p>
            {position && <p className="text-sm text-text-dim">{position}</p>}
            <h1 className="font-heading text-3xl leading-tight font-semibold sm:text-4xl">{headline}</h1>
            {explainer && <p className="mt-2 max-w-xl text-base leading-relaxed text-text-secondary">{explainer}</p>}
            {!queued && !step && <p className="mt-2 text-sm text-text-dim">Stage: {job.stage}</p>}
          </div>
        </div>
        <LiveProgress progress={job.progress} />
        {pollError && (
          <p role="alert" className="text-sm text-gate-caution">
            This page stopped updating. {pollError} Reload to pick the study up again.
          </p>
        )}
      </Entrance>

      <Entrance order={2} className="border-t border-surface-seam pt-8">
        <PipelineTrack statuses={stepStatuses(job)} model={job.segmentation_model} />
      </Entrance>

      <Entrance order={3} className="grid gap-10 border-t border-surface-seam pt-8 lg:grid-cols-2">
        <SeriesMatrix job={job} />
        <section aria-labelledby="qc-heading">
          <h2 id="qc-heading" className="font-heading text-base font-semibold">
            Input checks
          </h2>
          {!job.input_qc_pre && !job.input_qc_post && (
            <p className="mt-4 text-sm text-text-dim">Findings appear here as each check finishes.</p>
          )}
          <div className="mt-2 flex flex-col gap-5">
            {job.input_qc_pre && (
              <Rise>
                <InputQCPanel title="Before registration" report={job.input_qc_pre} />
              </Rise>
            )}
            {job.input_qc_post && (
              <Rise>
                <InputQCPanel title="After registration" report={job.input_qc_post} />
              </Rise>
            )}
          </div>
        </section>
      </Entrance>
    </div>
  );
}
