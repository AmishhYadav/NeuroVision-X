import type { ClinicalJob } from "../../api";
import { stepStatuses } from "../../lib/pipelineSteps";
import { PipelineTrack } from "./intake/PipelineTrack";

/**
 * The "Pipeline" section of the details sheet: a heading over the shared
 * track, coloured by `stepStatuses(job)`. (The live, large version on the
 * processing screen uses the same `PipelineTrack`.)
 */
export function PipelineStepper({ job }: { job: ClinicalJob | null }) {
  return (
    <section className="border-t border-surface-seam pt-5" aria-label="Pipeline steps">
      <h2 className="font-heading text-base font-semibold">Pipeline</h2>
      <p className="mb-4 text-xs text-text-dim">Fixed order, from upload to report.</p>
      <PipelineTrack statuses={job ? stepStatuses(job) : undefined} model={job?.segmentation_model} />
    </section>
  );
}
