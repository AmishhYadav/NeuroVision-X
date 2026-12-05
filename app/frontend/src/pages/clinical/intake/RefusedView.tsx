import type { ClinicalJob } from "../../../api";
import { InputQCPanel } from "../InputQCPanel";
import { RefusalBanner } from "../RefusalBanner";
import { TrainingOverlapBanner } from "../TrainingOverlapBanner";
import { Entrance } from "../../../components/workspace/motionKit";
import { IntakeNav } from "./IntakeNav";
import { SignalList } from "./SignalList";
import { PRIMARY_BUTTON, SECONDARY_BUTTON } from "./ui";

interface RefusedViewProps {
  job: ClinicalJob;
  onBack: () => void;
  onOpenDetails: () => void;
}

/**
 * Screen (c): a refused job. A correct outcome, so it is calm: amber, plain
 * words, and a way forward. The training-overlap notice (an honest label the
 * e2e suite asserts) stays above the verdict whenever the job carries one.
 *
 * Left: the verdict, the reason and the two actions. Right: what the gate
 * measured against its thresholds, then the input checks. On a phone the
 * verdict comes first and the evidence follows.
 */
export function RefusedView({ job, onBack, onOpenDetails }: RefusedViewProps) {
  return (
    <div className="mx-auto flex max-w-6xl flex-col gap-8 px-4 py-6 sm:px-6 sm:py-8">
      <Entrance order={0} className="flex flex-col gap-4">
        <IntakeNav jobId={job.job_id} onBack={onBack} />
        <TrainingOverlapBanner job={job} compact />
      </Entrance>

      <div className="grid gap-x-16 gap-y-10 lg:grid-cols-[minmax(0,5fr)_minmax(0,6fr)]">
        <Entrance order={1} className="min-w-0 lg:sticky lg:top-8 lg:self-start lg:pt-4">
          <RefusalBanner
            job={job}
            actions={
              <>
                <button type="button" className={PRIMARY_BUTTON} onClick={onBack}>
                  Upload another study
                </button>
                <button type="button" className={SECONDARY_BUTTON} onClick={onOpenDetails}>
                  See pipeline details
                </button>
              </>
            }
          />
        </Entrance>

        <div className="flex min-w-0 flex-col gap-8">
          <Entrance order={2}>
            <SignalList job={job} />
          </Entrance>
          {(job.input_qc_pre || job.input_qc_post) && (
            <Entrance order={3} className="flex flex-col gap-6">
              {job.input_qc_pre && <InputQCPanel title="Input QC — before registration" report={job.input_qc_pre} />}
              {job.input_qc_post && <InputQCPanel title="Input QC — after registration" report={job.input_qc_post} />}
            </Entrance>
          )}
        </div>
      </div>
    </div>
  );
}
