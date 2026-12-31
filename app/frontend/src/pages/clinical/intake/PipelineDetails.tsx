import type { ClinicalJob } from "../../../api";
import { ClinicalJobStatus } from "../ClinicalJobStatus";
import { GatekeeperPanel } from "../GatekeeperPanel";
import { InputQCPanel } from "../InputQCPanel";
import { PipelineStepper } from "../PipelineStepper";
import { StudyNotes } from "../StudyNotes";

/**
 * Everything that explains how a job went, as the content of the "Pipeline &
 * QC" sheet: status, the step track, every gatekeeper signal (with the raw
 * decision) and both input-QC reports. Shared by the finished-study workspace
 * and the refused / failed screens, so the detail is the same wherever you
 * open it from.
 */
export function PipelineDetails({ job }: { job: ClinicalJob }) {
  return (
    <>
      <ClinicalJobStatus job={job} />
      <PipelineStepper job={job} />
      <StudyNotes notes={job.preprocess_warnings} />
      {job.gatekeeper_decision && <GatekeeperPanel job={job} />}
      {job.input_qc_pre && <InputQCPanel title="Input QC — before registration" report={job.input_qc_pre} />}
      {job.input_qc_post && <InputQCPanel title="Input QC — after registration" report={job.input_qc_post} />}
    </>
  );
}
