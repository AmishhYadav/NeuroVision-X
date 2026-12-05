import { PIPELINE_STEPS } from "../../../lib/pipelineSteps";

/**
 * One plain sentence per pipeline step, shown while that step is running.
 * Fixed text about what the step does (nothing here is data), kept beside the
 * step list's own `detail` so the two cannot drift: every key in
 * `PIPELINE_STEPS` has an entry (a unit test checks it).
 */
export const STEP_EXPLAINER: Record<string, string> = {
  ingest: "Reading the DICOM series and giving each one a role: T1, T1CE, T2 or FLAIR.",
  qc_pre: "Checking that the raw series are complete and usable before anything is changed.",
  register: "Aligning every series to the SRI24 atlas and removing the skull.",
  qc_post: "Checking the aligned images a second time.",
  prep: "Reorienting, normalising and cropping the images to what the network expects.",
  segment: "Running the network that outlines the tumour regions (ET, TC and WT).",
  gate: "Judging whether the result is safe to show: proceed, proceed with caution, or refuse.",
  outputs: "Preparing the Grad-CAM map, the DICOM-SEG file and the report.",
};

/** The display label for the step a stage string belongs to, or null if it maps to none. */
export function stepLabelForIndex(index: number): string | null {
  return PIPELINE_STEPS[index]?.label ?? null;
}
