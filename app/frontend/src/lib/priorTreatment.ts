// The one question asked at upload, and what follows from each answer. Pure,
// so the form's rules are tested without a browser.

import type { PriorTreatment } from "../api";

export const PRIOR_TREATMENT_QUESTION = "Has this patient already had brain surgery or radiotherapy?";

export const PRIOR_TREATMENT_OPTIONS: { value: PriorTreatment; label: string }[] = [
  { value: "none", label: "No" },
  { value: "yes", label: "Yes" },
  { value: "unknown", label: "Not sure" },
];

/** What the answer will mean for the result; null when there is nothing to warn about. */
export function priorTreatmentNote(answer: PriorTreatment | null, secondModelAvailable = false): string | null {
  if (answer === "yes")
    return secondModelAvailable
      ? "A separate model for scans after treatment will be used, so the result can be at best a caution."
      : "The model has only learned scans from before treatment, so the tool will refuse this scan.";
  if (answer === "unknown") return "The result can be at best a caution.";
  return null;
}

/** One study as it will be sent: the file and everything typed or chosen about it. */
export interface StudyUpload {
  file: File;
  /** As typed; blank means not given. */
  age: string;
  priorTreatment: PriorTreatment;
}

/** Null until the question is answered: nothing is sent on the reader's behalf. */
export function toStudyUpload(file: File, age: string, answer: PriorTreatment | null): StudyUpload | null {
  return answer === null ? null : { file, age, priorTreatment: answer };
}
