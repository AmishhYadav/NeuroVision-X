// The two questions asked at upload, and what follows from each answer. Pure,
// so the form's rules are tested without a browser. Both are facts the scan
// does not show and the tool does not check.

import type { Diagnosis, PriorTreatment } from "../api";

export const PRIOR_TREATMENT_QUESTION = "Has this patient already had brain surgery or radiotherapy?";

export const PRIOR_TREATMENT_OPTIONS: { value: PriorTreatment; label: string }[] = [
  { value: "none", label: "No" },
  { value: "yes", label: "Yes" },
  { value: "unknown", label: "Not sure" },
];

export const DIAGNOSIS_QUESTION = "Is this a glioma, known or suspected?";

export const DIAGNOSIS_OPTIONS: { value: Diagnosis; label: string }[] = [
  { value: "glioma", label: "Yes" },
  { value: "other", label: "No" },
  { value: "unknown", label: "Not sure" },
];

const AT_BEST_CAUTION = "The result can be at best a caution.";

/** What the answer will mean for the result; null when there is nothing to warn about. */
export function priorTreatmentNote(answer: PriorTreatment | null, secondModelAvailable = false): string | null {
  if (answer === "yes")
    return secondModelAvailable
      ? "A separate model for scans after treatment will be used, so the result can be at best a caution."
      : "The model has only learned scans from before treatment, so the tool will refuse this scan.";
  if (answer === "unknown") return AT_BEST_CAUTION;
  return null;
}

/** The same for the disease. */
export function diagnosisNote(answer: Diagnosis | null): string | null {
  if (answer === "other") return "The model has only learned gliomas, so the tool will refuse this scan.";
  if (answer === "unknown") return `A metastasis or an abscess can look like a glioma. ${AT_BEST_CAUTION}`;
  return null;
}

/** Why the scan cannot be sent yet, or null once both questions are answered. */
export function missingAnswerNote(treatment: PriorTreatment | null, diagnosis: Diagnosis | null): string | null {
  if (treatment === null && diagnosis === null) return "Answer the two questions to start.";
  if (treatment === null) return "Answer the question about surgery or radiotherapy to start.";
  if (diagnosis === null) return "Answer the question about the disease to start.";
  return null;
}

/** One study as it will be sent: the file and everything typed or chosen about it. */
export interface StudyUpload {
  file: File;
  /** As typed; blank means not given. */
  age: string;
  priorTreatment: PriorTreatment;
  diagnosis: Diagnosis;
}

/** Null until both questions are answered: nothing is sent on the reader's behalf. */
export function toStudyUpload(
  file: File,
  age: string,
  priorTreatment: PriorTreatment | null,
  diagnosis: Diagnosis | null,
): StudyUpload | null {
  return priorTreatment === null || diagnosis === null ? null : { file, age, priorTreatment, diagnosis };
}
