// How a study is named everywhere it appears: "ID 12345 · scan 2 Mar 2026".
// Pure, so it is unit-tested; `pages/clinical/StudyName.tsx` only lays it out.

import type { ClinicalJob } from "../api";

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

export const NO_PATIENT_ID = "No patient ID in the files";
export const NO_SCAN_DATE = "scan date not in the files";
export const MIXED_STUDY = "More than one patient or scan date in the files";
export const NOT_READ = "Patient and scan date not read";

/**
 * "2026-03-02" -> "2 Mar 2026"; null when absent or not a real date.
 *
 * The three numbers are read straight from the text. `new Date("2026-03-02")`
 * means midnight UTC, so `getDate()` would answer 1 March anywhere west of
 * Greenwich; a scan date has no time zone and must not move.
 */
export function formatScanDate(iso: string | null | undefined): string | null {
  const match = /^(\d{4})-(\d{2})-(\d{2})$/.exec(iso ?? "");
  if (!match) return null;
  const [year, month, day] = [Number(match[1]), Number(match[2]), Number(match[3])];
  // Round trip through UTC only to reject days that do not exist (31 April).
  const check = new Date(Date.UTC(year, month - 1, day));
  if (check.getUTCMonth() !== month - 1 || check.getUTCDate() !== day) return null;
  return `${day} ${MONTHS[month - 1]} ${year}`;
}

export interface StudyName {
  /** "ID 12345", or why there is none. */
  patient: string;
  /** "scan 2 Mar 2026"; null when `patient` is already the whole sentence. */
  scan: string | null;
}

type Named = Pick<ClinicalJob, "patient_id" | "study_date" | "ingest_result">;

/**
 * Null means "not read yet" (or never: the job stopped before ingest), which
 * must not be worded as "not in the files". A study refused for mixing two
 * patients or dates has null fields too, and says so rather than claiming
 * there is no ID.
 */
export function studyName(job: Named): StudyName | null {
  const id = job.patient_id?.trim();
  const date = formatScanDate(job.study_date);
  if (!id && !date) {
    if (job.ingest_result?.identity?.conflict) return { patient: MIXED_STUDY, scan: null };
    if (!job.ingest_result) return null;
  }
  return { patient: id ? `ID ${id}` : NO_PATIENT_ID, scan: date ? `scan ${date}` : NO_SCAN_DATE };
}

/** One line of text, for titles, accessible names and the delete confirmation. */
export function studyNameText(job: Named): string {
  const name = studyName(job);
  if (!name) return NOT_READ;
  return name.scan ? `${name.patient} · ${name.scan}` : name.patient;
}
