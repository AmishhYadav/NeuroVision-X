// How the report's `clinical` block reads on screen and on paper. Pure.

import type { ClinicalSoftware, ClinicalStudyFacts, Diagnosis, PriorTreatment, RegionKey } from "../api";

export const NOT_IN_FILES = "not in the files";
export const NOT_RECORDED = "not recorded";

export const CLINICAL_REGIONS: { key: RegionKey; name: string }[] = [
  { key: "WT", name: "Whole tumour" },
  { key: "TC", name: "Tumour core" },
  { key: "ET", name: "Enhancing tumour" },
];

/** Below this the volume would print as 0.0 mL although something is there. */
const SMALLEST_SHOWN_MM3 = 50;

/** One decimal below 100 mL, none from there up. */
export function mlDecimals(mm3: number): 0 | 1 {
  return Math.round(mm3 / 100) >= 1000 ? 0 : 1;
}

export function formatMl(mm3: number): string {
  if (mm3 === 0) return "0 mL";
  if (mm3 < SMALLEST_SHOWN_MM3) return "under 0.1 mL";
  return `${(mm3 / 1000).toFixed(mlDecimals(mm3))} mL`;
}

/**
 * Both ends at one precision, set by the upper end. A lower end that shows as
 * zero reads "up to …". `measured` is the volume printed beside the range: if
 * rounding an end would push that printed number outside the range, the end is
 * rounded outwards instead.
 */
export function formatVolumeRange(lower: number, upper: number, measured: number): string {
  if (upper < SMALLEST_SHOWN_MM3) return formatMl(upper);
  const decimals = mlDecimals(upper);
  const step = 10 ** decimals;
  const shown = Number((measured / 1000).toFixed(mlDecimals(measured)));
  let low = Number((lower / 1000).toFixed(decimals));
  let high = Number((upper / 1000).toFixed(decimals));
  if (lower <= measured && low > shown) low = Math.floor((lower / 1000) * step) / step;
  if (upper >= measured && high < shown) high = Math.ceil((upper / 1000) * step) / step;
  if (low === 0) return `up to ${high.toFixed(decimals)} mL`;
  return `${low.toFixed(decimals)} to ${high.toFixed(decimals)} mL`;
}

export interface TrackGeometry {
  /** Fractions of the track, 0 to 1. */
  start: number;
  end: number;
  at: number;
}

/**
 * Where a range and its measured volume sit on a track that starts at ZERO and
 * ends at the upper end. Starting at zero keeps a wide range looking wide: a
 * track from end to end would draw every range the same.
 */
export function trackGeometry(measured: number, lower: number, upper: number): TrackGeometry {
  const scale = Math.max(upper, measured);
  if (!(scale > 0)) return { start: 0, end: 0, at: 0 };
  const place = (v: number) => Math.min(1, Math.max(0, v / scale));
  return { start: place(lower), end: place(upper), at: place(measured) };
}

export function formatAge(study: Pick<ClinicalStudyFacts, "age_years" | "age_source">): string {
  const { age_years: age, age_source: source } = study;
  if (age === null) return NOT_IN_FILES;
  const years = Number(age.toFixed(1));
  const entered = source === "entered" ? " (entered at upload)" : "";
  return `${years} ${years === 1 ? "year" : "years"}${entered}`;
}

const TREATMENT_WORDS: Record<PriorTreatment, string> = { none: "none reported", yes: "yes", unknown: "not sure" };

export function treatmentWords(answer: PriorTreatment): string {
  return TREATMENT_WORDS[answer];
}

const DISEASE_WORDS: Record<Diagnosis, string> = {
  glioma: "glioma, known or suspected",
  other: "another disease than a glioma",
  unknown: "not known",
};

export function diseaseWords(answer: Diagnosis): string {
  return DISEASE_WORDS[answer];
}

function recorded(value: string | number | null): string {
  return value === null ? NOT_RECORDED : String(value);
}

function codeState(modified: boolean | null): string {
  if (modified === null) return NOT_RECORDED;
  return modified ? "changed since that revision" : "unchanged since that revision";
}

/** Label / value rows naming the software that made the report. */
export function softwareRows(s: ClinicalSoftware): [string, string][] {
  const libraries = Object.entries(s.libraries);
  return [
    ["Software", recorded(s.name)],
    ["Code revision", recorded(s.code_revision)],
    ["Code", codeState(s.code_modified)],
    ["Model", recorded(s.model)],
    ["Checkpoint SHA-256", recorded(s.checkpoint_sha256)],
    ["Window overlap", recorded(s.window_overlap)],
    ["Registration seed", recorded(s.registration_seed)],
    ["Brain extraction", recorded(s.brain_extraction)],
    ...(libraries.length === 0
      ? [["Libraries", NOT_RECORDED] as [string, string]]
      : libraries.map(([name, version]): [string, string] => [name, recorded(version)])),
  ];
}
