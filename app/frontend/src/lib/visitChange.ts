// Comparing two studies of one patient: reading the server's answer, wording
// the numbers, and deciding which studies are offered. Pure.
//
// All or nothing, like `clinicalBlock.ts`: an answer that is not shaped as the
// contract says is not drawn at all, and a range is never kept without the
// sentence that says what it means. Nothing here says progression or response.

import type { ChangeReading, ClinicalJob, ComparedStudy, RegionChange, RegionKey, VisitChange } from "../api";
import { formatMl } from "./clinicalFormat";
import { formatScanDate } from "./studyName";

const DECISIONS = ["proceed", "proceed_with_caution", "refuse"] as const;
const TREATMENTS = ["none", "yes", "unknown"] as const;
const READINGS = ["larger", "smaller", "within_error"] as const;

class Malformed extends Error {}

type Obj = Record<string, unknown>;

function obj(v: unknown): Obj {
  if (v === null || typeof v !== "object" || Array.isArray(v)) throw new Malformed();
  return v as Obj;
}

function text(v: unknown): string {
  if (typeof v !== "string" || v.trim().length === 0) throw new Malformed();
  return v;
}

function num(v: unknown): number {
  if (typeof v !== "number" || !Number.isFinite(v)) throw new Malformed();
  return v;
}

/** A finite number that is zero or more. */
function size(v: unknown): number {
  const n = num(v);
  if (n < 0) throw new Malformed();
  return n;
}

function oneOf<T extends string>(v: unknown, allowed: readonly T[]): T {
  const found = allowed.find((a) => a === v);
  if (found === undefined) throw new Malformed();
  return found;
}

function study(v: unknown): ComparedStudy {
  const s = obj(v);
  const studyDate = text(s.study_date);
  if (formatScanDate(studyDate) === null) throw new Malformed();
  return {
    job_id: text(s.job_id),
    patient_id: text(s.patient_id).trim(),
    study_date: studyDate,
    decision: oneOf(s.decision, DECISIONS),
    prior_treatment: oneOf(s.prior_treatment, TREATMENTS),
  };
}

function percentRange(v: unknown): [number, number] {
  if (!Array.isArray(v) || v.length !== 2) throw new Malformed();
  const lower = num(v[0]);
  const upper = num(v[1]);
  if (lower > upper) throw new Malformed();
  return [lower, upper];
}

function region(v: unknown, hasError: boolean): RegionChange {
  const r = obj(v);
  const range = r.range_percent === null ? null : percentRange(r.range_percent);
  const reading: ChangeReading | null = r.reading === null ? null : oneOf(r.reading, READINGS);
  if (hasError && (range === null) !== (reading === null)) throw new Malformed();
  return {
    earlier_mm3: size(r.earlier_mm3),
    later_mm3: size(r.later_mm3),
    change_mm3: num(r.change_mm3),
    change_percent: num(r.change_percent),
    range_percent: hasError ? range : null,
    reading: hasError ? reading : null,
  };
}

/** The comparison, or null when it is not shaped as the contract says. */
export function parseVisitChange(raw: unknown): VisitChange | null {
  try {
    const block = obj(raw);
    const earlier = study(block.earlier);
    const later = study(block.later);
    // Two patients side by side would be worse than no page.
    if (earlier.patient_id !== later.patient_id || earlier.job_id === later.job_id) throw new Malformed();
    const days = size(block.days_between);
    if (!Number.isInteger(days)) throw new Malformed();

    let error: VisitChange["error"] = null;
    if (block.error !== null) {
      const e = obj(block.error);
      error = {
        level: size(e.level),
        n_patients: size(e.n_patients),
        statement: text(e.statement),
        caveat: text(e.caveat),
      };
    }
    const reason = block.no_error_reason === null ? null : text(block.no_error_reason);
    if ((error === null) === (reason === null)) throw new Malformed();

    const regions = obj(block.regions);
    const read = (key: RegionKey) => region(regions[key], error !== null);
    if (!Array.isArray(block.cautions)) throw new Malformed();
    return {
      earlier,
      later,
      days_between: days,
      regions: { WT: read("WT"), TC: read("TC"), ET: read("ET") },
      error,
      no_error_reason: reason,
      scale_note: text(block.scale_note),
      cautions: block.cautions.map(text),
    };
  } catch (err) {
    if (err instanceof Malformed) return null;
    throw err;
  }
}

// ------------------------------------------------------------- wording //

const MINUS = "\u2212";

const sign = (v: number) => (v > 0 ? "+" : MINUS);

/** A change in volume, always signed unless it is exactly nothing. */
export function signedMl(mm3: number): string {
  if (mm3 === 0) return formatMl(0);
  const size = formatMl(Math.abs(mm3));
  return `${sign(mm3)}${size.startsWith("under") ? " " : ""}${size}`;
}

/** Whole percent from 10 up, one decimal below; a tiny change never prints as "-0%". */
export function signedPercent(percent: number): string {
  if (percent === 0) return "0%";
  const size = Math.abs(percent);
  const tenth = Math.round(size * 10) / 10;
  if (tenth === 0) return `${sign(percent)} under 0.1%`;
  return `${sign(percent)}${tenth >= 10 ? size.toFixed(0) : tenth.toFixed(1)}%`;
}

export function formatPercentRange([lower, upper]: [number, number]): string {
  return `${signedPercent(lower)} to ${signedPercent(upper)}`;
}

export function readingWords(reading: ChangeReading | null): string {
  if (reading === "larger") return "Larger than the measurement error";
  if (reading === "smaller") return "Smaller, beyond the measurement error";
  if (reading === "within_error") return "Not told apart from measurement error";
  return "No range for this region";
}

/** "2 Mar 2026 compared with 8 Dec 2025, 84 days apart". */
export function comparisonSentence(change: Pick<VisitChange, "earlier" | "later" | "days_between">): string {
  const { earlier, later, days_between: days } = change;
  const apart = days === 0 ? "the same day" : days === 1 ? "1 day apart" : `${days} days apart`;
  return `${formatScanDate(later.study_date)} compared with ${formatScanDate(earlier.study_date)}, ${apart}`;
}

// --------------------------------------------------------------- lines //

/** The largest percentage any line has to hold, so every region is drawn on one scale. */
export function rangeExtent(regions: RegionChange[]): number {
  return Math.max(
    0,
    ...regions.flatMap((r) => (r.range_percent ? [...r.range_percent, r.change_percent].map((v) => Math.abs(v)) : [])),
  );
}

/** Where a value sits on a line from -extent to +extent, as a fraction; 0.5 is no change. */
export function onLine(percent: number, extent: number): number {
  if (!(extent > 0)) return 0.5;
  return Math.min(1, Math.max(0, 0.5 + percent / (2 * extent)));
}

// ------------------------------------------------------- which studies //

type Offerable = Pick<ClinicalJob, "job_id" | "state" | "patient_id" | "study_date" | "created_at">;

const sortDate = (job: Offerable) => (formatScanDate(job.study_date) === null ? "" : (job.study_date ?? ""));

/**
 * The other finished studies of the same patient, newest scan first (undated
 * last). IDs are matched exactly after trimming; a missing ID matches nothing,
 * not even another missing one.
 */
export function studiesToCompare<T extends Offerable>(
  current: Pick<ClinicalJob, "job_id" | "patient_id">,
  jobs: T[],
): T[] {
  const patient = current.patient_id?.trim();
  if (!patient) return [];
  return jobs
    .filter((j) => j.state === "done" && j.job_id !== current.job_id && j.patient_id?.trim() === patient)
    .sort((a, b) => sortDate(b).localeCompare(sortDate(a)) || b.created_at - a.created_at);
}

// --------------------------------------------------------------- paths //

const PREFIX = "/clinical/compare/";

export function comparePath(first: string, second: string): string {
  return `${PREFIX}${encodeURIComponent(first)}/${encodeURIComponent(second)}`;
}

/** The two job ids in a compare URL, or null when it does not name two. */
export function parseComparePath(pathname: string): { first: string; second: string } | null {
  if (!pathname.startsWith(PREFIX)) return null;
  const parts = pathname.slice(PREFIX.length).replace(/\/$/, "").split("/");
  if (parts.length !== 2 || !parts[0] || !parts[1]) return null;
  try {
    return { first: decodeURIComponent(parts[0]), second: decodeURIComponent(parts[1]) };
  } catch {
    return null; // a stray "%" is not a job id
  }
}
