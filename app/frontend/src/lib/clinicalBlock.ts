// Reads the report's optional `clinical` block. All or nothing: a block that
// is not shaped as the contract says is treated as absent, so the page never
// shows half a verdict or a range without the sentence that says what it means.

import type { GateDecisionValue, RegionKey, ReportClinical } from "../api";

const DECISIONS = ["proceed", "proceed_with_caution", "refuse"] as const;
const TREATMENTS = ["none", "yes", "unknown"] as const;
const DIAGNOSES = ["glioma", "other", "unknown"] as const;
const AGE_SOURCES = ["dicom", "entered"] as const;
const SEG_STATUSES = ["written", "not_written"] as const;

class Malformed extends Error {}

type Obj = Record<string, unknown>;

function obj(v: unknown): Obj {
  if (v === null || typeof v !== "object" || Array.isArray(v)) throw new Malformed();
  return v as Obj;
}

function list(v: unknown): unknown[] {
  if (!Array.isArray(v)) throw new Malformed();
  return v;
}

function text(v: unknown): string {
  if (typeof v !== "string" || v.length === 0) throw new Malformed();
  return v;
}

/** A finite number that is zero or more: every number in this block is. */
function count(v: unknown): number {
  if (typeof v !== "number" || !Number.isFinite(v) || v < 0) throw new Malformed();
  return v;
}

function bool(v: unknown): boolean {
  if (typeof v !== "boolean") throw new Malformed();
  return v;
}

function oneOf<T extends string>(v: unknown, allowed: readonly T[]): T {
  const found = allowed.find((a) => a === v);
  if (found === undefined) throw new Malformed();
  return found;
}

function orNull<T>(v: unknown, read: (v: unknown) => T): T | null {
  return v === null || v === undefined ? null : read(v);
}

/** `text`, but an empty string is as good as a missing value. */
function textOrNull(v: unknown): string | null {
  if (v === "") return null;
  return orNull(v, text);
}

function study(v: unknown): ReportClinical["study"] {
  const s = obj(v);
  return {
    patient_id: textOrNull(s.patient_id),
    study_date: textOrNull(s.study_date),
    study_uid: textOrNull(s.study_uid),
    age_years: orNull(s.age_years, count),
    age_source: orNull(s.age_source, (a) => oneOf(a, AGE_SOURCES)),
    prior_treatment: oneOf(s.prior_treatment, TREATMENTS),
    diagnosis: orNull(s.diagnosis, (d) => oneOf(d, DIAGNOSES)),
    series: list(s.series).map((entry) => {
      const e = obj(entry);
      return { role: text(e.role), description: textOrNull(e.description), n_images: orNull(e.n_images, count) };
    }),
  };
}

function gate(v: unknown): ReportClinical["gate"] {
  const g = obj(v);
  const decision: GateDecisionValue = oneOf(g.decision, DECISIONS);
  const reasons = list(g.reasons).map((reason) => {
    const r = obj(reason);
    return { signal: text(r.signal), decision: oneOf(r.decision, DECISIONS), message: text(r.message) };
  });
  return { decision, reasons };
}

function limits(v: unknown): [number, number] {
  const pair = list(v);
  if (pair.length !== 2) throw new Malformed();
  const lower = count(pair[0]);
  const upper = count(pair[1]);
  if (lower > upper) throw new Malformed();
  return [lower, upper];
}

function volumes(v: unknown): ReportClinical["volumes"] {
  const block = obj(v);
  const regions = obj(block.regions);
  const range = orNull(block.range, (value) => {
    const d = obj(value);
    return {
      level: count(d.level),
      method: text(d.method),
      fit: text(d.fit),
      n_patients: count(d.n_patients),
      sources: list(d.sources).map(text),
      statement: text(d.statement),
      caveat: text(d.caveat),
    };
  });
  const reason = textOrNull(block.no_range_reason);
  if ((range === null) === (reason === null)) throw new Malformed();

  const region = (key: RegionKey) => {
    const entry = obj(regions[key]);
    return {
      mm3: count(entry.mm3),
      // Never a range without the sentence that explains it.
      range_mm3: range === null ? null : orNull(entry.range_mm3, limits),
    };
  };
  return {
    regions: { WT: region("WT"), TC: region("TC"), ET: region("ET") },
    range,
    no_range_reason: reason,
    // Optional: absent from every report written before the second model.
    cavity_mm3: orNull(block.cavity_mm3, count),
    // Optional: absent from reports written before 2026-12-31.
    note: textOrNull(block.note),
  };
}

function segmentation(v: unknown): ReportClinical["segmentation_object"] {
  const s = obj(v);
  return {
    status: oneOf(s.status, SEG_STATUSES),
    reason: textOrNull(s.reason),
    native_volumes_mm3: orNull(s.native_volumes_mm3, (value) => {
      const n = obj(value);
      return { WT: count(n.WT), TC: count(n.TC), ET: count(n.ET) };
    }),
  };
}

function software(v: unknown): ReportClinical["software"] {
  const s = obj(v);
  return {
    name: textOrNull(s.name),
    code_revision: textOrNull(s.code_revision),
    code_modified: orNull(s.code_modified, bool),
    model: textOrNull(s.model),
    checkpoint_sha256: textOrNull(s.checkpoint_sha256),
    window_overlap: orNull(s.window_overlap, count),
    registration_seed: orNull(s.registration_seed, count),
    brain_extraction: textOrNull(s.brain_extraction),
    libraries: Object.fromEntries(
      Object.entries(obj(s.libraries)).map(([name, version]) => [name, textOrNull(version)]),
    ),
  };
}

/** The block, or null when there is none or it is not shaped as the contract says. */
export function parseClinicalBlock(raw: unknown): ReportClinical | null {
  try {
    const block = obj(raw);
    return {
      study: study(block.study),
      gate: gate(block.gate),
      volumes: volumes(block.volumes),
      segmentation_object: segmentation(block.segmentation_object),
      software: software(block.software),
    };
  } catch (err) {
    if (err instanceof Malformed) return null;
    throw err;
  }
}
