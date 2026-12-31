import type { ClinicalJob, GateDecisionValue, GatekeeperSignalVerdict } from "../../../api";

/**
 * Pure helpers that turn the gatekeeper's verdicts into things the intake
 * screens can draw: numeric rows (a value against its thresholds) and a plain
 * list of why a study was refused. Everything is read from the job; the only
 * text added is fixed sentence templates around the numbers.
 */

export interface ThresholdMark {
  at: number;
  /** What crossing this mark means, e.g. "refuse below 0.707". */
  label: string;
}

export interface ThresholdRow {
  id: string;
  label: string;
  /** The label without its signal prefix ("WT", "Patient age"), for use inside a sentence. */
  short: string;
  /** Formatted value for display, units included. */
  display: string;
  value: number;
  /** The bar spans 0..scaleMax. */
  scaleMax: number;
  marks: ThresholdMark[];
  decision: GateDecisionValue;
  /** One sentence a screen reader (and the eye) can take instead of the bar. */
  summary: string;
}

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function finite(v: unknown): v is number {
  return typeof v === "number" && Number.isFinite(v);
}

const DECISIONS: readonly GateDecisionValue[] = ["proceed", "proceed_with_caution", "refuse"];
function isDecision(v: unknown): v is GateDecisionValue {
  return typeof v === "string" && (DECISIONS as readonly string[]).includes(v);
}

const SEVERITY: Record<GateDecisionValue, number> = { refuse: 0, proceed_with_caution: 1, proceed: 2 };

/** Dice-like values to 3 decimals, the same precision the gate's own thresholds are reported at. */
export function fmt3(n: number): string {
  return n.toFixed(3);
}

/**
 * The numeric readouts inside one verdict. Only the three shapes the backend is
 * known to send are drawn as bars (`predicted_dice.per_region`, the
 * `uneven_brightness` strength and the `intended_use` age); anything else
 * returns no rows and is shown as text.
 */
export function thresholdRows(verdict: GatekeeperSignalVerdict): ThresholdRow[] {
  const { detail } = verdict;

  if (verdict.signal === "predicted_dice" && isRecord(detail.per_region)) {
    const rows: ThresholdRow[] = [];
    for (const [region, raw] of Object.entries(detail.per_region)) {
      if (!isRecord(raw)) continue;
      const { value, low_cut, high_cut, decision } = raw;
      if (!finite(value) || !finite(low_cut) || !finite(high_cut) || !isDecision(decision)) continue;
      rows.push({
        id: `predicted_dice-${region}`,
        label: `Predicted Dice, ${region}`,
        short: region,
        display: fmt3(value),
        value,
        scaleMax: 1,
        marks: [
          { at: low_cut, label: `refuse below ${fmt3(low_cut)}` },
          { at: high_cut, label: `proceed from ${fmt3(high_cut)}` },
        ],
        decision,
        summary: `${fmt3(value)}. Refused below ${fmt3(low_cut)}, proceeds from ${fmt3(high_cut)}.`,
      });
    }
    return rows;
  }

  if (verdict.signal === "uneven_brightness" && finite(detail.value) && finite(detail.caution_above)) {
    const { value, caution_above: limit } = detail;
    return [
      {
        id: "uneven_brightness",
        label: "Unevenness of the brightness",
        short: "brightness",
        display: fmt3(value),
        value,
        scaleMax: Math.max(value, limit) * 1.25,
        marks: [{ at: limit, label: `caution above ${fmt3(limit)}` }],
        decision: verdict.decision,
        summary: `${fmt3(value)}. Caution above ${fmt3(limit)}.`,
      },
    ];
  }

  if (verdict.signal === "intended_use" && finite(detail.age_years) && finite(detail.min_age_years)) {
    const age = detail.age_years;
    const min = detail.min_age_years;
    return [
      {
        id: "intended_use-age",
        label: "Patient age",
        short: "age",
        display: `${age} y`,
        value: age,
        scaleMax: Math.max(age, min) * 1.25,
        marks: [{ at: min, label: `adult minimum ${min} y` }],
        decision: verdict.decision,
        summary: `${age} years. The adult minimum is ${min} years.`,
      },
    ];
  }

  return [];
}

/**
 * The verdicts in the three groups the refused screen draws. `used` is what
 * counted, strongest first: it includes a signal with nothing to measure when
 * it still changed the outcome (no age in the files, or "Not sure" about
 * earlier treatment), so a caution never hides under "not available".
 */
export function groupVerdicts(verdicts: GatekeeperSignalVerdict[]) {
  const enabled = verdicts.filter((v) => v.enabled);
  const counted = (v: GatekeeperSignalVerdict) => v.available || v.decision !== "proceed";
  return {
    used: enabled.filter(counted).sort((a, b) => SEVERITY[a.decision] - SEVERITY[b.decision]),
    unavailable: enabled.filter((v) => !counted(v)),
    informational: verdicts.filter((v) => !v.enabled),
  };
}

export interface RefusalReason {
  key: string;
  /** Where the refusal came from, in words. */
  source: string;
  message: string;
}

/**
 * Every reason a refused job was refused, most specific first. A study can be
 * refused at ingest (only `job.error`), by either input-QC pass, or by the
 * gatekeeper, so all are read and only the ones that fired contribute.
 * `predicted_dice` is rewritten as a sentence from its own numbers instead of
 * the backend's terse "worst region decision is refuse (WT)", and so is the age rule.
 */
export function refusalReasons(job: ClinicalJob): RefusalReason[] {
  const reasons: RefusalReason[] = [];

  const qc = [
    { report: job.input_qc_pre, source: "Input check before registration", key: "pre" },
    { report: job.input_qc_post, source: "Input check after registration", key: "post" },
  ];
  for (const { report, source, key } of qc) {
    for (const f of report?.findings ?? []) {
      if (f.severity === "refuse") reasons.push({ key: `${key}-${f.check}`, source, message: f.message });
    }
  }

  for (const v of job.gatekeeper_decision?.verdicts ?? []) {
    if (v.decision !== "refuse" || !v.enabled) continue;
    const source = "Gatekeeper";
    const refusedRegions = thresholdRows(v).filter((r) => r.decision === "refuse");
    if (v.signal === "predicted_dice" && refusedRegions.length > 0) {
      for (const r of refusedRegions) {
        const low = r.marks[0]?.at;
        const base = `The estimated Dice for ${r.short} is ${r.display}`;
        reasons.push({
          key: r.id,
          source,
          message: low === undefined ? `${base}.` : `${base}, below the refusal threshold of ${fmt3(low)}.`,
        });
      }
    } else if (v.signal === "intended_use" && finite(v.detail.age_years) && finite(v.detail.min_age_years)) {
      reasons.push({
        key: v.signal,
        source,
        message: `This tool is for adults only. The patient's age is ${v.detail.age_years}; the minimum is ${v.detail.min_age_years}.`,
      });
    } else {
      reasons.push({ key: v.signal, source, message: v.message });
    }
  }

  if (reasons.length === 0 && job.error) reasons.push({ key: "error", source: "Pipeline", message: job.error });
  return reasons;
}
