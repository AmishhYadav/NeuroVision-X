import { describe, expect, it } from "vitest";
import type { ClinicalJob, GatekeeperSignalVerdict } from "../../../api";
import { PIPELINE_STEPS } from "../../../lib/pipelineSteps";
import { groupVerdicts, refusalReasons, thresholdRows } from "./signals";
import { STEP_EXPLAINER } from "./stepCopy";

function verdict(over: Partial<GatekeeperSignalVerdict>): GatekeeperSignalVerdict {
  return { signal: "input_qc", decision: "proceed", available: true, enabled: true, message: "", detail: {}, ...over };
}

// Numbers copied from a real refused job (WT 0.626 against a 0.707 refusal cut).
const PREDICTED_DICE = verdict({
  signal: "predicted_dice",
  decision: "refuse",
  message: "predicted_dice: worst region decision is refuse (WT)",
  detail: {
    per_region: {
      WT: { value: 0.6263, low_cut: 0.7074, high_cut: 0.7889, decision: "refuse" },
      TC: { value: 0.6854, low_cut: 0.4652, high_cut: 0.6596, decision: "proceed" },
    },
  },
});

function job(over: Partial<ClinicalJob>): ClinicalJob {
  return {
    job_id: "j",
    state: "refused",
    stage: "gatekeeper",
    progress: 0.85,
    case_id: "c",
    error: null,
    ingest_result: null,
    input_qc_pre: null,
    input_qc_post: null,
    preprocess_warnings: null,
    gatekeeper_decision: null,
    created_at: 0,
    updated_at: 0,
    ...over,
  };
}

describe("thresholdRows", () => {
  it("draws one row per predicted-Dice region, with both thresholds as marks", () => {
    const rows = thresholdRows(PREDICTED_DICE);
    expect(rows.map((r) => r.label)).toEqual(["Predicted Dice, WT", "Predicted Dice, TC"]);
    expect(rows[0].display).toBe("0.626");
    expect(rows[0].decision).toBe("refuse");
    expect(rows[0].marks.map((m) => m.at)).toEqual([0.7074, 0.7889]);
    expect(rows[0].summary).toBe("0.626. Refused below 0.707, proceeds from 0.789.");
  });

  it("reads intended-use age against the adult minimum", () => {
    const [row] = thresholdRows(verdict({ signal: "intended_use", detail: { age_years: 52, min_age_years: 18 } }));
    expect(row.display).toBe("52 y");
    expect(row.marks[0].at).toBe(18);
    expect(row.scaleMax).toBeGreaterThan(52);
  });

  it("reads the strength of the brightness field against its limit", () => {
    const [row] = thresholdRows(
      verdict({
        signal: "uneven_brightness",
        decision: "proceed_with_caution",
        detail: { value: 0.434, caution_above: 0.28 },
      }),
    );
    expect(row.display).toBe("0.434");
    expect(row.marks).toEqual([{ at: 0.28, label: "caution above 0.280" }]);
    expect(row.scaleMax).toBeCloseTo(0.5425);
    expect(row.decision).toBe("proceed_with_caution");
  });

  it("returns nothing for a verdict with no known numeric shape", () => {
    expect(thresholdRows(verdict({ signal: "conformal_band", detail: {} }))).toEqual([]);
    expect(
      thresholdRows(verdict({ signal: "predicted_dice", detail: { per_region: { WT: { value: "x" } } } })),
    ).toEqual([]);
    expect(thresholdRows(verdict({ signal: "intended_use", detail: { age_years: null, min_age_years: 18 } }))).toEqual(
      [],
    );
  });
});

describe("refusalReasons", () => {
  it("rewrites predicted_dice as a sentence from its own numbers, only for the refused region", () => {
    const reasons = refusalReasons(job({ gatekeeper_decision: { decision: "refuse", verdicts: [PREDICTED_DICE] } }));
    expect(reasons).toHaveLength(1);
    expect(reasons[0].message).toBe("The estimated Dice for WT is 0.626, below the refusal threshold of 0.707.");
  });

  it("says in plain words that a child is out of scope", () => {
    const child = verdict({
      signal: "intended_use",
      decision: "refuse",
      detail: { age_years: 9, min_age_years: 18 },
      message: "outside intended use: adult glioma only (age 9 y < 18 y).",
    });
    const reasons = refusalReasons(job({ gatekeeper_decision: { decision: "refuse", verdicts: [child] } }));
    expect(reasons.map((r) => r.message)).toEqual([
      "This tool is for adults only. The patient's age is 9; the minimum is 18.",
    ]);
  });

  it("ignores disabled signals and falls back to job.error when no structured reason exists", () => {
    const disabled = verdict({ signal: "ood_score", decision: "refuse", enabled: false, message: "not used" });
    const reasons = refusalReasons(
      job({ error: "ingest failed to find T2", gatekeeper_decision: { decision: "proceed", verdicts: [disabled] } }),
    );
    expect(reasons).toEqual([{ key: "error", source: "Pipeline", message: "ingest failed to find T2" }]);
  });

  it("collects refuse-severity input-QC findings from both passes", () => {
    const finding = (check: string) => ({ check, severity: "refuse" as const, message: `${check} failed`, detail: {} });
    const reasons = refusalReasons(
      job({
        input_qc_pre: { verdict: "refuse", findings: [finding("a")] },
        input_qc_post: { verdict: "refuse", findings: [finding("b")] },
      }),
    );
    expect(reasons.map((r) => r.message)).toEqual(["a failed", "b failed"]);
  });
});

describe("earlier treatment", () => {
  const unanswered = verdict({
    signal: "prior_treatment",
    decision: "proceed_with_caution",
    available: false,
    message: "Nobody said.",
  });
  const treated = verdict({ signal: "prior_treatment", decision: "refuse", message: "Marked as treated." });

  it("gives the backend's own message as the reason for a refusal", () => {
    const reasons = refusalReasons(job({ gatekeeper_decision: { decision: "refuse", verdicts: [treated] } }));
    expect(reasons).toEqual([{ key: "prior_treatment", source: "Gatekeeper", message: "Marked as treated." }]);
  });

  it("counts an unanswered question that cautioned, though there was nothing to measure", () => {
    const notAsked = verdict({ signal: "prior_treatment", available: false });
    expect(groupVerdicts([unanswered]).used).toEqual([unanswered]);
    expect(groupVerdicts([unanswered]).unavailable).toEqual([]);
    expect(groupVerdicts([notAsked]).unavailable).toEqual([notAsked]);
  });

  it("puts the strongest outcome first and keeps unconsulted signals apart", () => {
    const off = verdict({ signal: "ood_score", enabled: false });
    const fine = verdict({ signal: "input_qc" });
    const groups = groupVerdicts([fine, off, unanswered, treated]);
    expect(groups.used).toEqual([treated, unanswered, fine]);
    expect(groups.informational).toEqual([off]);
  });
});

describe("STEP_EXPLAINER", () => {
  it("has a sentence for every pipeline step", () => {
    for (const step of PIPELINE_STEPS) expect(STEP_EXPLAINER[step.key]).toBeTruthy();
  });
});
