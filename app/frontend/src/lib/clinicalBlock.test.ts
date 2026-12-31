import { describe, expect, it } from "vitest";
import { parseClinicalBlock } from "./clinicalBlock";
import { validateReport } from "./report";

function block() {
  return {
    study: {
      patient_id: "A1",
      study_date: "2026-03-02",
      study_uid: null,
      age_years: 57,
      age_source: "entered",
      prior_treatment: "none",
      diagnosis: "glioma" as string | null,
      series: [{ role: "t1", description: null, n_images: 192 }],
    },
    gate: { decision: "proceed_with_caution", reasons: [] },
    volumes: {
      regions: {
        WT: { mm3: 176025, range_mm3: [139512, 222297] },
        TC: { mm3: 44233, range_mm3: [19068, 101867] },
        ET: { mm3: 28791, range_mm3: [15563, 52317] },
      },
      range: {
        level: 0.9,
        method: "band",
        fit: "F3",
        n_patients: 516,
        sources: ["brats"],
        statement: "Statement.",
        caveat: "Caveat.",
      },
      no_range_reason: null as string | null,
      cavity_mm3: null as number | null,
      note: null as string | null,
    },
    segmentation_object: { status: "not_written", reason: "No source series.", native_volumes_mm3: null },
    software: {
      name: "NeuroVision-X",
      code_revision: null,
      code_modified: null,
      model: "neurovision",
      checkpoint_sha256: null,
      window_overlap: 0.5,
      registration_seed: 42,
      brain_extraction: "HD-BET",
      libraries: { torch: "2.13.0" },
    },
  };
}

const report = (extra: object) => ({
  case_id: "c",
  disclaimer: "d",
  not_claimed: [["a", "b"]],
  anatomy: { caveat: "c" },
  eloquence: { evidence: "e", citation: "f" },
  provenance: {},
  burden: {},
  ...extra,
});

describe("parseClinicalBlock", () => {
  it("reads a block with ranges", () => {
    expect(parseClinicalBlock(block())).toEqual(block());
  });

  it("reads the cavity volume, and treats a report without one as not measured", () => {
    const b = block();
    const measured = parseClinicalBlock({ ...b, volumes: { ...b.volumes, cavity_mm3: 5210 } });
    expect(measured?.volumes.cavity_mm3).toBe(5210);
    const older: Partial<typeof b.volumes> = { ...b.volumes };
    delete older.cavity_mm3;
    expect(parseClinicalBlock({ ...b, volumes: older })?.volumes.cavity_mm3).toBeNull();
  });

  it("reads the note about a small core, and treats an older report as having none", () => {
    const b = block();
    expect(parseClinicalBlock({ ...b, volumes: { ...b.volumes, note: "Check it." } })?.volumes.note).toBe("Check it.");
    const older: Partial<typeof b.volumes> = { ...b.volumes };
    delete older.note;
    expect(parseClinicalBlock({ ...b, volumes: older })?.volumes.note).toBeNull();
  });

  it("rejects the block when the cavity volume is malformed", () => {
    for (const cavity_mm3 of [-1, "12", Number.NaN]) {
      const b = block();
      expect(parseClinicalBlock({ ...b, volumes: { ...b.volumes, cavity_mm3 } })).toBeNull();
    }
  });

  it("reads a report from before the disease was asked about, and rejects an unknown answer", () => {
    const b = block();
    const older: Partial<typeof b.study> = { ...b.study };
    delete older.diagnosis;
    expect(parseClinicalBlock({ ...b, study: older })?.study.diagnosis).toBeNull();
    expect(parseClinicalBlock({ ...b, study: { ...b.study, diagnosis: "metastasis" } })).toBeNull();
  });

  it("reads a block without a range and drops stray range ends", () => {
    const b = block();
    const parsed = parseClinicalBlock({
      ...b,
      volumes: { ...b.volumes, range: null, no_range_reason: "Switched off." },
    });
    expect(parsed?.volumes.no_range_reason).toBe("Switched off.");
    expect(parsed?.volumes.regions.WT.range_mm3).toBeNull();
  });

  it.each([
    [
      "neither a range nor a reason",
      (b: ReturnType<typeof block>) => ({ ...b, volumes: { ...b.volumes, range: null } }),
    ],
    [
      "both a range and a reason",
      (b: ReturnType<typeof block>) => ({ ...b, volumes: { ...b.volumes, no_range_reason: "x" } }),
    ],
    [
      "a reversed range",
      (b: ReturnType<typeof block>) => ({
        ...b,
        volumes: { ...b.volumes, regions: { ...b.volumes.regions, WT: { mm3: 1, range_mm3: [2, 1] } } },
      }),
    ],
    ["an unknown verdict", (b: ReturnType<typeof block>) => ({ ...b, gate: { decision: "maybe", reasons: [] } })],
    ["no software", (b: ReturnType<typeof block>) => ({ ...b, software: null })],
  ])("treats %s as no block", (_name, damage) => {
    expect(parseClinicalBlock(damage(block()))).toBeNull();
  });
});

describe("validateReport and the clinical block", () => {
  it("does not require it", () => {
    expect(validateReport(report({})).clinical).toBeUndefined();
  });

  it("keeps a good one and drops a malformed one without failing the report", () => {
    expect(validateReport(report({ clinical: block() })).clinical?.gate.decision).toBe("proceed_with_caution");
    const bad = validateReport(report({ clinical: { study: 3 } }));
    expect(bad.case_id).toBe("c");
    expect("clinical" in bad).toBe(false);
  });
});
