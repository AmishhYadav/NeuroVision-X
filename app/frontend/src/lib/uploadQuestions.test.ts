import { describe, expect, it } from "vitest";
import {
  DIAGNOSIS_OPTIONS,
  PRIOR_TREATMENT_OPTIONS,
  diagnosisNote,
  missingAnswerNote,
  priorTreatmentNote,
  toStudyUpload,
} from "./uploadQuestions";

const file = new File(["x"], "study.zip");

describe("prior treatment question", () => {
  it("offers No, Yes and Not sure, sending none, yes and unknown", () => {
    expect(PRIOR_TREATMENT_OPTIONS.map((o) => [o.label, o.value])).toEqual([
      ["No", "none"],
      ["Yes", "yes"],
      ["Not sure", "unknown"],
    ]);
  });

  it("warns for Yes and Not sure only", () => {
    expect(priorTreatmentNote(null)).toBeNull();
    expect(priorTreatmentNote("none")).toBeNull();
    expect(priorTreatmentNote("yes")).toMatch(/the tool will refuse this scan/);
    expect(priorTreatmentNote("unknown")).toBe("The result can be at best a caution.");
  });

  it("says which model is used for Yes, only when the server has the second one", () => {
    expect(priorTreatmentNote("yes", true)).toBe(
      "A separate model for scans after treatment will be used, so the result can be at best a caution.",
    );
    expect(priorTreatmentNote("yes", false)).toBe(priorTreatmentNote("yes"));
    expect(priorTreatmentNote("unknown", true)).toBe(priorTreatmentNote("unknown"));
    expect(priorTreatmentNote("none", true)).toBeNull();
  });
});

describe("disease question", () => {
  it("offers Yes, No and Not sure, sending glioma, other and unknown", () => {
    expect(DIAGNOSIS_OPTIONS.map((o) => [o.label, o.value])).toEqual([
      ["Yes", "glioma"],
      ["No", "other"],
      ["Not sure", "unknown"],
    ]);
  });

  it("warns for No and Not sure only", () => {
    expect(diagnosisNote(null)).toBeNull();
    expect(diagnosisNote("glioma")).toBeNull();
    expect(diagnosisNote("other")).toMatch(/the tool will refuse this scan/);
    expect(diagnosisNote("unknown")).toMatch(/at best a caution/);
  });
});

describe("what is sent", () => {
  it("names the question that is still open", () => {
    expect(missingAnswerNote(null, null)).toMatch(/two questions/);
    expect(missingAnswerNote(null, "glioma")).toMatch(/surgery or radiotherapy/);
    expect(missingAnswerNote("none", null)).toMatch(/disease/);
    expect(missingAnswerNote("yes", "other")).toBeNull();
  });

  it("builds nothing to send until both questions are answered", () => {
    expect(toStudyUpload(file, "57", null, null)).toBeNull();
    expect(toStudyUpload(file, "57", "yes", null)).toBeNull();
    expect(toStudyUpload(file, "57", null, "glioma")).toBeNull();
    expect(toStudyUpload(file, "57", "yes", "glioma")).toEqual({
      file,
      age: "57",
      priorTreatment: "yes",
      diagnosis: "glioma",
    });
  });
});
