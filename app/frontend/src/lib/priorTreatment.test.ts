import { describe, expect, it } from "vitest";
import { PRIOR_TREATMENT_OPTIONS, priorTreatmentNote, toStudyUpload } from "./priorTreatment";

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

  it("builds nothing to send until the question is answered", () => {
    expect(toStudyUpload(file, "57", null)).toBeNull();
    expect(toStudyUpload(file, "57", "yes")).toEqual({ file, age: "57", priorTreatment: "yes" });
  });
});
