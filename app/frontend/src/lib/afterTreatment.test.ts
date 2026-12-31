import { describe, expect, it } from "vitest";
import type { GatekeeperSignalVerdict } from "../api";
import { cavityState, isSecondModel, modelName, onlyStandingNotice, treatmentNotice } from "./afterTreatment";

function verdict(signal: string, decision: GatekeeperSignalVerdict["decision"], message = ""): GatekeeperSignalVerdict {
  return { signal, decision, message, available: true, enabled: true, detail: {} };
}

describe("isSecondModel", () => {
  it("treats a missing or neurovision model as an ordinary study", () => {
    expect(isSecondModel(undefined)).toBe(false);
    expect(isSecondModel(null)).toBe(false);
    expect(isSecondModel("")).toBe(false);
    expect(isSecondModel("neurovision")).toBe(false);
    expect(isSecondModel("nnunet_prepost")).toBe(true);
  });
});

describe("modelName", () => {
  it("names the second model and passes any other through", () => {
    expect(modelName("nnunet_prepost")).toBe("nnU-Net (nnunet_prepost)");
    expect(modelName("something_else")).toBe("something_else");
  });
});

describe("treatmentNotice", () => {
  it("prefers the report's gate reason, then the job's verdict", () => {
    const reasons = [{ signal: "prior_treatment", message: "from the report" }];
    const verdicts = [verdict("prior_treatment", "proceed_with_caution", "from the job")];
    expect(treatmentNotice(reasons, verdicts)).toBe("from the report");
    expect(treatmentNotice(undefined, verdicts)).toBe("from the job");
    expect(treatmentNotice([], [verdict("prior_treatment", "proceed", "answered no")])).toBeNull();
    expect(treatmentNotice(undefined, undefined)).toBeNull();
  });
});

describe("onlyStandingNotice", () => {
  it("is true only when prior_treatment alone is below proceed", () => {
    const standing = verdict("prior_treatment", "proceed_with_caution");
    expect(onlyStandingNotice([standing, verdict("input_qc", "proceed")])).toBe(true);
    expect(onlyStandingNotice([standing, verdict("input_qc", "proceed_with_caution")])).toBe(false);
    expect(onlyStandingNotice([verdict("input_qc", "proceed")])).toBe(false);
    expect(onlyStandingNotice(undefined)).toBe(false);
  });
});

describe("cavityState", () => {
  it("gives the volume when there is one", () => {
    expect(cavityState(1200, null)).toEqual({ kind: "volume", mm3: 1200 });
  });
  it("says none for a zero volume or an all-zero mask", () => {
    expect(cavityState(0, null)).toEqual({ kind: "none" });
    expect(cavityState(null, new Uint8Array(8))).toEqual({ kind: "none" });
  });
  it("says nothing when neither is known, or a mask has voxels but the report has no number", () => {
    expect(cavityState(null, null)).toBeNull();
    expect(cavityState(undefined, null)).toBeNull();
    expect(cavityState(null, new Uint8Array([0, 1]))).toBeNull();
  });
});
