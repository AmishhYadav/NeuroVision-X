import { describe, expect, it } from "vitest";
import {
  compareDisabledReason,
  explainerCopy,
  lensDisabledReason,
  outlineAvailable,
  resolveCompare,
} from "./compare";

describe("compareDisabledReason", () => {
  it("allows everything when the case has both masks", () => {
    for (const o of ["prediction", "truth", "disagreement"] as const) {
      expect(compareDisabledReason(o, true, true)).toBeNull();
    }
  });
  it("blocks Prediction and Disagreement without a prediction, but not Truth", () => {
    expect(compareDisabledReason("prediction", true, false)).toMatch(/prediction/);
    expect(compareDisabledReason("disagreement", true, false)).toMatch(/prediction/);
    expect(compareDisabledReason("truth", true, false)).toBeNull();
  });
  it("blocks Truth and Disagreement without a label, but not Prediction", () => {
    expect(compareDisabledReason("truth", false, true)).toMatch(/label/);
    expect(compareDisabledReason("disagreement", false, true)).toMatch(/label/);
    expect(compareDisabledReason("prediction", false, true)).toBeNull();
  });
});

describe("resolveCompare", () => {
  it("keeps the wanted mode when the case allows it", () => {
    expect(resolveCompare("disagreement", true, true)).toBe("disagreement");
  });
  it("falls back to Prediction, then to Truth", () => {
    expect(resolveCompare("disagreement", false, true)).toBe("prediction");
    expect(resolveCompare("truth", false, true)).toBe("prediction");
    expect(resolveCompare("prediction", true, false)).toBe("truth");
    expect(resolveCompare("disagreement", true, false)).toBe("truth");
  });
});

describe("lens and outline rules", () => {
  it("needs saved logits for the Uncertainty lens", () => {
    expect(lensDisabledReason("uncertainty", false)).toMatch(/logits/);
    expect(lensDisabledReason("uncertainty", true)).toBeNull();
    expect(lensDisabledReason("anatomy", false)).toBeNull();
  });
  it("offers the outline only over the prediction and with a label", () => {
    expect(outlineAvailable("prediction", true)).toBe(true);
    expect(outlineAvailable("truth", true)).toBe(false);
    expect(outlineAvailable("prediction", false)).toBe(false);
  });
});

describe("explainerCopy", () => {
  it("says something different for each mode", () => {
    const leads = new Set(
      (["prediction", "truth", "disagreement"] as const).map((c) => explainerCopy(c, "anatomy").lead),
    );
    expect(leads.size).toBe(3);
  });
  it("adds the entropy sentence only for the Uncertainty lens", () => {
    expect(explainerCopy("prediction", "anatomy").caveat).not.toMatch(/entropy/);
    expect(explainerCopy("prediction", "uncertainty").caveat).toMatch(/entropy/);
    expect(explainerCopy("truth", "uncertainty").caveat).toMatch(/entropy/);
  });
});
