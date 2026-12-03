import { describe, expect, it } from "vitest";
import {
  alphaPercent,
  effectiveRegion,
  heatOverlayFor,
  lensCopy,
  lensDisabledReason,
  type LensAvailability,
} from "./lens";

const ALL: LensAvailability = {
  uncertainty: true,
  bound: { WT: true, TC: true },
  explain: { WT: true, TC: true },
};

describe("heatOverlayFor", () => {
  it("folds a lens and a region into the data layer's single overlay value", () => {
    expect(heatOverlayFor("anatomy", "WT")).toBe("none");
    expect(heatOverlayFor("uncertainty", "TC")).toBe("entropy");
    expect(heatOverlayFor("bound", "WT")).toBe("band_wt");
    expect(heatOverlayFor("bound", "TC")).toBe("band_tc");
    expect(heatOverlayFor("explain", "WT")).toBe("gradcam_wt");
    expect(heatOverlayFor("explain", "TC")).toBe("gradcam_tc");
  });
});

describe("effectiveRegion", () => {
  it("keeps the wanted region while its buffer exists", () => {
    expect(effectiveRegion("bound", "TC", ALL)).toBe("TC");
  });
  it("falls back to the other region when the wanted one has no buffer", () => {
    const noTc = { ...ALL, bound: { WT: true, TC: false } };
    expect(effectiveRegion("bound", "TC", noTc)).toBe("WT");
  });
});

describe("lensDisabledReason", () => {
  it("is null when buffers exist and names the cause when they do not", () => {
    expect(lensDisabledReason("uncertainty", ALL)).toBeNull();
    expect(lensDisabledReason("uncertainty", { ...ALL, uncertainty: false })).toMatch(/logits/);
    expect(lensDisabledReason("bound", { ...ALL, bound: { WT: false, TC: false } })).toMatch(/threshold/);
    expect(lensDisabledReason("anatomy", { ...ALL, uncertainty: false })).toBeNull();
  });
});

describe("lensCopy: error bound", () => {
  it("describes the restrictive side as orange = mask only, outside the set", () => {
    const c = lensCopy("bound", { threshold: 0.725, reference: 0.5, side: "restrictive", alpha: 0.1 });
    expect(c.lead).toMatch(/mask only, outside that set/);
    expect(c.lead).not.toMatch(/margin/);
  });
  it("describes the permissive side as a margin beyond the mask", () => {
    const c = lensCopy("bound", { threshold: 0.3, reference: 0.5, side: "permissive", alpha: 0.1 });
    expect(c.lead).toMatch(/margin/);
  });
  it("admits an unknown side and an unreported alpha instead of guessing", () => {
    const c = lensCopy("bound", { threshold: null, reference: null, side: null, alpha: null });
    expect(c.lead).toMatch(/did not say which side/);
    expect(c.caveat).toMatch(/not reported by the server/);
  });
  it("states the average-case limit with the served alpha, never per patient", () => {
    const c = lensCopy("bound", { threshold: 0.725, reference: 0.5, side: "restrictive", alpha: 0.1 });
    expect(c.caveat).toMatch(/Averaged over scans like the training data/);
    expect(c.caveat).toMatch(/at most 10% of tumour voxels/);
    expect(c.caveat).toMatch(/not a guarantee for this patient/);
  });
});

describe("alphaPercent", () => {
  it("drops trailing zeros", () => {
    expect(alphaPercent(0.1)).toBe("10");
    expect(alphaPercent(0.125)).toBe("12.5");
    expect(alphaPercent(0.05)).toBe("5");
  });
});
