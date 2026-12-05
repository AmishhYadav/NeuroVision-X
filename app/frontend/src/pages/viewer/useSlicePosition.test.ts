import { describe, expect, it } from "vitest";
import { centredPlanes, clampSlice } from "./useSlicePosition";

describe("centredPlanes", () => {
  it("starts every plane in the middle", () => {
    expect(centredPlanes({ sagittal: 135, coronal: 170, axial: 142 })).toEqual({
      sagittal: 67,
      coronal: 85,
      axial: 71,
    });
  });
});

describe("clampSlice", () => {
  it("keeps the cursor inside the plane", () => {
    expect(clampSlice(-5, 100)).toBe(0);
    expect(clampSlice(250, 100)).toBe(99);
    expect(clampSlice(42, 100)).toBe(42);
  });
  it("copes with an empty plane", () => {
    expect(clampSlice(3, 0)).toBe(0);
  });
});
