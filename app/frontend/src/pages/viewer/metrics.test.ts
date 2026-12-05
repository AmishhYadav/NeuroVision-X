import { describe, expect, it } from "vitest";
import { barFraction, fmt, hd95Scale, maxOf } from "./metrics";

describe("fmt", () => {
  it("keeps the fixed decimals the old panel used", () => {
    expect(fmt(0.98528, 3)).toBe("0.985");
    expect(fmt(1, 2)).toBe("1.00");
    expect(fmt(143.77, 1)).toBe("143.8");
  });
  it("shows a dash for a missing value, not 0", () => {
    expect(fmt(null, 3)).toBe("—");
    expect(fmt(undefined, 1)).toBe("—");
  });
});

describe("barFraction", () => {
  it("scales a value against the maximum", () => {
    expect(barFraction(0.5, 1)).toBe(0.5);
    expect(barFraction(70, 140)).toBe(0.5);
  });
  it("clamps and refuses to draw missing or impossible values", () => {
    expect(barFraction(2, 1)).toBe(1);
    expect(barFraction(-1, 1)).toBe(0);
    expect(barFraction(null, 1)).toBeNull();
    expect(barFraction(1, 0)).toBeNull();
    expect(barFraction(Number.NaN, 1)).toBeNull();
  });
});

describe("hd95Scale", () => {
  it("never goes below 10 mm", () => {
    expect(hd95Scale([1, 1, 1])).toBe(10);
    expect(hd95Scale([])).toBe(10);
    expect(hd95Scale([null, undefined])).toBe(10);
  });
  it("rounds the largest distance up to a multiple of 5", () => {
    expect(hd95Scale([3.2, 11.1, null])).toBe(15);
    expect(hd95Scale([20, 4])).toBe(20);
    expect(hd95Scale([42.5])).toBe(45);
  });
});

describe("maxOf", () => {
  it("ignores missing values", () => {
    expect(maxOf([2.8, null, 140.6, undefined])).toBe(140.6);
    expect(maxOf([])).toBe(0);
  });
});
