import { describe, expect, it } from "vitest";
import { figureAt, parseFigure } from "./figure";

describe("parseFigure", () => {
  it("splits a volume", () => {
    expect(parseFigure("143.8 mL")).toEqual({ value: 143.8, decimals: 1, suffix: " mL" });
  });
  it("splits a percentage and a bare integer", () => {
    expect(parseFigure("89.4%")).toEqual({ value: 89.4, decimals: 1, suffix: "%" });
    expect(parseFigure("3")).toEqual({ value: 3, decimals: 0, suffix: "" });
  });
  it("leaves words, dashes and signed numbers alone", () => {
    expect(parseFigure("left")).toBeNull();
    expect(parseFigure("—")).toBeNull();
    expect(parseFigure("−2.0 mm")).toBeNull();
  });
});

describe("figureAt", () => {
  const f = parseFigure("143.8 mL")!;
  it("starts at zero with the same format and ends on the original text", () => {
    expect(figureAt(f, 0)).toBe("0.0 mL");
    expect(figureAt(f, 1)).toBe("143.8 mL");
  });
  it("round-trips every one-decimal volume exactly", () => {
    for (const text of ["0.0 mL", "0.1 mL", "12.3 mL", "999.9 mL", "0.5%", "100.0%"]) {
      expect(figureAt(parseFigure(text)!, 1)).toBe(text);
    }
  });
});
