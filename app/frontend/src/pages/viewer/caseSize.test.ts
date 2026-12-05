import { describe, expect, it } from "vitest";
import type { CaseSummary } from "../../api";
import { sizeFractions } from "./caseSize";

const base: CaseSummary = {
  case_id: "a",
  dice_mean: null,
  dice: null,
  has_label: true,
  has_logits: true,
  has_report: true,
};

describe("sizeFractions", () => {
  it("scales each volume against the largest case", () => {
    const f = sizeFractions([
      { ...base, case_id: "small", wt_volume_ml: 25 },
      { ...base, case_id: "big", wt_volume_ml: 100 },
    ]);
    expect(f.get("small")).toBe(0.25);
    expect(f.get("big")).toBe(1);
  });
  it("gives a case without a volume no bar instead of a zero-length one", () => {
    const f = sizeFractions([
      { ...base, case_id: "linked" },
      { ...base, case_id: "big", wt_volume_ml: 100 },
    ]);
    expect(f.get("linked")).toBeNull();
  });
  it("does not divide by zero when no case has a volume", () => {
    expect(sizeFractions([{ ...base }]).get("a")).toBeNull();
  });
});
