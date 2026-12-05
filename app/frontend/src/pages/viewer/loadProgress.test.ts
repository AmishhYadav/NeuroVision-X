import { describe, expect, it } from "vitest";
import type { CaseDetail, UncertaintyBuffer, VolumeBuffer } from "../../api";
import { loadProgress } from "./loadProgress";
import { EMPTY_SHOWN, type ShownCase } from "./shownCase";

const vol = (): VolumeBuffer => ({ data: new Uint8Array(1), shape: [1, 1, 1] });
const detail = (hasLabel: boolean, hasLogits: boolean): CaseDetail => ({
  meta: {
    case_id: "c",
    shape: [1, 1, 1],
    original_shape: [1, 1, 1],
    bbox: [],
    spacing: [1, 1, 1],
    has_label: hasLabel,
    has_prediction: true,
    has_logits: hasLogits,
    planes: { sagittal: 1, coronal: 1, axial: 1 },
  },
  metrics: null,
  regions: {
    prediction: { ET: { voxels: 0, ml: 0 }, TC: { voxels: 0, ml: 0 }, WT: { voxels: 0, ml: 0 } },
    label: null,
  },
  has_report: false,
});

describe("loadProgress", () => {
  it("is 0 before anything arrives", () => {
    expect(loadProgress(EMPTY_SHOWN)).toBe(0);
  });

  it("reaches exactly 1 for a case that has no label and no logits", () => {
    const shown: ShownCase = {
      ...EMPTY_SHOWN,
      detail: detail(false, false),
      volumes: { t1: vol(), t1ce: vol(), t2: vol(), flair: vol() },
      profile: {
        case_id: "c",
        planes: {
          axial: { n: 0, tumor: [], error: null, entropy: null },
          coronal: { n: 0, tumor: [], error: null, entropy: null },
          sagittal: { n: 0, tumor: [], error: null, entropy: null },
        },
      },
    };
    expect(loadProgress(shown)).toBe(1);
  });

  it("counts the label and the entropy volume only for a case that has them", () => {
    const base: ShownCase = {
      ...EMPTY_SHOWN,
      detail: detail(true, true),
      volumes: { t1: vol(), t1ce: vol(), t2: vol(), flair: vol() },
    };
    expect(loadProgress(base)).toBeCloseTo(4 / 7);
    const unc: UncertaintyBuffer = { data: new Uint8Array(1), shape: [1, 1, 1], kind: null };
    expect(loadProgress({ ...base, labelMask: vol(), uncertainty: unc })).toBeCloseTo(6 / 7);
  });
});
