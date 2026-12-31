import { describe, expect, it } from "vitest";
import {
  diseaseWords,
  formatAge,
  formatMl,
  formatVolumeRange,
  softwareRows,
  trackGeometry,
  treatmentWords,
} from "./clinicalFormat";

describe("formatMl", () => {
  it("uses one decimal below 100 mL and none from there up", () => {
    expect(formatMl(400)).toBe("0.4 mL");
    expect(formatMl(28791)).toBe("28.8 mL");
    expect(formatMl(176025)).toBe("176 mL");
    expect(formatMl(99940)).toBe("99.9 mL");
    expect(formatMl(99960)).toBe("100 mL");
  });

  it("separates nothing from very little", () => {
    expect(formatMl(0)).toBe("0 mL");
    expect(formatMl(10)).toBe("under 0.1 mL");
  });
});

describe("formatVolumeRange", () => {
  it("gives both ends the precision of the upper end", () => {
    expect(formatVolumeRange(139511.9, 222296.6, 176025)).toBe("140 to 222 mL");
    expect(formatVolumeRange(19067.6, 101867.5, 44233)).toBe("19 to 102 mL");
    expect(formatVolumeRange(15562.6, 52317.1, 28791)).toBe("15.6 to 52.3 mL");
  });

  it("reads a lower end of zero as 'up to'", () => {
    expect(formatVolumeRange(0, 3100, 800)).toBe("up to 3.1 mL");
    expect(formatVolumeRange(400, 222000, 5000)).toBe("up to 222 mL");
  });

  it("never rounds the printed volume out of its own range", () => {
    // The range was widened to the reported 28.8 mL; the upper end drops the decimals.
    expect(formatVolumeRange(28760, 150000, 28760)).toBe("28 to 150 mL");
    expect(formatVolumeRange(20000, 100400, 100400)).toBe("20 to 100 mL");
  });

  it("does not invent a range around nothing", () => {
    expect(formatVolumeRange(0, 0, 0)).toBe("0 mL");
    expect(formatVolumeRange(0, 20, 0)).toBe("under 0.1 mL");
  });
});

describe("trackGeometry", () => {
  it("starts the track at zero, so a wider range covers more of it", () => {
    const narrow = trackGeometry(100, 90, 110);
    const wide = trackGeometry(100, 20, 200);
    expect(narrow.end - narrow.start).toBeLessThan(wide.end - wide.start);
    expect(wide).toEqual({ start: 0.1, end: 1, at: 0.5 });
  });

  it("does not divide by zero and stays on the track", () => {
    expect(trackGeometry(0, 0, 0)).toEqual({ start: 0, end: 0, at: 0 });
    expect(trackGeometry(5, 5, 5)).toEqual({ start: 1, end: 1, at: 1 });
    expect(trackGeometry(20, 0, 10)).toEqual({ start: 0, end: 0.5, at: 1 });
  });
});

describe("words", () => {
  it("states age and where it came from", () => {
    expect(formatAge({ age_years: 57, age_source: "entered" })).toBe("57 years (entered at upload)");
    expect(formatAge({ age_years: 1, age_source: "dicom" })).toBe("1 year");
    expect(formatAge({ age_years: null, age_source: null })).toBe("not in the files");
  });

  it("states earlier treatment", () => {
    expect([treatmentWords("none"), treatmentWords("yes"), treatmentWords("unknown")]).toEqual([
      "none reported",
      "yes",
      "not sure",
    ]);
  });

  it("states the disease as the uploader told it", () => {
    expect([diseaseWords("glioma"), diseaseWords("other"), diseaseWords("unknown")]).toEqual([
      "glioma, known or suspected",
      "another disease than a glioma",
      "not known",
    ]);
  });

  it("never prints null or None for software", () => {
    const rows = softwareRows({
      name: null,
      code_revision: null,
      code_modified: true,
      model: "neurovision",
      checkpoint_sha256: null,
      window_overlap: 0.5,
      registration_seed: null,
      brain_extraction: null,
      libraries: { torch: null },
    });
    expect(Object.fromEntries(rows)).toMatchObject({
      Software: "not recorded",
      Code: "changed since that revision",
      "Registration seed": "not recorded",
      torch: "not recorded",
    });
    expect(rows.flat().join(" ")).not.toMatch(/null|None|undefined/);
  });
});
