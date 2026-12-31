// The cavity rows of the workspace and the report, read off the rendered markup
// (no DOM in this test runner). The state itself is covered by lib/afterTreatment.test.ts.

import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { ClinicalRegionVolume } from "../../api";
import { CavityRow } from "../report/ClinicalVolumeFacts";
import { CavityVolume } from "./VolumesWithRange";

const empty: ClinicalRegionVolume = { mm3: 0, range_mm3: null };

const report = (cavity_mm3: number | null) =>
  renderToStaticMarkup(
    React.createElement(CavityRow, {
      volumes: { regions: { WT: empty, TC: empty, ET: empty }, range: null, no_range_reason: null, cavity_mm3 },
    }),
  );

describe("cavity rows", () => {
  it("gives the cavity its own labelled volume", () => {
    const html = renderToStaticMarkup(React.createElement(CavityVolume, { cavity: { kind: "volume", mm3: 9203 } }));
    for (const markup of [html, report(9203)]) {
      expect(markup).toContain("Resection cavity (not tumour)");
      expect(markup).toContain("9.2 mL");
    }
  });

  it("says none was found, without a volume", () => {
    const html = renderToStaticMarkup(React.createElement(CavityVolume, { cavity: { kind: "none" } }));
    for (const markup of [html, report(0)]) {
      expect(markup).toContain("No resection cavity found.");
      expect(markup).not.toContain("mL");
    }
  });

  it("draws nothing when the cavity was not measured", () => {
    expect(renderToStaticMarkup(React.createElement(CavityVolume, { cavity: null }))).toBe("");
    expect(report(null)).toBe("");
  });
});
