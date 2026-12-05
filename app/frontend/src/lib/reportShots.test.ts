// Tests for the report page's shot script. Pure logic: a small report fixture
// shaped like a real one (left-sided tumour, caudate epicentre) is run through
// the real interpretReport and then through shotsForReport.
import { describe, expect, it } from "vitest";
import type { AtlasStructureRow, ReportResponse } from "../api";
import { MAX_ATLAS_STRUCTURES } from "./atlasSelection";
import { interpretReport } from "./reportInterpretation";
import {
  COMPOSITION_STEP,
  dominantSide,
  reportStructureSelection,
  shotsForReport,
  structureView,
  tumourView,
  viewNote,
  visibleClasses,
  type ChapterShot,
} from "./reportShots";
import { viewAngles, type TwinShot } from "./twinShots";

function structureRow(structure: string, frac: number) {
  return {
    region: "WT",
    structure,
    laterality: structure.endsWith("_R") ? "R" : "L",
    lobe: "deep",
    eloquence: "eloquent",
    matched_term: null,
    n_voxels: 100,
    volume_mm3: 100,
    frac_of_tumour: 0.03,
    frac_of_structure: frac,
  };
}

function makeReport(side: "left" | "right" | null = "left", withInvolvement = true): ReportResponse {
  return {
    report_version: 1,
    case_id: "CASE_1",
    generated_utc: "2026-08-19T04:58:27+00:00",
    disclaimer: "Research only.",
    not_claimed: [["WHO grade", "Needs histology."]],
    burden: {
      volumes: { vol_NCR_mm3: 20000, vol_ED_mm3: 80000, vol_ET_mm3: 40000, vol_TC_mm3: 60000, vol_WT_mm3: 140000 },
      fractions: {
        frac_enhancing_of_wt: 0.28,
        frac_necrotic_of_wt: 0.14,
        frac_edema_of_wt: 0.58,
        frac_enhancing_of_tc: 0.66,
        frac_necrotic_of_tc: 0.34,
        ratio_edema_to_core: 1.3,
      },
      shape: { sphericity_WT: 0.6, sphericity_TC: 0.7, sphericity_ET: 0.3, surface_area_WT_mm2: 20000 },
      multifocality: { n_components_WT: 1, largest_component_frac_WT: 1 },
      laterality: { dominant_side_WT: side, frac_left_WT: 0.9, frac_contralateral_WT: 0.1 },
      centroid: {},
      other: {},
    },
    anatomy: {
      atlas: { name: "tzo116plus", version: "2.0" },
      caveat: "Healthy-brain atlas.",
      coverage_line: "",
      region: "WT",
      structures: [structureRow("Caudate_L", 0.89), structureRow("Putamen_L", 0.77), structureRow("Mystery_L", 0.5)],
      n_structures_involved: 30,
      frac_unlabelled: 0.2,
    },
    ...(withInvolvement
      ? {
          involvement: {
            caveat: "c",
            not_vasari: "n",
            lower_bound_notes: [],
            groups: { ventricle_overlap_mm3: 4400, ventricle_contact: true, ventricle_frac_of_group: 0.2 },
            tissue: { cortical_frac_of_tumour: 0.4, white_matter_frac_of_tumour: 0.5, csf_frac_of_tumour: 0.1 },
            epicentre: {
              epicentre_structure: "Caudate_L",
              epicentre_distance_mm: 3.5,
              epicentre_side: "left",
              epicentre_lobe: "deep",
            },
            other: {},
          },
        }
      : {}),
    eloquence: {
      classification: "Sawaya",
      citation: "c",
      evidence: "e",
      source_owns_claim: "s",
      involved: [
        { structure: "Caudate_L", laterality: "L", frac_of_tumour: 0.03, frac_of_structure: 0.89 },
        { structure: "Caudate_R", laterality: "R", frac_of_tumour: 0.001, frac_of_structure: 0.02 },
      ],
      distance_mm: 0,
      near_eloquent_threshold_mm: 5,
      near_eloquent: true,
      coverage_gaps: [],
    },
    provenance: {
      atlas_name: "tzo116plus",
      atlas_version: "2.0",
      atlas_source: "x",
      atlas_licence: "x",
      knowledge_versions: {},
      segmentation_source: "prediction",
      segmentation_dir: null,
      code_revision: null,
      generated_utc: "2026-08-19T04:58:27+00:00",
    },
  };
}

function row(index: number, name: string, laterality: string): AtlasStructureRow {
  return { index, name, laterality, lobe: "deep", eloquence: "eloquent", matched_term: null };
}
const TABLE: AtlasStructureRow[] = [
  row(71, "Caudate_L", "L"),
  row(72, "Caudate_R", "R"),
  row(73, "Putamen_L", "L"),
  row(117, "LateralVentricle_L", "L"),
  row(118, "LateralVentricle_R", "R"),
  row(121, "CorpusCallosum", "midline"),
];

function script(report = makeReport()): ChapterShot[] {
  return shotsForReport(report, interpretReport(report), TABLE);
}
const chapter = (shots: ChapterShot[], id: string): ChapterShot => {
  const c = shots.find((s) => s.sectionId === id);
  if (!c) throw new Error(`no chapter ${id}`);
  return c;
};

describe("sides", () => {
  it("reads the dominant side from the report", () => {
    expect(dominantSide(makeReport("left"))).toBe("left");
    expect(dominantSide(makeReport("right"))).toBe("right");
    expect(dominantSide(makeReport(null))).toBeNull();
  });
  it("aims the overview at the tumour's side", () => {
    expect(chapter(script(makeReport("left")), "overview").shot.view).toBe("oblique-left");
    expect(chapter(script(makeReport("right")), "overview").shot.view).toBe("oblique-right");
    expect(chapter(script(makeReport(null)), "overview").shot.view).toEqual({ azimuthDeg: 0, elevationDeg: 18 });
  });
  it("views a structure from its own side", () => {
    expect(viewAngles(structureView("L", null)).azimuthDeg).toBeGreaterThan(0);
    expect(viewAngles(structureView("R", null)).azimuthDeg).toBeLessThan(0);
    expect(structureView("midline", "right")).toBe(tumourView("right"));
  });
});

describe("structure selection", () => {
  it("puts the report's top regions first, then epicentre, ventricles and eloquent regions, deduplicated", () => {
    const sel = reportStructureSelection(makeReport(), TABLE);
    expect(sel.slice(0, 2)).toEqual([71, 73]); // Caudate_L, Putamen_L; Mystery_L is not in the table
    expect(sel).toContain(117);
    expect(sel).toContain(118);
    expect(sel).toContain(72); // Caudate_R, from the eloquence list
    expect(new Set(sel).size).toBe(sel.length);
    expect(sel.length).toBeLessThanOrEqual(MAX_ATLAS_STRUCTURES);
  });
  it("leaves out the ventricles when the report has no involvement block", () => {
    expect(reportStructureSelection(makeReport("left", false), TABLE)).not.toContain(117);
  });
  it("is empty without an atlas table", () => {
    expect(reportStructureSelection(makeReport(), null)).toEqual([]);
  });
});

describe("shotsForReport", () => {
  const shots = script();

  it("makes one chapter per section, plus pathology and technical", () => {
    const ids = shots.map((s) => s.sectionId);
    expect(ids).toEqual([
      "overview",
      "size",
      "composition",
      "location",
      "regions",
      "shape",
      "connectivity",
      "surroundings",
      "eloquence",
      "limits",
      "pathology",
      "technical",
    ]);
  });

  it("drops the surroundings chapter when the report has no involvement block", () => {
    expect(script(makeReport("left", false)).map((s) => s.sectionId)).not.toContain("surroundings");
  });

  it("gives every shot (chapters and steps) a unique id", () => {
    const ids = shots.flatMap((c) => [c.shot.id, ...(c.steps ?? []).map((s) => s.shot.id)]);
    expect(new Set(ids).size).toBe(ids.length);
  });

  it("overview: a long fly-in from far, toward the tumour's side; no other shot flies in", () => {
    const fly = chapter(shots, "overview").shot.flyIn;
    expect(fly).toBeDefined();
    expect(fly?.distanceScale).toBeGreaterThanOrEqual(2);
    expect(fly?.durationS).toBeGreaterThanOrEqual(1.6);
    expect(fly?.durationS).toBeLessThanOrEqual(2.4);
    // A left-sided tumour (view azimuth +) is approached from the front side, so the sweep ends on the left.
    expect(fly?.swingDeg).toBeLessThan(0);
    expect(chapter(script(makeReport("right")), "overview").shot.flyIn?.swingDeg).toBeGreaterThan(0);
    const others = shots
      .flatMap((c) => [c, ...(c.steps ?? []).map((s) => ({ ...c, shot: s.shot }))])
      .filter((c) => c.sectionId !== "overview");
    for (const c of others) expect(c.shot.flyIn).toBeUndefined();
  });

  it("overview: brain at ~0.25, turntable, no atlas shells", () => {
    const { shot } = chapter(shots, "overview");
    expect(shot.brainOpacity).toBeCloseTo(0.25);
    expect(shot.autoRotate).toBe(true);
    expect(shot.visibleStructures).toEqual([]);
  });

  it("size: one step per volume row, in row order, peeling the right class", () => {
    const steps = chapter(shots, "size").steps ?? [];
    expect(steps.map((s) => s.match)).toEqual([
      "Whole tumour",
      "Tumour core",
      "Enhancing tumour",
      "Necrotic core",
      "Oedema",
    ]);
    const [wt, tc, et, ncr, ed] = steps.map((s) => s.shot);
    expect(wt.classOpacity).toEqual({});
    expect(tc.classOpacity?.oedema).toBeLessThanOrEqual(0.1);
    expect(tc.classOpacity?.enhancing).toBeUndefined();
    expect(et.classOpacity?.oedema).toBeLessThan(0.2);
    expect(visibleClasses(et)).toEqual(["enhancing"]);
    expect(visibleClasses(ncr)).toEqual(["necrotic"]);
    expect(visibleClasses(ed)).toEqual(["oedema"]);
    expect(visibleClasses(tc)).toEqual(["enhancing", "necrotic"]);
  });

  it("size captions carry the report's own formatted values", () => {
    const steps = chapter(shots, "size").steps ?? [];
    expect(steps[0].caption).toBe("Highlighted: whole tumour · 140.0 mL");
    expect(steps[1].caption).toBe("Highlighted: tumour core · 60.0 mL");
  });

  it("composition: five segments, each isolating its class, with the percentage from the report", () => {
    const steps = chapter(shots, "composition").steps ?? [];
    expect(steps.map((s) => s.id)).toEqual(Object.values(COMPOSITION_STEP));
    expect(visibleClasses(steps[0].shot)).toEqual(["oedema"]);
    expect(steps[0].caption).toContain("58.0%");
    expect(visibleClasses(steps[2].shot)).toEqual(["necrotic"]);
    expect(visibleClasses(steps[3].shot)).toEqual(["enhancing"]);
    expect(steps[4].caption).toContain("34.0%");
  });

  it("location: an oblique view from the epicentre structure's own side (the patient's left), structure lit", () => {
    const c = chapter(shots, "location");
    // +azimuth is the patient's LEFT (twinShots.ts); Caudate_L is a left structure.
    expect(viewAngles(c.shot.view).azimuthDeg).toBeGreaterThan(0);
    expect(viewAngles(c.shot.view).azimuthDeg).toBeLessThan(90); // oblique, not a pure side view
    expect(c.shot.view).not.toBe("front");
    expect(c.shot.midline).toBeUndefined(); // the front view that showed the midline is given up
    expect(c.shot.highlightStructure).toBe(71);
    expect(c.shot.visibleStructures).toEqual([71]);
    expect(c.caption).toContain("caudate nucleus");
    expect(c.caption).toContain("Distance from epicentre to that structure: 3.5 mm");
  });

  it("location: the tumour is faded and the shell light so nothing hides the structure", () => {
    const { shot } = chapter(shots, "location");
    expect(visibleClasses(shot)).toEqual([]);
    for (const v of Object.values(shot.classOpacity ?? {})) expect(v).toBeLessThanOrEqual(0.15);
    expect(shot.brainOpacity ?? 1).toBeLessThanOrEqual(0.15);
    expect(shot.zoom ?? 1).toBeLessThanOrEqual(1);
  });

  it("location: a right-sided epicentre is viewed from the patient's right, even if the tumour is on the left", () => {
    const report = makeReport("left");
    if (report.involvement) report.involvement.epicentre.epicentre_structure = "Caudate_R";
    const c = chapter(script(report), "location");
    expect(viewAngles(c.shot.view).azimuthDeg).toBeLessThan(0);
    expect(c.shot.highlightStructure).toBe(72);
  });

  it("location: a midline epicentre falls back to the tumour's side", () => {
    const report = makeReport("right");
    if (report.involvement) report.involvement.epicentre.epicentre_structure = "CorpusCallosum";
    const c = chapter(script(report), "location");
    expect(c.shot.view).toBe(tumourView("right"));
  });

  it("location without an epicentre shows the tumour from its side and names no structure", () => {
    const report = makeReport("left", false);
    const c = chapter(script(report), "location");
    expect(c.shot.highlightStructure).toBeNull();
    expect(c.shot.view).toBe(tumourView("left"));
    expect(c.shot.midline).toBeUndefined();
  });

  it("regions: one step per top structure the page meshes, each viewed from its own side", () => {
    const steps = chapter(shots, "regions").steps ?? [];
    expect(steps.map((s) => s.match)).toEqual(["left caudate nucleus", "left putamen"]);
    for (const s of steps) {
      expect(viewAngles(s.shot.view).azimuthDeg).toBeGreaterThan(0); // patient's left
      expect(s.shot.visibleStructures).toEqual([s.shot.highlightStructure]);
    }
    expect(steps[0].caption).toBe("Highlighted: left caudate nucleus · 89.0% of it is inside the tumour");
  });

  it("every structure-focused shot keeps the tumour faded to 0.3 and the zoom at or below 1 (occlusion rule)", () => {
    const focused: TwinShot[] = shots
      .flatMap((c) => (c.steps ?? []).map((s) => s.shot))
      .filter((s) => typeof s.focus === "object" && "structure" in s.focus);
    expect(focused.length).toBeGreaterThan(0);
    for (const s of focused) {
      expect(s.zoom ?? 1).toBeLessThanOrEqual(1);
      for (const cls of ["necrotic", "oedema", "enhancing"] as const) {
        expect(s.classOpacity?.[cls]).toBeLessThanOrEqual(0.3);
      }
    }
  });

  it("a right-sided structure is viewed from the right", () => {
    const steps = chapter(shots, "eloquence").steps ?? [];
    const right = steps.find((s) => s.match === "right caudate nucleus");
    expect(right).toBeDefined();
    expect(viewAngles(right!.shot.view).azimuthDeg).toBeLessThan(0);
  });

  it("eloquence uses the regions chapter's wording for a share it already words", () => {
    const steps = chapter(shots, "eloquence").steps ?? [];
    expect(steps[0].caption).toBe("Highlighted: left caudate nucleus · 89.0% of it is inside the tumour");
    // Caudate_R is not in the regions list, so only the bare figure exists.
    expect(steps[1].caption).toBe("Highlighted: right caudate nucleus · 2.0%");
  });

  it("shape is the tumour alone, closer, turning; connectivity is the tumour alone from above", () => {
    const shape = chapter(shots, "shape").shot;
    expect(shape.brainOpacity).toBeLessThanOrEqual(0.05);
    expect(shape.zoom).toBeGreaterThan(1);
    expect(shape.autoRotate).toBe(true);
    expect(chapter(shots, "connectivity").shot.view).toBe("top");
  });

  it("surroundings shows the lateral ventricles and nothing else", () => {
    const c = chapter(shots, "surroundings");
    expect(c.shot.visibleStructures).toEqual([117, 118]);
    expect(c.caption).toContain("Ventricle overlap: 4.4 mL");
  });

  it("limits is a calm wide shot, the brain more present than elsewhere", () => {
    const { shot } = chapter(shots, "limits");
    expect(shot.brainOpacity).toBeCloseTo(0.3);
    expect(shot.autoRotate).toBeUndefined();
    expect(shot.zoom ?? 1).toBeLessThan(1);
  });

  it("makes no steps for structures the atlas table does not know", () => {
    const none = shotsForReport(makeReport(), interpretReport(makeReport()), null);
    expect(chapter(none, "regions").steps).toEqual([]);
    expect(chapter(none, "location").shot.highlightStructure).toBeNull();
  });
});

describe("viewNote", () => {
  const note = (view: TwinShot["view"]) => viewNote({ id: "x", view, focus: "brain" });
  it("says the patient's left is on the right of a front view", () => {
    expect(note("front")).toBe("Seen from the front: the patient's left is on the right of the picture.");
  });
  it("reverses it from behind", () => {
    expect(note("back")).toBe("Seen from the back: the patient's left is on the left of the picture.");
  });
  it("puts the patient's front to the left of a left-side view and to the right of a right-side view", () => {
    expect(note("left")).toBe("Seen from the patient's left side: the patient's front is on the left of the picture.");
    expect(note("right")).toBe(
      "Seen from the patient's right side: the patient's front is on the right of the picture.",
    );
  });
  it("from above with the front at the top, the patient's left is on the left", () => {
    expect(note("top")).toBe("Seen from above: the patient's left is on the left of the picture.");
  });
  it("keeps the front-left oblique on the same side as the front view", () => {
    expect(note("oblique-left")).toContain("left is on the right");
  });
  it("is silent while the camera is turning", () => {
    expect(viewNote({ id: "x", view: "front", focus: "brain", autoRotate: true })).toBeNull();
  });
});
