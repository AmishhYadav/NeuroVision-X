// The script of the report page's scroll-linked 3D twin: for every chapter
// (and for the rows inside a chapter) which TwinShot the brain should be
// showing, plus the plain-words caption that says what is lit.
//
// Pure: no React, no three.js, no fetch - runs and is tested under plain Node
// (reportShots.test.ts). The camera maths lives in twinShots.ts; this file only
// DECIDES where to look, from the report's own data.
//
// Two rules this file keeps:
//  1. Every sentence and number in a caption is an already-formatted fact from
//     interpretReport (or a name from humanStructureName). Nothing is worded
//     or computed here.
//  2. Sides come from the report (burden.laterality, the atlas table's own
//     laterality field) and from the unit-tested twinShots views, never from
//     the scene's raw X sign (scene +X is the patient's LEFT; the scene's
//     hemisphere groups are named for the patient since 2026-12-05).
import type { AtlasStructureRow, ReportResponse } from "../api";
import type { ClassName } from "../workers/twinMesh.worker";
import { selectStructures, structureIndexForName } from "./atlasSelection";
import { burdenLabel } from "./report";
import {
  humanStructureName,
  type InterpretedFact,
  type InterpretedReport,
  type InterpretedSection,
} from "./reportInterpretation";
import { twinAxes, viewAngles, viewDirection, type TwinShot, type TwinView, type Vec3 } from "./twinShots";

// --------------------------------------------------------------------- //
// Types
// --------------------------------------------------------------------- //

/** A shot tied to one row/segment inside a chapter (a size row, a region row, a composition segment). */
export interface ReportStep {
  /** Unique across the page. Rows carry it as data-step-id. */
  id: string;
  /** What the row is called in its chapter ("Tumour core", "left caudate nucleus"): how the page finds the row. */
  match: string;
  shot: TwinShot;
  /** "Highlighted: left caudate nucleus · 89.4% of it is inside the tumour" */
  caption: string;
}

export interface ChapterShot {
  /** An InterpretedSection id, or "pathology" / "technical" (the two chapters the interpreter does not make). */
  sectionId: string;
  shot: TwinShot;
  caption: string;
  steps?: ReportStep[];
}

/** Stable ids for the composition chapter's five segments (shared with ReportFacts). */
export const COMPOSITION_STEP = {
  wtOedema: "composition:wt-oedema",
  wtEnhancing: "composition:wt-enhancing",
  wtNecrotic: "composition:wt-necrotic",
  tcEnhancing: "composition:tc-enhancing",
  tcNecrotic: "composition:tc-necrotic",
} as const;

export const CLASS_NAME: Record<ClassName, string> = {
  necrotic: "Necrotic core",
  oedema: "Oedema",
  enhancing: "Enhancing tumour",
};

// --------------------------------------------------------------------- //
// Small helpers
// --------------------------------------------------------------------- //

type Side = "left" | "right" | null;

/** The side the whole tumour mostly lies on, from the report's own laterality block. */
export function dominantSide(report: ReportResponse): Side {
  const v = report.burden.laterality?.dominant_side_WT;
  return v === "left" || v === "right" ? v : null;
}

/** A three-quarter view from the tumour's side (a little above); from the front when the side is unknown. */
export function tumourView(side: Side): TwinView {
  if (side === "left") return "oblique-left";
  if (side === "right") return "oblique-right";
  return { azimuthDeg: 0, elevationDeg: 18 };
}

/**
 * The camera for a shot about ONE atlas structure: on the structure's own
 * side, a little forward and above. Viewed from the other side the tumour
 * (and the opposite hemisphere) sits between the camera and the structure
 * and fills the frame. A midline structure (or one with no laterality) falls
 * back to the tumour's side.
 */
export function structureView(laterality: string | null | undefined, side: Side): TwinView {
  if (laterality === "L") return { azimuthDeg: 65, elevationDeg: 12 };
  if (laterality === "R") return { azimuthDeg: -65, elevationDeg: 12 };
  return tumourView(side);
}

function lowerFirst(s: string): string {
  return s.charAt(0).toLowerCase() + s.slice(1);
}

function sectionOf(interpreted: InterpretedReport, id: InterpretedSection["id"]): InterpretedSection | undefined {
  return interpreted.sections.find((s) => s.id === id);
}

function factOf(section: InterpretedSection | undefined, label: string): InterpretedFact | undefined {
  return section?.facts.find((f) => f.label === label);
}

const highlighted = (what: string, detail?: string): string => `Highlighted: ${what}${detail ? ` · ${detail}` : ""}`;
const showing = (what: string, detail?: string): string => `Showing: ${what}${detail ? ` · ${detail}` : ""}`;

// --------------------------------------------------------------------- //
// Which atlas shells the page needs
// --------------------------------------------------------------------- //

/** The atlas index of the tumour's epicentre structure, if the report names one the table knows. */
function epicentreIndex(report: ReportResponse, table: AtlasStructureRow[] | null): number | null {
  const name = report.involvement?.epicentre?.epicentre_structure;
  return typeof name === "string" ? structureIndexForName(table, name) : null;
}

/** The lateral ventricles (both sides), only when the report has an involvement block at all. */
function ventricleIndices(report: ReportResponse, table: AtlasStructureRow[] | null): number[] {
  if (!report.involvement || !table) return [];
  return table.filter((r) => r.name.startsWith("LateralVentricle")).map((r) => r.index);
}

function eloquentIndices(report: ReportResponse, table: AtlasStructureRow[] | null): number[] {
  const out: number[] = [];
  for (const row of report.eloquence.involved) {
    const i = structureIndexForName(table, row.structure);
    if (i !== null) out.push(i);
  }
  return out;
}

/**
 * Which atlas structures to mesh for this page, in priority order, capped by
 * selectStructures (MAX_ATLAS_STRUCTURES): the report's top regions first, then
 * the epicentre, the lateral ventricles, and the involved eloquent regions.
 */
export function reportStructureSelection(report: ReportResponse, table: AtlasStructureRow[] | null): number[] {
  if (!table) return [];
  const epicentre = epicentreIndex(report, table);
  return selectStructures({
    report,
    table,
    extra: [
      ...(epicentre === null ? [] : [epicentre]),
      ...ventricleIndices(report, table),
      ...eloquentIndices(report, table),
    ],
  });
}

// --------------------------------------------------------------------- //
// Shot building blocks
// --------------------------------------------------------------------- //

const NO_SHELLS: number[] = [];

/**
 * Fade some tumour classes. Isolating a class by fading the others, rather
 * than making it glow (TwinShot.emphasisClass): the glow washes the Okabe-Ito
 * colour out toward yellow/white, and the legend must name the colour on screen.
 */
// A class that ENCLOSES the one being shown is hidden (0), never merely faded:
// oedema wraps the core and enhancing tissue wraps the necrotic centre, so a
// translucent outer layer tints what is inside it (orange seen through 10%
// teal rendered mustard-yellow, blue through orange near-white) and the twin
// stopped matching its own legend. Classes INSIDE the shown one may stay faded.
function peel(faded: Partial<Record<ClassName, number>>) {
  return { classOpacity: faded };
}

/** A tumour-focused shot with the brain nearly invisible: the base of the size / composition / shape chapters. */
function tumourShot(id: string, side: Side, extra: Partial<TwinShot> = {}): TwinShot {
  return {
    id,
    view: tumourView(side),
    focus: "tumour",
    zoom: 1,
    brainOpacity: 0.08,
    visibleStructures: NO_SHELLS,
    ...extra,
  };
}

/**
 * One atlas structure in focus. The occlusion rule from the twin's own test
 * screenshots: the camera sits on the structure's side, the tumour classes are
 * faded to 0.3 so they never fill the frame, and zoom stays <= 1.
 */
function structureShot(id: string, index: number, laterality: string | null | undefined, side: Side): TwinShot {
  return {
    id,
    view: structureView(laterality, side),
    focus: { structure: index },
    zoom: 0.7,
    brainOpacity: 0.06,
    classOpacity: { necrotic: 0.3, oedema: 0.3, enhancing: 0.3 },
    visibleStructures: [index],
    highlightStructure: index,
  };
}

function calmShot(id: string, side: Side): TwinShot {
  return {
    id,
    view: tumourView(side),
    focus: "brain",
    zoom: 0.9,
    brainOpacity: 0.3,
    classOpacity: { necrotic: 0.4, oedema: 0.4, enhancing: 0.4 },
    visibleStructures: NO_SHELLS,
  };
}

// --------------------------------------------------------------------- //
// Per-chapter steps
// --------------------------------------------------------------------- //

function sizeSteps(section: InterpretedSection, side: Side): ReportStep[] {
  // Row label -> how the tumour is peeled for that row.
  const rows: [string, string, Partial<TwinShot>][] = [
    ["vol_WT_mm3", "wt", peel({})],
    ["vol_TC_mm3", "tc", peel({ oedema: 0 })],
    ["vol_ET_mm3", "et", peel({ oedema: 0, necrotic: 0.12 })],
    ["vol_NCR_mm3", "ncr", peel({ oedema: 0, enhancing: 0 })],
    ["vol_ED_mm3", "ed", peel({ necrotic: 0.1, enhancing: 0.1 })],
  ];
  const steps: ReportStep[] = [];
  for (const [key, id, look] of rows) {
    const label = burdenLabel(key);
    const fact = factOf(section, label);
    if (!fact) continue;
    steps.push({
      id: `size:${id}`,
      match: label,
      shot: tumourShot(`size:${id}`, side, look),
      caption: highlighted(lowerFirst(label), fact.value),
    });
  }
  return steps;
}

/** The composition chapter looks at the tumour from a little above and to the side, so the layers read as layers. */
function compositionView(side: Side): TwinView {
  return { azimuthDeg: side === "right" ? -25 : 25, elevationDeg: 25 };
}

function compositionSteps(section: InterpretedSection, side: Side): ReportStep[] {
  const rows: [string, string, string, Partial<TwinShot>][] = [
    [
      COMPOSITION_STEP.wtOedema,
      "frac_edema_of_wt",
      "swelling (oedema), of the whole marked region",
      peel({ necrotic: 0.15, enhancing: 0.15 }),
    ],
    [
      COMPOSITION_STEP.wtEnhancing,
      "frac_enhancing_of_wt",
      "enhancing tissue, of the whole marked region",
      peel({ oedema: 0, necrotic: 0.15 }),
    ],
    [
      COMPOSITION_STEP.wtNecrotic,
      "frac_necrotic_of_wt",
      "necrotic tissue, of the whole marked region",
      peel({ oedema: 0, enhancing: 0 }),
    ],
    [
      COMPOSITION_STEP.tcEnhancing,
      "frac_enhancing_of_tc",
      "enhancing tissue, within the solid core",
      peel({ oedema: 0, necrotic: 0.15 }),
    ],
    [
      COMPOSITION_STEP.tcNecrotic,
      "frac_necrotic_of_tc",
      "necrotic tissue, within the solid core",
      peel({ oedema: 0, enhancing: 0 }),
    ],
  ];
  const steps: ReportStep[] = [];
  for (const [id, key, what, look] of rows) {
    const fact = factOf(section, burdenLabel(key));
    if (!fact) continue;
    steps.push({
      id,
      match: id,
      shot: tumourShot(id, side, { ...look, view: compositionView(side) }),
      caption: highlighted(what, fact.value),
    });
  }
  return steps;
}

/** One step per structure the table knows AND the page meshes, in the report's own order. */
function structureSteps(
  prefix: string,
  rows: { structure: string; laterality: string | null }[],
  table: AtlasStructureRow[],
  selected: ReadonlySet<number>,
  side: Side,
  detailFor: (structure: string) => string | undefined,
): ReportStep[] {
  const steps: ReportStep[] = [];
  for (const row of rows) {
    const index = structureIndexForName(table, row.structure);
    if (index === null || !selected.has(index)) continue;
    const name = humanStructureName(row.structure);
    const laterality = table.find((t) => t.index === index)?.laterality ?? row.laterality;
    steps.push({
      id: `${prefix}:${row.structure}`,
      match: name,
      shot: structureShot(`${prefix}:${row.structure}`, index, laterality, side),
      caption: highlighted(name, detailFor(row.structure)),
    });
  }
  return steps;
}

// --------------------------------------------------------------------- //
// The script
// --------------------------------------------------------------------- //

/**
 * One ChapterShot per interpreted section, plus "pathology" (a job's entered
 * pathology chapter) and "technical" (the raw-data chapter) so the page can
 * look the shot up by chapter id whatever it ends up rendering.
 */
export function shotsForReport(
  report: ReportResponse,
  interpreted: InterpretedReport,
  atlasTable: AtlasStructureRow[] | null,
): ChapterShot[] {
  const side = dominantSide(report);
  const selection = reportStructureSelection(report, atlasTable);
  const selected = new Set(selection);
  const table = atlasTable ?? [];
  const out: ChapterShot[] = [];

  const topIndices = report.anatomy.structures
    .map((r) => structureIndexForName(atlasTable, r.structure))
    .filter((i): i is number => i !== null && selected.has(i));

  for (const section of interpreted.sections) {
    switch (section.id) {
      case "overview":
        out.push({
          sectionId: "overview",
          shot: {
            id: "overview",
            view: tumourView(side),
            focus: "brain",
            zoom: 0.85,
            brainOpacity: 0.25,
            visibleStructures: NO_SHELLS,
            autoRotate: true,
            // The page's opening move: in from far away, starting nearer the front and sweeping
            // round to the tumour's side (-55 degrees of azimuth is toward the patient's right,
            // so the sweep ends on the left; a right-sided tumour mirrors it).
            flyIn: { distanceScale: 2.4, swingDeg: side === "right" ? 55 : -55, durationS: 2.2 },
          },
          caption: showing("the whole marked region, all three tissue classes"),
        });
        break;

      case "size":
        out.push({
          sectionId: "size",
          shot: tumourShot("size", side),
          caption: showing("the whole marked region", factOf(section, burdenLabel("vol_WT_mm3"))?.value),
          steps: sizeSteps(section, side),
        });
        break;

      case "composition":
        out.push({
          sectionId: "composition",
          shot: tumourShot("composition", side, { view: compositionView(side) }),
          caption: showing("the three tissue classes"),
          steps: compositionSteps(section, side),
        });
        break;

      case "location": {
        const epi = epicentreIndex(report, atlasTable);
        const epiName = report.involvement?.epicentre?.epicentre_structure;
        const lit = epi !== null && selected.has(epi);
        const share = section.facts.find((f) => f.label.startsWith("Share on the"));
        const distance = factOf(section, "Distance from epicentre to that structure");
        // The structure's hemisphere, from the atlas table first (the same field the regions steps use),
        // then from the report's own epicentre block.
        const epiSide =
          (epi !== null ? table.find((t) => t.index === epi)?.laterality : null) ??
          report.involvement?.epicentre?.epicentre_laterality;
        out.push({
          sectionId: "location",
          shot: {
            id: "location",
            // Oblique, from the epicentre structure's own side. A straight front view put the tumour
            // between the camera and a deep structure, which read as a dark blob; from its own side the
            // structure sits beside the tumour. This gives up the front view that showed the midline, so
            // the midline plane is not drawn (author's call, 2026-12-05). The oblique "tumour side" view
            // is the fallback when the structure is on the midline or the report names none.
            view: lit ? structureView(typeof epiSide === "string" ? epiSide : null, side) : tumourView(side),
            focus: "brain",
            zoom: 1,
            brainOpacity: 0.1,
            // The tumour classes stay faint so they never hide the structure (the occlusion rule).
            classOpacity: { necrotic: 0.12, oedema: 0.12, enhancing: 0.12 },
            visibleStructures: lit ? [epi] : NO_SHELLS,
            highlightStructure: lit ? epi : null,
          },
          caption:
            lit && typeof epiName === "string"
              ? highlighted(
                  `${humanStructureName(epiName)}, the epicentre structure`,
                  distance ? `${distance.label}: ${distance.value}` : undefined,
                )
              : showing("the whole marked region", share ? `${share.label}: ${share.value}` : undefined),
        });
        break;
      }

      case "regions": {
        const rowFacts = section.facts.slice(2);
        out.push({
          sectionId: "regions",
          shot: tumourShot("regions", side, {
            zoom: 0.9,
            classOpacity: { necrotic: 0.4, oedema: 0.4, enhancing: 0.4 },
            visibleStructures: topIndices,
          }),
          caption: showing("the regions the tumour covers most"),
          steps: structureSteps("regions", report.anatomy.structures, table, selected, side, (structure) => {
            const label = humanStructureName(structure);
            return rowFacts.find((f) => f.label === label)?.value;
          }),
        });
        break;
      }

      case "shape":
        out.push({
          sectionId: "shape",
          shot: tumourShot("shape", side, { zoom: 1.25, brainOpacity: 0.05, autoRotate: true }),
          caption: showing("the tumour on its own, turning slowly"),
        });
        break;

      case "connectivity":
        out.push({
          sectionId: "connectivity",
          shot: tumourShot("connectivity", side, { view: "top", zoom: 1.15, brainOpacity: 0.04 }),
          caption: showing("the tumour on its own, from above"),
        });
        break;

      case "surroundings": {
        const vents = ventricleIndices(report, atlasTable).filter((i) => selected.has(i));
        const overlap = factOf(section, "Ventricle overlap");
        out.push({
          sectionId: "surroundings",
          shot: {
            id: "surroundings",
            view: { azimuthDeg: 180, elevationDeg: 70 },
            focus: "brain",
            zoom: 1.2,
            brainOpacity: 0.1,
            classOpacity: { necrotic: 0.45, oedema: 0.45, enhancing: 0.45 },
            visibleStructures: vents,
          },
          caption: highlighted("the lateral ventricles", overlap ? `${overlap.label}: ${overlap.value}` : undefined),
        });
        break;
      }

      case "eloquence": {
        const involved = eloquentIndices(report, atlasTable).filter((i) => selected.has(i));
        const regionFacts = sectionOf(interpreted, "regions")?.facts ?? [];
        out.push({
          sectionId: "eloquence",
          shot: tumourShot("eloquence", side, {
            zoom: 0.9,
            classOpacity: { necrotic: 0.3, oedema: 0.3, enhancing: 0.3 },
            visibleStructures: involved,
          }),
          caption: showing("the regions the report lists as eloquent and the tumour overlaps"),
          steps: structureSteps("eloquence", report.eloquence.involved, table, selected, side, (structure) => {
            const label = humanStructureName(structure);
            // The regions chapter words this same share; the eloquence ledger shows only the bare figure.
            return (regionFacts.find((f) => f.label === label) ?? factOf(section, label))?.value;
          }),
        });
        break;
      }

      case "limits":
        out.push({
          sectionId: "limits",
          shot: calmShot("limits", side),
          caption: showing("the whole brain and the tumour"),
        });
        break;
    }
  }

  out.push({
    sectionId: "pathology",
    shot: calmShot("pathology", side),
    caption: showing("the whole brain and the tumour"),
  });
  out.push({
    sectionId: "technical",
    shot: calmShot("technical", side),
    caption: showing("the whole brain and the tumour"),
  });
  return out;
}

// --------------------------------------------------------------------- //
// What the HUD says about a shot
// --------------------------------------------------------------------- //

/** Tumour classes a shot leaves clearly visible (for the legend). */
export function visibleClasses(shot: TwinShot): ClassName[] {
  const all: ClassName[] = ["enhancing", "necrotic", "oedema"];
  return all.filter((c) => (shot.classOpacity?.[c] ?? 1) >= 0.3);
}

function cross(a: Vec3, b: Vec3): Vec3 {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}
function dot(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
function unit(a: Vec3): Vec3 {
  const len = Math.hypot(a[0], a[1], a[2]) || 1;
  return [a[0] / len, a[1] / len, a[2] / len];
}

/** Which way the camera is standing, in words, from its azimuth/elevation. */
function standingPoint(azimuthDeg: number, elevationDeg: number): string {
  if (elevationDeg >= 60) return "above";
  if (elevationDeg <= -60) return "below";
  const az = ((azimuthDeg % 360) + 360) % 360;
  const names = [
    "the front",
    "the front left",
    "the patient's left side",
    "the back left",
    "the back",
    "the back right",
    "the patient's right side",
    "the front right",
  ];
  return names[Math.round(az / 45) % 8];
}

/**
 * One line that says which way round the picture is, e.g. "Seen from the
 * front: the patient's left is on the right of the picture." Looking at a
 * head from the front puts the patient's left on YOUR right, the classic
 * left/right trap, so every still view says it. Derived from the real
 * twinAxes() and the camera maths (camera up = scene vertical), not typed
 * in. null while the camera is turning (the answer keeps changing).
 */
export function viewNote(shot: TwinShot): string | null {
  if (shot.autoRotate) return null;
  const axes = twinAxes();
  const { azimuthDeg, elevationDeg } = viewAngles(shot.view);
  // Straight above/below the screen "right" is undefined; the camera rig stays ~5 degrees off the pole.
  const el = Math.max(-80, Math.min(80, elevationDeg));
  const dir = viewDirection({ azimuthDeg, elevationDeg: el }, axes);
  const forward: Vec3 = [-dir[0], -dir[1], -dir[2]];
  const right = unit(cross(forward, axes.superior));
  const left = dot(right, axes.left);
  const front = dot(right, axes.anterior);
  const from = `Seen from ${standingPoint(azimuthDeg, elevationDeg)}`;
  if (Math.abs(left) >= 0.5)
    return `${from}: the patient's left is on the ${left > 0 ? "right" : "left"} of the picture.`;
  if (Math.abs(front) >= 0.5)
    return `${from}: the patient's front is on the ${front > 0 ? "right" : "left"} of the picture.`;
  return `${from}.`;
}
