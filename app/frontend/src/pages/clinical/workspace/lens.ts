// The "lens" model of the finished-study screen.
//
// The old toolbar had six heat buttons ("Band (WT)", "Grad-CAM (TC)" ...).
// A reader thinks in four questions instead - what did the model draw, how
// sure was it, how far off might it be, what did it look at - so the UI
// offers those four lenses, plus a region choice (whole tumour / tumour core)
// for the two lenses that exist per region. `heatOverlayFor` folds the pair
// back into the single `HeatOverlay` value the data layer already understands,
// so buffer selection and the twin's layer logic are untouched.

import type { ConformalMeta } from "../../../api";
import { isSecondModel } from "../../../lib/afterTreatment";

export type Lens = "anatomy" | "uncertainty" | "bound" | "explain";
export type Region = "WT" | "TC";
export type HeatOverlay = "none" | "entropy" | "band_wt" | "band_tc" | "gradcam_wt" | "gradcam_tc";

export const LENSES: { value: Lens; label: string }[] = [
  { value: "anatomy", label: "Anatomy" },
  { value: "uncertainty", label: "Uncertainty" },
  // "Miss bound", not "Error bound": it limits missed tumour only (the card says it in full).
  { value: "bound", label: "Miss bound" },
  { value: "explain", label: "Explanation" },
];

/**
 * The lenses that exist for this job's model. The model for scans after treatment has no miss bound and no
 * explanation map, so those two are left out rather than greyed with a reason that would be wrong.
 */
export function lensesFor(model: string | undefined): typeof LENSES {
  return isSecondModel(model) ? LENSES.filter((l) => l.value === "anatomy" || l.value === "uncertainty") : LENSES;
}

export const REGION_LABEL: Record<Region, string> = { WT: "Whole tumour", TC: "Tumour core" };

/** Which buffers actually arrived for this job. */
export interface LensAvailability {
  uncertainty: boolean;
  bound: Record<Region, boolean>;
  explain: Record<Region, boolean>;
}

export function heatOverlayFor(lens: Lens, region: Region): HeatOverlay {
  if (lens === "uncertainty") return "entropy";
  if (lens === "bound") return region === "WT" ? "band_wt" : "band_tc";
  if (lens === "explain") return region === "WT" ? "gradcam_wt" : "gradcam_tc";
  return "none";
}

/** True for the two lenses that exist per region. */
export function lensHasRegions(lens: Lens): boolean {
  return lens === "bound" || lens === "explain";
}

/** Whether a region's buffer exists for a lens (always true for region-less lenses). */
export function regionAvailable(lens: Lens, region: Region, a: LensAvailability): boolean {
  if (lens === "bound") return a.bound[region];
  if (lens === "explain") return a.explain[region];
  return true;
}

/**
 * The region actually shown: the wanted one when its buffer exists, else the
 * other one. Derived on every render so a missing buffer never leaves the UI
 * pointing at a region with nothing to draw.
 */
export function effectiveRegion(lens: Lens, wanted: Region, a: LensAvailability): Region {
  if (regionAvailable(lens, wanted, a)) return wanted;
  const other: Region = wanted === "WT" ? "TC" : "WT";
  return regionAvailable(lens, other, a) ? other : wanted;
}

/** Null when the lens can be used; otherwise why not, in plain words (used as the disabled tooltip). */
export function lensDisabledReason(lens: Lens, a: LensAvailability): string | null {
  if (lens === "uncertainty")
    return a.uncertainty ? null : "Not available: this study has no saved logits to measure uncertainty from.";
  if (lens === "bound")
    return a.bound.WT || a.bound.TC ? null : "Not available: no fitted conformal threshold for this study.";
  if (lens === "explain")
    return a.explain.WT || a.explain.TC ? null : "Not available: no explanation map was produced for this study.";
  return null;
}

/** "10" for 0.1, "12.5" for 0.125: no trailing zeros. */
export function alphaPercent(alpha: number): string {
  return String(Number((alpha * 100).toFixed(1)));
}

export interface LensCopy {
  /** What the picture shows. */
  lead: string;
  /** What it does not show; null when there is nothing to caution. */
  caveat: string | null;
}

/**
 * Plain-language explainer under the lens switcher.
 *
 * The error-bound wording follows the buffer's own `X-Conformal-Side` (see
 * lessons.md: the band was once labelled for the wrong side for three weeks)
 * and always says "averaged over scans like the training data": it is an
 * average-case, in-distribution bound, never a per-patient guarantee.
 */
export function lensCopy(lens: Lens, conformal: ConformalMeta | null, model?: string): LensCopy {
  if (isSecondModel(model)) {
    // Neither "a single pass" (this model averages over mirrored copies) nor "nothing drawn on top" (the cavity is).
    if (lens === "uncertainty")
      return { ...lensCopy("uncertainty", null), lead: "Brighter voxels are where the model was least sure." };
    if (lens === "anatomy")
      return {
        ...lensCopy("anatomy", null),
        lead: "The model's predicted tumour in class colours. Any resection cavity is drawn in neutral grey.",
      };
  }
  if (lens === "uncertainty") {
    return {
      lead: "Brighter voxels are where the model was least sure, measured from a single pass.",
      caveat: "It points to places worth a second look; it is not a probability that the mask is wrong.",
    };
  }
  if (lens === "explain") {
    return {
      lead: "Where the network looked when it drew the selected region (Seg-Grad-CAM). Brighter means more evidence for it.",
      caveat: "It shows what the model relied on, not whether the mask is right.",
    };
  }
  if (lens === "bound") {
    const side = conformal?.side ?? null;
    const lead =
      side === "restrictive"
        ? "Pale voxels are in both the mask and the calibrated set; orange voxels are in the mask only, outside that set."
        : side === "permissive"
          ? "Pale voxels are inside the mask; orange voxels are a margin the calibrated set adds beyond it."
          : "Pale voxels are in both masks and orange voxels in only one; the server did not say which side this band sits on.";
    const miss =
      conformal?.alpha != null
        ? `mask and band together miss at most ${alphaPercent(conformal.alpha)}% of tumour voxels`
        : "mask and band together stay within the calibrated miss rate (not reported by the server)";
    return {
      lead,
      caveat: `Averaged over scans like the training data, ${miss}. It is not a guarantee for this patient.`,
    };
  }
  return {
    lead: "The model's predicted tumour in class colours, with nothing drawn on top.",
    caveat: "Pick another lens to see how sure the model was.",
  };
}
