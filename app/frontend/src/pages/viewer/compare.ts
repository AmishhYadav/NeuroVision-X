// What the viewer's two "what am I looking at" controls mean, as plain data
// and pure functions so the rules (which options a case allows, what the
// explainer says) are testable without rendering anything.
//
// Compare picks which mask is drawn on the scan: the model's, the ground
// truth, or only where they differ. Lens adds the model's predictive entropy
// on top. These are the same switches the old toolbar had (Prediction /
// Truth / Disagreement, and "Predictive entropy"), regrouped.

import type { OverlayMode } from "../../lib/render";

export type Compare = OverlayMode;
export type Lens = "anatomy" | "uncertainty";

export const COMPARE_OPTIONS: { value: Compare; label: string }[] = [
  { value: "prediction", label: "Prediction" },
  { value: "truth", label: "Truth" },
  { value: "disagreement", label: "Disagreement" },
];

export const LENS_OPTIONS: { value: Lens; label: string }[] = [
  { value: "anatomy", label: "Anatomy" },
  { value: "uncertainty", label: "Uncertainty" },
];

/** Why a Compare option cannot be chosen for this case, or null if it can. */
export function compareDisabledReason(
  option: Compare,
  hasLabel: boolean,
  hasPrediction: boolean,
): string | null {
  // Prediction needs a saved prediction; Truth needs a label; Disagreement
  // compares the two, so it needs both.
  if (option !== "truth" && !hasPrediction) return "No saved prediction for this case.";
  if (option !== "prediction" && !hasLabel) return "No ground-truth label for this case.";
  return null;
}

/**
 * The Compare value to actually use: the wanted one if this case allows it,
 * otherwise the first allowed fallback (Prediction, then Truth). Derived at
 * render time so there is no effect that "repairs" state after a case change.
 */
export function resolveCompare(wanted: Compare, hasLabel: boolean, hasPrediction: boolean): Compare {
  if (compareDisabledReason(wanted, hasLabel, hasPrediction) === null) return wanted;
  if (compareDisabledReason("prediction", hasLabel, hasPrediction) === null) return "prediction";
  if (compareDisabledReason("truth", hasLabel, hasPrediction) === null) return "truth";
  return wanted;
}

export function lensDisabledReason(lens: Lens, hasLogits: boolean): string | null {
  return lens === "uncertainty" && !hasLogits ? "No saved logits for this case." : null;
}

/** Whether the ground-truth outline can be drawn (only over the model's mask, and only with a label). */
export function outlineAvailable(compare: Compare, hasLabel: boolean): boolean {
  return hasLabel && compare === "prediction";
}

export interface ExplainerCopy {
  /** The sentence that matters. */
  lead: string;
  /** A second, quieter sentence. */
  caveat?: string;
}

/** The one or two sentences under the controls. Colours named here are the ones the scan uses (see lib/colors.ts). */
export function explainerCopy(compare: Compare, lens: Lens): ExplainerCopy {
  const base: Record<Compare, ExplainerCopy> = {
    prediction: {
      lead: "What the model drew, in class colours.",
      caveat: "Turn on the outline to see the edge of the ground-truth tumour against it.",
    },
    truth: {
      lead: "The ground-truth label for this case, in the same class colours.",
    },
    disagreement: {
      lead: "Only where prediction and truth differ, whatever the class. Where they agree nothing is drawn.",
    },
  };
  const copy = base[compare];
  if (lens === "uncertainty") {
    return {
      lead: copy.lead,
      caveat: `${copy.caveat ? `${copy.caveat} ` : ""}Predictive entropy is drawn over the scan: brighter where the model was less sure.`,
    };
  }
  return copy;
}
