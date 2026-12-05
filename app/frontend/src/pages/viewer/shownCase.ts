import type { Plane } from "../../api";
import type { CaseDataState } from "../../hooks/useCaseData";

/** The part of the loaded case state the workspace draws. */
export type ShownCase = Pick<
  CaseDataState,
  "detail" | "volumes" | "predictionMask" | "labelMask" | "uncertainty" | "profile"
>;

/**
 * What the UI sees while the loaded data does not belong to the selected case.
 * `useCaseData` keeps the PREVIOUS case's data while the next one loads; App
 * hands the workspace the hook state only when it is literally the selected
 * case's (lib/caseConsistency `dataForSelection`), else this.
 */
export const EMPTY_SHOWN: ShownCase = {
  detail: null,
  volumes: {},
  predictionMask: null,
  labelMask: null,
  uncertainty: null,
  profile: null,
};

export const ZERO_PLANES: Record<Plane, number> = { sagittal: 0, coronal: 0, axial: 0 };
export const PLANES: Plane[] = ["axial", "coronal", "sagittal"];
export const PLANE_LABEL: Record<Plane, string> = { axial: "Axial", coronal: "Coronal", sagittal: "Sagittal" };

// Module-level so this is the *same* array across renders: a fresh `[]` while
// the profile is still loading would redraw the ribbon on unrelated renders.
export const EMPTY_PROFILE: number[] = [];
