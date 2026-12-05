import type { Modality } from "../api";

// Visual left-to-right order of the modality chips; keys 1-4 map to this same
// order, so the shortcut matches what the reader sees on screen. Shared by the
// research case viewer and the clinical study workspace.
export const MODALITY_ORDER: Modality[] = ["t1ce", "t1", "t2", "flair"];
