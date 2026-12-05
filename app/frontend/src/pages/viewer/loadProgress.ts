import type { ShownCase } from "./shownCase";

/**
 * How much of a case has arrived, 0..1. A case pulls four modality volumes
 * plus masks, entropy and the profile (~20 MB), and the bar must be able to
 * reach 100% for every case: it counts against what THIS case actually has,
 * so a case with no label or no logits is not left stalled short of the end.
 */
export function loadProgress(shown: ShownCase): number {
  const meta = shown.detail?.meta;
  // modalities + profile + label (if any) + logits (if any)
  const expected = 4 + 1 + (meta?.has_label ? 1 : 0) + (meta?.has_logits ? 1 : 0);
  const loaded =
    Object.keys(shown.volumes).length +
    (shown.profile ? 1 : 0) +
    (shown.labelMask ? 1 : 0) +
    (shown.uncertainty ? 1 : 0);
  return Math.min(1, loaded / expected);
}
