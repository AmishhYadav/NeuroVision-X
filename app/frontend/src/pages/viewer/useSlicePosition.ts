import { useCallback, useMemo, useState } from "react";
import type { Plane } from "../../api";
import { ZERO_PLANES } from "./shownCase";

/** Where each plane's slice cursor starts for a case: the middle of every plane. */
export function centredPlanes(counts: Record<Plane, number>): Record<Plane, number> {
  return {
    sagittal: Math.floor(counts.sagittal / 2),
    coronal: Math.floor(counts.coronal / 2),
    axial: Math.floor(counts.axial / 2),
  };
}

export function clampSlice(index: number, count: number): number {
  return Math.min(Math.max(count - 1, 0), Math.max(0, index));
}

interface SliceState {
  caseId: string | null;
  indices: Record<Plane, number>;
}

/**
 * The slice cursor for each plane. It belongs to ONE case: when the case
 * changes the cursors go back to the middle, and that is derived here (the
 * stored state names the case it was set for) instead of reset by an effect
 * that would first render one frame with the old case's indices.
 */
export function useSlicePosition(caseId: string | null, counts: Record<Plane, number> | null) {
  const [state, setState] = useState<SliceState>({ caseId: null, indices: ZERO_PLANES });
  // Memoised so `indices` keeps one identity between renders (effects depend on it).
  const centred = useMemo(() => (counts ? centredPlanes(counts) : ZERO_PLANES), [counts]);
  const indices = state.caseId === caseId && caseId !== null ? state.indices : centred;

  const set = useCallback(
    (plane: Plane, index: number) => {
      if (!counts || caseId === null) return;
      setState((prev) => {
        const base = prev.caseId === caseId ? prev.indices : centredPlanes(counts);
        return { caseId, indices: { ...base, [plane]: clampSlice(index, counts[plane]) } };
      });
    },
    [caseId, counts],
  );

  // A relative step uses the functional update, so keys auto-repeating faster
  // than React re-renders still add up (a closure over `indices` would not).
  const move = useCallback(
    (plane: Plane, delta: number) => {
      if (!counts || caseId === null) return;
      setState((prev) => {
        const base = prev.caseId === caseId ? prev.indices : centredPlanes(counts);
        return { caseId, indices: { ...base, [plane]: clampSlice(base[plane] + delta, counts[plane]) } };
      });
    },
    [caseId, counts],
  );

  return { indices, set, move };
}
