import { useMemo } from "react";
import {
  CONFORMAL_BAND,
  GRADCAM,
  PREDICTIVE_ENTROPY_SINGLE_PASS,
  type Plane,
  type UncertaintyBuffer,
} from "../../../api";
import type { TwinActiveLayer } from "../../../components/BrainTwinScene";
import {
  bandStats,
  entropyProfile,
  entropyStats,
  gradcamStats,
  type BandStats,
  type EntropyStats,
  type GradcamStats,
} from "../../../lib/heatStats";
import { opaque } from "../../../lib/opaque";
import {
  effectiveRegion,
  heatOverlayFor,
  type HeatOverlay,
  type Lens,
  type LensAvailability,
  type Region,
} from "./lens";

type Optional<T> = T | null | undefined;

interface HeatInput {
  lens: Lens;
  /** The region the user last asked for; the effective one may differ if its buffer is missing. */
  wantedRegion: Region;
  uncertainty: UncertaintyBuffer | null;
  conformalBand: Partial<Record<Region, Optional<UncertaintyBuffer>>>;
  gradcam: Partial<Record<Region, Optional<UncertaintyBuffer>>>;
  maskData: Uint8Array | null;
  maskShape: [number, number, number] | null;
  ribbonPlane: Plane;
}

export interface StudyHeat {
  availability: LensAvailability;
  region: Region;
  heatOverlay: HeatOverlay;
  heatBuffer: UncertaintyBuffer | null;
  showHeat: boolean;
  activeLayer: TwinActiveLayer | null;
  heatKind: string | null;
  heatRegion: Region | null;
  entropy: EntropyStats | null;
  band: BandStats | null;
  gradcam: GradcamStats | null;
  /** Per-slice mean entropy for the ribbon; entropy lens only. */
  entropyRibbon: number[] | null;
}

/**
 * Everything derived from "which lens, which region": the one buffer in play,
 * the twin's painted layer, and the statistics for the Lens tab.
 *
 * This is the old viewer's heat-overlay logic moved out unchanged in meaning:
 * the lens/region pair folds into the same six-valued `HeatOverlay`, and from
 * there buffer selection, the twin layer's cache key (`heatOverlay`, so WT <->
 * TC never reuses stale scalars) and the stats memos are as they were.
 */
export function useStudyHeat(input: HeatInput): StudyHeat {
  const { lens, wantedRegion, uncertainty, conformalBand, gradcam, maskData, maskShape, ribbonPlane } = input;

  const availability: LensAvailability = {
    uncertainty: uncertainty !== null,
    bound: { WT: !!conformalBand.WT, TC: !!conformalBand.TC },
    explain: { WT: !!gradcam.WT, TC: !!gradcam.TC },
  };
  const region = effectiveRegion(lens, wantedRegion, availability);
  const heatOverlay = heatOverlayFor(lens, region);

  const heatBuffer: UncertaintyBuffer | null =
    heatOverlay === "entropy"
      ? uncertainty
      : heatOverlay === "band_wt"
        ? (conformalBand.WT ?? null)
        : heatOverlay === "band_tc"
          ? (conformalBand.TC ?? null)
          : heatOverlay === "gradcam_wt"
            ? (gradcam.WT ?? null)
            : heatOverlay === "gradcam_tc"
              ? (gradcam.TC ?? null)
              : null;
  const showHeat = heatOverlay !== "none" && heatBuffer !== null;

  // `key` is the overlay value itself ("band_wt" vs "band_tc") rather than the
  // buffer's `kind`, which both regions share; `kind` is validated against the
  // three kinds scalarsToColors can paint, so an unknown header paints nothing
  // instead of mislabelling a layer.
  const activeLayer: TwinActiveLayer | null = useMemo(() => {
    if (heatOverlay === "none" || !heatBuffer) return null;
    const kind = heatBuffer.kind;
    if (kind !== PREDICTIVE_ENTROPY_SINGLE_PASS && kind !== CONFORMAL_BAND && kind !== GRADCAM) return null;
    return { key: heatOverlay, kind, data: opaque(heatBuffer.data), conformal: heatBuffer.conformal ?? null };
  }, [heatOverlay, heatBuffer]);

  const heatKind = heatBuffer?.kind ?? null;
  const heatData = heatOverlay !== "none" ? (heatBuffer?.data ?? null) : null;
  const heatRegion: Region | null = heatOverlay.endsWith("_wt") ? "WT" : heatOverlay.endsWith("_tc") ? "TC" : null;

  const entropy = useMemo(
    () =>
      heatData && maskData && heatKind === PREDICTIVE_ENTROPY_SINGLE_PASS ? entropyStats(heatData, maskData) : null,
    [heatData, maskData, heatKind],
  );
  const band = useMemo(
    () => (heatData && heatKind === CONFORMAL_BAND ? bandStats(heatData) : null),
    [heatData, heatKind],
  );
  const cam = useMemo(
    () =>
      heatData && maskData && heatKind === GRADCAM && heatRegion ? gradcamStats(heatData, maskData, heatRegion) : null,
    [heatData, maskData, heatKind, heatRegion],
  );
  const entropyRibbon = useMemo(
    () =>
      heatData && maskShape && heatKind === PREDICTIVE_ENTROPY_SINGLE_PASS
        ? entropyProfile(heatData, maskShape, ribbonPlane)
        : null,
    [heatData, maskShape, heatKind, ribbonPlane],
  );

  return {
    availability,
    region,
    heatOverlay,
    heatBuffer,
    showHeat,
    activeLayer,
    heatKind,
    heatRegion,
    entropy,
    band,
    gradcam: cam,
    entropyRibbon,
  };
}
