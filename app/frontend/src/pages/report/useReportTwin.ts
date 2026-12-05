// Loads what the report page's 3D twin needs - four modality volumes, the
// segmentation the report was measured on, and the atlas shells - for either
// source of a report (a research test case or a clinical job), and shapes it
// into the props BrainTwinScene takes.
//
// The text of the report never waits for any of this: ReportPage renders from
// the report JSON alone, and the stage shows a placeholder until `status` is
// "ready", or a quiet note if it ends "unavailable".
//
// Which mask is drawn follows the report, not a preference: a report measured
// on the model's segmentation draws the PREDICTION, one measured on the
// reference label draws the LABEL. The picture must agree with the numbers.
import { useEffect, useMemo, useState } from "react";
import {
  ATLAS_STRUCTURE_INDEX,
  getAtlasStructures,
  getCaseAtlas,
  getClinicalJobAtlas,
  getClinicalJobGeometry,
  getClinicalJobMask,
  getClinicalJobVolume,
  type AtlasBuffer,
  type AtlasStructureRow,
  type Modality,
  type ReportResponse,
} from "../../api";
import type { BrainTwinInput, TwinAtlasInput } from "../../components/BrainTwinScene";
import { useCaseData } from "../../hooks/useCaseData";
import { opaque } from "../../lib/opaque";
import { reportStructureSelection } from "../../lib/reportShots";
import { settleSupplementary } from "../../lib/supplementaryFetch";

export type TwinSource = { kind: "case"; id: string } | { kind: "job"; id: string };

export type TwinStatus = "loading" | "ready" | "unavailable";

export interface ReportTwin {
  status: TwinStatus;
  input: BrainTwinInput | null;
  atlas: TwinAtlasInput | null;
}

const MODALITIES: Modality[] = ["t1", "t1ce", "t2", "flair"];
// Only used if a response lacks its own X-Volume-Shape header (see getBinary).
const FALLBACK_SHAPE: [number, number, number] = [1, 1, 1];

/** The same few things from either source. */
interface Core {
  /** Which case/job this data is for; compared with the source before use, so a previous one is never drawn. */
  id: string | null;
  shape: [number, number, number] | null;
  spacing: [number, number, number] | null;
  /** In MODALITIES order, or null until all four have arrived. */
  volumes: Uint8Array[] | null;
  prediction: Uint8Array | null;
  label: Uint8Array | null;
  failed: boolean;
}

const EMPTY_CORE: Core = {
  id: null,
  shape: null,
  spacing: null,
  volumes: null,
  prediction: null,
  label: null,
  failed: false,
};

function isAbort(err: unknown): boolean {
  return err instanceof DOMException && err.name === "AbortError";
}

/** A clinical job's core data. Geometry (voxel spacing) is required: without it the twin cannot be scaled. */
function useJobCore(jobId: string | null): Core {
  const [core, setCore] = useState<Core>(EMPTY_CORE);
  useEffect(() => {
    if (!jobId) {
      setCore(EMPTY_CORE);
      return;
    }
    const controller = new AbortController();
    const { signal } = controller;
    setCore(EMPTY_CORE);
    (async () => {
      try {
        const [volumes, mask, geometry] = await Promise.all([
          Promise.all(MODALITIES.map((m) => getClinicalJobVolume(jobId, m, FALLBACK_SHAPE, signal))),
          getClinicalJobMask(jobId, FALLBACK_SHAPE, signal),
          getClinicalJobGeometry(jobId, signal),
        ]);
        if (signal.aborted) return;
        setCore({
          id: jobId,
          shape: geometry.shape,
          spacing: geometry.spacing,
          volumes: volumes.map((v) => v.data),
          prediction: mask.data,
          label: null,
          failed: false,
        });
      } catch (err) {
        if (!isAbort(err)) setCore({ ...EMPTY_CORE, id: jobId, failed: true });
      }
    })();
    return () => controller.abort();
  }, [jobId]);
  return core;
}

/** A research case's core data, through the viewer's own cache (so arriving from the viewer is instant). */
function useCaseCore(caseId: string | null): Core {
  const data = useCaseData(caseId);
  return useMemo((): Core => {
    if (!caseId || data.caseId !== caseId || !data.detail) {
      return { ...EMPTY_CORE, failed: Boolean(caseId) && data.error !== null && !data.loading };
    }
    const volumes = MODALITIES.map((m) => data.volumes[m]?.data);
    const complete = volumes.every((v): v is Uint8Array => v !== undefined);
    return {
      id: caseId,
      shape: data.detail.meta.shape,
      spacing: data.detail.meta.spacing,
      volumes: complete ? volumes : null,
      prediction: data.predictionMask?.data ?? null,
      label: data.labelMask?.data ?? null,
      failed: false,
    };
  }, [caseId, data]);
}

/** The atlas structure-index volume and its name table. Both optional: without them the twin just has no atlas shells. */
function useAtlasData(source: TwinSource): {
  atlas: AtlasBuffer | null;
  table: AtlasStructureRow[] | null;
  settled: boolean;
} {
  const [state, setState] = useState<{
    key: string | null;
    atlas: AtlasBuffer | null;
    table: AtlasStructureRow[] | null;
  }>({
    key: null,
    atlas: null,
    table: null,
  });
  const key = `${source.kind}:${source.id}`;
  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    const warnings: string[] = []; // a missing atlas is not worth a message here; the shells are simply absent
    const volume =
      source.kind === "job"
        ? getClinicalJobAtlas(source.id, FALLBACK_SHAPE, signal)
        : getCaseAtlas(source.id, FALLBACK_SHAPE, signal);
    Promise.all([
      settleSupplementary("Atlas", volume, warnings),
      settleSupplementary("Atlas structures", getAtlasStructures(signal), warnings),
    ])
      .then(([atlas, table]) => {
        if (signal.aborted) return;
        // Only ever treat a buffer as atlas data when the server's own header says so.
        const trusted = atlas && atlas.kind === ATLAS_STRUCTURE_INDEX ? atlas : null;
        setState({ key, atlas: trusted, table: table ? table.structures : null });
      })
      .catch((err: unknown) => {
        if (!isAbort(err)) setState({ key, atlas: null, table: null });
      });
    return () => controller.abort();
  }, [key, source.kind, source.id]);
  const settled = state.key === key;
  return { atlas: settled ? state.atlas : null, table: settled ? state.table : null, settled };
}

export function useReportTwin(source: TwinSource, report: ReportResponse | null): ReportTwin {
  const caseCore = useCaseCore(source.kind === "case" ? source.id : null);
  const jobCore = useJobCore(source.kind === "job" ? source.id : null);
  const core = source.kind === "case" ? caseCore : jobCore;
  const atlasData = useAtlasData(source);

  const basis = report?.provenance.segmentation_source ?? null;
  const mask = basis === "label" ? core.label : basis === "prediction" ? core.prediction : null;
  const coreMatches = core.id === source.id;

  const input = useMemo((): BrainTwinInput | null => {
    if (!coreMatches || !core.shape || !core.spacing || !core.volumes || !mask || !basis) return null;
    return {
      caseId: source.id,
      shape: core.shape,
      spacing: core.spacing,
      modalityVolumes: opaque(core.volumes),
      tumorMask: opaque(mask),
      tumorSource: basis,
    };
  }, [coreMatches, core.shape, core.spacing, core.volumes, mask, basis, source.id]);

  const selection = useMemo(
    () => (report ? reportStructureSelection(report, atlasData.table) : []),
    [report, atlasData.table],
  );
  const atlas = useMemo((): TwinAtlasInput | null => {
    if (!atlasData.atlas || !atlasData.table || selection.length === 0) return null;
    return { volume: opaque(atlasData.atlas.data), selection, table: atlasData.table };
  }, [atlasData.atlas, atlasData.table, selection]);

  // Loaded but the mask the report was measured on does not exist: nothing honest to draw.
  const noMask = coreMatches && core.volumes !== null && basis !== null && mask === null;
  if (core.failed || noMask) return { status: "unavailable", input: null, atlas: null };
  // Hold the scene back until the atlas has settled, so its shells arrive with the brain rather than re-framing the camera afterwards.
  if (input && atlasData.settled) return { status: "ready", input, atlas };
  return { status: "loading", input: null, atlas: null };
}
