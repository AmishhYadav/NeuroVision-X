import { LayoutGrid } from "lucide-react";
import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import type { ClinicalJob, Modality, Plane } from "../../api";
import type { BrainTwinInput, TwinAtlasInput } from "../../components/BrainTwinScene";
// The scene's code (three.js) loads on first use; same props as BrainTwinScene.
import { LazyBrainTwinScene as BrainTwinScene } from "../../components/LazyBrainTwinScene";
import { Legend } from "../../components/Legend";
import { DisplayPopover } from "../../components/workspace/DisplayPopover";
import { Inspector } from "../../components/workspace/Inspector";
import { Entrance } from "../../components/workspace/motionKit";
import { Segmented } from "../../components/workspace/Segmented";
import { Sheet } from "../../components/workspace/Sheet";
import { SliceCanvas } from "../../components/workspace/SliceCanvas";
import { StageGrid, type StageItem, type StageLayout } from "../../components/workspace/StageGrid";
import { TwinPlaceholder } from "../../components/workspace/TwinPlaceholder";
import { SliceRibbon } from "../../components/SliceRibbon";
import { useClinicalJobVolumes } from "../../hooks/useClinicalJobVolumes";
import { useClinicalReport } from "../../hooks/useClinicalReport";
import { isSecondModel, NOT_AVAILABLE_MESSAGE } from "../../lib/afterTreatment";
import { selectStructures, structureIndexForName, structureRow } from "../../lib/atlasSelection";
import { MODALITY_ORDER } from "../../lib/modalities";
import { navigateTo } from "../../lib/navigate";
import { opaque } from "../../lib/opaque";
import { sliceIndexer } from "../../lib/slicing";
import { reportRowForStructure } from "../../lib/structureDetail";
import { tumourProfile } from "../../lib/tumourProfile";
import { SegmentationNote, SEGMENTATION_NOTE_ID } from "./SegmentationNote";
import { StudySidebar } from "./StudySidebar";
import { TrainingOverlapBanner } from "./TrainingOverlapBanner";
import { UncertaintyCard } from "./UncertaintyCard";
import { FirstRunTip } from "./workspace/FirstRunTip";
import { LensBar } from "./workspace/LensBar";
import { type Lens, type Region } from "./workspace/lens";
import { StudyHeader } from "./workspace/StudyHeader";
import { useStudyExport } from "./workspace/useStudyExport";
import { useStudyHeat } from "./workspace/useStudyHeat";
import { MolecularPanel } from "./MolecularPanel";

const ZERO_PLANES: Record<Plane, number> = { sagittal: 0, coronal: 0, axial: 0 };
const PLANE_LABEL: Record<Plane, string> = { axial: "Axial", coronal: "Coronal", sagittal: "Sagittal" };
const PLANES: Plane[] = ["axial", "coronal", "sagittal"];
// Fixed, not a slider - matches App.tsx's own choice so both viewers render
// heat identically.
const UNCERTAINTY_OPACITY = 0.6;

type InspectorTabId = "summary" | "lens" | "pathology";

interface ClinicalStudyViewerProps {
  job: ClinicalJob;
  /** Leave this study (drops the job id; the upload page returns). */
  onBack: () => void;
  /** The pipeline stepper, gate signals and input-QC panels, shown in the "Pipeline & QC" sheet. */
  details: ReactNode;
}

/**
 * The finished-study workspace for a `"done"` clinical job.
 *
 * Three areas under a slim study header: the **stage** (the 3D twin large by
 * default, the three slice planes as a filmstrip beside it - click one to swap
 * it onto the stage), the **lens bar** above it (what the picture shows and
 * how much to trust it), and the **inspector** on the right (Summary, the
 * active lens's numbers, and confirmed pathology). The full report is its own
 * page; this screen only links to it.
 *
 * Data flow is unchanged from the previous viewer: `useClinicalJobVolumes`
 * fetches everything in parallel, the twin input is built exactly as before,
 * and only ONE `BrainTwinScene` is ever mounted (a second WebGL context is
 * both costly and capped by the browser) - it is moved between stage and
 * filmstrip by changing CSS grid areas, never by re-parenting it.
 */
export function ClinicalStudyViewer({ job, onBack, details }: ClinicalStudyViewerProps) {
  const jobId = job.job_id;
  const decision = job.gatekeeper_decision?.decision ?? null;
  const {
    volumes,
    predictionMask,
    cavity,
    uncertainty,
    conformalBand,
    gradcam,
    atlas,
    atlasTable,
    geometry,
    loading,
    error,
    warnings,
  } = useClinicalJobVolumes(jobId, true, job.segmentation_model);
  // A study from the model for scans after treatment: a cavity layer, no miss bound, no explanation map.
  const secondModel = isSecondModel(job.segmentation_model);
  // Only mounted for a `"done"` job, so fetching the report is always safe.
  const reportState = useClinicalReport(jobId, true);

  const [modality, setModality] = useState<Modality>("t1ce");
  const [layout, setLayout] = useState<StageLayout>("focus");
  const [stageId, setStageId] = useState<"twin" | Plane>("twin");
  const [lastPlane, setLastPlane] = useState<Plane>("axial");
  const [sliceIndices, setSliceIndices] = useState<Record<Plane, number>>(ZERO_PLANES);
  const [overlayOpacity, setOverlayOpacity] = useState(0.55);
  const [lens, setLens] = useState<Lens>("anatomy");
  const [cavityShown, setCavityShown] = useState(true);
  const [wantedRegion, setWantedRegion] = useState<Region>("WT");
  const [tab, setTab] = useState<InspectorTabId>("summary");
  const [detailsOpen, setDetailsOpen] = useState(false);
  // The atlas structure lit in the twin: written by a shell click/hover in the
  // scene and by the Summary tab's rows, so it lives here.
  const [highlightedStructure, setHighlightedStructure] = useState<number | null>(null);
  // Structures the user added on top of the report's own selection.
  const [extraStructures, setExtraStructures] = useState<number[]>([]);
  const twinHostRef = useRef<HTMLDivElement>(null);

  // A new job has no relationship to the previous one's structures.
  useEffect(() => {
    setHighlightedStructure(null);
    setExtraStructures([]);
  }, [jobId]);

  // --- What data is ready ------------------------------------------------
  const coreReady = MODALITY_ORDER.every((m) => volumes[m]?.data != null) && predictionMask?.data != null;
  const twinDataReady = geometry != null && coreReady;
  // Everything but the geometry arrived and the batch is over: the twin cannot
  // be built for this job, so the stage falls back to a slice instead of
  // waiting forever. (While `loading`, or before volumes arrive, it just waits.)
  const twinUnavailable = coreReady && geometry == null && !loading;
  const effectiveStage: "twin" | Plane = stageId === "twin" && twinUnavailable ? "axial" : stageId;
  const twinMounted = layout === "focus" && twinDataReady;
  const twinOnStage = twinMounted && effectiveStage === "twin";

  const shape =
    volumes.t1ce?.shape ??
    volumes.t1?.shape ??
    volumes.t2?.shape ??
    volumes.flair?.shape ??
    predictionMask?.shape ??
    null;
  const planeCounts: Record<Plane, number> = shape
    ? {
        sagittal: sliceIndexer("sagittal", shape).count,
        coronal: sliceIndexer("coronal", shape).count,
        axial: sliceIndexer("axial", shape).count,
      }
    : ZERO_PLANES;

  // The plane the ribbon and the arrow keys follow: the big slice if one is on
  // the stage, otherwise the last plane the reader touched.
  const ribbonPlane: Plane = layout === "focus" && effectiveStage !== "twin" ? effectiveStage : lastPlane;

  const maskData = predictionMask?.data ?? null;
  const maskShape = predictionMask?.shape ?? null;
  // An all-zero mask is "no cavity found": no layer, no switch, no legend entry.
  const cavityData = useMemo(() => (cavity && cavity.data.some((v) => v !== 0) ? cavity.data : null), [cavity]);
  const drawnCavity = cavityShown ? cavityData : null;
  const entropyNote = secondModel ? "one model, no sampling · aleatoric + epistemic combined" : undefined;
  const heat = useStudyHeat({
    lens,
    wantedRegion,
    uncertainty,
    conformalBand,
    gradcam,
    maskData,
    maskShape,
    ribbonPlane,
  });

  const twinInput: BrainTwinInput | null = useMemo(() => {
    if (!twinMounted || !geometry) return null;
    return {
      caseId: jobId,
      shape: geometry.shape,
      spacing: geometry.spacing,
      modalityVolumes: opaque(MODALITY_ORDER.map((m) => volumes[m]!.data)),
      tumorMask: opaque(predictionMask!.data),
      tumorSource: "prediction",
    };
  }, [twinMounted, geometry, volumes, predictionMask, jobId]);

  // Which atlas structures get a shell: the report's own top rows plus any the
  // user added (selection logic lives in lib/atlasSelection.ts).
  const atlasSelection = useMemo(
    () => selectStructures({ report: reportState.report, table: atlasTable, extra: extraStructures }),
    [reportState.report, atlasTable, extraStructures],
  );
  const twinAtlas: TwinAtlasInput | null = useMemo(
    () =>
      atlas && atlasTable && atlasSelection.length > 0
        ? { volume: opaque(atlas.data), selection: atlasSelection, table: atlasTable }
        : null,
    [atlas, atlasTable, atlasSelection],
  );
  const reportDerived = useMemo(() => {
    const set = new Set<number>();
    if (!reportState.report || !atlasTable) return set;
    for (const row of reportState.report.anatomy.structures) {
      const index = structureIndexForName(atlasTable, row.structure);
      if (index !== null) set.add(index);
    }
    return set;
  }, [reportState.report, atlasTable]);

  const segmentation = reportState.report?.clinical?.segmentation_object;
  const segmentationMissing = segmentation?.status === "not_written" ? segmentation : null;

  const { exporting, exportError, exportStudy } = useStudyExport(jobId, twinHostRef, twinOnStage);

  // Real per-slice tumour fraction of the predicted mask (same definition as
  // the backend's /profile). One pass per (mask, plane), so scrubbing is free.
  const tumorProfile = useMemo(
    () => (maskData && maskShape ? tumourProfile(maskData, maskShape, ribbonPlane) : []),
    [maskData, maskShape, ribbonPlane],
  );
  const voxelMm3 = geometry ? geometry.spacing[0] * geometry.spacing[1] * geometry.spacing[2] : null;

  // Centre the view the first time this job's shape becomes known.
  useEffect(() => {
    if (!shape) return;
    setSliceIndices({
      sagittal: Math.floor(planeCounts.sagittal / 2),
      coronal: Math.floor(planeCounts.coronal / 2),
      axial: Math.floor(planeCounts.axial / 2),
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [shape]);

  // Arrow keys step the ribbon's plane (left/right by 1, up/down by 10), as in
  // the research viewer. Ignored in form fields and while the sheet is open.
  useEffect(() => {
    function onKeyDown(e: KeyboardEvent) {
      const target = e.target as HTMLElement | null;
      if (target && ["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName)) return;
      if (!shape || detailsOpen) return;
      const delta =
        e.key === "ArrowRight"
          ? 1
          : e.key === "ArrowLeft"
            ? -1
            : e.key === "ArrowUp"
              ? 10
              : e.key === "ArrowDown"
                ? -10
                : 0;
      if (delta === 0) return;
      e.preventDefault();
      const count = planeCounts[ribbonPlane];
      setSliceIndices((prev) => ({
        ...prev,
        [ribbonPlane]: Math.min(count - 1, Math.max(0, prev[ribbonPlane] + delta)),
      }));
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [shape, detailsOpen, ribbonPlane, planeCounts]);

  function chooseLens(next: Lens) {
    setLens(next);
    // Picking a lens is a request to see its numbers: bring the Lens tab up
    // unless the reader is deliberately on Pathology.
    if (next !== "anatomy" && tab === "summary") setTab("lens");
  }

  function stage(id: string) {
    if (id === "twin" || PLANES.includes(id as Plane)) {
      setStageId(id as "twin" | Plane);
      if (id !== "twin") setLastPlane(id as Plane);
      setLayout("focus");
    }
  }

  const structureName = (index: number | null) =>
    index !== null ? (structureRow(atlasTable, index)?.name ?? null) : null;

  if (error) {
    return (
      <div className="flex flex-1 flex-col items-center justify-center gap-3 p-8 text-center">
        <p className="text-sm text-text-primary">{error}</p>
        <button type="button" className="btn-secondary" onClick={onBack}>
          Back to all studies
        </button>
      </div>
    );
  }

  const modalityChips = (
    <div className="absolute bottom-2 left-2 z-10 rounded-lg bg-surface-panel">
      <Segmented
        label="Modality"
        size="sm"
        layoutId="modality-pill"
        value={modality}
        onChange={setModality}
        options={MODALITY_ORDER.map((m) => ({ value: m, label: m.toUpperCase() }))}
      />
    </div>
  );

  const sliceItem = (plane: Plane): StageItem => ({
    id: plane,
    label: PLANE_LABEL[plane],
    readout: `${sliceIndices[plane]} / ${Math.max(planeCounts[plane] - 1, 0)}`,
    content: (mode) => (
      <SliceCanvas
        plane={plane}
        planeLabel={PLANE_LABEL[plane]}
        sliceIndex={sliceIndices[plane]}
        shape={shape}
        image={opaque(volumes[modality]?.data)}
        predictionMask={opaque(predictionMask?.data)}
        uncertainty={opaque(heat.heatBuffer?.data)}
        overlayOpacity={overlayOpacity}
        showUncertainty={heat.showHeat}
        uncertaintyOpacity={heat.showHeat ? UNCERTAINTY_OPACITY : 0}
        cavityMask={opaque(drawnCavity)}
        focusable={mode !== "thumb"}
        controlsBelow={mode === "tile" && plane === "axial"}
      />
    ),
    overlay: (mode) => (mode === "stage" || (mode === "tile" && plane === "axial") ? modalityChips : null),
  });

  const twinBadge =
    decision === "proceed_with_caution" ? "Proceed with caution" : decision === "proceed" ? "Proceed" : null;
  const twinItem: StageItem = {
    id: "twin",
    label: "3D twin",
    content: () =>
      twinMounted ? (
        // The scene draws its own layer legend, but the Lens tab already shows
        // the same one (and also covers the 2D slices), so hide the twin's copy
        // instead of showing the legend twice. The structure list stays.
        <div
          ref={twinHostRef}
          data-testid="clinical-twin-host"
          className="h-full w-full bg-surface-panel [&_[data-testid=twin-layer-legend]]:hidden"
        >
          <BrainTwinScene
            input={twinInput}
            badge={twinBadge}
            badgeTone={decision === "proceed_with_caution" ? "caution" : "neutral"}
            loadingSlot={<TwinPlaceholder />}
            activeLayer={heat.activeLayer}
            atlas={twinAtlas}
            cavity={opaque(drawnCavity)}
            highlightedStructure={highlightedStructure}
            onStructureSelect={setHighlightedStructure}
            structureDetail={(index) => reportRowForStructure(reportState.report, atlasTable, index)}
          />
        </div>
      ) : (
        <TwinPlaceholder />
      ),
    overlay: (mode) => (mode === "stage" ? <FirstRunTip /> : null),
  };

  const items: StageItem[] = [...(layout === "slices" || twinUnavailable ? [] : [twinItem]), ...PLANES.map(sliceItem)];

  const pathology = reportState.report?.molecular ? (
    <MolecularPanel jobId={jobId} molecular={reportState.report.molecular} />
  ) : (
    <p className="text-[13px] text-text-secondary">
      {reportState.status === "loading"
        ? "Loading the report…"
        : "This study's report has no pathology section, so there is nothing to enter."}
    </p>
  );

  const lensPanel = (
    <div className="flex flex-col gap-4">
      {heat.showHeat ? (
        <UncertaintyCard
          kind={heat.heatKind}
          region={heat.heatRegion}
          entropy={heat.entropy}
          band={heat.band}
          conformal={heat.heatBuffer?.conformal ?? null}
          gradcam={heat.gradcam}
          voxelMm3={voxelMm3}
          entropyNote={entropyNote}
        />
      ) : (
        <p className="text-[13px] leading-relaxed text-text-secondary">
          {secondModel
            ? "Anatomy shows the model's mask in class colours. Choose Uncertainty above to see where the model was least sure."
            : "Anatomy shows the model's mask in class colours with nothing on top. Choose Uncertainty, Miss bound or Explanation above to see how much to trust it."}
        </p>
      )}
      {secondModel && (
        <p className="text-[13px] leading-relaxed text-text-secondary">
          Miss bound and Explanation: {NOT_AVAILABLE_MESSAGE}
        </p>
      )}
      <Legend
        overlayMode="prediction"
        showUncertainty={heat.showHeat}
        hasLabel={false}
        uncertaintyKind={heat.heatBuffer?.kind ?? null}
        conformal={heat.heatBuffer?.conformal ?? null}
        cavity={drawnCavity !== null}
        entropyNote={entropyNote}
      />
    </div>
  );

  const focusStageClass =
    layout === "slices"
      ? "md:h-[56vh] xl:h-auto xl:min-h-0 xl:flex-1"
      : "h-[60vh] min-h-[22rem] md:h-[56vh] xl:h-auto xl:min-h-0 xl:flex-1";

  return (
    <div className="flex flex-none flex-col xl:min-h-0 xl:flex-1">
      <div className="shrink-0 px-3 pt-3 empty:hidden">
        <TrainingOverlapBanner job={job} compact />
      </div>

      <Entrance order={0} className="sticky top-0 z-30 mt-3 shrink-0">
        <StudyHeader
          job={job}
          onDeleted={onBack}
          decision={decision}
          onBack={onBack}
          onOpenDetails={() => setDetailsOpen(true)}
          onExport={() => void exportStudy()}
          exporting={exporting}
          exportError={exportError}
          exportNoteId={segmentationMissing ? SEGMENTATION_NOTE_ID : undefined}
          onOpenReport={() => navigateTo(`/report/job/${encodeURIComponent(jobId)}`)}
          reportAvailable={reportState.status !== "not_found"}
        />
      </Entrance>

      {/* Under the header, not in it: the header is sticky and a long reason must be free to scroll away. */}
      {segmentationMissing && <SegmentationNote reason={segmentationMissing.reason} />}

      <div className="flex flex-none flex-col xl:min-h-0 xl:flex-1 xl:flex-row">
        <Entrance order={1} className="flex min-w-0 flex-none flex-col gap-3 p-3 xl:min-h-0 xl:flex-1">
          <LensBar
            lens={lens}
            onLens={chooseLens}
            region={heat.region}
            onRegion={setWantedRegion}
            availability={heat.availability}
            conformal={heat.heatBuffer?.conformal ?? null}
            model={job.segmentation_model}
            trailing={
              <>
                <button
                  type="button"
                  aria-pressed={layout === "slices"}
                  onClick={() => setLayout((l) => (l === "slices" ? "focus" : "slices"))}
                  title={layout === "slices" ? "Back to the focus layout" : "Show the three slices side by side"}
                  className={`inline-flex min-h-9 min-w-9 touch-manipulation items-center justify-center gap-1.5 rounded-lg border px-2.5 text-[13px] transition-colors pointer-coarse:min-h-touch pointer-coarse:min-w-touch ${
                    layout === "slices"
                      ? "border-brand-primary/40 bg-brand-primary/15 text-text-primary"
                      : "border-surface-seam text-text-secondary hover:bg-surface-raised hover:text-text-primary"
                  }`}
                >
                  <LayoutGrid size={14} aria-hidden="true" />
                  <span className="max-md:sr-only">3 slices</span>
                </button>
                <DisplayPopover
                  testId="clinical-atlas-structures-toggle"
                  overlayOpacity={overlayOpacity}
                  onOpacity={setOverlayOpacity}
                  cavity={cavityData ? { shown: cavityShown, onChange: setCavityShown } : undefined}
                  atlasTable={atlasTable}
                  twinOn={twinMounted}
                  shown={atlasSelection}
                  fromReport={reportDerived}
                  onToggleStructure={(index, checked) =>
                    setExtraStructures((prev) =>
                      checked ? (prev.includes(index) ? prev : [...prev, index]) : prev.filter((i) => i !== index),
                    )
                  }
                />
              </>
            }
          />

          {warnings.length > 0 && (
            <div
              data-testid="clinical-layer-warnings"
              role="status"
              className="flex flex-col gap-0.5 text-xs text-text-dim"
            >
              {warnings.map((w) => (
                <span key={w}>Layer unavailable — {w}</span>
              ))}
            </div>
          )}
          {loading && (
            <p role="status" className="sr-only">
              Loading segmentation…
            </p>
          )}

          <div className={`relative ${focusStageClass}`}>
            <StageGrid layout={layout} stageId={effectiveStage} items={items} onStage={stage} />
          </div>

          <SliceRibbon
            planeLabel={PLANE_LABEL[ribbonPlane]}
            sliceCount={planeCounts[ribbonPlane]}
            currentIndex={sliceIndices[ribbonPlane]}
            onScrub={(i) => setSliceIndices((prev) => ({ ...prev, [ribbonPlane]: i }))}
            tumor={tumorProfile}
            error={null}
            entropy={heat.entropyRibbon}
            onFocusRibbon={() => setLastPlane(ribbonPlane)}
          />
        </Entrance>

        <Entrance
          order={2}
          className="flex flex-none flex-col border-t border-surface-seam xl:min-h-0 xl:w-[22.5rem] xl:border-t-0 xl:border-l"
        >
          <Inspector
            tab={tab}
            onTab={setTab}
            label="Study details"
            tabs={[
              { id: "summary", label: "Summary" },
              { id: "lens", label: "Lens", marker: lens !== "anatomy" ? "a lens is active" : undefined },
              { id: "pathology", label: "Pathology" },
            ]}
            panels={{
              summary: (
                <StudySidebar
                  job={job}
                  cavityMask={opaque(cavity?.data)}
                  report={reportState.report}
                  reportStatus={reportState.status}
                  onHoverStructure={(name) =>
                    setHighlightedStructure(name ? structureIndexForName(atlasTable, name) : null)
                  }
                  highlightedStructureName={structureName(highlightedStructure)}
                />
              ),
              lens: lensPanel,
              pathology,
            }}
          />
        </Entrance>
      </div>

      <Sheet open={detailsOpen} onClose={() => setDetailsOpen(false)} title="Pipeline & QC">
        {details}
      </Sheet>
    </div>
  );
}
