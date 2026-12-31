import { useEffect, useMemo, useState } from "react";
import type { Modality, Plane } from "../../api";
import type { BrainTwinInput } from "../../components/BrainTwinScene";
// The scene's code (three.js) loads on first use; same props as BrainTwinScene.
import { LazyBrainTwinScene as BrainTwinScene } from "../../components/LazyBrainTwinScene";
import { Legend } from "../../components/Legend";
import { SliceRibbon } from "../../components/SliceRibbon";
import { Inspector } from "../../components/workspace/Inspector";
import { Entrance } from "../../components/workspace/motionKit";
import { Segmented } from "../../components/workspace/Segmented";
import { SliceCanvas } from "../../components/workspace/SliceCanvas";
import { StageGrid, type StageItem, type StageLayout } from "../../components/workspace/StageGrid";
import { TwinPlaceholder } from "../../components/workspace/TwinPlaceholder";
import { MODALITY_ORDER } from "../../lib/modalities";
import { opaque } from "../../lib/opaque";
import { AccuracyPanel } from "./AccuracyPanel";
import { CompareBar, type StageView } from "./CompareBar";
import { resolveCompare, type Compare, type Lens } from "./compare";
import { Explainer } from "./Explainer";
import { loadProgress } from "./loadProgress";
import { EMPTY_PROFILE, PLANES, PLANE_LABEL, ZERO_PLANES, type ShownCase } from "./shownCase";
import { useSlicePosition } from "./useSlicePosition";
import { VolumePanel } from "./VolumePanel";

// Fixed, not a slider - the clinical workspace makes the same choice so both
// viewers draw entropy identically.
const UNCERTAINTY_OPACITY = 0.6;

type InspectorTabId = "accuracy" | "volume" | "legend";
const TABS: { id: InspectorTabId; label: string }[] = [
  { id: "accuracy", label: "Accuracy" },
  { id: "volume", label: "Volume" },
  { id: "legend", label: "Legend" },
];

interface CaseWorkspaceProps {
  /** The loaded case, or EMPTY_SHOWN while what is in memory is not this case's (the stale-case guard lives in App). */
  data: ShownCase;
  /** Data is still arriving, or the data in memory is another case's. */
  loading: boolean;
  /** False while a sheet is open, so its keys do not also step the slice. */
  keysEnabled: boolean;
}

/**
 * The research viewer's body for one selected case: the control row, the
 * stage (3D twin large with the three slices as a filmstrip, or the three
 * slices side by side), the slice ribbon, and the inspector (Accuracy,
 * Volume, Legend). It mirrors the clinical study workspace's structure and
 * reuses its stage, tabs and motion.
 *
 * Only ONE BrainTwinScene is ever mounted (a second WebGL context is costly
 * and capped): it lives in a fixed tile and is moved between stage and
 * filmstrip by changing CSS grid areas, and is unmounted in the three-slices
 * layout.
 */
export function CaseWorkspace({ data, loading, keysEnabled }: CaseWorkspaceProps) {
  const { detail } = data;
  const meta = detail?.meta ?? null;
  const hasLabel = meta?.has_label ?? false;
  const hasPrediction = meta?.has_prediction ?? false;
  const hasLogits = meta?.has_logits ?? false;
  const planeCounts = meta?.planes ?? null;
  const counts = planeCounts ?? ZERO_PLANES;

  const [modality, setModality] = useState<Modality>("t1ce");
  const [wantedCompare, setWantedCompare] = useState<Compare>("prediction");
  const [wantedLens, setWantedLens] = useState<Lens>("anatomy");
  const [showOutline, setShowOutline] = useState(true);
  const [opacity, setOpacity] = useState(0.55);
  const [layout, setLayout] = useState<StageLayout>("focus");
  const [stageId, setStageId] = useState<"twin" | Plane>("twin");
  const [lastPlane, setLastPlane] = useState<Plane>("axial");
  const [tab, setTab] = useState<InspectorTabId>("accuracy");

  // What the controls show is what this case allows (derived, not synced).
  const compare = resolveCompare(wantedCompare, hasLabel, hasPrediction);
  const lens: Lens = wantedLens === "uncertainty" && hasLogits ? "uncertainty" : "anatomy";
  const showUncertainty = lens === "uncertainty";

  const { indices, set: setSlice, move: moveSlice } = useSlicePosition(meta?.case_id ?? null, planeCounts);
  const ribbonPlane: Plane = layout === "focus" && stageId !== "twin" ? stageId : lastPlane;

  // Keys: 1-4 pick the modality; arrows step the ribbon's plane (left/right by
  // one slice, up/down by ten). Ignored in form fields and while a sheet is up.
  useEffect(() => {
    function onKeyDown(e: KeyboardEvent) {
      const target = e.target as HTMLElement | null;
      if (target && ["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName)) return;
      if (!meta || !keysEnabled) return;
      if (e.key >= "1" && e.key <= "4") {
        const m = MODALITY_ORDER[parseInt(e.key, 10) - 1];
        if (m) setModality(m);
        return;
      }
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
      moveSlice(ribbonPlane, delta);
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [meta, keysEnabled, ribbonPlane, moveSlice]);

  // The twin is built only while its tile is mounted (a worker pass over a
  // full volume is not free) and only once every modality has arrived, so the
  // brain shell reflects the whole case, not a partial one.
  const twinMounted = layout === "focus";
  const twinInput: BrainTwinInput | null = useMemo(() => {
    if (!twinMounted || !detail) return null;
    const modalityVolumes = Object.values(data.volumes)
      .map((v) => v?.data)
      .filter((d): d is Uint8Array => d != null);
    if (modalityVolumes.length < 4) return null;
    const tumour = data.labelMask ?? data.predictionMask;
    return {
      caseId: detail.meta.case_id, // the data's own id, never the selection
      shape: detail.meta.shape,
      spacing: detail.meta.spacing,
      modalityVolumes: opaque(modalityVolumes),
      tumorMask: opaque(tumour?.data ?? null),
      tumorSource: data.labelMask ? "label" : data.predictionMask ? "prediction" : null,
    };
  }, [twinMounted, detail, data.volumes, data.labelMask, data.predictionMask]);

  function stage(id: string) {
    if (id === "twin" || PLANES.includes(id as Plane)) {
      setStageId(id as "twin" | Plane);
      if (id !== "twin") setLastPlane(id as Plane);
      setLayout("focus");
    }
  }

  function chooseLens(next: Lens) {
    setWantedLens(next);
    // Asking for the uncertainty layer is asking to read its colour scale.
    if (next === "uncertainty") setTab("legend");
  }

  // "Scan view" = the three slices side by side; "3D twin" = the twin on the stage.
  const view: StageView = layout === "focus" && stageId === "twin" ? "twin" : "scan";
  function chooseView(next: StageView) {
    if (next === "twin") {
      setStageId("twin");
      setLayout("focus");
    } else {
      setLayout("slices");
    }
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
    readout: `${indices[plane]} / ${Math.max(counts[plane] - 1, 0)}`,
    content: (mode) => (
      <SliceCanvas
        plane={plane}
        planeLabel={PLANE_LABEL[plane]}
        sliceIndex={indices[plane]}
        shape={meta?.shape ?? null}
        image={opaque(data.volumes[modality]?.data)}
        predictionMask={opaque(data.predictionMask?.data)}
        labelMask={opaque(data.labelMask?.data)}
        uncertainty={opaque(data.uncertainty?.data)}
        overlayMode={compare}
        showTruthOutline={showOutline}
        overlayOpacity={opacity}
        showUncertainty={showUncertainty}
        uncertaintyOpacity={UNCERTAINTY_OPACITY}
        focusable={mode !== "thumb"}
        controlsBelow={mode === "tile" && plane === "axial"}
      />
    ),
    overlay: (mode) => (mode === "stage" || (mode === "tile" && plane === "axial") ? modalityChips : null),
  });

  const twinItem: StageItem = {
    id: "twin",
    label: "3D twin",
    content: () => (
      // The scene stays mounted while the case loads (a new WebGL context per
      // case switch is the expensive part); the placeholder just covers it,
      // and the scene shows the same one (loadingSlot) while it meshes.
      <div className="relative h-full w-full bg-surface-panel">
        <BrainTwinScene input={twinInput} loadingSlot={<TwinPlaceholder />} />
        {twinInput === null && (
          <div className="absolute inset-0">
            <TwinPlaceholder />
          </div>
        )}
      </div>
    ),
  };

  const items: StageItem[] = [...(layout === "slices" ? [] : [twinItem]), ...PLANES.map(sliceItem)];

  const stageClass =
    layout === "slices"
      ? "md:h-[56vh] xl:h-auto xl:min-h-0 xl:flex-1"
      : "h-[60vh] min-h-[22rem] md:h-[56vh] xl:h-auto xl:min-h-0 xl:flex-1";

  const profilePlane = data.profile?.planes[ribbonPlane];
  const progress = loadProgress(data);

  return (
    <div className="flex flex-none flex-col xl:min-h-0 xl:flex-1 xl:flex-row">
      <Entrance order={1} className="flex min-w-0 flex-none flex-col gap-3 p-3 xl:min-h-0 xl:flex-1">
        <CompareBar
          compare={compare}
          onCompare={setWantedCompare}
          hasLabel={hasLabel}
          hasPrediction={hasPrediction}
          lens={lens}
          onLens={chooseLens}
          hasLogits={hasLogits}
          view={view}
          onView={chooseView}
          opacity={opacity}
          onOpacity={setOpacity}
        />
        <Explainer
          compare={compare}
          lens={lens}
          hasLabel={hasLabel}
          showOutline={showOutline}
          onToggleOutline={() => setShowOutline((v) => !v)}
        />

        <div className={`relative ${stageClass}`}>
          <StageGrid layout={layout} stageId={stageId} items={items} onStage={stage} />
          {/* Determinate (we know how many artifacts are outstanding): a hairline
              along the top of the stage. The percentage is in the header. */}
          {loading && (
            <div
              aria-hidden="true"
              className="pointer-events-none absolute inset-x-0 top-0 z-20 h-0.5 origin-left bg-brand-primary transition-transform duration-200 ease-out motion-reduce:transition-none"
              style={{ transform: `scaleX(${progress})` }}
            />
          )}
        </div>

        <SliceRibbon
          planeLabel={PLANE_LABEL[ribbonPlane]}
          sliceCount={counts[ribbonPlane]}
          currentIndex={indices[ribbonPlane]}
          onScrub={(i) => setSlice(ribbonPlane, i)}
          tumor={profilePlane?.tumor ?? EMPTY_PROFILE}
          error={profilePlane?.error ?? null}
          entropy={profilePlane?.entropy ?? null}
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
          label="Case details"
          tabs={TABS}
          panels={{
            accuracy: <AccuracyPanel metrics={detail?.metrics ?? null} loading={detail === null} />,
            volume: <VolumePanel regions={detail?.regions ?? null} loading={detail === null} />,
            legend: (
              <Legend
                overlayMode={compare}
                showUncertainty={showUncertainty}
                hasLabel={hasLabel}
                uncertaintyKind={data.uncertainty?.kind ?? null}
              />
            ),
          }}
        />
      </Entrance>
    </div>
  );
}
