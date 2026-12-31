// The digital twin: a real 3D reconstruction of WHICHEVER case is currently
// selected in the tool, not a fixed demo case. The brain shell is a
// surface-nets isosurface of that case's own skull-stripped nonzero-voxel
// mask; the tumour sub-structures are the same treatment applied to its
// real label (or, if this case has no ground truth, its real saved
// prediction) - both computed in a Web Worker (workers/twinMesh.worker.ts)
// from the exact volumes useCaseData already fetched, so a different case
// selection produces a genuinely different tumour, sized and shaped as it
// really is.
//
// The twin can also be PAINTED with the same per-voxel layers the 2D slice
// view shows (predictive entropy, the conformal band, Grad-CAM) - each
// tumour class's mesh vertices are coloured by that layer's value sampled
// one voxel inward from the surface (see lib/vertexScalars.ts for why: a
// vertex sits exactly on the class boundary, where an entropy-like quantity
// is maximal by construction, so sampling AT the surface would paint every
// tumour uniformly "maximally uncertain" and say nothing). Switching which
// layer is active never re-runs the surface-nets mesh pass - only a cheap
// resample against geometry the worker already computed - because the mesh
// shape does not depend on which layer is being displayed.
//
// Interaction: drag to orbit, scroll/pinch to zoom (drei OrbitControls),
// click a hemisphere to slide the brain apart, click a tumour
// sub-structure to dolly in and read its real volume for this case.
//
// DIRECTED mode (the optional `shot` prop, see lib/twinShots.ts): a parent -
// the scroll-driven report page - scripts the camera and what is visible, and
// the scene animates to each shot. With no shot (or null) none of that code
// runs and the scene behaves exactly as described above. `chrome="minimal"`
// hides the scene's own overlay UI so the parent can draw its own.
import { Suspense, useEffect, useMemo, useRef, useState, type ReactNode, type RefObject } from "react";
import { Canvas, useFrame, type ThreeEvent } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import type { AtlasStructureRow, ConformalMeta } from "../api";
import { hexToRgb } from "../lib/colors";
import { scalarsToColors, type VertexLayerKind } from "../lib/vertexColors";
import { structureRow } from "../lib/atlasSelection";
import { meshCavity } from "../lib/cavityMesh";
import { Opaque, opaque } from "../lib/opaque";
import { structureColor } from "../lib/structureColors";
import { splitIndexAtMidline } from "../lib/twinGeometry";
import {
  applyStructure,
  applyTumour,
  createAppearanceState,
  createRegistry,
  restoreAppearance,
  stepAppearance,
} from "../lib/twinAppearance";
import {
  FLIGHT_LAMBDA,
  boundsCenterRadius,
  dampAngle,
  focusKey,
  resolveFocusBounds,
  turntableStep,
  unionBounds,
  type Bounds,
  type TwinShot,
} from "../lib/twinShots";
import { usePrefersReducedMotion } from "../lib/usePrefersReducedMotion";
import { ByPointer } from "./ByPointer";
import type {
  TwinMeshRequest,
  TwinMeshResult,
  TwinSampleRequest,
  TwinSampleResult,
  TwinStructuresRequest,
  TwinStructuresResult,
} from "../workers/twinMesh.worker";
import { Legend } from "./Legend";
import { SHOT_MAX_DISTANCE, SHOT_MIN_DISTANCE, TwinShotRig } from "./TwinShotRig";
import { SideLetter } from "./SideLetter";
import { TwinMidline } from "./TwinMidline";

export type ClassName = "necrotic" | "oedema" | "enhancing";

const CLASS_HEX: Record<ClassName, string> = {
  necrotic: "#56B4E9",
  oedema: "#009E73",
  enhancing: "#D55E00",
};
const CLASS_LABEL: Record<ClassName, string> = {
  necrotic: "Necrotic core",
  oedema: "Oedema",
  enhancing: "Enhancing tumour",
};

interface MeshBuf {
  position: Float32Array;
  normal: Float32Array;
  index: Uint32Array;
}

function toGeometry(buf: MeshBuf): THREE.BufferGeometry {
  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.BufferAttribute(buf.position, 3));
  geom.setAttribute("normal", new THREE.BufferAttribute(buf.normal, 3));
  geom.setIndex(new THREE.BufferAttribute(buf.index, 1));
  return geom;
}

/** The patient's side: right is scene X < 0 (twinGeometry.ts). */
type Side = "right" | "left";

/** A mesh cut at the midline. Each half has GPU buffers of its own, so it can be freed alone; null for an empty half. */
function splitGeometry(geom: THREE.BufferGeometry): Record<Side, THREE.BufferGeometry | null> {
  const position = geom.getAttribute("position").array as Float32Array;
  const normal = geom.getAttribute("normal").array as Float32Array;
  const { right, left } = splitIndexAtMidline(position, geom.getIndex()!.array);
  const half = (index: Uint32Array) => (index.length > 0 ? toGeometry({ position, normal, index }) : null);
  return { right: half(right), left: half(left) };
}

function rgbToThreeColor(hex: string): THREE.Color {
  const [r, g, b] = hexToRgb(hex);
  return new THREE.Color(r / 255, g / 255, b / 255);
}

/** structureColor's [0,1] RGB triple as a CSS hex string, for the legend/detail-card swatches (three.js meshes use structureColor directly - see TwinModel.renderStructureMesh). */
function structureColorHex(index: number): string {
  const [r, g, b] = structureColor(index);
  const toHex = (c: number) =>
    Math.round(c * 255)
      .toString(16)
      .padStart(2, "0");
  return `#${toHex(r)}${toHex(g)}${toHex(b)}`;
}

export interface BrainTwinInput {
  caseId: string;
  shape: [number, number, number];
  spacing: [number, number, number];
  // Opaque-wrapped (lib/opaque.ts): React dev enumerates every index of a raw
  // typed array in a changed prop, which cost seconds per render.
  modalityVolumes: Opaque<Uint8Array[]>;
  tumorMask: Opaque<Uint8Array> | null;
  tumorSource: "label" | "prediction" | null;
}

/**
 * The one scalar layer currently selected to paint the tumour meshes.
 * `kind` is the exact backend `X-Uncertainty-Kind` value and decides how
 * `scalarsToColors` colours it. `key` is a separate cache key because two
 * buffers can share a `kind` (the conformal band and Grad-CAM are each
 * fetched for both the WT and TC regions) - keying the scene's scalar cache
 * by `kind` alone would let switching WT<->TC silently reuse the wrong
 * region's stale scalars, so the caller (ClinicalStudyViewer) passes its own
 * selector value (e.g. `"band_wt"`) as `key` to force a fresh sample on
 * every region switch.
 */
export interface TwinActiveLayer {
  key: string;
  kind: VertexLayerKind;
  data: Opaque<Uint8Array>;
  /** Conformal operating point, only used to label the legend. */
  conformal?: ConformalMeta | null;
}

interface TwinGeometries {
  /** The patient's RIGHT hemisphere: the scene X < 0 half (+X = patient left, twinGeometry.ts). */
  brainRight: THREE.BufferGeometry;
  /** The patient's LEFT hemisphere: the scene X >= 0 half. */
  brainLeft: THREE.BufferGeometry;
  tumor: Partial<Record<ClassName, THREE.BufferGeometry>>;
}

/** Atlas structure shells to draw - see BrainTwinSceneProps.atlas for the field meanings. */
export interface TwinAtlasInput {
  volume: Opaque<Uint8Array>;
  selection: number[];
  table: AtlasStructureRow[];
}

// Module-level LRU of worker mesh results, so remounting the scene (view
// switch) or revisiting a recent case does not re-mesh. The buffers in a
// result were transferred to the main thread by the worker, so the main
// thread owns them; they are never posted back to the worker with a
// transfer list (the "sample" request structured-clones voxelGeometry).
const MESH_LRU_SIZE = 5;
const meshLru = new Map<string, TwinMeshResult>();

/** Everything that defines the meshed input: case/job id, which mask fed the tumour surfaces, and the grid shape. */
function meshKey(input: BrainTwinInput): string {
  return `${input.caseId}|${input.tumorSource ?? "none"}|${input.shape.join("x")}`;
}
function lruGet(key: string): TwinMeshResult | undefined {
  const hit = meshLru.get(key);
  if (hit) {
    meshLru.delete(key);
    meshLru.set(key, hit); // refresh recency
  }
  return hit;
}
function lruSet(key: string, value: TwinMeshResult): void {
  meshLru.delete(key);
  meshLru.set(key, value);
  while (meshLru.size > MESH_LRU_SIZE) {
    const oldest = meshLru.keys().next().value;
    if (oldest === undefined) break;
    meshLru.delete(oldest);
  }
}

/**
 * Owns the worker, dispatches one mesh job per case, and caches results by
 * case id. Also resolves `activeLayer`'s scalars for the current case: if
 * they were not already included in the case's mesh response (e.g. the
 * layer was picked after the mesh finished), it sends a cheap "sample"
 * message that reuses the mesh's own voxel geometry instead of re-meshing.
 * And, when `atlas` names a non-empty selection, meshes those atlas
 * structures against the case's own scene frame (see TwinMeshResult.frame),
 * again without re-meshing the brain or tumour.
 */
function useTwinMesh(
  input: BrainTwinInput | null,
  activeLayer: TwinActiveLayer | null,
  atlas: TwinAtlasInput | null,
): {
  result: TwinMeshResult | null;
  geometries: TwinGeometries | null;
  computing: boolean;
  /** activeLayer's per-class scalars for the CURRENT case, or null if there is no active layer or its scalars have not arrived yet. */
  activeLayerScalars: Partial<Record<ClassName, Float32Array>> | null;
  /** Meshed shells for the CURRENT case + atlas.selection, or null if atlas is absent/empty or not yet meshed. */
  structureGeometries: Map<number, THREE.BufferGeometry> | null;
  structuresComputing: boolean;
} {
  const workerRef = useRef<Worker | null>(null);
  // Base mesh geometry lives in the module-level meshLru above - independent
  // of which layer is active, so switching layers never touches it.
  // Sampled scalars per case, then per the caller's `key` (see
  // TwinActiveLayer's docstring on why `key` and not `kind`).
  const layerCacheRef = useRef<Map<string, Map<string, Partial<Record<ClassName, Float32Array>>>>>(new Map());
  // Meshed atlas structures per case, then per selection key
  // (`selection.join(",")` - a different selection is a different set of
  // shells, but revisiting a previously-seen selection, e.g. switching case
  // and back, is free).
  const structuresCacheRef = useRef<Map<string, Map<string, TwinStructuresResult["structures"]>>>(new Map());
  const requestIdRef = useRef(0);
  // A "structures" request shares this same requestId counter with "mesh"
  // and "sample" requests (see the pendingRef type below), so the two
  // request kinds serialise against each other rather than racing - a
  // structures request fired just after a sample request will simply wait
  // its turn. Both are cheap compared to the initial mesh pass, so this is
  // acceptable rather than needing its own independent id space.
  const pendingRef = useRef<{
    type: "mesh" | "sample" | "structures";
    caseId: string;
    key?: string;
    meshKey?: string;
  } | null>(null);
  // Read inside the mesh-request effect without adding activeLayer as a
  // dependency - that effect must stay keyed on caseId alone (a case switch
  // is the only thing that should trigger a re-mesh).
  const activeLayerRef = useRef(activeLayer);
  const [result, setResult] = useState<TwinMeshResult | null>(null);
  const [computing, setComputing] = useState(false);
  // layerCacheRef is a plain ref (mutated off the React render cycle by the
  // worker's onmessage), so bump this to force activeLayerScalars to
  // recompute after a sample response lands.
  const [layerVersion, setLayerVersion] = useState(0);
  // Same idea as layerVersion, but for structuresCacheRef - forces
  // structureGeometries to recompute after a "structures" response lands.
  const [structuresVersion, setStructuresVersion] = useState(0);
  const [structuresComputing, setStructuresComputing] = useState(false);

  useEffect(() => {
    activeLayerRef.current = activeLayer;
  }, [activeLayer]);

  useEffect(() => {
    workerRef.current = new Worker(new URL("../workers/twinMesh.worker.ts", import.meta.url), {
      type: "module",
    });
    workerRef.current.onmessage = (e: MessageEvent<TwinMeshResult | TwinSampleResult | TwinStructuresResult>) => {
      const data = e.data;
      if (data.requestId !== requestIdRef.current) return; // stale response from a superseded request
      const pending = pendingRef.current;

      if ("kind" in data && data.kind === "sample") {
        // A sample request only ever carries ONE layer, so its single
        // entry is the one being resolved.
        const perClass = Object.values(data.layerScalars)[0];
        if (perClass && pending?.type === "sample" && pending.key && pending.meshKey) {
          let caseLayers = layerCacheRef.current.get(pending.meshKey);
          if (!caseLayers) {
            caseLayers = new Map();
            layerCacheRef.current.set(pending.meshKey, caseLayers);
          }
          caseLayers.set(pending.key, perClass);
          setLayerVersion((v) => v + 1);
        }
        setComputing(false);
        return;
      }

      if ("kind" in data && data.kind === "structures") {
        if (pending?.type === "structures" && pending.key && pending.meshKey) {
          let caseStructures = structuresCacheRef.current.get(pending.meshKey);
          if (!caseStructures) {
            caseStructures = new Map();
            structuresCacheRef.current.set(pending.meshKey, caseStructures);
          }
          caseStructures.set(pending.key, data.structures);
          setStructuresVersion((v) => v + 1);
        }
        setStructuresComputing(false);
        return;
      }

      if (pending?.type === "mesh" && pending.meshKey) lruSet(pending.meshKey, data);
      // The mesh request may itself have carried the active layer (see the
      // request-building effect below) - fold its result into the same
      // per-key cache a later "sample" response would use, so the two paths
      // are indistinguishable to activeLayerScalars.
      if (data.layerScalars && pending?.type === "mesh" && pending.key && pending.meshKey) {
        const perClass = Object.values(data.layerScalars)[0];
        if (perClass) {
          let caseLayers = layerCacheRef.current.get(pending.meshKey);
          if (!caseLayers) {
            caseLayers = new Map();
            layerCacheRef.current.set(pending.meshKey, caseLayers);
          }
          caseLayers.set(pending.key, perClass);
        }
      }
      setResult(data);
      setComputing(false);
    };
    return () => workerRef.current?.terminate();
  }, []);

  // Mesh request: fires only on a case switch. Always asks the worker to
  // keep voxel geometry (`keepVoxelGeometry: true`) so a later layer switch
  // can be served by a "sample" message instead of a re-mesh, and includes
  // whichever layer is active right now so the common case (a layer is
  // already selected when a new case loads) costs zero extra round trips.
  useEffect(() => {
    if (!input) {
      setResult(null);
      return;
    }
    const key = meshKey(input);
    const cached = lruGet(key);
    if (cached) {
      setResult(cached);
      setComputing(false);
      return;
    }
    requestIdRef.current += 1;
    setComputing(true);
    const layer = activeLayerRef.current;
    pendingRef.current = { type: "mesh", caseId: input.caseId, key: layer?.key, meshKey: key };
    const request: TwinMeshRequest = {
      requestId: requestIdRef.current,
      caseId: input.caseId,
      shape: input.shape,
      // The worker uses `spacing` only to convert voxel counts to mL for
      // `classVolumesMl` - the mesh geometry itself assumes every case sits
      // on the 1 mm SRI24 grid, which holds for both the research (`/cases`)
      // and clinical (`/clinical/jobs`) paths, so spacing never rescales the
      // isosurface itself.
      spacing: input.spacing,
      modalityVolumes: input.modalityVolumes.value,
      tumorMask: input.tumorMask?.value ?? null,
      tumorSource: input.tumorSource,
      scalarLayers: layer ? { [layer.kind]: layer.data.value } : undefined,
      keepVoxelGeometry: true,
    };
    // Deliberately NOT transferred: these are the SAME ArrayBuffers
    // useCaseData handed to the 2D viewport (Viewport.tsx / SliceRibbon.tsx
    // read caseData.volumes[modality].data directly). Transferring them
    // would detach them from the main thread and blank out the 2D view the
    // moment the twin computes. A structured-clone copy costs more, but the
    // 2D viewport must keep working while the twin is open.
    workerRef.current?.postMessage(request);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [input?.caseId, input?.tumorSource]);

  // Layer request: fires whenever the active layer changes (or a cached
  // case turns out not to have this layer's scalars yet) - never re-meshes,
  // only resamples the case's already-computed voxel geometry.
  useEffect(() => {
    if (!input || !activeLayer) return;
    const cachedMesh = lruGet(meshKey(input));
    if (!cachedMesh || !cachedMesh.voxelGeometry) return; // mesh not ready yet; the mesh effect above will carry this layer once it lands
    const caseLayers = layerCacheRef.current.get(meshKey(input));
    if (caseLayers?.has(activeLayer.key)) return; // already sampled

    requestIdRef.current += 1;
    pendingRef.current = { type: "sample", caseId: input.caseId, key: activeLayer.key, meshKey: meshKey(input) };
    const request: TwinSampleRequest = {
      kind: "sample",
      requestId: requestIdRef.current,
      caseId: input.caseId,
      shape: input.shape,
      layers: { [activeLayer.kind]: activeLayer.data.value },
      voxelGeometry: cachedMesh.voxelGeometry,
    };
    workerRef.current?.postMessage(request);
  }, [input, activeLayer, result]);

  // Structures request: fires whenever the case, the atlas volume, or the
  // selection changes (or a cached case turns out not to have THIS selection
  // meshed yet) - never re-meshes the brain/tumour, only meshes the newly
  // selected structures against the case's own scene frame (result.frame).
  useEffect(() => {
    if (!input || !atlas || atlas.selection.length === 0) return;
    const cachedMesh = lruGet(meshKey(input));
    if (!cachedMesh) return; // mesh (and its frame) not ready yet
    const key = atlas.selection.join(",");
    const caseStructures = structuresCacheRef.current.get(meshKey(input));
    if (caseStructures?.has(key)) return; // already meshed

    requestIdRef.current += 1;
    setStructuresComputing(true);
    pendingRef.current = { type: "structures", caseId: input.caseId, key, meshKey: meshKey(input) };
    const request: TwinStructuresRequest = {
      kind: "structures",
      requestId: requestIdRef.current,
      caseId: input.caseId,
      shape: input.shape,
      // Deliberately NOT transferred (see TwinStructuresRequest's docstring)
      // - the caller (the report/atlas panel a later unit wires up) keeps
      // its own copy of this volume for the next selection change.
      atlas: atlas.volume.value,
      selection: atlas.selection,
      frame: cachedMesh.frame,
    };
    workerRef.current?.postMessage(request);
  }, [input, atlas, result]);

  const geometries = useMemo<TwinGeometries | null>(() => {
    if (!result) return null;
    const tumor: Partial<Record<ClassName, THREE.BufferGeometry>> = {};
    for (const [name, buf] of Object.entries(result.tumor)) {
      if (buf) tumor[name as ClassName] = toGeometry(buf);
    }
    return {
      brainRight: toGeometry(result.brainRight),
      brainLeft: toGeometry(result.brainLeft),
      tumor,
    };
  }, [result]);

  // Free the GPU buffers of a replaced / unmounted geometry set. Keyed on the
  // geometries object itself, so the cleanup only runs for the set that is
  // being replaced, never for the one the next render uses.
  useEffect(() => {
    if (!geometries) return;
    return () => {
      geometries.brainRight.dispose();
      geometries.brainLeft.dispose();
      for (const g of Object.values(geometries.tumor)) g?.dispose();
    };
  }, [geometries]);

  const activeLayerScalars = useMemo(() => {
    if (!input || !activeLayer) return null;
    return layerCacheRef.current.get(meshKey(input))?.get(activeLayer.key) ?? null;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [input?.caseId, input?.tumorSource, activeLayer, layerVersion, result]);

  const structureGeometries = useMemo(() => {
    if (!input || !atlas || atlas.selection.length === 0) return null;
    const key = atlas.selection.join(",");
    const structures = structuresCacheRef.current.get(meshKey(input))?.get(key);
    if (!structures) return null;
    const out = new Map<number, THREE.BufferGeometry>();
    for (const [indexStr, buf] of Object.entries(structures)) {
      out.set(Number(indexStr), toGeometry(buf));
    }
    return out;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [input?.caseId, input?.tumorSource, atlas, structuresVersion]);

  useEffect(() => {
    if (!structureGeometries) return;
    return () => {
      for (const g of structureGeometries.values()) g.dispose();
    };
  }, [structureGeometries]);

  return {
    result,
    geometries,
    computing,
    activeLayerScalars,
    structureGeometries,
    structuresComputing,
  };
}

// geometries / colorsByClass / structureGeometries are Opaque-wrapped: a
// BufferGeometry's own enumerable keys reach its typed arrays, which React's
// dev prop-diffing would walk (see lib/opaque.ts).
interface TwinModelProps {
  geometries: Opaque<NonNullable<ReturnType<typeof useTwinMesh>["geometries"]>>;
  separated: boolean;
  onToggleSeparate: () => void;
  selected: ClassName | null;
  onSelect: (c: ClassName | null) => void;
  /** Per-class vertex RGB from scalarsToColors, or absent/no-entry -> that class keeps its flat class colour. */
  colorsByClass: Opaque<Partial<Record<ClassName, Float32Array>>> | null;
  /** Meshed atlas structure shells to render, keyed by atlas index, or null when none are selected/ready. */
  structureGeometries: Opaque<Map<number, THREE.BufferGeometry>> | null;
  /** Atlas index to draw more opaque/emissive, or null/absent for none. */
  highlightedStructure?: number | null;
  /** Fired on a shell click (its index) or on empty space (null, via the canvas's onPointerMissed). */
  onStructureSelect?: (index: number | null) => void;
  /** Directed mode: the shot whose opacities / glow / midline the model fades toward; absent = today's static look. */
  shot?: TwinShot | null;
  /** prefers-reduced-motion: directed fades jump instead of animating, and the turntable does not run. */
  reducedMotion?: boolean;
  /** Set by the parent's OrbitControls (any drag, wheel or pinch); the turntable stays stopped once true. */
  userControlRef: RefObject<boolean>;
  /** Brain bounding box: places the side letters and sizes the mid-sagittal plane (directed mode only). */
  brainBounds?: Bounds | null;
  cavityGeometry?: Opaque<THREE.BufferGeometry> | null;
}

const HEMISPHERE_GAP = 0.55;
// A cool light grey, far from every tumour class and heat ramp colour.
const CAVITY_COLOR = 0xc9ced6;
// Selection highlight when a class is vertex-painted: white rather than the
// class hue, so the glow reads as "selected" without fighting the layer's
// own colour ramp (which the class hue would, since it's what painting
// replaces).
const PAINTED_EMISSIVE = new THREE.Color(0xffffff);

function TwinModel({
  geometries: geometriesHandle,
  separated,
  onToggleSeparate,
  selected,
  onSelect,
  colorsByClass: colorsHandle,
  structureGeometries: structureHandle,
  highlightedStructure = null,
  onStructureSelect,
  shot = null,
  reducedMotion = false,
  userControlRef,
  brainBounds = null,
  cavityGeometry = null,
}: TwinModelProps) {
  const geometries = geometriesHandle.value;
  const colorsByClass = colorsHandle?.value ?? null;
  const structureGeometries = structureHandle?.value ?? null;
  const groupRef = useRef<THREE.Group>(null);
  const rightRef = useRef<THREE.Group>(null);
  const leftRef = useRef<THREE.Group>(null);

  // Directed mode only. `registry` lists the meshes the director fades;
  // `appearance` holds the values currently on screen (see twinAppearance.ts).
  const directed = shot !== null;
  const [registry] = useState(createRegistry);
  const [appearance] = useState(createAppearanceState);

  useFrame((_, delta) => {
    if (groupRef.current) {
      if (directed) {
        // A directed shot's anatomical views assume the model has not been
        // spun, so ease any leftover turntable rotation back to zero (the
        // short way round) and leave the turning to the camera.
        groupRef.current.rotation.y = reducedMotion
          ? 0
          : dampAngle(groupRef.current.rotation.y, 0, FLIGHT_LAMBDA, delta);
      } else {
        groupRef.current.rotation.y += turntableStep(delta, {
          reducedMotion,
          userInteracted: userControlRef.current,
        });
      }
    }
    if (shot) {
      stepAppearance(registry, appearance, shot, {
        shellBack: shellBackMaterial,
        shellFront: shellFrontMaterial,
        selected,
        highlighted: highlightedStructure,
        dt: delta,
        snap: reducedMotion,
      });
    }
    const targetShift = separated ? HEMISPHERE_GAP : 0;
    if (rightRef.current) {
      rightRef.current.position.x = THREE.MathUtils.damp(rightRef.current.position.x, -targetShift, 4, delta);
    }
    if (leftRef.current) {
      leftRef.current.position.x = THREE.MathUtils.damp(leftRef.current.position.x, targetShift, 4, delta);
    }
  });

  // Two-pass transparency: rendering the shell with DoubleSide in a single
  // pass causes near-parallel triangles to overlap additively at glancing
  // angles, producing bright streaks (the white ray artifacts). Splitting
  // into a BackSide pass (drawn first, the far wall) and a FrontSide pass
  // (drawn second, the near wall) eliminates self-overlap because each pass
  // only draws one face per triangle. polygonOffset on the back pass pushes
  // it slightly behind, preventing z-fighting at shallow angles.
  const shellBackMaterial = useMemo(
    () =>
      new THREE.MeshStandardMaterial({
        color: 0xe7eaee,
        transparent: true,
        opacity: 0.12,
        roughness: 0.6,
        metalness: 0,
        side: THREE.BackSide,
        depthWrite: false,
        polygonOffset: true,
        polygonOffsetFactor: 1,
        polygonOffsetUnits: 1,
      }),
    [],
  );
  const shellFrontMaterial = useMemo(
    () =>
      new THREE.MeshStandardMaterial({
        color: 0xe7eaee,
        transparent: true,
        opacity: 0.16,
        roughness: 0.6,
        metalness: 0,
        side: THREE.FrontSide,
        depthWrite: false,
      }),
    [],
  );

  // Free the shell materials' GPU programs when replaced / on unmount.
  useEffect(() => () => shellBackMaterial.dispose(), [shellBackMaterial]);
  useEffect(() => () => shellFrontMaterial.dispose(), [shellFrontMaterial]);

  // Leaving directed mode: hand every mesh back to its undirected look. The
  // JSX below does not re-apply props that did not change, so without this a
  // faded tumour would stay faded after the shot is removed.
  const latestRef = useRef({ selected, highlightedStructure });
  useEffect(() => {
    latestRef.current = { selected, highlightedStructure };
  });
  useEffect(() => {
    if (!directed) return;
    return () => {
      restoreAppearance(registry, appearance, {
        shellBack: shellBackMaterial,
        shellFront: shellFrontMaterial,
        selected: latestRef.current.selected,
        highlighted: latestRef.current.highlightedStructure,
      });
    };
  }, [directed, registry, appearance, shellBackMaterial, shellFrontMaterial]);

  const tumorClasses = Object.keys(geometries.tumor) as ClassName[];

  // Apart, the tumour and the cavity are cut at the midline and each part moves
  // with its own hemisphere, as the atlas shells do: nothing disappears, and a
  // tumour that crosses the midline opens to show its layers.
  const cavity = cavityGeometry?.value ?? null;
  const halves = useMemo(() => {
    if (!separated) return null;
    const tumor: Partial<Record<ClassName, ReturnType<typeof splitGeometry>>> = {};
    for (const [cls, geom] of Object.entries(geometries.tumor)) tumor[cls as ClassName] = splitGeometry(geom);
    return { tumor, cavity: cavity && splitGeometry(cavity) };
  }, [separated, geometries, cavity]);
  useEffect(() => {
    if (!halves) return;
    return () => {
      for (const pair of [...Object.values(halves.tumor), halves.cavity]) {
        pair?.right?.dispose();
        pair?.left?.dispose();
      }
    };
  }, [halves]);

  // Which hemisphere group each structure shell belongs to, so it slides
  // apart WITH that hemisphere when the brain is separated (same rule the
  // worker's splitMesh uses for the brain itself). twinGeometry.ts defines
  // +X = patient LEFT, so scene X < 0 is the patient's RIGHT hemisphere and
  // X >= 0 the patient's LEFT. The names here follow the patient, not the
  // screen. Computed once per structureGeometries change via
  // computeBoundingBox() rather than on every frame - a structure shell's
  // geometry never moves once meshed, only the group it sits in does.
  const structureSides = useMemo(() => {
    const sides = new Map<number, Side>();
    if (!structureGeometries) return sides;
    for (const [index, geom] of structureGeometries) {
      geom.computeBoundingBox();
      const bbox = geom.boundingBox;
      const centerX = bbox ? (bbox.min.x + bbox.max.x) / 2 : 0;
      sides.set(index, centerX < 0 ? "right" : "left");
    }
    return sides;
  }, [structureGeometries]);

  const rightStructures: [number, THREE.BufferGeometry][] = [];
  const leftStructures: [number, THREE.BufferGeometry][] = [];
  if (structureGeometries) {
    for (const [index, geom] of structureGeometries) {
      (structureSides.get(index) === "right" ? rightStructures : leftStructures).push([index, geom]);
    }
  }

  // Translucent atlas structure shell: opacity/emissive step up when this
  // index is the highlighted one (report-table hover/click, controlled by
  // the parent), same pattern as the tumour meshes' own selected-vs-not
  // emissiveIntensity step below. `stopPropagation` keeps a shell click from
  // also toggling hemisphere separation (the click would otherwise bubble to
  // the hemisphere group's own onClick).
  const renderStructureMesh = (index: number, geom: THREE.BufferGeometry) => {
    const isHighlighted = highlightedStructure === index;
    const [r, g, b] = structureColor(index);
    const color = new THREE.Color(r, g, b);
    return (
      <mesh
        key={`structure-${index}`}
        geometry={geom}
        ref={(mesh) => {
          // Directed mode fades shells imperatively; register this one and put
          // it on the value the director is at right now (a shell that meshes
          // late starts invisible and fades in rather than popping).
          if (!mesh) return;
          registry.structure.set(index, mesh);
          if (directed) applyStructure(registry, appearance, index);
          return () => {
            if (registry.structure.get(index) === mesh) registry.structure.delete(index);
          };
        }}
        onClick={(e: ThreeEvent<MouseEvent>) => {
          e.stopPropagation();
          onStructureSelect?.(index);
        }}
      >
        <meshStandardMaterial
          transparent
          opacity={isHighlighted ? 0.55 : 0.28}
          roughness={0.5}
          depthWrite={false}
          side={THREE.DoubleSide}
          color={color}
          emissive={color}
          emissiveIntensity={isHighlighted ? 0.35 : 0.08}
        />
      </mesh>
    );
  };

  // Imperative, not a JSX attribute prop: BufferGeometry attributes are
  // mutated directly (same pattern toGeometry already uses for
  // position/normal/index), and this needs to re-run whenever EITHER the
  // mesh geometry OR the active layer's colours change, independently of
  // each other. `deleteAttribute` (rather than leaving stale colours
  // attached) is what lets a class fall back to its flat colour the moment
  // no layer is active, or the moment this class has no scalars for the
  // active layer.
  useEffect(() => {
    for (const cls of Object.keys(geometries.tumor) as ClassName[]) {
      const colors = colorsByClass?.[cls];
      for (const geom of [geometries.tumor[cls], halves?.tumor[cls]?.right, halves?.tumor[cls]?.left]) {
        if (!geom) continue;
        if (colors) {
          geom.setAttribute("color", new THREE.BufferAttribute(colors, 3));
        } else if (geom.hasAttribute("color")) {
          geom.deleteAttribute("color");
        }
      }
    }
  }, [geometries, colorsByClass, halves]);

  // One tumour class: its whole surface, or (apart) the part on one side.
  const renderTumour = (cls: ClassName, geometry: THREE.BufferGeometry, part: Side | "whole") => {
    const painted = Boolean(colorsByClass?.[cls]);
    return (
      <mesh
        // `painted` in the key remounts the material when painting toggles:
        // `vertexColors` changes the compiled shader (USE_COLOR), so an
        // existing MeshStandardMaterial cannot be mutated in place.
        key={`${cls}-${painted}-${part}`}
        geometry={geometry}
        ref={(mesh) => {
          if (!mesh) return;
          registry.tumour.set(cls, mesh);
          if (directed) applyTumour(registry, appearance, cls);
          return () => {
            if (registry.tumour.get(cls) === mesh) registry.tumour.delete(cls);
          };
        }}
        onClick={(e: ThreeEvent<MouseEvent>) => {
          e.stopPropagation();
          onSelect(selected === cls ? null : cls);
        }}
      >
        <meshStandardMaterial
          vertexColors={painted}
          color={painted ? 0xffffff : rgbToThreeColor(CLASS_HEX[cls])}
          roughness={0.35}
          metalness={0.05}
          emissive={painted ? PAINTED_EMISSIVE : rgbToThreeColor(CLASS_HEX[cls])}
          emissiveIntensity={selected === cls ? 0.35 : 0.08}
          // A half is open at the midline, so its inside shows too.
          side={part === "whole" ? THREE.FrontSide : THREE.DoubleSide}
        />
      </mesh>
    );
  };

  // The resection cavity is not tumour: matte, translucent, neutral. It goes in
  // the OPAQUE pass with its own blending, drawn first and without writing
  // depth, so every tumour surface paints over it wherever they overlap on
  // screen - the tumour is always on top, even from behind the cavity.
  const renderCavity = (geometry: THREE.BufferGeometry, part: Side | "whole") => (
    <mesh key={`cavity-${part}`} geometry={geometry} renderOrder={-1}>
      <meshStandardMaterial
        color={CAVITY_COLOR}
        roughness={1}
        metalness={0}
        opacity={0.45}
        depthWrite={false}
        side={part === "whole" ? THREE.FrontSide : THREE.DoubleSide}
        blending={THREE.CustomBlending}
        blendSrc={THREE.SrcAlphaFactor}
        blendDst={THREE.OneMinusSrcAlphaFactor}
        blendSrcAlpha={THREE.OneFactor}
        blendDstAlpha={THREE.OneMinusSrcAlphaFactor}
      />
    </mesh>
  );

  // Inside the hemisphere groups, so these parts slide with their side.
  const renderHalves = (side: Side) =>
    halves && (
      <>
        {halves.cavity?.[side] && renderCavity(halves.cavity[side], side)}
        {tumorClasses.map((cls) => {
          const part = halves.tumor[cls]?.[side];
          return part && renderTumour(cls, part, side);
        })}
      </>
    );

  return (
    <group
      ref={groupRef}
      onPointerDown={() => {
        userControlRef.current = true;
      }}
    >
      <group ref={rightRef}>
        {/* Back-side pass first (far wall), then front-side (near wall). */}
        <mesh
          ref={(m) => {
            registry.shell[0] = m;
          }}
          geometry={geometries.brainRight}
          material={shellBackMaterial}
          renderOrder={0}
        />
        <mesh
          ref={(m) => {
            registry.shell[1] = m;
          }}
          geometry={geometries.brainRight}
          material={shellFrontMaterial}
          renderOrder={1}
          onClick={(e: ThreeEvent<MouseEvent>) => {
            e.stopPropagation();
            onToggleSeparate();
          }}
        />
        {rightStructures.map(([index, geom]) => renderStructureMesh(index, geom))}
        {renderHalves("right")}
        {brainBounds && <SideLetter side="right" bounds={brainBounds} />}
      </group>
      <group ref={leftRef}>
        <mesh
          ref={(m) => {
            registry.shell[2] = m;
          }}
          geometry={geometries.brainLeft}
          material={shellBackMaterial}
          renderOrder={0}
        />
        <mesh
          ref={(m) => {
            registry.shell[3] = m;
          }}
          geometry={geometries.brainLeft}
          material={shellFrontMaterial}
          renderOrder={1}
          onClick={(e: ThreeEvent<MouseEvent>) => {
            e.stopPropagation();
            onToggleSeparate();
          }}
        />
        {leftStructures.map(([index, geom]) => renderStructureMesh(index, geom))}
        {renderHalves("left")}
        {brainBounds && <SideLetter side="left" bounds={brainBounds} />}
      </group>

      {/* Tumour meshes render AFTER the atlas shells above (JSX/paint order),
          so a tumour surface is never hidden behind a translucent structure
          shell occupying the same space. */}
      {!halves && (
        <>
          {cavity && renderCavity(cavity, "whole")}
          {tumorClasses.map((cls) => {
            const geometry = geometries.tumor[cls];
            return geometry && renderTumour(cls, geometry, "whole");
          })}
        </>
      )}

      {directed && brainBounds && <TwinMidline bounds={brainBounds} registry={registry} state={appearance} />}
    </group>
  );
}

function CameraDolly({
  controlsRef,
  target,
}: {
  controlsRef: React.RefObject<import("three-stdlib").OrbitControls | null>;
  target: THREE.Vector3;
}) {
  useFrame((_, delta) => {
    const controls = controlsRef.current;
    if (!controls) return;
    controls.target.x = THREE.MathUtils.damp(controls.target.x, target.x, 4, delta);
    controls.target.y = THREE.MathUtils.damp(controls.target.y, target.y, 4, delta);
    controls.target.z = THREE.MathUtils.damp(controls.target.z, target.z, 4, delta);
    controls.update();
  });
  return null;
}

const DEFAULT_TARGET = new THREE.Vector3(0, 0, 0);

// A tiny atlas shell would otherwise zoom the camera onto its surface.
const MIN_FOCUS_RADIUS = 0.15;

/**
 * A geometry's bounding box as plain numbers.
 * three caches the box on the geometry after the first computeBoundingBox, so
 * this is computed once per geometry, not once per call.
 */
function boundsOf(geom: THREE.BufferGeometry): Bounds | null {
  if (!geom.boundingBox) geom.computeBoundingBox();
  const b = geom.boundingBox;
  if (!b || b.isEmpty()) return null;
  return { min: [b.min.x, b.min.y, b.min.z], max: [b.max.x, b.max.y, b.max.z] };
}

export interface BrainTwinSceneProps {
  input: BrainTwinInput | null;
  /** Short text rendered top-left over the canvas (e.g. "PROCEED WITH CAUTION"). Absent → nothing rendered. */
  badge?: string | null;
  /** Visual tone of the badge. */
  badgeTone?: "caution" | "neutral";
  /** The scalar layer currently painting the tumour meshes, or null/absent -> flat class colours (today's look). */
  activeLayer?: TwinActiveLayer | null;
  /** Atlas structure shells to draw. `volume` is the uint8 structure-index volume in the same (D,H,W) layout as input.tumorMask; `selection` the indices to mesh (already capped by selectStructures); `table` the structure metadata. */
  atlas?: TwinAtlasInput | null;
  /**
   * (D,H,W) {0,1} resection cavity in the same layout as input.tumorMask, drawn as a matte neutral shell
   * that the tumour always paints over. Absent or null = no layer.
   */
  cavity?: Opaque<Uint8Array> | null;
  /** Structure index to emphasise (hover/click from the report table), or null. Controlled by the parent. */
  highlightedStructure?: number | null;
  /** Fired when the user clicks a shell (index) or clicks empty space (null). */
  onStructureSelect?: (index: number | null) => void;
  /** Per-structure detail the parent computes from the report (e.g. overlap fractions). Absent → the card shows name/laterality/lobe/eloquence only. */
  structureDetail?: (index: number) => { fracOfStructure: number | null; fracOfTumour: number | null } | null;
  /**
   * Directed mode: a parent-scripted camera + visibility state (see
   * lib/twinShots.ts). A change of `shot.id` starts a smooth transition.
   * Absent or null = the scene's normal self-directed behaviour, unchanged.
   */
  shot?: TwinShot | null;
  /** "minimal" hides the scene's own overlay UI (badge, hint, legends, detail cards) so a parent can draw its own HUD. Default "full". */
  chrome?: "full" | "minimal";
  /**
   * Whether the wheel / pinch zooms the camera (default true). A page that
   * scrolls past the canvas passes false: OrbitControls would otherwise eat
   * every wheel tick over the stage, and set touch-action:none so a finger
   * on the canvas could not scroll the page either. Drag-to-orbit stays.
   */
  allowZoom?: boolean;
  /**
   * What to show while the geometry is being meshed, in place of the scene's
   * own plain "Reconstructing this case's geometry…" sentence. A host that
   * already has a loading placeholder for the earlier (data-loading) phase
   * passes the same one here, so a single placeholder covers both phases.
   * Absent = the sentence.
   */
  loadingSlot?: ReactNode;
}

export function BrainTwinScene({
  input,
  badge,
  badgeTone = "neutral",
  activeLayer = null,
  atlas = null,
  cavity = null,
  highlightedStructure = null,
  onStructureSelect,
  structureDetail,
  shot = null,
  chrome = "full",
  allowZoom = true,
  loadingSlot,
}: BrainTwinSceneProps) {
  const { result, geometries, computing, activeLayerScalars, structureGeometries } = useTwinMesh(
    input,
    activeLayer,
    atlas,
  );
  // Meshed against the same frame as the brain; the caseId check keeps a previous case's frame out of it.
  const cavityGeometry = useMemo(() => {
    if (!cavity || !input || !result || result.caseId !== input.caseId) return null;
    const mesh = meshCavity(cavity.value, input.shape, result.frame);
    return mesh ? toGeometry(mesh) : null;
  }, [cavity, input, result]);
  useEffect(() => () => cavityGeometry?.dispose(), [cavityGeometry]);
  const [separatedState, setSeparated] = useState(false);
  const [selected, setSelected] = useState<ClassName | null>(null);
  const controlsRef = useRef<import("three-stdlib").OrbitControls | null>(null);

  // Directed mode: the shot, not the user's clicks, decides what is emphasised,
  // and the hemispheres stay together.
  const directed = shot !== null;
  const showChrome = chrome === "full";
  const separated = !directed && separatedState;
  const activeHighlight = shot ? (shot.highlightStructure ?? null) : highlightedStructure;
  const reducedMotion = usePrefersReducedMotion();
  // Set by OrbitControls' onStart when the user grabs the camera; the shot rig
  // reads it (pauses the turntable, stops a flight) and clears it on a new id.
  const userControlRef = useRef(false);

  // In a short host (the clinical 2x2 tile) or on a touch screen the
  // Structures list starts collapsed: in the tile it cannot crowd out the layer
  // legend, and on a phone its 44 px rows would cover half the brain. A narrow
  // host (a phone) also gets a slimmer legend and a hint that wraps around it.
  const hostRef = useRef<HTMLDivElement>(null);
  const [compact, setCompact] = useState(false);
  const [narrow, setNarrow] = useState(false);
  useEffect(() => {
    const el = hostRef.current;
    if (!el) return;
    const coarse = window.matchMedia("(pointer: coarse)");
    const ro = new ResizeObserver((entries) => {
      const rect = entries[0]?.contentRect;
      const h = rect?.height ?? el.clientHeight;
      const w = rect?.width ?? el.clientWidth;
      setCompact(h < 420 || coarse.matches);
      setNarrow(w < 480);
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // A new case resets the view - a previous case's separated/selected state
  // has no meaning for a different tumour.
  useEffect(() => {
    setSeparated(false);
    setSelected(null);
  }, [input?.caseId]);

  // Directed mode: what the camera frames. Computed from the real meshed
  // geometry (bounding boxes), so it is right for THIS case's brain and tumour.
  const brainBounds = useMemo(() => {
    if (!geometries) return null;
    const parts = [boundsOf(geometries.brainRight), boundsOf(geometries.brainLeft)];
    return unionBounds(parts.filter((b): b is Bounds => b !== null));
  }, [geometries]);

  const focusId = shot ? focusKey(shot.focus) : null;
  const focusFrame = useMemo(() => {
    if (!geometries || focusId === null || !shot) return null;
    const tumour: Partial<Record<ClassName, Bounds>> = {};
    for (const cls of Object.keys(geometries.tumor) as ClassName[]) {
      const geom = geometries.tumor[cls];
      const b = geom ? boundsOf(geom) : null;
      if (b) tumour[cls] = b;
    }
    const structures = new Map<number, Bounds>();
    for (const [index, geom] of structureGeometries ?? []) {
      const b = boundsOf(geom);
      if (b) structures.set(index, b);
    }
    const bounds = resolveFocusBounds(shot.focus, { brain: brainBounds, tumour, structures });
    return bounds ? boundsCenterRadius(bounds, MIN_FOCUS_RADIUS) : null;
    // `shot.focus` is read through its stable key (focusId): a parent that
    // builds a fresh focus object every render must not look like a new focus.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [geometries, structureGeometries, brainBounds, focusId]);

  const dollyTarget = useMemo(() => {
    // Apart, the tumour has left its centroid and both halves must stay in view.
    if (selected && !separated && result?.tumorCentroidScene) {
      const [x, y, z] = result.tumorCentroidScene;
      return new THREE.Vector3(x, y, z);
    }
    return DEFAULT_TARGET;
  }, [selected, separated, result]);

  // scalarsToColors throws on an unrecognised kind (by design - see
  // vertexColors.ts), so this only ever runs it against a real,
  // caller-provided kind; a class with no scalars for this layer (too small
  // to have been sampled, or not yet resampled) is simply absent from the
  // result and keeps its flat colour (see TwinModel's colorsByClass usage).
  const colorsByClass = useMemo(() => {
    if (!activeLayer || !activeLayerScalars) return null;
    const out: Partial<Record<ClassName, Float32Array>> = {};
    for (const cls of Object.keys(activeLayerScalars) as ClassName[]) {
      const scalars = activeLayerScalars[cls];
      if (scalars) out[cls] = scalarsToColors(scalars, activeLayer.kind);
    }
    return out;
  }, [activeLayer, activeLayerScalars]);

  // Geometric mean, not a claim about accuracy - see the detail card below.
  const selectedLayerMean =
    selected && activeLayer && activeLayerScalars?.[selected]
      ? activeLayerScalars[selected]!.reduce((sum, v) => sum + v, 0) / activeLayerScalars[selected]!.length
      : null;

  return (
    // OrbitControls writes an inline touch-action:none on the canvas when it
    // connects, so a plain style prop would lose; an !important class wins.
    // pan-y keeps a vertical swipe scrolling the page, a horizontal one orbits.
    <div ref={hostRef} className={`relative h-full w-full ${allowZoom ? "" : "[&_canvas]:touch-pan-y!"}`}>
      <Canvas
        camera={{ position: [0, 0.3, 2.6], fov: 42 }}
        onPointerMissed={() => {
          setSelected(null);
          onStructureSelect?.(null);
        }}
        dpr={[1, 2]}
        // `preserveDrawingBuffer` keeps the rendered frame in the backbuffer
        // after compositing, instead of the default WebGL clear - required
        // for `canvas.toDataURL()` to return the actual picture rather than
        // black (both the E2E harness's pixel assertions and T6's export
        // snapshot read the canvas this way). Costs one extra buffer copy
        // per frame, which is acceptable at this scene's size.
        gl={{ preserveDrawingBuffer: true }}
      >
        <ambientLight intensity={0.55} />
        <directionalLight position={[2, 3, 4]} intensity={1.1} />
        <directionalLight position={[-2, -1, -3]} intensity={0.3} />
        <Suspense fallback={null}>
          {geometries && (
            <>
              <TwinModel
                geometries={opaque(geometries)}
                separated={separated}
                onToggleSeparate={() => {
                  if (!directed) setSeparated((v) => !v);
                }}
                selected={selected}
                onSelect={setSelected}
                colorsByClass={opaque(colorsByClass)}
                structureGeometries={opaque(structureGeometries)}
                highlightedStructure={activeHighlight}
                onStructureSelect={onStructureSelect}
                shot={shot}
                reducedMotion={reducedMotion}
                userControlRef={userControlRef}
                brainBounds={brainBounds}
                cavityGeometry={opaque(cavityGeometry)}
              />
              {shot && focusFrame ? (
                <TwinShotRig
                  controlsRef={controlsRef}
                  shot={shot}
                  focus={focusFrame}
                  reducedMotion={reducedMotion}
                  userControlRef={userControlRef}
                />
              ) : (
                !directed && <CameraDolly controlsRef={controlsRef} target={dollyTarget} />
              )}
            </>
          )}
        </Suspense>
        <OrbitControls
          ref={controlsRef}
          enablePan={false}
          enableZoom={allowZoom}
          // A directed shot may frame something small (a single atlas shell)
          // or pull right back, so it needs a wider range than free orbit.
          minDistance={directed ? SHOT_MIN_DISTANCE : 1.1}
          maxDistance={directed ? SHOT_MAX_DISTANCE : 4.5}
          onStart={() => {
            userControlRef.current = true;
          }}
          rotateSpeed={0.6}
          zoomSpeed={0.7}
        />
      </Canvas>

      {showChrome && badge && (
        <div
          data-testid="twin-badge"
          role="status"
          className={`chip pointer-events-none absolute top-3 left-3 ${
            badgeTone === "caution" ? "border-data-amber/60 text-data-amber" : ""
          }`}
        >
          {badge}
        </div>
      )}

      {!geometries &&
        // `input !== null` as well as `computing`: `computing` is set in an
        // effect, one frame after the input arrives, and in that frame a slot
        // host would otherwise flash "Pick a case" between its own placeholder
        // and this one.
        (loadingSlot && (computing || input !== null) ? (
          <div className="absolute inset-0">{loadingSlot}</div>
        ) : (
          <div className="absolute inset-0 flex items-center justify-center">
            <span className="text-xs text-text-dim">
              {computing ? "Reconstructing this case's geometry…" : "Pick a case to build its twin."}
            </span>
          </div>
        ))}

      {showChrome && geometries && (
        // Wraps instead of truncating. The right-hand reserve is the width of
        // the Structures legend (slimmer on a narrow host), so the two never meet.
        <p
          className={`pointer-events-none absolute bottom-3 left-3 text-xs leading-snug text-pretty text-text-dim ${
            !(structureGeometries && structureGeometries.size > 0) && !activeLayer
              ? "max-w-[calc(100%-1.5rem)]"
              : narrow
                ? "max-w-[calc(100%-12.5rem)]"
                : "max-w-[calc(100%-18rem)]"
          }`}
        >
          <ByPointer fine="Drag to orbit · scroll to zoom" coarse="Drag to orbit · pinch to zoom" />
          {!directed && (
            <>
              {" · "}
              <ByPointer fine="click" coarse="tap" /> a hemisphere to separate
            </>
          )}
          {structureGeometries && structureGeometries.size > 0 && (
            <>
              {" · "}
              <ByPointer fine="click" coarse="tap" /> a structure
            </>
          )}
        </p>
      )}

      {/* Tumour detail (top) and structure detail (below it, when both are
          open at once) stack in one flex column rather than two independently
          top-positioned cards, so a tall tumour card never overlaps the
          structure card beneath it. */}
      {showChrome && geometries && (selected || (activeHighlight !== null && atlas)) && (
        <div className="absolute top-3 right-3 flex w-56 flex-col gap-2">
          {selected && result && (
            <div className="glass-panel px-3 py-3">
              <div className="mb-1 flex items-center gap-2">
                <span
                  className="h-2.5 w-2.5 shrink-0 rounded-[2px]"
                  style={{ backgroundColor: CLASS_HEX[selected] }}
                  aria-hidden="true"
                />
                <span className="text-xs text-text-primary">{CLASS_LABEL[selected]}</span>
                <button
                  type="button"
                  onClick={() => setSelected(null)}
                  className="ml-auto rounded-md px-1 text-text-dim transition-colors hover:text-text-primary"
                  aria-label="Close tumour detail"
                >
                  ×
                </button>
              </div>
              <p className="tabular text-xs text-text-secondary">
                <span className="font-mono tabular-nums">{(result.classVolumesMl[selected] ?? 0).toFixed(2)}</span> ml,
                this case
              </p>
              <p className="mt-1 text-xs leading-relaxed text-text-dim">
                {result.tumorSource === "label" ? "Real ground-truth label" : "Real saved model prediction"},{" "}
                {result.caseId}.
              </p>
              {selectedLayerMean !== null && (
                <p className="mt-1 text-xs leading-relaxed text-text-dim">
                  mean {activeLayer!.kind} at surface−1 voxel: {selectedLayerMean.toFixed(2)}
                </p>
              )}
            </div>
          )}

          {activeHighlight !== null &&
            atlas &&
            (() => {
              const row = structureRow(atlas.table, activeHighlight);
              if (!row) return null; // stale index (a report/atlas version mismatch) - nothing to show
              const detail = structureDetail?.(activeHighlight) ?? null;
              return (
                <div data-testid="twin-structure-detail" className="glass-panel px-3 py-3">
                  <div className="mb-1 flex items-center gap-2">
                    <span
                      className="h-2.5 w-2.5 shrink-0 rounded-[2px]"
                      style={{ backgroundColor: structureColorHex(activeHighlight) }}
                      aria-hidden="true"
                    />
                    <span className="font-mono text-xs text-text-primary">{row.name}</span>
                    <button
                      type="button"
                      onClick={() => onStructureSelect?.(null)}
                      className="ml-auto rounded-md px-1 text-text-dim transition-colors hover:text-text-primary"
                      aria-label="Close structure detail"
                    >
                      ×
                    </button>
                  </div>
                  <p className="text-xs text-text-secondary">
                    {row.laterality ?? "—"} · {row.lobe ?? "—"}
                  </p>
                  {/* Raw table value, verbatim - never invented (e.g. never
                      substitute a friendlier word than what the atlas's own
                      eloquence field actually says). */}
                  <p className="mt-1 text-xs text-text-secondary">{row.eloquence ?? "—"}</p>
                  {detail && (detail.fracOfStructure !== null || detail.fracOfTumour !== null) && (
                    <p className="mt-1 text-xs leading-relaxed text-text-dim">
                      {detail.fracOfStructure !== null &&
                        `${(detail.fracOfStructure * 100).toFixed(0)}% of ${row.name} overlaps the mask`}
                      {detail.fracOfStructure !== null && detail.fracOfTumour !== null && " · "}
                      {detail.fracOfTumour !== null && `${(detail.fracOfTumour * 100).toFixed(0)}% of the tumour`}
                    </p>
                  )}
                </div>
              );
            })()}
        </div>
      )}

      {/* Bottom-right column holding BOTH overlays (structures above, layer
          legend below) so they can never overlap each other. */}
      {showChrome && (activeLayer || (structureGeometries && structureGeometries.size > 0)) && (
        <div className="absolute right-3 bottom-3 flex max-h-[calc(100%-1.5rem)] flex-col items-end gap-2 overflow-hidden">
          {structureGeometries && structureGeometries.size > 0 && atlas && (
            <div
              data-testid="twin-structure-legend"
              className={`glass-panel min-h-0 w-full p-2 ${narrow ? "max-w-[11rem]" : "max-w-[16rem]"}`}
            >
              <details open={!compact}>
                <summary className="eyebrow cursor-pointer px-1 pb-1 pointer-coarse:pb-0 pointer-coarse:leading-(--spacing-touch)">
                  Structures ({atlas.selection.filter((i) => structureGeometries.has(i)).length})
                </summary>
                <div className="flex max-h-48 flex-col gap-1 overflow-auto">
                  {/* atlas.selection's own order (report order), not the Map's
                      - Object.entries on the worker's numeric-keyed structures
                      object always comes back in ascending index order in JS,
                      which would silently re-sort this list away from the
                      report's involvement ranking. */}
                  {atlas.selection
                    .filter((index) => structureGeometries.has(index))
                    .map((index) => {
                      const row = structureRow(atlas.table, index);
                      return (
                        <button
                          key={index}
                          type="button"
                          onClick={() => onStructureSelect?.(index)}
                          className="flex touch-manipulation items-center gap-2 rounded-sm text-left transition-colors hover:bg-surface-raised/50 pointer-coarse:min-h-touch"
                        >
                          <span
                            className="h-2.5 w-2.5 shrink-0 rounded-[2px]"
                            style={{ backgroundColor: structureColorHex(index) }}
                            aria-hidden="true"
                          />
                          <span className="truncate font-mono text-[11px] text-text-secondary">
                            {row?.name ?? `#${index}`}
                          </span>
                        </button>
                      );
                    })}
                </div>
              </details>
            </div>
          )}

          {/* Label the layer ONLY by the header value passed in via
              activeLayer.kind - never an invented string - so the twin can
              never show a name for a quantity the backend did not actually
              send. */}
          {activeLayer && (
            <div data-testid="twin-layer-legend" className="w-full max-w-[16rem] shrink-0 rounded-[10px]">
              <Legend
                overlayMode="prediction"
                showUncertainty
                hasLabel={false}
                uncertaintyKind={activeLayer.kind}
                conformal={activeLayer.conformal ?? null}
              />
            </div>
          )}
        </div>
      )}
    </div>
  );
}
