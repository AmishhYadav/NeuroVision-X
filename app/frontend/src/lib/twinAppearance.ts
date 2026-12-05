// The imperative half of the twin's "directed" mode: fading meshes toward the
// opacity / glow a TwinShot asks for, one frame at a time.
//
// WHY imperative (mutating materials in useFrame) instead of React props:
// a fade is 60 tiny changes per second. Pushing each through React state would
// re-render the scene every frame; mutating `material.opacity` costs nothing
// and R3F leaves it alone as long as the JSX prop it was created with does
// not change (BrainTwinScene passes constants in directed mode for that
// reason). Only three.js objects are touched here, no WebGL context is
// needed, so this is unit-tested under plain Node (twinAppearance.test.ts).
import * as THREE from "three";
import type { ClassName } from "../workers/twinMesh.worker";
import {
  FADE_LAMBDA,
  GLOW_REST,
  GLOW_SELECTED,
  SHELL_BACK_RATIO,
  SHELL_FRONT_OPACITY,
  STRUCTURE_GLOW_HIGHLIGHT,
  STRUCTURE_OPACITY,
  STRUCTURE_OPACITY_HIGHLIGHT,
  dampValue,
  isHidden,
  midlineTarget,
  shellTarget,
  structureTarget,
  tumourTarget,
  type MeshTarget,
  type TwinShot,
} from "./twinShots";

/** Every mesh the director fades. Filled by ref callbacks in BrainTwinScene. */
export interface AppearanceRegistry {
  /** Brain shell meshes: left/right x back/front pass (any may be null). */
  shell: (THREE.Mesh | null)[];
  tumour: Map<ClassName, THREE.Mesh>;
  structure: Map<number, THREE.Mesh>;
  /** Mid-sagittal plane parts. userData.fade holds each part's full-strength opacity. */
  midline: Set<THREE.Mesh | THREE.LineSegments>;
}

export function createRegistry(): AppearanceRegistry {
  return { shell: [null, null, null, null], tumour: new Map(), structure: new Map(), midline: new Set() };
}

/** The values currently on screen (not the targets). */
export interface AppearanceState {
  /** Front-pass shell opacity; the back pass is derived from it. */
  brain: number;
  tumour: Map<ClassName, MeshTarget>;
  structure: Map<number, MeshTarget>;
  /** 0..1 strength of the mid-sagittal plane. */
  midline: number;
  /** False until the first step has run: shells that already exist start at their normal look, later ones fade in from nothing. */
  started: boolean;
}

export function createAppearanceState(): AppearanceState {
  return { brain: SHELL_FRONT_OPACITY, tumour: new Map(), structure: new Map(), midline: 0, started: false };
}

// Hidden meshes are skipped by the renderer (visible=false) AND must not catch
// clicks. Raycaster does not look at `visible`, so a hidden class would still
// swallow a click meant for the shell behind it unless its raycast is a no-op.
const NO_RAYCAST: THREE.Mesh["raycast"] = () => undefined;

function setHidden(obj: THREE.Object3D & { raycast: THREE.Mesh["raycast"] }, hidden: boolean): void {
  obj.visible = !hidden;
  obj.raycast = hidden ? NO_RAYCAST : THREE.Mesh.prototype.raycast;
}

/** Current value of a tumour class (a class never seen is at its normal, fully opaque look). */
export function tumourEntry(state: AppearanceState, cls: ClassName): MeshTarget {
  let entry = state.tumour.get(cls);
  if (!entry) {
    entry = { opacity: 1, glow: GLOW_REST };
    state.tumour.set(cls, entry);
  }
  return entry;
}

export function structureEntry(state: AppearanceState, index: number): MeshTarget {
  let entry = state.structure.get(index);
  if (!entry) {
    entry = { opacity: state.started ? 0 : STRUCTURE_OPACITY, glow: GLOW_REST };
    state.structure.set(index, entry);
  }
  return entry;
}

function applyToStandard(mesh: THREE.Mesh, value: MeshTarget): void {
  const mat = mesh.material;
  if (mat instanceof THREE.MeshStandardMaterial) {
    mat.opacity = value.opacity;
    mat.emissiveIntensity = value.glow;
    // Opaque tumours stay in three's opaque pass (so shells in front of them
    // blend over them exactly as today); they only become transparent while
    // actually faded. `transparent` is baked into the compiled shader, hence
    // needsUpdate - three caches both variants after the first flip.
    const wantTransparent = mat.opacity < 0.999;
    if (mat.transparent !== wantTransparent) {
      mat.transparent = wantTransparent;
      mat.needsUpdate = true;
    }
  }
  setHidden(mesh, isHidden(value.opacity));
}

/** Put a freshly mounted tumour mesh on the value the director is currently at (no one-frame flash). */
export function applyTumour(reg: AppearanceRegistry, state: AppearanceState, cls: ClassName): void {
  const mesh = reg.tumour.get(cls);
  if (mesh) applyToStandard(mesh, tumourEntry(state, cls));
}

export function applyStructure(reg: AppearanceRegistry, state: AppearanceState, index: number): void {
  const mesh = reg.structure.get(index);
  if (mesh) applyToStandard(mesh, structureEntry(state, index));
}

export function applyMidline(reg: AppearanceRegistry, state: AppearanceState): void {
  for (const part of reg.midline) {
    const mat = part.material;
    if (mat instanceof THREE.MeshBasicMaterial || mat instanceof THREE.LineBasicMaterial) {
      const full = typeof part.userData.fade === "number" ? part.userData.fade : 0;
      mat.opacity = state.midline * full;
    }
    // visible only: the plane's raycast is a permanent no-op (set when it is built).
    part.visible = !isHidden(state.midline);
  }
}

function applyShell(
  reg: AppearanceRegistry,
  shellBack: THREE.MeshStandardMaterial,
  shellFront: THREE.MeshStandardMaterial,
  front: number,
): void {
  shellFront.opacity = front;
  shellBack.opacity = front * SHELL_BACK_RATIO;
  for (const mesh of reg.shell) if (mesh) setHidden(mesh, isHidden(front));
}

export interface StepContext {
  shellBack: THREE.MeshStandardMaterial;
  shellFront: THREE.MeshStandardMaterial;
  /** The class the user clicked, for the existing selection glow. */
  selected: ClassName | null;
  /** The shell to emphasise: the shot's highlightStructure, not the undirected prop. */
  highlighted: number | null;
  dt: number;
  /** Reduced motion: jump straight to the targets. */
  snap: boolean;
}

function approach(entry: MeshTarget, target: MeshTarget, ctx: StepContext): void {
  entry.opacity = ctx.snap ? target.opacity : dampValue(entry.opacity, target.opacity, FADE_LAMBDA, ctx.dt);
  entry.glow = ctx.snap ? target.glow : dampValue(entry.glow, target.glow, FADE_LAMBDA, ctx.dt);
}

/** One frame: move every fade toward the shot and write it onto the meshes. */
export function stepAppearance(
  reg: AppearanceRegistry,
  state: AppearanceState,
  shot: TwinShot,
  ctx: StepContext,
): void {
  const shell = shellTarget(shot);
  state.brain = ctx.snap ? shell.front : dampValue(state.brain, shell.front, FADE_LAMBDA, ctx.dt);
  applyShell(reg, ctx.shellBack, ctx.shellFront, state.brain);

  for (const [cls, mesh] of reg.tumour) {
    const entry = tumourEntry(state, cls);
    approach(entry, tumourTarget(shot, cls, ctx.selected), ctx);
    applyToStandard(mesh, entry);
  }
  for (const [index, mesh] of reg.structure) {
    const entry = structureEntry(state, index);
    approach(entry, structureTarget(shot, index, ctx.highlighted), ctx);
    applyToStandard(mesh, entry);
  }

  const midline = midlineTarget(shot);
  state.midline = ctx.snap ? midline : dampValue(state.midline, midline, FADE_LAMBDA, ctx.dt);
  applyMidline(reg, state);
  state.started = true;
}

/**
 * Leaving directed mode: hand every mesh back to the look the undirected
 * scene gives it (BrainTwinScene's JSX does not re-apply a prop that did not
 * change, so without this a faded tumour would stay faded).
 */
export function restoreAppearance(
  reg: AppearanceRegistry,
  state: AppearanceState,
  ctx: Pick<StepContext, "shellBack" | "shellFront" | "selected" | "highlighted">,
): void {
  applyShell(reg, ctx.shellBack, ctx.shellFront, SHELL_FRONT_OPACITY);
  for (const [cls, mesh] of reg.tumour) {
    applyToStandard(mesh, { opacity: 1, glow: ctx.selected === cls ? GLOW_SELECTED : GLOW_REST });
  }
  for (const [index, mesh] of reg.structure) {
    const lit = ctx.highlighted === index;
    applyToStandard(mesh, {
      opacity: lit ? STRUCTURE_OPACITY_HIGHLIGHT : STRUCTURE_OPACITY,
      glow: lit ? STRUCTURE_GLOW_HIGHLIGHT : GLOW_REST,
    });
  }
  state.midline = 0;
  state.started = false;
  state.brain = SHELL_FRONT_OPACITY;
  state.tumour.clear();
  state.structure.clear();
  applyMidline(reg, state);
}
