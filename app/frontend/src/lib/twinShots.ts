// Pure maths for the digital twin's "directed" mode: a parent describes a
// SHOT (where the camera sits, what it looks at, what is visible) and
// BrainTwinScene animates toward it. Everything here is free of React and
// three.js (plain number tuples), so it runs and is unit-tested under plain
// Node - see twinShots.test.ts. The three.js side lives in
// components/TwinShotRig.tsx (camera) and lib/twinAppearance.ts (opacity).
//
// WHY the anatomical axes are derived rather than typed in: this project has
// already shipped a mirrored brain once (see twinGeometry.ts) and a mirrored
// brain still looks like a brain. If "left" were written here as +X by hand,
// a future change to the voxel -> scene mapping could silently flip every
// "left" / "right" shot with nothing failing. So `twinAxes()` asks the REAL
// voxelToScene() which way each anatomical direction goes, and everything
// else is built from that.
import type { ClassName } from "../workers/twinMesh.worker";
import { voxelToScene } from "./twinGeometry";

export type Vec3 = [number, number, number];

export type TwinView =
  | "front"
  | "back"
  | "left"
  | "right"
  | "top"
  | "bottom"
  | "oblique-left"
  | "oblique-right"
  | { azimuthDeg: number; elevationDeg: number };

export type TwinFocus = "brain" | "tumour" | { tumourClass: ClassName } | { structure: number };

export interface TwinShot {
  /** A change of id starts a transition; the same id never restarts one. */
  id: string;
  /** PATIENT-anatomical direction: "left" = camera on the patient's left, looking at the left hemisphere. */
  view: TwinView;
  /** What the orbit target centres on. Falls back to "brain" if that geometry is absent. */
  focus: TwinFocus;
  /** 1 (default) = focus framed snugly with margin; >1 closer. */
  zoom?: number;
  /** Brain shell opacity 0..1 (default: the scene's own default, SHELL_FRONT_OPACITY). */
  brainOpacity?: number;
  /** Per tumour class 0..1; a missing class = 1. */
  classOpacity?: Partial<Record<ClassName, number>>;
  /** That class glows (emissive up); the others are unchanged. */
  emphasisClass?: ClassName | null;
  /** Hemispheres slid apart (the existing feature). */
  separated?: boolean;
  /** Atlas shells to show (a subset of atlas.selection); null/absent = all meshed shells. */
  visibleStructures?: number[] | null;
  /** Emphasised shell; overrides the `highlightedStructure` prop while directed. */
  highlightStructure?: number | null;
  /** Slow turntable about the vertical axis around the target. */
  autoRotate?: boolean;
  /** Faint translucent mid-sagittal plane (ice accent). */
  midline?: boolean;
  /**
   * Begin far out and travel in to this shot (see flyInAt). Used only for the
   * FIRST shot a rig ever flies; later visits to the same shot take the normal
   * short flight. Ignored under reduced motion (the camera cuts to the pose).
   */
  flyIn?: ShotFlyIn;
}

/** A long approach: where the camera starts, relative to where the shot ends. */
export interface ShotFlyIn {
  /** Start distance as a multiple of the shot's own camera distance (2 = twice as far). */
  distanceScale: number;
  /** Degrees of patient-view AZIMUTH (as in viewAngles: + is toward the patient's left) the camera starts away from the goal view; it unwinds to 0 on arrival. */
  swingDeg: number;
  /** Seconds the approach takes. */
  durationS: number;
}

// ---------------------------------------------------------------------------
// Anatomical axes
// ---------------------------------------------------------------------------

/** The three anatomical directions as unit vectors in SCENE space. */
export interface TwinAxes {
  left: Vec3;
  anterior: Vec3;
  superior: Vec3;
}

function sub(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}
function neg(a: Vec3): Vec3 {
  return [-a[0], -a[1], -a[2]];
}
function dot(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
function length(a: Vec3): number {
  return Math.sqrt(dot(a, a));
}
function normalize(a: Vec3): Vec3 {
  const len = length(a);
  return len < 1e-12 ? [0, 0, 0] : [a[0] / len, a[1] / len, a[2] / len];
}

/**
 * Where patient-left, anterior and superior point in scene space, read off
 * the real voxelToScene() rather than assumed.
 *
 * The only anatomical facts used are the three voxel-axis directions that
 * twinGeometry.ts documents for the (d, h, w) grid: d runs patient RIGHT ->
 * LEFT, h runs ANTERIOR -> POSTERIOR, w runs INFERIOR -> SUPERIOR. So "one
 * step toward patient-left" is one step along +d; "one step anterior" is one
 * step along -h; "one step superior" is one step along +w. We push each
 * through voxelToScene (centre 0, scale 1) and take the difference from the
 * origin.
 */
export function twinAxes(): TwinAxes {
  const at = (d: number, h: number, w: number): Vec3 => {
    const p = voxelToScene(Float32Array.of(d, h, w), [0, 0, 0], 1);
    return [p[0], p[1], p[2]];
  };
  const origin = at(0, 0, 0);
  return {
    left: normalize(sub(at(1, 0, 0), origin)),
    anterior: normalize(neg(sub(at(0, 1, 0), origin))),
    superior: normalize(sub(at(0, 0, 1), origin)),
  };
}

// ---------------------------------------------------------------------------
// Views
// ---------------------------------------------------------------------------

/**
 * A view as two angles. azimuth 0 = in front of the patient (the camera sees
 * the face), +90 = patient's left, 180 = behind, -90 (270) = patient's right.
 * elevation 0 = level with the head, +90 = straight down from above.
 *
 * "top" and "bottom" sit exactly on the pole, where the azimuth cannot be
 * seen in the direction itself - but it still decides which way is "up" on
 * screen once the camera looks straight down. top uses 180 (camera a hair
 * behind the pole) so the patient's front is at the top of the screen;
 * bottom uses 0 for the same reason.
 */
export interface ViewAngles {
  azimuthDeg: number;
  elevationDeg: number;
}

const NAMED_VIEWS: Record<Exclude<TwinView, { azimuthDeg: number; elevationDeg: number }>, ViewAngles> = {
  front: { azimuthDeg: 0, elevationDeg: 0 },
  left: { azimuthDeg: 90, elevationDeg: 0 },
  back: { azimuthDeg: 180, elevationDeg: 0 },
  right: { azimuthDeg: -90, elevationDeg: 0 },
  top: { azimuthDeg: 180, elevationDeg: 90 },
  bottom: { azimuthDeg: 0, elevationDeg: -90 },
  "oblique-left": { azimuthDeg: 40, elevationDeg: 18 },
  "oblique-right": { azimuthDeg: -40, elevationDeg: 18 },
};

export function viewAngles(view: TwinView): ViewAngles {
  return typeof view === "string" ? NAMED_VIEWS[view] : view;
}

/**
 * Unit vector from the orbit target to the camera, in scene space.
 * direction = cos(el) * (cos(az) * anterior + sin(az) * left) + sin(el) * superior
 */
export function viewDirection(view: TwinView, axes: TwinAxes): Vec3 {
  const { azimuthDeg, elevationDeg } = viewAngles(view);
  const az = (azimuthDeg * Math.PI) / 180;
  const el = (elevationDeg * Math.PI) / 180;
  const horizontal = Math.cos(el);
  const out: Vec3 = [0, 0, 0];
  for (let i = 0; i < 3; i++) {
    out[i] =
      horizontal * (Math.cos(az) * axes.anterior[i] + Math.sin(az) * axes.left[i]) + Math.sin(el) * axes.superior[i];
  }
  return normalize(out);
}

/**
 * The same view as three.js Spherical angles about the scene's vertical (+Y)
 * axis: theta (azimuth, measured from +Z toward +X) and phi (from straight
 * up). The camera rig damps these two numbers instead of the XYZ position so
 * a move between views ARCS around the brain rather than cutting straight
 * through it (front -> back as a straight line would pass through the head).
 *
 * theta comes from the HORIZONTAL part of the direction (not the full
 * vector), so a view exactly on a pole ("top"/"bottom") still has a
 * well-defined theta - the vector there is ~(0, 1, 0) and its x/z are
 * rounding noise.
 */
export function viewSpherical(view: TwinView, axes: TwinAxes): { theta: number; phi: number } {
  const { azimuthDeg } = viewAngles(view);
  const az = (azimuthDeg * Math.PI) / 180;
  const h: Vec3 = [0, 0, 0];
  for (let i = 0; i < 3; i++) h[i] = Math.cos(az) * axes.anterior[i] + Math.sin(az) * axes.left[i];
  const dir = viewDirection(view, axes);
  return { theta: Math.atan2(h[0], h[2]), phi: Math.acos(Math.min(1, Math.max(-1, dir[1]))) };
}

/**
 * OrbitControls (three's Spherical) is unstable exactly AT the poles: the
 * azimuth is undefined there and the camera can flip. Keep the camera this
 * far (radians, ~5 degrees) from straight up / straight down.
 */
export const POLE_MARGIN = 0.087;

/** Clamp a polar angle phi (0 = straight above, PI = straight below) away from the poles. */
export function clampPhi(phi: number): number {
  return Math.min(Math.PI - POLE_MARGIN, Math.max(POLE_MARGIN, phi));
}

// ---------------------------------------------------------------------------
// Framing
// ---------------------------------------------------------------------------

/** Free space kept around the focus when zoom = 1. */
export const FRAME_MARGIN = 1.15;

/**
 * Camera distance at which a sphere of `bboxRadius` fits the view with ~15%
 * margin, divided by `zoom`. Fit is measured on the vertical field of view;
 * pass `aspect` (width / height) to also respect a portrait canvas, where the
 * horizontal field of view is the narrower one.
 */
export function frameDistance(bboxRadius: number, fovDeg: number, zoom = 1, aspect?: number): number {
  const halfV = (fovDeg * Math.PI) / 360;
  let half = halfV;
  if (aspect !== undefined && aspect > 0 && aspect < 1) {
    half = Math.atan(Math.tan(halfV) * aspect); // horizontal half-angle
  }
  const z = zoom > 0 ? zoom : 1;
  return (bboxRadius * FRAME_MARGIN) / Math.sin(half) / z;
}

export interface Bounds {
  min: Vec3;
  max: Vec3;
}

export function unionBounds(list: readonly Bounds[]): Bounds | null {
  const first = list[0];
  if (!first) return null;
  const min: Vec3 = [...first.min];
  const max: Vec3 = [...first.max];
  for (const b of list) {
    for (let i = 0; i < 3; i++) {
      if (b.min[i] < min[i]) min[i] = b.min[i];
      if (b.max[i] > max[i]) max[i] = b.max[i];
    }
  }
  return { min, max };
}

/**
 * Centre and framing radius of a box. The radius is the LARGEST half-extent
 * (not the half-diagonal): a sphere of that radius contains an ellipsoid with
 * the same extents from every viewing angle, and it frames a brain at about
 * the size the scene's own default camera does. The half-diagonal would push
 * the brain ~40% further away. `minRadius` stops a tiny structure from
 * zooming the camera to its surface.
 */
export function boundsCenterRadius(b: Bounds, minRadius = 0): { center: Vec3; radius: number } {
  const center: Vec3 = [(b.min[0] + b.max[0]) / 2, (b.min[1] + b.max[1]) / 2, (b.min[2] + b.max[2]) / 2];
  const half = Math.max(b.max[0] - b.min[0], b.max[1] - b.min[1], b.max[2] - b.min[2]) / 2;
  return { center, radius: Math.max(half, minRadius) };
}

/** The geometry bounds a scene has to offer a focus. */
export interface FocusSources {
  brain: Bounds | null;
  tumour: Partial<Record<ClassName, Bounds>>;
  structures: ReadonlyMap<number, Bounds>;
}

/** A stable string for a focus, so a parent passing a fresh object each render does not look like a change. */
export function focusKey(focus: TwinFocus): string {
  if (typeof focus === "string") return focus;
  if ("tumourClass" in focus) return `class:${focus.tumourClass}`;
  return `structure:${focus.structure}`;
}

/** Bounds the orbit target should frame: the focus' own geometry, else the brain, else null (nothing meshed yet). */
export function resolveFocusBounds(focus: TwinFocus, sources: FocusSources): Bounds | null {
  let picked: Bounds | null = null;
  if (focus === "tumour") {
    picked = unionBounds(Object.values(sources.tumour));
  } else if (typeof focus === "object" && "tumourClass" in focus) {
    picked = sources.tumour[focus.tumourClass] ?? null;
  } else if (typeof focus === "object") {
    picked = sources.structures.get(focus.structure) ?? null;
  }
  return picked ?? sources.brain;
}

// ---------------------------------------------------------------------------
// Damping
// ---------------------------------------------------------------------------

/** Camera flight speed. exp(-3 * 1.0 s) ~ 5% left after one second: a ~1 s move. */
export const FLIGHT_LAMBDA = 3;
/** Opacity / glow fade speed: slightly quicker than the camera so the picture settles with it. */
export const FADE_LAMBDA = 3.5;
/** Below this opacity a mesh is not drawn at all (saves fill rate) and cannot be clicked. */
export const HIDDEN_BELOW = 0.02;
/** Turntable speed, radians per second (the undirected scene spins at 0.15 too). */
export const TURNTABLE_RATE = 0.15;

/**
 * How far the undirected scene's model turns this frame (radians). It never
 * turns under reduced motion (nothing may spin by itself), and stops for good
 * once the user has touched the view (a drag from anywhere on the canvas, a
 * wheel/pinch, or a press on the model), so it never fights their hand.
 */
export function turntableStep(dt: number, state: { reducedMotion: boolean; userInteracted: boolean }): number {
  return state.reducedMotion || state.userInteracted ? 0 : TURNTABLE_RATE * dt;
}
/** Closer than this a damped value is considered arrived and snaps exactly. */
export const SETTLE_EPS = 1e-3;

export function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

/**
 * Frame-rate independent move of `current` toward `target`:
 * the same maths as THREE.MathUtils.damp (an exponential approach), so a
 * 30 Hz and a 120 Hz display take the same wall-clock time. Snaps onto the
 * target once it is within SETTLE_EPS, so animations really end.
 */
export function dampValue(current: number, target: number, lambda: number, dt: number): number {
  const next = current + (target - current) * (1 - Math.exp(-lambda * dt));
  return Math.abs(target - next) < SETTLE_EPS ? target : next;
}

/** Signed shortest rotation from angle `from` to angle `to`, in (-PI, PI]. */
export function shortestAngle(from: number, to: number): number {
  const twoPi = Math.PI * 2;
  let d = (to - from) % twoPi;
  if (d > Math.PI) d -= twoPi;
  if (d <= -Math.PI) d += twoPi;
  return d;
}

/** dampValue for an angle: takes the short way round (359 deg -> 1 deg is a 2 degree move, not 358). */
export function dampAngle(current: number, target: number, lambda: number, dt: number): number {
  const delta = shortestAngle(current, target);
  const moved = dampValue(0, delta, lambda, dt);
  return moved === delta ? target : current + moved;
}

// ---------------------------------------------------------------------------
// Fly-in
// ---------------------------------------------------------------------------

/** Cubic ease-out: fast at first, settling gently. Maps 0..1 to 0..1 and is exactly 1 at 1. */
export function easeOutCubic(t: number): number {
  const u = 1 - clamp01(t);
  return 1 - u * u * u;
}

/** Linear blend that lands EXACTLY on `to` at e = 1 (so "arrived" can be tested with ===). */
export function mix(from: number, to: number, e: number): number {
  return e >= 1 ? to : from + (to - from) * e;
}

/**
 * The camera's distance and azimuth (three.js theta, radians) `t` (0..1) of
 * the way through a fly-in, given where the shot ends. It starts
 * `distanceScale` times as far and `swingDeg` of azimuth away, and eases out to the goal
 * pose. Measured against the LIVE goal each frame, so if the thing being
 * framed changes size mid-flight (atlas shells finishing meshing) the camera
 * stays continuous.
 */
export function flyInAt(
  fly: ShotFlyIn,
  t: number,
  goalRadius: number,
  goalTheta: number,
): { radius: number; theta: number; progress: number } {
  const e = easeOutCubic(t);
  const remaining = 1 - e;
  return {
    radius: e >= 1 ? goalRadius : goalRadius * (1 + (fly.distanceScale - 1) * remaining),
    // theta follows the patient-view azimuth directly (azimuth 0 = in front = theta 0,
    // azimuth 90 = the patient's left = theta PI/2), so the swing adds straight on.
    theta: e >= 1 ? goalTheta : goalTheta + (fly.swingDeg * Math.PI * remaining) / 180,
    progress: e,
  };
}

export function isHidden(opacity: number): boolean {
  return opacity < HIDDEN_BELOW;
}

// ---------------------------------------------------------------------------
// Appearance targets (what each mesh should fade toward)
// ---------------------------------------------------------------------------

/** The scene's own resting look: BrainTwinScene's shell front pass, back pass, tumour glow, atlas shells. */
export const SHELL_FRONT_OPACITY = 0.16;
export const SHELL_BACK_RATIO = 0.75; // back pass 0.12 / front 0.16 in the undirected scene
export const GLOW_REST = 0.08;
export const GLOW_SELECTED = 0.35;
export const GLOW_EMPHASIS = 0.6;
export const STRUCTURE_OPACITY = 0.28;
export const STRUCTURE_OPACITY_HIGHLIGHT = 0.55;
export const STRUCTURE_GLOW_HIGHLIGHT = 0.35;
/** Mid-sagittal plane: fill and outline strength at full "midline". */
export const MIDLINE_FILL_OPACITY = 0.06;
export const MIDLINE_OUTLINE_OPACITY = 0.4;

export interface ShellTarget {
  front: number;
  back: number;
}
export function shellTarget(shot: TwinShot): ShellTarget {
  const front = clamp01(shot.brainOpacity ?? SHELL_FRONT_OPACITY);
  return { front, back: front * SHELL_BACK_RATIO };
}

export interface MeshTarget {
  opacity: number;
  glow: number;
}

/** `selected` is the class the user clicked (the scene's existing selection glow); emphasis wins over it. */
export function tumourTarget(shot: TwinShot, cls: ClassName, selected: ClassName | null): MeshTarget {
  const glow = shot.emphasisClass === cls ? GLOW_EMPHASIS : selected === cls ? GLOW_SELECTED : GLOW_REST;
  return { opacity: clamp01(shot.classOpacity?.[cls] ?? 1), glow };
}

/**
 * An atlas shell is shown when no subset is given, when it is in the subset,
 * or when it is the highlighted one (highlighting a shell the script hid
 * would otherwise be invisible, which is never what the script means).
 */
export function structureTarget(shot: TwinShot, index: number, highlighted: number | null): MeshTarget {
  const isHighlighted = highlighted === index;
  const subset = shot.visibleStructures;
  const shown = subset == null || subset.includes(index) || isHighlighted;
  return {
    opacity: shown ? (isHighlighted ? STRUCTURE_OPACITY_HIGHLIGHT : STRUCTURE_OPACITY) : 0,
    glow: isHighlighted ? STRUCTURE_GLOW_HIGHLIGHT : GLOW_REST,
  };
}

export function midlineTarget(shot: TwinShot): number {
  return shot.midline ? 1 : 0;
}
