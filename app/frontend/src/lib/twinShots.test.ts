import { describe, expect, it } from "vitest";
import { voxelToScene } from "./twinGeometry";
import {
  FRAME_MARGIN,
  HIDDEN_BELOW,
  POLE_MARGIN,
  SETTLE_EPS,
  SHELL_FRONT_OPACITY,
  boundsCenterRadius,
  clampPhi,
  dampAngle,
  dampValue,
  easeOutCubic,
  flyInAt,
  focusKey,
  frameDistance,
  isHidden,
  midlineTarget,
  mix,
  resolveFocusBounds,
  shellTarget,
  shortestAngle,
  structureTarget,
  tumourTarget,
  TURNTABLE_RATE,
  turntableStep,
  twinAxes,
  unionBounds,
  viewAngles,
  viewDirection,
  viewSpherical,
  type Bounds,
  type ShotFlyIn,
  type TwinShot,
  type Vec3,
} from "./twinShots";

const axes = twinAxes();
const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const len = (a: Vec3) => Math.sqrt(dot(a, a));
const close = (a: Vec3, b: Vec3) => {
  for (let i = 0; i < 3; i++) expect(a[i]).toBeCloseTo(b[i], 9);
};

describe("twinAxes (derived from the real voxelToScene)", () => {
  it("patient-left is the scene direction a voxel on the patient's left moves in", () => {
    // d runs patient RIGHT -> LEFT (twinGeometry.ts), so a voxel with a larger
    // d than the centre lies on the patient's left. Push it through the real
    // mapping: it must land on the side `axes.left` points to.
    const centre: [number, number, number] = [70, 85, 70];
    const leftVoxel = Float32Array.of(centre[0] + 30, centre[1], centre[2]);
    const scene = voxelToScene(leftVoxel, centre, 0.0125);
    expect(dot([scene[0], scene[1], scene[2]], axes.left)).toBeGreaterThan(0.3);
    // and the mirror voxel (patient right) lands on the opposite side
    const rightScene = voxelToScene(Float32Array.of(centre[0] - 30, centre[1], centre[2]), centre, 0.0125);
    expect(dot([rightScene[0], rightScene[1], rightScene[2]], axes.left)).toBeLessThan(-0.3);
  });

  it("anterior is toward smaller h, superior toward larger w", () => {
    const centre: [number, number, number] = [70, 85, 70];
    const front = voxelToScene(Float32Array.of(centre[0], centre[1] - 20, centre[2]), centre, 0.0125);
    expect(dot([front[0], front[1], front[2]], axes.anterior)).toBeGreaterThan(0.2);
    const up = voxelToScene(Float32Array.of(centre[0], centre[1], centre[2] + 20), centre, 0.0125);
    expect(dot([up[0], up[1], up[2]], axes.superior)).toBeGreaterThan(0.2);
  });

  it("is an orthonormal, right-handed (Left, Superior, Anterior) frame matching twinGeometry's documented +X/+Y/+Z", () => {
    expect(len(axes.left)).toBeCloseTo(1, 9);
    expect(len(axes.anterior)).toBeCloseTo(1, 9);
    expect(len(axes.superior)).toBeCloseTo(1, 9);
    expect(dot(axes.left, axes.anterior)).toBeCloseTo(0, 9);
    expect(dot(axes.left, axes.superior)).toBeCloseTo(0, 9);
    expect(dot(axes.anterior, axes.superior)).toBeCloseTo(0, 9);
    // Pinned on purpose: if the mapping is ever changed, this fails loudly and
    // the camera rig's spherical (+Y up, +Z = theta 0) assumption is re-checked.
    close(axes.left, [1, 0, 0]);
    close(axes.superior, [0, 1, 0]);
    close(axes.anterior, [0, 0, 1]);
    // L x S = A  (right-handed)
    const l = axes.left;
    const s = axes.superior;
    const cross: Vec3 = [l[1] * s[2] - l[2] * s[1], l[2] * s[0] - l[0] * s[2], l[0] * s[1] - l[1] * s[0]];
    close(cross, axes.anterior);
  });
});

describe("viewDirection", () => {
  it('"left" points to the patient\'s left, "right" to the right', () => {
    close(viewDirection("left", axes), axes.left);
    close(viewDirection("right", axes), [-axes.left[0], -axes.left[1], -axes.left[2]]);
  });
  it('"front" is anterior, "back" posterior', () => {
    close(viewDirection("front", axes), axes.anterior);
    close(viewDirection("back", axes), [-axes.anterior[0], -axes.anterior[1], -axes.anterior[2]]);
  });
  it('"top" is superior, "bottom" inferior', () => {
    close(viewDirection("top", axes), axes.superior);
    close(viewDirection("bottom", axes), [-axes.superior[0], -axes.superior[1], -axes.superior[2]]);
  });
  it("oblique views are unit blends of front, the side, and above", () => {
    for (const [name, side] of [
      ["oblique-left", 1],
      ["oblique-right", -1],
    ] as const) {
      const d = viewDirection(name, axes);
      expect(len(d)).toBeCloseTo(1, 9);
      expect(dot(d, axes.anterior)).toBeGreaterThan(0.5); // in front
      expect(side * dot(d, axes.left)).toBeGreaterThan(0.3); // toward the named side
      expect(dot(d, axes.superior)).toBeGreaterThan(0.2); // a little above
    }
  });
  it("{azimuthDeg, elevationDeg} matches the named views at the right angles", () => {
    const same = (a: Vec3, b: Vec3) => close(a, b);
    same(viewDirection({ azimuthDeg: 0, elevationDeg: 0 }, axes), viewDirection("front", axes));
    same(viewDirection({ azimuthDeg: 90, elevationDeg: 0 }, axes), viewDirection("left", axes));
    same(viewDirection({ azimuthDeg: 180, elevationDeg: 0 }, axes), viewDirection("back", axes));
    same(viewDirection({ azimuthDeg: -90, elevationDeg: 0 }, axes), viewDirection("right", axes));
    same(viewDirection({ azimuthDeg: 270, elevationDeg: 0 }, axes), viewDirection("right", axes));
    same(viewDirection({ azimuthDeg: 0, elevationDeg: 90 }, axes), viewDirection("top", axes));
    same(viewDirection({ azimuthDeg: 0, elevationDeg: -90 }, axes), viewDirection("bottom", axes));
  });
  it("elevation lifts the camera above the horizon by that angle", () => {
    const d = viewDirection({ azimuthDeg: 30, elevationDeg: 40 }, axes);
    expect(dot(d, axes.superior)).toBeCloseTo(Math.sin((40 * Math.PI) / 180), 9);
    expect(len(d)).toBeCloseTo(1, 9);
  });
});

describe("viewSpherical (three.js theta/phi about +Y)", () => {
  it("theta 0 is the front, +90 deg the patient's left, phi 90 deg is level", () => {
    expect(viewSpherical("front", axes).theta).toBeCloseTo(0, 9);
    expect(viewSpherical("left", axes).theta).toBeCloseTo(Math.PI / 2, 9);
    expect(Math.abs(viewSpherical("back", axes).theta)).toBeCloseTo(Math.PI, 9);
    expect(viewSpherical("right", axes).theta).toBeCloseTo(-Math.PI / 2, 9);
    expect(viewSpherical("left", axes).phi).toBeCloseTo(Math.PI / 2, 9);
  });
  it("keeps a defined azimuth on the poles (it decides which way is up on screen)", () => {
    expect(viewSpherical("top", axes).phi).toBeCloseTo(0, 6);
    expect(Math.abs(viewSpherical("top", axes).theta)).toBeCloseTo(Math.PI, 9); // camera a hair behind: front is screen-up
    expect(viewSpherical("bottom", axes).phi).toBeCloseTo(Math.PI, 6);
    expect(viewSpherical("bottom", axes).theta).toBeCloseTo(0, 9);
  });
  it("round-trips: a point built from theta/phi equals viewDirection", () => {
    for (const v of ["oblique-left", "oblique-right", { azimuthDeg: 120, elevationDeg: -25 }] as const) {
      const { theta, phi } = viewSpherical(v, axes);
      const fromSpherical: Vec3 = [Math.sin(phi) * Math.sin(theta), Math.cos(phi), Math.sin(phi) * Math.cos(theta)];
      close(fromSpherical, viewDirection(v, axes));
    }
  });
  it("clampPhi keeps the camera off the poles", () => {
    expect(clampPhi(0)).toBe(POLE_MARGIN);
    expect(clampPhi(Math.PI)).toBeCloseTo(Math.PI - POLE_MARGIN, 12);
    expect(clampPhi(1.2)).toBe(1.2);
  });
});

describe("viewAngles", () => {
  it("passes a custom view through and resolves a named one", () => {
    expect(viewAngles({ azimuthDeg: 12, elevationDeg: 34 })).toEqual({ azimuthDeg: 12, elevationDeg: 34 });
    expect(viewAngles("left")).toEqual({ azimuthDeg: 90, elevationDeg: 0 });
  });
});

describe("frameDistance", () => {
  it("fits a sphere in the vertical FOV with 15% margin", () => {
    const r = 0.9;
    const fov = 42;
    const d = frameDistance(r, fov);
    // From distance d the sphere subtends asin(r/d) <= half the fov, with 15% to spare.
    expect(Math.asin(r / d) * (180 / Math.PI) * 2).toBeLessThan(fov);
    expect(r / d / Math.sin((fov * Math.PI) / 360)).toBeCloseTo(1 / FRAME_MARGIN, 9);
  });
  it("divides by zoom", () => {
    expect(frameDistance(1, 40, 2)).toBeCloseTo(frameDistance(1, 40, 1) / 2, 12);
    expect(frameDistance(1, 40, 0.5)).toBeCloseTo(frameDistance(1, 40, 1) * 2, 12);
  });
  it("ignores a nonsense zoom", () => {
    expect(frameDistance(1, 40, 0)).toBe(frameDistance(1, 40, 1));
    expect(frameDistance(1, 40, -3)).toBe(frameDistance(1, 40, 1));
  });
  it("backs off on a portrait canvas, where the horizontal FOV is the limit", () => {
    expect(frameDistance(1, 40, 1, 0.5)).toBeGreaterThan(frameDistance(1, 40, 1));
    expect(frameDistance(1, 40, 1, 1.6)).toBe(frameDistance(1, 40, 1)); // landscape: vertical still limits
  });
  it("is bigger for a bigger or tighter-fov subject", () => {
    expect(frameDistance(2, 40)).toBeGreaterThan(frameDistance(1, 40));
    expect(frameDistance(1, 20)).toBeGreaterThan(frameDistance(1, 40));
  });
});

describe("bounds and focus", () => {
  const brain: Bounds = { min: [-0.7, -0.6, -0.9], max: [0.7, 0.6, 0.9] };
  const necrotic: Bounds = { min: [0.1, 0.1, 0.2], max: [0.3, 0.3, 0.4] };
  const oedema: Bounds = { min: [0.0, 0.0, 0.1], max: [0.5, 0.4, 0.6] };
  const shell: Bounds = { min: [-0.3, 0, 0], max: [-0.1, 0.1, 0.1] };
  const sources = {
    brain,
    tumour: { necrotic, oedema },
    structures: new Map<number, Bounds>([[7, shell]]),
  };

  it("unions boxes, and an empty list has no box", () => {
    expect(unionBounds([necrotic, oedema])).toEqual({ min: [0, 0, 0.1], max: [0.5, 0.4, 0.6] });
    expect(unionBounds([])).toBeNull();
  });
  it("centre is the box midpoint; radius the largest half-extent, floored by minRadius", () => {
    const { center, radius } = boundsCenterRadius(brain);
    expect(center).toEqual([0, 0, 0]);
    expect(radius).toBeCloseTo(0.9, 12);
    expect(boundsCenterRadius(shell, 0.15).radius).toBe(0.15);
    expect(boundsCenterRadius(shell).radius).toBeCloseTo(0.1, 12);
  });
  it('"brain" -> the brain; "tumour" -> all classes together', () => {
    expect(resolveFocusBounds("brain", sources)).toBe(brain);
    expect(resolveFocusBounds("tumour", sources)).toEqual(unionBounds([necrotic, oedema]));
  });
  it("a class or a structure resolves to its own box", () => {
    expect(resolveFocusBounds({ tumourClass: "necrotic" }, sources)).toBe(necrotic);
    expect(resolveFocusBounds({ structure: 7 }, sources)).toBe(shell);
  });
  it("falls back to the brain when that geometry is absent", () => {
    expect(resolveFocusBounds({ tumourClass: "enhancing" }, sources)).toBe(brain);
    expect(resolveFocusBounds({ structure: 99 }, sources)).toBe(brain);
    expect(resolveFocusBounds("tumour", { ...sources, tumour: {} })).toBe(brain);
  });
  it("is null only when nothing at all is meshed", () => {
    expect(resolveFocusBounds("brain", { brain: null, tumour: {}, structures: new Map() })).toBeNull();
  });
  it("focusKey is stable across fresh-but-equal objects", () => {
    expect(focusKey({ tumourClass: "oedema" })).toBe(focusKey({ tumourClass: "oedema" }));
    expect(focusKey({ structure: 4 })).not.toBe(focusKey({ structure: 5 }));
    expect(focusKey("brain")).not.toBe(focusKey("tumour"));
  });
});

describe("turntableStep", () => {
  it("turns at the turntable rate while nothing stops it", () => {
    expect(turntableStep(0.5, { reducedMotion: false, userInteracted: false })).toBeCloseTo(TURNTABLE_RATE * 0.5, 12);
  });
  it("never turns under reduced motion", () => {
    expect(turntableStep(0.5, { reducedMotion: true, userInteracted: false })).toBe(0);
  });
  it("stops once the user has touched the view", () => {
    expect(turntableStep(0.5, { reducedMotion: false, userInteracted: true })).toBe(0);
  });
});

describe("damping", () => {
  it("is exponential and frame-rate independent", () => {
    // One 1/30 s step must equal two 1/60 s steps.
    const one = dampValue(0, 1, 3, 1 / 30);
    const two = dampValue(dampValue(0, 1, 3, 1 / 60), 1, 3, 1 / 60);
    expect(one).toBeCloseTo(two, 12);
    expect(one).toBeCloseTo(1 - Math.exp(-3 / 30), 12);
  });
  it("lands about 95% of the way in a second at the camera speed", () => {
    let v = 0;
    for (let i = 0; i < 60; i++) v = dampValue(v, 1, 3, 1 / 60);
    expect(v).toBeGreaterThan(0.94);
    expect(v).toBeLessThan(0.96);
  });
  it("snaps exactly onto the target once it is close, so animations end", () => {
    expect(dampValue(1 - SETTLE_EPS / 2, 1, 3, 1 / 60)).toBe(1);
    let v = 0;
    let frames = 0;
    while (v !== 1 && frames < 1000) {
      v = dampValue(v, 1, 3, 1 / 60);
      frames++;
    }
    expect(v).toBe(1);
    expect(frames).toBeLessThan(150); // done in ~2 s of 60 Hz frames
  });
  it("never overshoots", () => {
    let v = 0;
    for (let i = 0; i < 200; i++) {
      v = dampValue(v, 0.4, 3.5, 1 / 60);
      expect(v).toBeLessThanOrEqual(0.4);
    }
  });
  it("shortestAngle picks the short way round", () => {
    expect(shortestAngle(0.1, 0.3)).toBeCloseTo(0.2, 12);
    expect(shortestAngle((350 * Math.PI) / 180, (10 * Math.PI) / 180)).toBeCloseTo((20 * Math.PI) / 180, 12);
    expect(shortestAngle((10 * Math.PI) / 180, (350 * Math.PI) / 180)).toBeCloseTo((-20 * Math.PI) / 180, 12);
    expect(shortestAngle(3, 3 + 2 * Math.PI)).toBeCloseTo(0, 12);
  });
  it("dampAngle crosses the +-PI seam instead of unwinding the long way", () => {
    // from just past -PI (about 179.4 deg on the other side) toward +PI-0.1:
    const from = -Math.PI + 0.05;
    const to = Math.PI - 0.05;
    const next = dampAngle(from, to, 3, 1 / 60);
    expect(next).toBeLessThan(from); // moves further negative (the short, 0.1 rad way)...
    expect(from - next).toBeLessThan(0.1); // ...never the 6.1 rad way
    expect(dampAngle(0, 0.0005, 3, 1 / 60)).toBe(0.0005); // settles exactly
  });
});

describe("appearance targets", () => {
  const base: TwinShot = { id: "s", view: "front", focus: "brain" };

  it("hidden below the cut-off", () => {
    expect(isHidden(HIDDEN_BELOW - 0.001)).toBe(true);
    expect(isHidden(HIDDEN_BELOW)).toBe(false);
    expect(isHidden(0)).toBe(true);
  });
  it("shell defaults to the scene's own look and clamps a bad value; the back pass keeps its ratio", () => {
    expect(shellTarget(base)).toEqual({ front: SHELL_FRONT_OPACITY, back: SHELL_FRONT_OPACITY * 0.75 });
    expect(shellTarget({ ...base, brainOpacity: 0.4 }).front).toBe(0.4);
    expect(shellTarget({ ...base, brainOpacity: 7 }).front).toBe(1);
    expect(shellTarget({ ...base, brainOpacity: -1 }).front).toBe(0);
    expect(shellTarget(base).front).toBeCloseTo(0.16, 12);
    expect(shellTarget(base).back).toBeCloseTo(0.12, 12);
  });
  it("a missing class is fully opaque; zero hides it", () => {
    const shot: TwinShot = { ...base, classOpacity: { oedema: 0.2, necrotic: 0 } };
    expect(tumourTarget(shot, "enhancing", null).opacity).toBe(1);
    expect(tumourTarget(shot, "oedema", null).opacity).toBe(0.2);
    expect(isHidden(tumourTarget(shot, "necrotic", null).opacity)).toBe(true);
  });
  it("emphasis raises glow above both rest and the click selection; others stay put", () => {
    const shot: TwinShot = { ...base, emphasisClass: "enhancing" };
    const rest = tumourTarget(base, "necrotic", null).glow;
    const sel = tumourTarget(base, "necrotic", "necrotic").glow;
    const emph = tumourTarget(shot, "enhancing", "enhancing").glow;
    expect(sel).toBeGreaterThan(rest);
    expect(emph).toBeGreaterThan(sel);
    expect(tumourTarget(shot, "necrotic", null).glow).toBe(rest);
  });
  it("structures: all shown by default, only the subset when given, none when empty", () => {
    expect(structureTarget(base, 3, null).opacity).toBeGreaterThan(0);
    const some: TwinShot = { ...base, visibleStructures: [3, 5] };
    expect(structureTarget(some, 3, null).opacity).toBeGreaterThan(0);
    expect(structureTarget(some, 4, null).opacity).toBe(0);
    expect(structureTarget({ ...base, visibleStructures: [] }, 3, null).opacity).toBe(0);
    expect(structureTarget({ ...base, visibleStructures: null }, 4, null).opacity).toBeGreaterThan(0);
  });
  it("a highlighted shell is brighter, and shown even if the subset left it out", () => {
    const some: TwinShot = { ...base, visibleStructures: [3] };
    const plain = structureTarget(some, 3, null);
    const lit = structureTarget(some, 3, 3);
    expect(lit.opacity).toBeGreaterThan(plain.opacity);
    expect(lit.glow).toBeGreaterThan(plain.glow);
    expect(structureTarget(some, 9, 9).opacity).toBeGreaterThan(0);
  });
  it("midline is 0 or 1", () => {
    expect(midlineTarget(base)).toBe(0);
    expect(midlineTarget({ ...base, midline: true })).toBe(1);
  });
});

describe("fly-in", () => {
  const fly: ShotFlyIn = { distanceScale: 2.4, swingDeg: -55, durationS: 2 };

  it("easeOutCubic runs 0 to 1, fast first, and clamps outside 0..1", () => {
    expect(easeOutCubic(0)).toBe(0);
    expect(easeOutCubic(1)).toBe(1);
    expect(easeOutCubic(0.5)).toBeGreaterThan(0.5); // ease-OUT: more than half done at half time
    expect(easeOutCubic(-1)).toBe(0);
    expect(easeOutCubic(3)).toBe(1);
  });

  it("mix lands exactly on the target at 1 (so arrival can be tested with ===)", () => {
    expect(mix(3, 7, 0)).toBe(3);
    expect(mix(0.1, 0.7, 1)).toBe(0.7);
    expect(mix(0, 10, 0.25)).toBeCloseTo(2.5);
  });

  it("starts distanceScale times as far and swingDeg of azimuth away, and ends exactly on the goal", () => {
    const axes = twinAxes();
    const goalView = { azimuthDeg: 40, elevationDeg: 18 };
    const goalTheta = viewSpherical(goalView, axes).theta;
    const start = flyInAt(fly, 0, 3, goalTheta);
    expect(start.radius).toBeCloseTo(3 * 2.4);
    // The start azimuth is the goal's minus 55 degrees: read it back through the real view maths.
    const expected = viewSpherical({ azimuthDeg: 40 - 55, elevationDeg: 18 }, axes).theta;
    expect(shortestAngle(start.theta, expected)).toBeCloseTo(0, 6);
    const end = flyInAt(fly, 1, 3, goalTheta);
    expect(end.radius).toBe(3);
    expect(end.theta).toBe(goalTheta);
  });

  it("only ever closes in: the radius never grows as time passes", () => {
    let last = Infinity;
    for (let i = 0; i <= 20; i++) {
      const { radius } = flyInAt(fly, i / 20, 3, 0);
      expect(radius).toBeLessThanOrEqual(last);
      last = radius;
    }
  });
});
