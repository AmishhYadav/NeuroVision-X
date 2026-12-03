import * as THREE from "three";
import { describe, expect, it } from "vitest";
import {
  applyMidline,
  applyTumour,
  createAppearanceState,
  createRegistry,
  restoreAppearance,
  stepAppearance,
  structureEntry,
  type AppearanceRegistry,
  type StepContext,
} from "./twinAppearance";
import { FADE_LAMBDA, type TwinShot } from "./twinShots";

function tumourMesh(): THREE.Mesh {
  return new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshStandardMaterial({ emissiveIntensity: 0.08 }));
}
function setup() {
  const reg: AppearanceRegistry = createRegistry();
  const state = createAppearanceState();
  const shellBack = new THREE.MeshStandardMaterial({ transparent: true, opacity: 0.12 });
  const shellFront = new THREE.MeshStandardMaterial({ transparent: true, opacity: 0.16 });
  const shellMesh = new THREE.Mesh(new THREE.BufferGeometry(), shellFront);
  reg.shell[1] = shellMesh;
  const ctx = (over: Partial<StepContext> = {}): StepContext => ({
    shellBack,
    shellFront,
    selected: null,
    highlighted: null,
    dt: 1 / 60,
    snap: false,
    ...over,
  });
  return { reg, state, shellBack, shellFront, shellMesh, ctx };
}
const shot = (over: Partial<TwinShot> = {}): TwinShot => ({ id: "a", view: "front", focus: "brain", ...over });
const run = (n: number, f: () => void) => {
  for (let i = 0; i < n; i++) f();
};
const matOf = (m: THREE.Mesh) => m.material as THREE.MeshStandardMaterial;

describe("stepAppearance", () => {
  it("fades a tumour class out gradually (never pops) and hides it once invisible", () => {
    const { reg, state, ctx } = setup();
    const mesh = tumourMesh();
    reg.tumour.set("oedema", mesh);
    const s = shot({ classOpacity: { oedema: 0 } });
    stepAppearance(reg, state, s, ctx());
    expect(matOf(mesh).opacity).toBeLessThan(1);
    expect(matOf(mesh).opacity).toBeGreaterThan(0.9); // one frame: a small step, not a jump
    expect(mesh.visible).toBe(true);
    run(240, () => stepAppearance(reg, state, s, ctx()));
    expect(matOf(mesh).opacity).toBe(0);
    expect(mesh.visible).toBe(false);
  });

  it("a hidden tumour class cannot intercept a click; it can again once it fades back", () => {
    const { reg, state, ctx } = setup();
    const mesh = new THREE.Mesh(
      new THREE.BoxGeometry(1, 1, 1),
      new THREE.MeshStandardMaterial(),
    );
    reg.tumour.set("necrotic", mesh);
    const hit = () => {
      mesh.updateMatrixWorld();
      const ray = new THREE.Raycaster(new THREE.Vector3(0, 0, 5), new THREE.Vector3(0, 0, -1));
      const out: THREE.Intersection[] = [];
      mesh.raycast(ray, out);
      return out.length;
    };
    expect(hit()).toBeGreaterThan(0);
    const hide = shot({ classOpacity: { necrotic: 0 } });
    run(240, () => stepAppearance(reg, state, hide, ctx()));
    expect(hit()).toBe(0);
    run(240, () => stepAppearance(reg, state, shot(), ctx()));
    expect(hit()).toBeGreaterThan(0);
    expect(mesh.visible).toBe(true);
  });

  it("only flips `transparent` while actually faded, so opaque tumours keep today's render pass", () => {
    const { reg, state, ctx } = setup();
    const mesh = tumourMesh();
    reg.tumour.set("enhancing", mesh);
    stepAppearance(reg, state, shot(), ctx());
    expect(matOf(mesh).transparent).toBe(false);
    stepAppearance(reg, state, shot({ classOpacity: { enhancing: 0.3 } }), ctx());
    expect(matOf(mesh).transparent).toBe(true);
  });

  it("emphasised class glows; the others stay at rest", () => {
    const { reg, state, ctx } = setup();
    const a = tumourMesh();
    const b = tumourMesh();
    reg.tumour.set("enhancing", a);
    reg.tumour.set("necrotic", b);
    const s = shot({ emphasisClass: "enhancing" });
    run(240, () => stepAppearance(reg, state, s, ctx()));
    expect(matOf(a).emissiveIntensity).toBeGreaterThan(0.5);
    expect(matOf(b).emissiveIntensity).toBeCloseTo(0.08, 9);
  });

  it("fades the brain shell both passes together, and hides it at ~0", () => {
    const { reg, state, shellBack, shellFront, shellMesh, ctx } = setup();
    const s = shot({ brainOpacity: 0.6 });
    run(240, () => stepAppearance(reg, state, s, ctx()));
    expect(shellFront.opacity).toBeCloseTo(0.6, 9);
    expect(shellBack.opacity).toBeCloseTo(0.45, 9);
    const gone = shot({ brainOpacity: 0 });
    run(240, () => stepAppearance(reg, state, gone, ctx()));
    expect(shellMesh.visible).toBe(false);
  });

  it("an atlas shell that meshes late fades IN from nothing; one present at the start begins at its normal look", () => {
    const { reg, state, ctx } = setup();
    const early = tumourMesh();
    reg.structure.set(1, early);
    stepAppearance(reg, state, shot(), ctx());
    expect(matOf(early).opacity).toBeGreaterThan(0.2); // started at the normal 0.28
    expect(structureEntry(state, 2).opacity).toBe(0); // late arrival starts at 0
    const late = tumourMesh();
    reg.structure.set(2, late);
    stepAppearance(reg, state, shot(), ctx());
    expect(matOf(late).opacity).toBeGreaterThan(0);
    expect(matOf(late).opacity).toBeLessThan(0.1);
    run(240, () => stepAppearance(reg, state, shot(), ctx()));
    expect(matOf(late).opacity).toBeCloseTo(0.28, 9);
  });

  it("visibleStructures hides the shells it leaves out", () => {
    const { reg, state, ctx } = setup();
    const keep = tumourMesh();
    const drop = tumourMesh();
    reg.structure.set(1, keep);
    reg.structure.set(2, drop);
    const s = shot({ visibleStructures: [1] });
    run(240, () => stepAppearance(reg, state, s, ctx()));
    expect(keep.visible).toBe(true);
    expect(drop.visible).toBe(false);
  });

  it("the mid-sagittal plane fades in and out", () => {
    const { reg, state, ctx } = setup();
    const plane = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshBasicMaterial({ opacity: 0 }));
    plane.userData.fade = 0.1;
    reg.midline.add(plane);
    applyMidline(reg, state);
    expect(plane.visible).toBe(false);
    const on = shot({ midline: true });
    run(240, () => stepAppearance(reg, state, on, ctx()));
    expect((plane.material as THREE.MeshBasicMaterial).opacity).toBeCloseTo(0.1, 9);
    expect(plane.visible).toBe(true);
    run(240, () => stepAppearance(reg, state, shot(), ctx()));
    expect(plane.visible).toBe(false);
  });

  it("reduced motion snaps straight to the shot in one frame", () => {
    const { reg, state, shellFront, ctx } = setup();
    const mesh = tumourMesh();
    reg.tumour.set("oedema", mesh);
    stepAppearance(reg, state, shot({ classOpacity: { oedema: 0 }, brainOpacity: 0.5 }), ctx({ snap: true }));
    expect(matOf(mesh).opacity).toBe(0);
    expect(mesh.visible).toBe(false);
    expect(shellFront.opacity).toBe(0.5);
  });

  it("a mesh remounted mid-shot (new material) is put on the current value at once", () => {
    const { reg, state, ctx } = setup();
    const first = tumourMesh();
    reg.tumour.set("oedema", first);
    const s = shot({ classOpacity: { oedema: 0 } });
    run(240, () => stepAppearance(reg, state, s, ctx()));
    const remounted = tumourMesh(); // e.g. the keyed remount when `separated` flips
    reg.tumour.set("oedema", remounted);
    applyTumour(reg, state, "oedema");
    expect(matOf(remounted).opacity).toBe(0);
    expect(remounted.visible).toBe(false);
  });

  it("uses the same speed as the documented fade constant (takes ~1 s, not instant)", () => {
    const { reg, state, ctx } = setup();
    const mesh = tumourMesh();
    reg.tumour.set("oedema", mesh);
    const s = shot({ classOpacity: { oedema: 0 } });
    run(30, () => stepAppearance(reg, state, s, ctx())); // half a second at 60 Hz
    const expected = Math.exp(-FADE_LAMBDA * 0.5);
    expect(matOf(mesh).opacity).toBeCloseTo(expected, 2);
  });
});

describe("restoreAppearance", () => {
  it("returns every mesh to the undirected look when the shot is removed", () => {
    const { reg, state, shellBack, shellFront, shellMesh, ctx } = setup();
    const tumour = tumourMesh();
    const shell = tumourMesh();
    reg.tumour.set("oedema", tumour);
    reg.structure.set(5, shell);
    const s = shot({ classOpacity: { oedema: 0 }, brainOpacity: 0, visibleStructures: [] });
    run(240, () => stepAppearance(reg, state, s, ctx()));
    expect(tumour.visible).toBe(false);
    expect(shellMesh.visible).toBe(false);
    restoreAppearance(reg, state, { shellBack, shellFront, selected: null, highlighted: null });
    expect(matOf(tumour).opacity).toBe(1);
    expect(matOf(tumour).transparent).toBe(false);
    expect(tumour.visible).toBe(true);
    expect(shellFront.opacity).toBeCloseTo(0.16, 12);
    expect(shellBack.opacity).toBeCloseTo(0.12, 12);
    expect(shellMesh.visible).toBe(true);
    expect(matOf(shell).opacity).toBeCloseTo(0.28, 12);
    expect(shell.visible).toBe(true);
  });
});
