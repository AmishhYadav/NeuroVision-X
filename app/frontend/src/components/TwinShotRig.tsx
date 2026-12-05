// The camera half of the twin's directed mode. Mounted by BrainTwinScene
// INSTEAD of CameraDolly whenever a `shot` is present.
//
// What it does each frame, only while a flight is active:
//   1. slide OrbitControls' target toward the shot's focus centre;
//   2. move the camera toward the shot's view, in SPHERICAL coordinates about
//      that target (distance, polar angle, azimuth), not in XYZ. Damping XYZ
//      makes a front -> back move a straight line through the middle of the
//      brain; damping the angles makes it swing round the outside.
// When the flight lands it stops touching the camera, so the user can orbit
// and zoom freely; dragging also cancels a flight in progress. A new shot id
// takes control back. With `autoRotate` it then nudges the azimuth slowly.
//
// FLY-IN: if the FIRST shot this rig ever flies carries `flyIn`, that flight
// is a timed ease-out from far away (and swung round) instead of the usual
// exponential damping. The twin is already drawn from frame one, small and
// distant, so the approach never delays it showing. Only the first shot:
// scrolling back to it later takes the normal short flight. Under reduced
// motion there is no approach, the camera cuts straight to the pose.
import { useEffect, useRef, type RefObject } from "react";
import { useFrame, useThree } from "@react-three/fiber";
import * as THREE from "three";
import type { OrbitControls } from "three-stdlib";
import {
  FLIGHT_LAMBDA,
  TURNTABLE_RATE,
  clampPhi,
  dampAngle,
  dampValue,
  flyInAt,
  frameDistance,
  mix,
  twinAxes,
  viewSpherical,
  type TwinShot,
  type Vec3,
} from "../lib/twinShots";

/** Camera distance limits for a directed shot (OrbitControls enforces the same ones for the user). */
export const SHOT_MIN_DISTANCE = 0.3;
// 9 (was 6.5) so a fly-in can start well outside the framed brain; OrbitControls
// clamps the camera to this, and a page with zoom off (the report) can't reach it.
export const SHOT_MAX_DISTANCE = 9;
/** A hitch (the first frames after the meshes upload) must not eat the approach: count at most this much time per frame. */
const MAX_FLY_DT = 0.1;

const AXES = twinAxes();

interface Props {
  controlsRef: RefObject<OrbitControls | null>;
  shot: TwinShot;
  focus: { center: Vec3; radius: number };
  reducedMotion: boolean;
  /** Set true by the parent when the user grabs the controls; cleared here on a new shot id. */
  userControlRef: RefObject<boolean>;
}

export function TwinShotRig({ controlsRef, shot, focus, reducedMotion, userControlRef }: Props) {
  const camera = useThree((s) => s.camera);
  const size = useThree((s) => s.size);
  // The latest shot, read inside useFrame without re-subscribing it. A parent
  // typically builds a new shot object every render; only `id` is a change.
  const shotRef = useRef(shot);
  useEffect(() => {
    shotRef.current = shot;
  });
  const flightRef = useRef(false);
  // The fly-in in progress, if any. `target` is where OrbitControls was looking
  // when it began (captured on its first frame).
  const flyInRef = useRef<{ t: number; target: THREE.Vector3 | null } | null>(null);
  const idRef = useRef<string | null>(null);
  const spherical = useRef(new THREE.Spherical());
  const offset = useRef(new THREE.Vector3());

  const [cx, cy, cz] = focus.center;
  // A boolean, not the flyIn object: a parent builds a new object each render and
  // the effect below must only re-run on real changes (it re-arms the flight).
  const hasFlyIn = Boolean(shot.flyIn);
  // Re-arm a flight on a new id, or when the thing we are framing changes
  // under the same id (e.g. atlas shells finish meshing after the shot began)
  // - unless the user has taken the camera, which a re-frame must not steal.
  useEffect(() => {
    if (idRef.current !== shot.id) {
      const first = idRef.current === null;
      idRef.current = shot.id;
      userControlRef.current = false;
      flyInRef.current = first && hasFlyIn && !reducedMotion ? { t: 0, target: null } : null;
    }
    if (!userControlRef.current) flightRef.current = true;
  }, [shot.id, hasFlyIn, cx, cy, cz, focus.radius, shot.zoom, userControlRef, reducedMotion]);

  useFrame((_, dt) => {
    const controls = controlsRef.current;
    if (!controls || !(camera instanceof THREE.PerspectiveCamera)) return;
    const current = shotRef.current;
    const user = userControlRef.current;
    if (user) {
      flightRef.current = false;
      flyInRef.current = null; // grabbing the view ends the approach too
    }

    const target = controls.target;
    const sph = spherical.current;
    const off = offset.current;
    off.copy(camera.position).sub(target);
    sph.setFromVector3(off);

    if (flightRef.current) {
      const goal = viewSpherical(current.view, AXES);
      const goalPhi = clampPhi(goal.phi);
      const goalRadius = THREE.MathUtils.clamp(
        frameDistance(focus.radius, camera.fov, current.zoom, size.width / Math.max(size.height, 1)),
        SHOT_MIN_DISTANCE,
        SHOT_MAX_DISTANCE,
      );
      const snap = reducedMotion;
      const step = (from: number, to: number) => (snap ? to : dampValue(from, to, FLIGHT_LAMBDA, dt));

      // Fly-in: advance its clock and read this frame's distance/azimuth off the
      // approach curve; otherwise damp as usual.
      const fly = flyInRef.current;
      const flyShot = current.flyIn;
      let approach: { radius: number; theta: number; progress: number } | null = null;
      if (fly && flyShot) {
        fly.target ??= target.clone();
        fly.t = Math.min(1, fly.t + Math.min(dt, MAX_FLY_DT) / Math.max(flyShot.durationS, 0.01));
        const a = flyInAt(flyShot, fly.t, goalRadius, goal.theta);
        approach = { ...a, radius: THREE.MathUtils.clamp(a.radius, SHOT_MIN_DISTANCE, SHOT_MAX_DISTANCE) };
        if (fly.t >= 1) flyInRef.current = null;
      }

      const tx = approach && fly?.target ? mix(fly.target.x, cx, approach.progress) : step(target.x, cx);
      const ty = approach && fly?.target ? mix(fly.target.y, cy, approach.progress) : step(target.y, cy);
      const tz = approach && fly?.target ? mix(fly.target.z, cz, approach.progress) : step(target.z, cz);
      const r = approach ? approach.radius : step(sph.radius, goalRadius);
      const phi = step(sph.phi, goalPhi);
      const theta = approach ? approach.theta : snap ? goal.theta : dampAngle(sph.theta, goal.theta, FLIGHT_LAMBDA, dt);

      target.set(tx, ty, tz);
      sph.set(r, phi, theta);
      off.setFromSpherical(sph);
      camera.position.copy(target).add(off);
      controls.update();
      if (tx === cx && ty === cy && tz === cz && r === goalRadius && phi === goalPhi && theta === goal.theta) {
        flightRef.current = false;
      }
    } else if (current.autoRotate && !user && !reducedMotion) {
      sph.theta += TURNTABLE_RATE * dt;
      off.setFromSpherical(sph);
      camera.position.copy(target).add(off);
      controls.update();
    }
  });

  return null;
}
