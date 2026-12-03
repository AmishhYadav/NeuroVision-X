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
  frameDistance,
  twinAxes,
  viewSpherical,
  type TwinShot,
  type Vec3,
} from "../lib/twinShots";

/** Camera distance limits for a directed shot (OrbitControls enforces the same ones for the user). */
export const SHOT_MIN_DISTANCE = 0.3;
export const SHOT_MAX_DISTANCE = 6.5;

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
  const idRef = useRef<string | null>(null);
  const spherical = useRef(new THREE.Spherical());
  const offset = useRef(new THREE.Vector3());

  const [cx, cy, cz] = focus.center;
  // Re-arm a flight on a new id, or when the thing we are framing changes
  // under the same id (e.g. atlas shells finish meshing after the shot began)
  // - unless the user has taken the camera, which a re-frame must not steal.
  useEffect(() => {
    if (idRef.current !== shot.id) {
      idRef.current = shot.id;
      userControlRef.current = false;
    }
    if (!userControlRef.current) flightRef.current = true;
  }, [shot.id, cx, cy, cz, focus.radius, shot.zoom, userControlRef]);

  useFrame((_, dt) => {
    const controls = controlsRef.current;
    if (!controls || !(camera instanceof THREE.PerspectiveCamera)) return;
    const current = shotRef.current;
    const user = userControlRef.current;
    if (user) flightRef.current = false;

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

      const tx = step(target.x, cx);
      const ty = step(target.y, cy);
      const tz = step(target.z, cz);
      const r = step(sph.radius, goalRadius);
      const phi = step(sph.phi, goalPhi);
      const theta = snap ? goal.theta : dampAngle(sph.theta, goal.theta, FLIGHT_LAMBDA, dt);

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
