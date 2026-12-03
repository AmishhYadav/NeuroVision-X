// The faint mid-sagittal plane a directed shot can show ("which side" is the
// tumour on?). A translucent ice-accent rectangle plus a thin outline, sized
// to the brain's bounding box and standing in the scene's YZ plane (normal
// along X = the left-right axis), so it splits the two hemispheres.
//
// It never takes part in click handling (raycast is a no-op), and its opacity
// is driven by twinAppearance.ts through the registry, not by React props.
import { useEffect, useMemo } from "react";
import * as THREE from "three";
import { applyMidline, type AppearanceRegistry, type AppearanceState } from "../lib/twinAppearance";
import { MIDLINE_FILL_OPACITY, MIDLINE_OUTLINE_OPACITY, type Bounds } from "../lib/twinShots";

// The chrome accent --color-brand-primary (oklch(0.86 0.075 215)) as sRGB hex:
// WebGL materials cannot read CSS variables.
const ICE = 0x97def0;
// Slightly larger than the brain so the plane reads as a plane, not a crop.
const OVERSIZE = 1.12;

const NO_RAYCAST: THREE.Mesh["raycast"] = () => undefined;

interface Props {
  bounds: Bounds;
  registry: AppearanceRegistry;
  state: AppearanceState;
}

export function TwinMidline({ bounds, registry, state }: Props) {
  const { center, geometry, edges } = useMemo(() => {
    const [minX, minY, minZ] = bounds.min;
    const [maxX, maxY, maxZ] = bounds.max;
    const g = new THREE.PlaneGeometry((maxZ - minZ) * OVERSIZE, (maxY - minY) * OVERSIZE);
    return {
      center: [(minX + maxX) / 2, (minY + maxY) / 2, (minZ + maxZ) / 2] as const,
      geometry: g,
      edges: new THREE.EdgesGeometry(g),
    };
  }, [bounds]);
  useEffect(
    () => () => {
      geometry.dispose();
      edges.dispose();
    },
    [geometry, edges],
  );

  // Register each part so the director can fade it; the returned cleanup
  // (React 19 ref cleanup) removes it again.
  const register = (full: number) => (part: THREE.Mesh | THREE.LineSegments | null) => {
    if (!part) return;
    part.raycast = NO_RAYCAST;
    part.userData.fade = full;
    registry.midline.add(part);
    applyMidline(registry, state);
    return () => {
      registry.midline.delete(part);
    };
  };

  return (
    // PlaneGeometry lies in XY; turning it a quarter about Y stands it in YZ.
    <group position={[center[0], center[1], center[2]]} rotation={[0, Math.PI / 2, 0]}>
      <mesh ref={register(MIDLINE_FILL_OPACITY)} geometry={geometry} renderOrder={2}>
        <meshBasicMaterial color={ICE} transparent opacity={0} depthWrite={false} side={THREE.DoubleSide} />
      </mesh>
      <lineSegments ref={register(MIDLINE_OUTLINE_OPACITY)} geometry={edges} renderOrder={2}>
        <lineBasicMaterial color={ICE} transparent opacity={0} depthWrite={false} />
      </lineSegments>
    </group>
  );
}
