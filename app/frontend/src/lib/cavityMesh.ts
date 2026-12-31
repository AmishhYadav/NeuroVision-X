// The resection cavity as one surface for the 3D twin, in the same scene frame
// as the brain and tumour. A cavity is a small compact region, so it is meshed
// cropped to its own bounding box (as the atlas structures are) on the main
// thread rather than through the worker.
import { meshStructure, structureBBoxes } from "./structureMesh";
import { normalToScene, voxelToScene } from "./twinGeometry";

export interface CavityMesh {
  position: Float32Array;
  normal: Float32Array;
  index: Uint32Array;
}

/** Null when the mask holds no cavity (or one too small to surface, under 20 voxels) or does not fit the grid. */
export function meshCavity(
  mask: Uint8Array,
  shape: [number, number, number],
  frame: { center: [number, number, number]; scale: number },
): CavityMesh | null {
  if (mask.length !== shape[0] * shape[1] * shape[2]) return null;
  const bbox = structureBBoxes(mask, shape, [1]).get(1);
  const raw = bbox ? meshStructure(mask, shape, 1, bbox) : null;
  if (!raw) return null;
  return {
    position: voxelToScene(raw.positions, frame.center, frame.scale),
    normal: normalToScene(raw.normals),
    index: raw.indices,
  };
}
