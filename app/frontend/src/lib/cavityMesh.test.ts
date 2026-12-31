import { describe, expect, it } from "vitest";
import { meshCavity } from "./cavityMesh";

const shape: [number, number, number] = [10, 12, 14];
const frame = { center: [5, 6, 7] as [number, number, number], scale: 0.1 };

function block(size: number): Uint8Array {
  const [, H, W] = shape;
  const mask = new Uint8Array(10 * 12 * 14);
  for (let d = 2; d < 2 + size; d++)
    for (let h = 3; h < 3 + size; h++) for (let w = 4; w < 4 + size; w++) mask[d * H * W + h * W + w] = 1;
  return mask;
}

describe("meshCavity", () => {
  it("gives nothing for an empty, tiny or wrong-sized mask", () => {
    expect(meshCavity(new Uint8Array(10 * 12 * 14), shape, frame)).toBeNull();
    expect(meshCavity(block(2), shape, frame)).toBeNull(); // 8 voxels
    expect(meshCavity(new Uint8Array(8), shape, frame)).toBeNull();
  });

  it("surfaces a cavity in the brain's scene frame", () => {
    const mesh = meshCavity(block(4), shape, frame);
    expect(mesh).not.toBeNull();
    const xs = Array.from(mesh!.position).filter((_, i) => i % 3 === 0);
    // Voxels d = 2..5 about a centre of 5 at 0.1 per voxel: X runs across the block, within a voxel of it.
    expect(Math.min(...xs)).toBeGreaterThanOrEqual((1 - 5) * 0.1);
    expect(Math.max(...xs)).toBeLessThanOrEqual((6 - 5) * 0.1);
    expect(mesh!.normal).toHaveLength(mesh!.position.length);
    expect(mesh!.index.length).toBeGreaterThan(0);
  });
});
