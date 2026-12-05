// Guards the 2026-12-05 case-switch freeze fix (see hideVoxels in api.ts):
// voxel bytes must stay readable but invisible to key enumeration, because
// React's dev-mode render logging walks every enumerable key of changed props.
import { describe, expect, it } from "vitest";
import { hideVoxels } from "./api";

describe("hideVoxels", () => {
  it("keeps data readable but out of key enumeration", () => {
    const bytes = new Uint8Array([1, 2, 3]);
    const buf = hideVoxels({ shape: [1, 1, 3] as [number, number, number] }, bytes);
    expect(buf.data).toBe(bytes);
    expect(Object.keys(buf)).toEqual(["shape"]);
    const seen: string[] = [];
    for (const k in buf) seen.push(k);
    expect(seen).not.toContain("data");
  });

  it("keeps extra metadata enumerable", () => {
    const buf = hideVoxels({ shape: [1, 1, 1] as [number, number, number], kind: "x" }, new Uint8Array(1));
    expect(Object.keys(buf).sort()).toEqual(["kind", "shape"]);
  });
});
