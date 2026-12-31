// "R" or "L" beside the 3D brain. The patient's right is on the left of the
// screen and the model can be turned, so the picture alone does not say which
// side is which. A sprite always faces the camera and moves with its side.
import { useEffect, useMemo } from "react";
import * as THREE from "three";
import type { Bounds } from "../lib/twinShots";

// --color-text-secondary as sRGB hex: WebGL materials cannot read CSS variables.
const COLOR = 0xb6bbc2;
const SIZE = 0.16;
const GAP = 0.1;

function letterTexture(letter: string): THREE.CanvasTexture {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 64;
  const ctx = canvas.getContext("2d");
  if (ctx) {
    ctx.font = "600 48px ui-monospace, monospace";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillStyle = "#ffffff";
    ctx.fillText(letter, 32, 34);
  }
  return new THREE.CanvasTexture(canvas);
}

export function SideLetter({ side, bounds }: { side: "right" | "left"; bounds: Bounds }) {
  const texture = useMemo(() => letterTexture(side === "right" ? "R" : "L"), [side]);
  useEffect(() => () => texture.dispose(), [texture]);
  const { min, max } = bounds;
  // Scene X < 0 is the patient's right (twinGeometry.ts).
  const x = side === "right" ? min[0] - GAP : max[0] + GAP;
  return (
    <sprite position={[x, (min[1] + max[1]) / 2, (min[2] + max[2]) / 2]} scale={SIZE}>
      <spriteMaterial map={texture} color={COLOR} transparent depthWrite={false} />
    </sprite>
  );
}
