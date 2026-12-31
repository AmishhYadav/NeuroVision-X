import { motion } from "motion/react";
import { useEffect, useRef } from "react";
import type { Plane } from "../../api";
import type { Opaque } from "../../lib/opaque";
import { renderSlice, type OverlayMode } from "../../lib/render";
import { EDGE_LETTERS } from "../../lib/slicing";
import { useReduce } from "./motionKit";

interface SliceCanvasProps {
  plane: Plane;
  planeLabel: string;
  sliceIndex: number;
  shape: [number, number, number] | null;
  image: Opaque<Uint8Array> | null;
  predictionMask: Opaque<Uint8Array> | null;
  /** Ground truth, for the research viewer's Truth / Disagreement modes and the outline. The clinical study has none. */
  labelMask?: Opaque<Uint8Array> | null;
  uncertainty: Opaque<Uint8Array> | null;
  /** Default "prediction" (the clinical study only ever shows the model's mask). */
  overlayMode?: OverlayMode;
  showTruthOutline?: boolean;
  overlayOpacity: number;
  showUncertainty: boolean;
  uncertaintyOpacity: number;
  /** Resection cavity to outline and hatch; only a study from the model for scans after treatment has one. */
  cavityMask?: Opaque<Uint8Array> | null;
  /** Whether the canvas can take keyboard focus (the stage and 3-up tiles: yes; filmstrip thumbnails: no). */
  focusable: boolean;
  /** The host lays controls along the bottom of a narrow tile: the lower orientation letter then sits above them. */
  controlsBelow?: boolean;
}

const EDGE_LETTER =
  "pointer-events-none absolute rounded-sm bg-black/60 px-1 py-0.5 font-mono text-xs leading-none text-text-primary";

/** Which way the patient faces, at the middle of each edge, as on any radiology screen. */
function EdgeLetters({ plane, controlsBelow }: { plane: Plane; controlsBelow: boolean }) {
  const { left, right, top, bottom } = EDGE_LETTERS[plane];
  return (
    <div aria-hidden="true" data-testid="edge-letters">
      <span className={`${EDGE_LETTER} top-1/2 left-1 -translate-y-1/2`}>{left}</span>
      <span className={`${EDGE_LETTER} top-1/2 right-1 -translate-y-1/2`}>{right}</span>
      <span className={`${EDGE_LETTER} top-1 left-1/2 -translate-x-1/2`}>{top}</span>
      <span className={`${EDGE_LETTER} ${controlsBelow ? "bottom-12" : "bottom-1"} left-1/2 -translate-x-1/2`}>
        {bottom}
      </span>
    </div>
  );
}

/**
 * One MRI slice with its mask / heat overlay, drawn to a canvas that fills its
 * box. The pixel work is `renderSlice` (the same function `Viewport` uses) so
 * a slice here is pixel-identical to the research viewer's; this component
 * exists only because `Viewport` carries its own header bar, which the
 * workspace's stage and filmstrip replace with their own chrome. Shared by the
 * clinical study and the research case viewer.
 *
 * Until the volume arrives it shows a slowly pulsing placeholder (static under
 * reduced motion) rather than an empty black box.
 */
export function SliceCanvas({
  plane,
  planeLabel,
  sliceIndex,
  shape,
  image,
  predictionMask,
  labelMask = null,
  uncertainty,
  overlayMode = "prediction",
  showTruthOutline = false,
  overlayOpacity,
  showUncertainty,
  uncertaintyOpacity,
  cavityMask = null,
  focusable,
  controlsBelow = false,
}: SliceCanvasProps) {
  const reduce = useReduce();
  const containerRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const offscreenRef = useRef<HTMLCanvasElement | null>(null);

  function draw() {
    const off = offscreenRef.current;
    const canvas = canvasRef.current;
    const container = containerRef.current;
    if (!off || !canvas || !container) return;
    const cw = container.clientWidth;
    const ch = container.clientHeight;
    if (cw === 0 || ch === 0) return;
    // Backing store in device pixels, CSS size pinned to the layout size, so
    // HiDPI screens are not blurred by an upsample (see Viewport.tsx).
    const dpr = window.devicePixelRatio || 1;
    canvas.width = cw * dpr;
    canvas.height = ch * dpr;
    canvas.style.width = `${cw}px`;
    canvas.style.height = `${ch}px`;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.fillStyle = "#000000";
    ctx.fillRect(0, 0, cw, ch);
    const scale = Math.min(cw / off.width, ch / off.height);
    const dw = off.width * scale;
    const dh = off.height * scale;
    ctx.drawImage(off, 0, 0, off.width, off.height, (cw - dw) / 2, (ch - dh) / 2, dw, dh);
  }

  // Re-render the slice's pixels only when a rendering input changes.
  useEffect(() => {
    if (!image || !shape) return;
    const imgData = renderSlice({
      plane,
      shape,
      sliceIndex,
      image: image.value,
      predictionMask: predictionMask?.value ?? null,
      labelMask: labelMask?.value ?? null,
      uncertainty: uncertainty?.value ?? null,
      overlayMode,
      overlayOpacity,
      showTruthOutline,
      showUncertainty,
      uncertaintyOpacity,
      cavityMask: cavityMask?.value ?? null,
    });
    if (!offscreenRef.current) offscreenRef.current = document.createElement("canvas");
    const off = offscreenRef.current;
    off.width = imgData.width;
    off.height = imgData.height;
    off.getContext("2d")?.putImageData(imgData, 0, 0);
    draw();
  }, [
    plane,
    shape,
    sliceIndex,
    image,
    predictionMask,
    labelMask,
    uncertainty,
    overlayMode,
    showTruthOutline,
    overlayOpacity,
    showUncertainty,
    uncertaintyOpacity,
    cavityMask,
  ]);

  // Redraw (no recompute) whenever the box resizes - which includes the end of
  // a stage/filmstrip swap.
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;
    const observer = new ResizeObserver(() => draw());
    observer.observe(container);
    return () => observer.disconnect();
  }, []);

  return (
    <div ref={containerRef} className="relative h-full w-full bg-surface-viewport">
      <canvas
        ref={canvasRef}
        tabIndex={focusable ? 0 : -1}
        aria-label={`${planeLabel} slice viewport`}
        className="block"
      />
      {image && <EdgeLetters plane={plane} controlsBelow={controlsBelow} />}
      {!image && (
        <motion.div
          aria-hidden="true"
          className="absolute inset-0 flex items-center justify-center"
          animate={reduce ? undefined : { opacity: [0.35, 0.8, 0.35] }}
          transition={{ duration: 2.4, repeat: Infinity, ease: "easeInOut" }}
        >
          <div className="h-3/5 w-3/5 max-w-40 rounded-[50%] border border-surface-seam" />
        </motion.div>
      )}
    </div>
  );
}
