import { Maximize2 } from "lucide-react";
import { motion } from "motion/react";
import type { CSSProperties, ReactNode } from "react";
import { tween, useReduce } from "./motionKit";
import { useMinWidth } from "./useMinWidth";

export type TileMode = "stage" | "thumb" | "tile";
export type StageLayout = "focus" | "slices";

export interface StageItem {
  id: string;
  /** Short name, shown on the tile ("Axial", "3D twin"). */
  label: string;
  /** Small mono readout on a big/3-up slice tile ("65 / 129"). */
  readout?: string;
  /** What fills the tile. Called per mode so a slice can drop keyboard focus when it is only a thumbnail. */
  content: (mode: TileMode) => ReactNode;
  /** Extra overlay inside the tile in a given mode (the first-run tip, the modality chips). */
  overlay?: (mode: TileMode) => ReactNode;
}

interface StageGridProps {
  layout: StageLayout;
  /** Id of the item on the big stage (focus layout). */
  stageId: string;
  /** Items in a FIXED order. The DOM order never changes, so no tile ever remounts when swapped. */
  items: StageItem[];
  onStage: (id: string) => void;
}

/** Where each tile sits, as CSS grid areas. Only the areas change on a swap; motion's `layout` animates the move. */
function template(layout: StageLayout, xl: boolean, md: boolean, count: number): CSSProperties {
  if (layout === "slices") {
    return md
      ? {
          gridTemplateColumns: "repeat(3, minmax(0, 1fr))",
          gridTemplateRows: "minmax(0, 1fr)",
          gridTemplateAreas: '"a b c"',
        }
      : {
          gridTemplateColumns: "minmax(0, 1fr)",
          gridTemplateRows: "repeat(3, 15rem)",
          gridTemplateAreas: '"a" "b" "c"',
        };
  }
  const strip = Math.max(count - 1, 1);
  if (xl) {
    return {
      gridTemplateColumns: "minmax(0, 1fr) 11rem",
      gridTemplateRows: `repeat(${strip}, minmax(0, 1fr))`,
      gridTemplateAreas: Array.from({ length: strip }, (_, i) => `"stage s${i}"`).join(" "),
    };
  }
  return {
    gridTemplateColumns: `repeat(${strip}, minmax(0, 1fr))`,
    gridTemplateRows: "minmax(0, 1fr) 7rem",
    gridTemplateAreas: `"${Array(strip).fill("stage").join(" ")}" "${Array.from({ length: strip }, (_, i) => `s${i}`).join(" ")}"`,
  };
}

/**
 * The stage: one big tile and a filmstrip of the others (focus layout), or the
 * three slice planes side by side (slices layout).
 *
 * Every tile is a direct child in a fixed order, placed with `grid-area`. A
 * swap only changes areas, so React never moves or remounts a tile - which is
 * what keeps the single WebGL context alive - and motion's `layout` animates
 * each tile from its old box to its new one.
 */
export function StageGrid({ layout, stageId, items, onStage }: StageGridProps) {
  const reduce = useReduce();
  const xl = useMinWidth(1280);
  const md = useMinWidth(768);
  const style = template(layout, xl, md, items.length);

  // Strip slot numbers: the non-stage items, in their fixed order.
  const strip = items.filter((i) => i.id !== stageId);
  const area = (id: string, index: number): string => {
    if (layout === "slices") return "abc"[index] ?? "c";
    if (id === stageId) return "stage";
    return `s${strip.findIndex((s) => s.id === id)}`;
  };

  return (
    <div
      className={`grid min-h-0 gap-3 ${layout === "slices" && !md ? "" : "h-full"}`}
      style={style}
    >
      {items.map((item, index) => {
        const mode: TileMode = layout === "slices" ? "tile" : item.id === stageId ? "stage" : "thumb";
        const thumb = mode === "thumb";
        return (
          <motion.div
            key={item.id}
            layout={!reduce}
            data-tile={item.id}
            data-mode={mode}
            transition={tween(reduce, 0.42)}
            // The 3D canvas measures its box with getBoundingClientRect, which
            // includes the layout animation's transform, so it can settle on a
            // mid-flight size (a swapped-out twin stayed stage-sized inside its
            // thumbnail). A window resize once the move is over makes it
            // re-measure the real box.
            onLayoutAnimationComplete={() =>
              // After a beat, so the transform has really been cleared when it measures.
              window.setTimeout(() => window.dispatchEvent(new Event("resize")), 60)
            }
            whileHover={thumb && !reduce ? { y: -2 } : undefined}
            style={{ gridArea: area(item.id, index), borderRadius: 10 }}
            className={`group relative min-h-0 min-w-0 overflow-hidden border bg-surface-viewport transition-colors duration-200 ${
              thumb ? "border-surface-seam hover:border-brand-primary/50" : "border-surface-seam"
            }`}
          >
            {/* A thumbnail is a button, not an interactive viewport: its overlay
                swallows pointer events so a small twin cannot be dragged by accident. */}
            <div
              className={`h-full w-full ${
                thumb ? "pointer-events-none" : ""
              } ${
                // The 3D scene draws its own legends, hints and cards as absolutely
                // positioned overlays sized for a big stage; in a thumbnail they
                // would cover the whole brain, so hide them there.
                thumb && item.id === "twin" ? "[&_.absolute]:hidden" : ""
              }`}
            >
              {item.content(mode)}
            </div>

            {mode !== "thumb" && item.overlay?.(mode)}

            {mode === "tile" ? (
              <button
                type="button"
                onClick={() => onStage(item.id)}
                title={`Enlarge ${item.label.toLowerCase()}`}
                className="absolute top-2 left-2 inline-flex min-h-7 touch-manipulation items-center gap-1.5 rounded-full border border-surface-seam bg-surface-panel px-2.5 text-xs text-text-secondary transition-colors hover:border-brand-primary/60 hover:text-text-primary"
              >
                {item.label}
                <Maximize2 size={11} aria-hidden="true" />
              </button>
            ) : mode === "stage" && item.id !== "twin" ? (
              <span className="pointer-events-none absolute top-2 left-2 inline-flex min-h-7 items-center rounded-full border border-surface-seam bg-surface-panel px-2.5 text-xs text-text-secondary">
                {item.label}
              </span>
            ) : null}

            {mode !== "thumb" && item.readout && (
              <span className="pointer-events-none absolute top-2 right-2 rounded-full bg-surface-panel px-2 font-mono text-[11px] leading-6 text-text-secondary">
                {item.readout}
              </span>
            )}

            {thumb && (
              <>
                <button
                  type="button"
                  data-testid={`clinical-stage-swap-${item.id}`}
                  onClick={() => onStage(item.id)}
                  aria-label={`Show ${item.label.toLowerCase()} on the stage`}
                  className="absolute inset-0 touch-manipulation focus-visible:outline-offset-[-2px]"
                />
                <span className="pointer-events-none absolute bottom-1.5 left-1.5 rounded-full bg-surface-panel px-2 text-[11px] leading-5 text-text-secondary">
                  {item.label}
                </span>
              </>
            )}
          </motion.div>
        );
      })}
    </div>
  );
}
