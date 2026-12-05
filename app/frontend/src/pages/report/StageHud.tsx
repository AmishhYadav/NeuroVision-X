// The text and controls laid over the 3D stage: which chapter this is, what
// is lit right now (in words), which tissue colours are visible, which way
// round the picture is, and a rail of dots to jump between chapters.
//
// Nothing here may block dragging the brain, so the overlay is
// pointer-events-none and only the rail's buttons opt back in. The look is the
// reading-room one: solid surfaces, hairlines, no blur, no gradient; the
// colour on the stage is the data's.
import { AnimatePresence, motion } from "motion/react";
import { structureColor } from "../../lib/structureColors";
import { CLASS_NAME } from "../../lib/reportShots";
import type { ClassName } from "../../workers/twinMesh.worker";
import { EASE_OUT, tween, useReduce } from "./motion";

export interface RailItem {
  id: string;
  number: string;
  title: string;
}

export interface HudProps {
  chapter: RailItem | null;
  /** "Highlighted: left caudate nucleus · 89.4% of it is inside the tumour" */
  caption: string;
  /** Which way round the picture is, or null while the camera is turning. */
  orientation: string | null;
  classes: ClassName[];
  /** The atlas shell currently lit, with its on-screen colour. */
  structure: { index: number; name: string } | null;
  rail: RailItem[];
  onJump: (id: string) => void;
}

// The data colours behind the twin's tumour classes (index.css tokens, same hues as the meshes).
const CLASS_SWATCH: Record<ClassName, string> = {
  enhancing: "bg-data-enhancing",
  necrotic: "bg-data-necrotic",
  oedema: "bg-data-oedema",
};

function structureSwatch(index: number): string {
  const [r, g, b] = structureColor(index);
  const hex = (v: number) =>
    Math.round(v * 255)
      .toString(16)
      .padStart(2, "0");
  return `#${hex(r)}${hex(g)}${hex(b)}`;
}

function Legend({ classes, structure }: Pick<HudProps, "classes" | "structure">) {
  if (classes.length === 0 && !structure) return null;
  return (
    <ul className="m-0 mt-2.5 flex list-none flex-wrap gap-x-4 gap-y-1 border-t border-surface-seam p-0 pt-2.5 text-xs text-text-secondary max-lg:hidden">
      {classes.map((c) => (
        <li key={c} className="flex items-center gap-1.5">
          <span className={`h-2.5 w-2.5 rounded-sm ${CLASS_SWATCH[c]}`} aria-hidden="true" />
          {CLASS_NAME[c]}
        </li>
      ))}
      {structure && (
        <li className="flex items-center gap-1.5">
          {/* The shell's colour is derived from its atlas index, so it has no token. */}
          <span
            className="h-2.5 w-2.5 rounded-sm"
            style={{ backgroundColor: structureSwatch(structure.index) }}
            aria-hidden="true"
          />
          {structure.name}
        </li>
      )}
    </ul>
  );
}

function Rail({
  items,
  activeId,
  onJump,
}: {
  items: RailItem[];
  activeId: string | null;
  onJump: (id: string) => void;
}) {
  const reduce = useReduce();
  return (
    <nav
      aria-label="Report chapters"
      className="pointer-events-auto absolute top-1/2 right-0.5 hidden -translate-y-1/2 lg:block"
    >
      <ol className="m-0 flex list-none flex-col p-0">
        {items.map((item) => {
          const active = item.id === activeId;
          return (
            <li key={item.id}>
              <button
                type="button"
                onClick={() => onJump(item.id)}
                aria-label={`Go to chapter ${item.number}: ${item.title}`}
                aria-current={active ? "location" : undefined}
                title={`${item.number}  ${item.title}`}
                // The dot is 8 px; the button around it is the hit area: 44 wide, 32 tall with a mouse (the rail
                // keeps its compact rhythm) and 44 x 44 on touch.
                className="group flex h-8 w-touch touch-manipulation items-center justify-center rounded-full pointer-coarse:h-touch"
              >
                <motion.span
                  aria-hidden="true"
                  className={`block rounded-full ${active ? "bg-brand-primary" : "bg-text-dim group-hover:bg-text-secondary"}`}
                  style={{ width: 8, height: 8 }}
                  animate={{ scale: active ? 1.6 : 1, opacity: active ? 1 : 0.55 }}
                  transition={tween(reduce, 0.3)}
                />
              </button>
            </li>
          );
        })}
      </ol>
    </nav>
  );
}

export function StageHud({ chapter, caption, orientation, classes, structure, rail, onJump }: HudProps) {
  const reduce = useReduce();
  const fade = { duration: reduce ? 0 : 0.22, ease: EASE_OUT };
  return (
    <div className="pointer-events-none absolute inset-0">
      <div className="absolute top-3 left-4 lg:top-[4.5rem] lg:left-8">
        <AnimatePresence mode="wait" initial={false}>
          {chapter && (
            <motion.p
              key={chapter.id}
              className="flex items-baseline gap-3 text-text-primary"
              initial={reduce ? false : { opacity: 0, y: 6 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0 }}
              transition={fade}
            >
              <span className="font-mono tabular text-sm text-text-dim">{chapter.number}</span>
              <span className="font-heading text-base font-semibold lg:text-xl">{chapter.title}</span>
            </motion.p>
          )}
        </AnimatePresence>
      </div>

      <div className="absolute right-4 bottom-3 left-4 lg:right-auto lg:bottom-8 lg:left-8 lg:max-w-[28rem]">
        <div className="rounded-lg border border-surface-seam bg-surface-panel px-3 py-2.5 lg:px-4 lg:py-3">
          <AnimatePresence mode="wait" initial={false}>
            <motion.p
              key={caption}
              className="text-xs leading-snug text-text-primary lg:text-sm"
              initial={reduce ? false : { opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              transition={fade}
            >
              {caption}
            </motion.p>
          </AnimatePresence>
          {orientation && <p className="mt-1 text-xs leading-snug text-text-dim max-lg:hidden">{orientation}</p>}
          <Legend classes={classes} structure={structure} />
        </div>
      </div>

      <p className="absolute right-12 bottom-8 hidden text-xs text-text-dim lg:block">Drag to turn the view</p>

      <Rail items={rail} activeId={chapter?.id ?? null} onJump={onJump} />
    </div>
  );
}
