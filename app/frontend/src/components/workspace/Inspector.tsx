import { AnimatePresence, motion } from "motion/react";
import { useRef, type KeyboardEvent, type ReactNode } from "react";
import { tween, useReduce } from "./motionKit";

export interface InspectorTabDef<T extends string> {
  id: T;
  label: string;
  /** When set, the tab shows a small dot and this text for screen readers (e.g. "a lens is active"), so its content is discoverable. */
  marker?: string;
}

interface InspectorProps<T extends string> {
  tab: T;
  onTab: (tab: T) => void;
  tabs: InspectorTabDef<T>[];
  /** Names the tablist ("Study details"). */
  label: string;
  panels: Record<T, ReactNode>;
}

/**
 * The right-hand column: a few tabs with a sliding underline and a
 * cross-fading panel. Standard tabs semantics - one tab stop, arrows move
 * between tabs, each tab names its panel. Generic over the tab ids so the
 * clinical study (Summary, Lens, Pathology) and the research case viewer
 * (Accuracy, Volume, Legend) share it.
 */
export function Inspector<T extends string>({ tab, onTab, tabs: TABS, label, panels }: InspectorProps<T>) {
  const reduce = useReduce();
  const refs = useRef<Map<T, HTMLButtonElement>>(new Map());

  function onKeyDown(e: KeyboardEvent<HTMLDivElement>) {
    const dir = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
    if (dir === 0) return;
    e.preventDefault();
    // Left/right here must not also step the slice index (that listener is on window).
    e.stopPropagation();
    const at = TABS.findIndex((t) => t.id === tab);
    const next = TABS[(at + dir + TABS.length) % TABS.length].id;
    onTab(next);
    refs.current.get(next)?.focus();
  }

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <div
        role="tablist"
        aria-label={label}
        onKeyDown={onKeyDown}
        className="flex shrink-0 gap-1 border-b border-surface-seam px-3"
      >
        {TABS.map((t) => {
          const selected = t.id === tab;
          return (
            <button
              key={t.id}
              ref={(el) => {
                if (el) refs.current.set(t.id, el);
                else refs.current.delete(t.id);
              }}
              id={`inspector-tab-${t.id}`}
              type="button"
              role="tab"
              aria-selected={selected}
              aria-controls={`inspector-panel-${t.id}`}
              tabIndex={selected ? 0 : -1}
              onClick={() => onTab(t.id)}
              className={`relative inline-flex min-h-11 pointer-coarse:min-h-touch touch-manipulation items-center gap-1.5 px-3 text-[13px] font-medium transition-colors ${
                selected ? "text-text-primary" : "text-text-secondary hover:text-text-primary"
              }`}
            >
              {t.label}
              {t.marker && (
                <>
                  <span className="h-1.5 w-1.5 rounded-full bg-brand-primary" aria-hidden="true" />
                  <span className="sr-only">({t.marker})</span>
                </>
              )}
              {selected && (
                <motion.span
                  layoutId="inspector-underline"
                  aria-hidden="true"
                  className="absolute inset-x-2 bottom-0 h-0.5 rounded-full bg-brand-primary"
                  transition={tween(reduce, 0.28)}
                />
              )}
            </button>
          );
        })}
      </div>
      <div className="min-h-0 flex-1 overflow-y-auto overscroll-contain">
        <AnimatePresence mode="wait" initial={false}>
          <motion.div
            key={tab}
            role="tabpanel"
            id={`inspector-panel-${tab}`}
            aria-labelledby={`inspector-tab-${tab}`}
            tabIndex={0}
            className="p-4"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={tween(reduce, 0.16)}
          >
            {panels[tab]}
          </motion.div>
        </AnimatePresence>
      </div>
    </div>
  );
}
