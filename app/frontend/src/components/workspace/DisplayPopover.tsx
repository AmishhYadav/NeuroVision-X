import { SlidersHorizontal } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { useEffect, useId, useRef, useState } from "react";
import type { AtlasStructureRow } from "../../api";
import { CAVITY_LABEL } from "../../lib/afterTreatment";
import { MAX_ATLAS_STRUCTURES } from "../../lib/atlasSelection";
import { tween, useReduce } from "./motionKit";

interface DisplayPopoverProps {
  overlayOpacity: number;
  onOpacity: (v: number) => void;
  /**
   * The atlas-structure list is clinical-only: it appears when ALL of these are
   * given (the research case viewer passes none and gets just the opacity).
   * Atlas rows, or null until they load. Structures are listed only while the twin is mounted (slices never draw shells).
   */
  atlasTable?: AtlasStructureRow[] | null;
  twinOn?: boolean;
  /** Indices currently shown as shells (report's own + user-added). */
  shown?: number[];
  /** Indices that came from the report: shown, labelled, and not removable here. */
  fromReport?: Set<number>;
  onToggleStructure?: (index: number, checked: boolean) => void;
  /** The resection cavity layer's switch; only given for a study that has a cavity to draw. */
  cavity?: { shown: boolean; onChange: (shown: boolean) => void };
  /** Test id of the trigger button. */
  testId?: string;
  /** Icon-only trigger on a phone (the word stays for screen readers). Default: the word always shows. */
  compact?: boolean;
}

/**
 * "Display": the settings you touch rarely. Overlay opacity and the extra
 * anatomical structures drawn in the twin live here instead of in the main
 * bar. A plain popover: Esc or an outside press closes it and focus returns to
 * the button.
 */
export function DisplayPopover(props: DisplayPopoverProps) {
  const {
    overlayOpacity,
    onOpacity,
    atlasTable,
    twinOn,
    shown,
    fromReport,
    onToggleStructure,
    cavity,
    testId,
    compact = false,
  } = props;
  const reduce = useReduce();
  const [open, setOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);
  const buttonRef = useRef<HTMLButtonElement>(null);
  const panelId = useId();

  useEffect(() => {
    if (!open) return;
    function onPointerDown(e: PointerEvent) {
      if (rootRef.current && !rootRef.current.contains(e.target as Node)) setOpen(false);
    }
    function onKeyDown(e: KeyboardEvent) {
      if (e.key === "Escape") {
        setOpen(false);
        buttonRef.current?.focus();
      }
    }
    document.addEventListener("pointerdown", onPointerDown);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("pointerdown", onPointerDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [open]);

  const sorted = atlasTable ? [...atlasTable].sort((a, b) => a.name.localeCompare(b.name)) : [];

  return (
    <div ref={rootRef} className="relative">
      <button
        ref={buttonRef}
        type="button"
        data-testid={testId}
        aria-expanded={open}
        aria-controls={open ? panelId : undefined}
        onClick={() => setOpen((v) => !v)}
        className="btn-secondary min-h-9 touch-manipulation !px-3 !py-1.5 text-[13px] pointer-coarse:min-h-touch"
      >
        <SlidersHorizontal size={14} aria-hidden="true" />
        <span className={compact ? "max-sm:sr-only" : undefined}>Display</span>
      </button>
      <AnimatePresence>
        {open && (
          <motion.div
            id={panelId}
            role="group"
            aria-label="Display settings"
            className="absolute top-full right-0 z-30 mt-2 w-72 origin-top-right rounded-xl border border-surface-seam bg-surface-raised p-3 shadow-xl"
            initial={reduce ? { opacity: 0 } : { opacity: 0, y: -4, scale: 0.98 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={reduce ? { opacity: 0 } : { opacity: 0, y: -4, scale: 0.98 }}
            transition={tween(reduce, 0.18)}
          >
            <div className="flex items-center justify-between gap-3 text-[13px] text-text-secondary">
              <span>Mask opacity</span>
              <span className="font-mono text-xs text-text-primary">{overlayOpacity.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0}
              max={1}
              step={0.01}
              value={overlayOpacity}
              onChange={(e) => onOpacity(parseFloat(e.target.value))}
              className="mt-2 w-full accent-brand-primary"
              aria-label="Overlay opacity"
            />

            {cavity && (
              <label className="mt-3 flex min-h-8 items-center gap-2 text-[13px] text-text-secondary pointer-coarse:min-h-touch">
                <input
                  type="checkbox"
                  checked={cavity.shown}
                  onChange={(e) => cavity.onChange(e.target.checked)}
                  className="accent-brand-primary"
                />
                {CAVITY_LABEL}
              </label>
            )}

            {twinOn && atlasTable && shown && fromReport && onToggleStructure && (
              <div className="mt-4 border-t border-surface-seam pt-3">
                <p className="flex items-baseline justify-between text-[13px] text-text-secondary">
                  <span>Structures in the 3D twin</span>
                  <span className="text-xs text-text-dim">{shown.length} shown</span>
                </p>
                <div className="mt-2 flex max-h-56 flex-col overflow-y-auto overscroll-contain">
                  {sorted.map((row) => {
                    const checked = shown.includes(row.index);
                    const locked = fromReport.has(row.index);
                    const atCap = !checked && shown.length >= MAX_ATLAS_STRUCTURES;
                    return (
                      <label
                        key={row.index}
                        title={atCap ? `${MAX_ATLAS_STRUCTURES} structures max` : undefined}
                        className={`flex min-h-8 items-center gap-2 rounded-md px-1.5 text-xs pointer-coarse:min-h-touch ${
                          locked || atCap ? "text-text-dim" : "text-text-secondary hover:bg-surface-seam/60"
                        }`}
                      >
                        <input
                          type="checkbox"
                          checked={checked}
                          disabled={locked || atCap}
                          onChange={(e) => onToggleStructure(row.index, e.target.checked)}
                          className="accent-brand-primary"
                        />
                        <span className="truncate font-mono">{row.name}</span>
                        {locked && <span className="ml-auto shrink-0 text-text-dim">from report</span>}
                      </label>
                    );
                  })}
                </div>
              </div>
            )}
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
