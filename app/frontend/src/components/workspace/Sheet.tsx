import { X } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { useEffect, useEffectEvent, useId, useRef, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { tween, useReduce } from "./motionKit";

interface SheetProps {
  open: boolean;
  onClose: () => void;
  title: string;
  children: ReactNode;
  /** Which edge it slides from. Default "right"; the case rail uses "left". */
  side?: "left" | "right";
}

const FOCUSABLE =
  'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), summary, [tabindex]:not([tabindex="-1"])';

/**
 * A modal sheet (right-hand by default). Slides in over a dimmed backdrop; Esc, the close
 * button and a backdrop click all close it. Focus moves into the sheet on
 * open, is trapped while it is open, and returns to whatever opened it.
 *
 * Portalled to `document.body`: the header that owns the trigger is animated
 * with a transform, which would otherwise become the containing block of this
 * `position: fixed` panel and pin it to the header instead of the window.
 * Reduced motion: opacity only, no slide.
 */
export function Sheet({ open, onClose, title, children, side = "right" }: SheetProps) {
  const slideFrom = side === "right" ? "100%" : "-100%";
  const reduce = useReduce();
  const panelRef = useRef<HTMLDivElement>(null);
  const closeRef = useRef<HTMLButtonElement>(null);
  const titleId = useId();
  // The parent re-renders often; an effect event keeps the latest onClose
  // without re-running the focus logic (which would steal focus every render).
  const close = useEffectEvent(onClose);

  useEffect(() => {
    if (!open) return;
    const opener = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    closeRef.current?.focus();

    function onKeyDown(e: KeyboardEvent) {
      if (e.key === "Escape") {
        e.stopPropagation();
        close();
        return;
      }
      if (e.key !== "Tab" || !panelRef.current) return;
      const items = [...panelRef.current.querySelectorAll<HTMLElement>(FOCUSABLE)].filter(
        (el) => el.offsetParent !== null,
      );
      if (items.length === 0) return;
      const first = items[0];
      const last = items[items.length - 1];
      const active = document.activeElement;
      if (e.shiftKey && (active === first || !panelRef.current.contains(active))) {
        e.preventDefault();
        last.focus();
      } else if (!e.shiftKey && (active === last || !panelRef.current.contains(active))) {
        e.preventDefault();
        first.focus();
      }
    }
    document.addEventListener("keydown", onKeyDown, true);
    return () => {
      document.removeEventListener("keydown", onKeyDown, true);
      opener?.focus();
    };
  }, [open]);

  return createPortal(
    <AnimatePresence>
      {open && (
        <div className="fixed inset-0 z-50">
          <motion.div
            className="absolute inset-0 bg-surface-viewport/60"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={tween(reduce, 0.2)}
            onClick={onClose}
            aria-hidden="true"
          />
          <motion.div
            ref={panelRef}
            role="dialog"
            aria-modal="true"
            aria-labelledby={titleId}
            className={`absolute inset-y-0 flex w-full max-w-[28rem] flex-col border-surface-seam bg-surface-page shadow-2xl ${
              side === "right" ? "right-0 border-l" : "left-0 border-r"
            }`}
            initial={reduce ? { opacity: 0 } : { x: slideFrom }}
            animate={reduce ? { opacity: 1 } : { x: 0 }}
            exit={reduce ? { opacity: 0 } : { x: slideFrom }}
            transition={tween(reduce, 0.34)}
          >
            <div className="flex shrink-0 items-center gap-3 border-b border-surface-seam px-4 py-3">
              <h2 id={titleId} className="font-heading text-base font-semibold">
                {title}
              </h2>
              <button
                ref={closeRef}
                type="button"
                onClick={onClose}
                aria-label={`Close ${title}`}
                className="ml-auto inline-flex h-9 w-9 touch-manipulation items-center justify-center rounded-lg text-text-secondary transition-colors hover:bg-surface-raised hover:text-text-primary pointer-coarse:h-11 pointer-coarse:w-11"
              >
                <X size={16} aria-hidden="true" />
              </button>
            </div>
            <div className="flex min-h-0 flex-1 flex-col gap-3 overflow-y-auto overscroll-contain p-4">
              {children}
            </div>
          </motion.div>
        </div>
      )}
    </AnimatePresence>,
    document.body,
  );
}
