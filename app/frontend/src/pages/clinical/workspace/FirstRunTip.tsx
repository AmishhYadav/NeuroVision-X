import { X } from "lucide-react";
import { motion } from "motion/react";
import { useState } from "react";
import { ByPointer } from "../../../components/ByPointer";
import { tween, useReduce } from "../../../components/workspace/motionKit";

const STORAGE_KEY = "nvx.clinical.workspaceTip.v1";

function alreadyDismissed(): boolean {
  try {
    return window.localStorage.getItem(STORAGE_KEY) === "1";
  } catch {
    // Storage blocked (private mode): show the tip, it just will not be remembered.
    return false;
  }
}

/**
 * A one-line, dismissible hint on the stage for first-time visitors. The
 * dismissal is remembered in localStorage, so it never comes back.
 */
export function FirstRunTip() {
  const reduce = useReduce();
  const [hidden, setHidden] = useState(alreadyDismissed);
  if (hidden) return null;

  function dismiss() {
    setHidden(true);
    try {
      window.localStorage.setItem(STORAGE_KEY, "1");
    } catch {
      /* not remembered; fine */
    }
  }

  return (
    // Below the twin's decision badge (top-left) until the stage is wide enough
    // to centre the tip beside it; the text wraps rather than being cut off.
    <div className="pointer-events-none absolute inset-x-0 top-12 z-10 flex justify-center px-3 xl:top-3 xl:px-14">
      <motion.p
        role="note"
        data-testid="clinical-first-run-tip"
        className="pointer-events-auto inline-flex max-w-full items-center gap-2 rounded-full border border-surface-seam bg-surface-raised py-1 pr-1 pl-3.5 text-xs leading-snug text-text-secondary"
        initial={reduce ? false : { opacity: 0, y: -6 }}
        animate={{ opacity: 1, y: 0 }}
        transition={tween(reduce, 0.34, 0.9)}
      >
        <span className="py-0.5 text-pretty">
          Drag to rotate · <ByPointer fine="click" coarse="tap" /> a structure · pick a lens to see uncertainty
        </span>
        <button
          type="button"
          onClick={dismiss}
          aria-label="Dismiss tip"
          className="inline-flex h-6 w-6 shrink-0 touch-manipulation items-center justify-center rounded-full text-text-dim transition-colors hover:bg-surface-seam hover:text-text-primary pointer-coarse:-my-2 pointer-coarse:-mr-2 pointer-coarse:h-touch pointer-coarse:w-touch"
        >
          <X size={12} aria-hidden="true" />
        </button>
      </motion.p>
    </div>
  );
}
