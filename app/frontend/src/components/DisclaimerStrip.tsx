import { ChevronUp } from "lucide-react";
import { useId, useState } from "react";
import { DISCLAIMER } from "../lib/disclaimer";

/**
 * The disclaimer on the full-height pages (case viewer, clinical workspace),
 * where it is a fixed strip under the content.
 *
 * From `sm` up it is the full sentence, as before. Below `sm` the sentence
 * would take about 14% of a phone screen for good, so there it collapses to one
 * line ("Research prototype · not for clinical use", the header's own wording,
 * which is hidden on phones) with a button that opens the full text. The full
 * text is always the same single element in the DOM; it is only hidden when
 * collapsed, never reworded. Opened, it overlays the content (absolute) instead
 * of pushing it, so the 3D canvas is not resized.
 */
export function DisclaimerStrip() {
  const [open, setOpen] = useState(false);
  const textId = useId();

  return (
    <div
      className="relative shrink-0 border-t border-surface-seam bg-surface-page text-[11px] text-text-dim"
      onKeyDown={(e) => {
        if (e.key === "Escape") setOpen(false);
      }}
    >
      <button
        type="button"
        aria-expanded={open}
        aria-controls={textId}
        onClick={() => setOpen((o) => !o)}
        className="flex min-h-7 w-full touch-manipulation items-center justify-between gap-3 px-4 text-left text-text-secondary pointer-coarse:min-h-touch sm:hidden"
      >
        <span className="min-w-0 truncate">Research prototype · not for clinical use</span>
        <span className="flex shrink-0 items-center gap-1 text-text-dim">
          {open ? "Hide notice" : "Read notice"}
          <ChevronUp
            className={`h-3.5 w-3.5 transition-transform duration-150 motion-reduce:transition-none ${open ? "rotate-180" : ""}`}
            aria-hidden="true"
          />
        </span>
      </button>
      <p
        id={textId}
        className={`px-4 py-3 leading-relaxed sm:px-4 sm:py-1 ${
          open
            ? "absolute inset-x-0 bottom-full z-20 border-t border-surface-seam bg-surface-panel sm:static sm:border-t-0 sm:bg-transparent"
            : "hidden sm:block"
        }`}
      >
        {DISCLAIMER}
      </p>
    </div>
  );
}
