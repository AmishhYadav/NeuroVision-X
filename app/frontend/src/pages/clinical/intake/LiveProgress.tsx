import { animate, motion, useMotionValue, useTransform } from "motion/react";
import { useEffect } from "react";
import { useReduce } from "../../../components/workspace/motionKit";

/** Matches `useClinicalJob`'s poll interval, so the bar is still gliding when the next real number lands. */
const GLIDE_SECONDS = 1.5;

/**
 * The job's real progress (`0..1`, straight from the API) as a bar and a
 * percentage. Between polls the shown value glides to the new number instead
 * of jumping; it never runs ahead of what the server reported, so there is no
 * made-up progress and no ETA. The bar is a scaleX (transform only).
 * Only the final percentage is exposed to assistive tech, as a progressbar.
 */
export function LiveProgress({ progress }: { progress: number }) {
  const reduce = useReduce();
  const target = Math.min(1, Math.max(0, progress));
  const shown = useMotionValue(target);
  const label = useTransform(shown, (v) => `${Math.round(v * 100)}%`);

  useEffect(() => {
    const controls = animate(shown, target, { duration: reduce ? 0 : GLIDE_SECONDS, ease: "linear" });
    return () => controls.stop();
  }, [shown, target, reduce]);

  return (
    <div className="flex items-center gap-4">
      <div
        role="progressbar"
        aria-label="Pipeline progress"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(target * 100)}
        className="h-1.5 flex-1 overflow-hidden rounded-full bg-surface-seam"
      >
        <motion.div className="h-full origin-left rounded-full bg-brand-primary" style={{ scaleX: shown }} />
      </div>
      <motion.span
        aria-hidden="true"
        className="tabular w-11 shrink-0 text-right font-mono text-sm text-text-secondary"
      >
        {label}
      </motion.span>
    </div>
  );
}
