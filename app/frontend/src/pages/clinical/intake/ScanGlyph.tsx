import { Brain } from "lucide-react";
import { motion } from "motion/react";
import { useReduce } from "../../../components/workspace/motionKit";

/**
 * An outline brain with a single scan line sweeping down it while the pipeline
 * is working. Decorative: hidden from assistive tech, and the sweep is dropped
 * under reduced motion. The line is a full-size box whose bottom border is the
 * line, translated top to bottom (transform only), clipped by the wrapper.
 */
export function ScanGlyph({ scanning }: { scanning: boolean }) {
  const reduce = useReduce();
  return (
    <div
      aria-hidden="true"
      className="relative h-20 w-20 shrink-0 overflow-hidden rounded-xl border border-surface-seam bg-surface-panel sm:h-24 sm:w-24"
    >
      <div className="flex h-full w-full items-center justify-center">
        <Brain strokeWidth={1.1} className="h-12 w-12 text-text-secondary sm:h-14 sm:w-14" />
      </div>
      {scanning && !reduce && (
        <motion.div
          className="absolute inset-0 border-b border-brand-primary"
          initial={{ y: "-100%" }}
          animate={{ y: "0%" }}
          transition={{ duration: 2.4, ease: "easeInOut", repeat: Infinity, repeatType: "reverse" }}
        />
      )}
    </div>
  );
}
