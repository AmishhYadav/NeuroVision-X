import { Brain } from "lucide-react";
import { motion } from "motion/react";
import { useReduce } from "./motionKit";

/**
 * Stands in for the 3D twin until its volumes and geometry are in: an outline
 * brain breathing slowly and one scan line sweeping top to bottom. Both are
 * transform/opacity only and stop under reduced motion, leaving the outline
 * and the sentence.
 */
export function TwinPlaceholder() {
  const reduce = useReduce();
  return (
    <div
      role="status"
      className="relative flex h-full w-full flex-col items-center justify-center gap-3 overflow-hidden bg-surface-panel"
    >
      {!reduce && (
        <div className="pointer-events-none absolute inset-0 overflow-hidden" aria-hidden="true">
          <motion.div
            className="h-full w-full border-t border-brand-primary/40"
            initial={{ y: "-4%" }}
            animate={{ y: "100%" }}
            transition={{ duration: 3.2, repeat: Infinity, ease: "linear" }}
          />
        </div>
      )}
      <motion.div
        aria-hidden="true"
        className="text-text-dim"
        animate={reduce ? undefined : { opacity: [0.35, 0.9, 0.35], scale: [0.98, 1, 0.98] }}
        transition={{ duration: 2.8, repeat: Infinity, ease: "easeInOut" }}
      >
        <Brain size={72} strokeWidth={1} />
      </motion.div>
      <p className="text-xs text-text-dim">Reconstructing this case's geometry…</p>
    </div>
  );
}
