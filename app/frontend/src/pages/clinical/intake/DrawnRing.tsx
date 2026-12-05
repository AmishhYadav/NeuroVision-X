import { motion } from "motion/react";
import type { ReactNode } from "react";
import { tween, useReduce } from "../../../components/workspace/motionKit";

const TONE = {
  caution: { stroke: "stroke-gate-caution", text: "text-gate-caution", ground: "bg-gate-caution/10" },
  fault: { stroke: "stroke-brand-pink", text: "text-brand-pink", ground: "bg-brand-pink/10" },
} as const;

/**
 * The outcome mark on the refused and failed screens: the same ring-that-draws
 * -itself the workspace's verdict pill uses, at a larger size, with an icon
 * fading up inside it. Decorative (the headline and label carry the meaning).
 */
export function DrawnRing({ tone, children }: { tone: keyof typeof TONE; children: ReactNode }) {
  const reduce = useReduce();
  const t = TONE[tone];
  return (
    <span
      aria-hidden="true"
      className={`relative inline-flex h-12 w-12 shrink-0 items-center justify-center rounded-full ${t.ground}`}
    >
      <svg viewBox="0 0 48 48" className="absolute inset-0 h-12 w-12 -rotate-90">
        <circle cx="24" cy="24" r="22" fill="none" strokeWidth="2" className="stroke-surface-seam" />
        <motion.circle
          cx="24"
          cy="24"
          r="22"
          fill="none"
          strokeWidth="2"
          strokeLinecap="round"
          className={t.stroke}
          initial={reduce ? false : { pathLength: 0 }}
          animate={{ pathLength: 1 }}
          transition={tween(reduce, 0.8, 0.1)}
        />
      </svg>
      <motion.span
        className={t.text}
        initial={reduce ? false : { opacity: 0, scale: 0.7 }}
        animate={{ opacity: 1, scale: 1 }}
        transition={tween(reduce, 0.3, 0.55)}
      >
        {children}
      </motion.span>
    </span>
  );
}
