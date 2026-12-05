import { Check, TriangleAlert } from "lucide-react";
import { motion } from "motion/react";
import { tween, useReduce } from "../../../components/workspace/motionKit";
import type { VerdictCopy } from "./verdict";

const TONE = {
  proceed: {
    text: "text-gate-proceed",
    stroke: "stroke-gate-proceed",
    pill: "border-gate-proceed/40 bg-gate-proceed/10",
  },
  caution: {
    text: "text-gate-caution",
    stroke: "stroke-gate-caution",
    pill: "border-gate-caution/40 bg-gate-caution/10",
  },
} as const;

/**
 * The verdict as a pill: a ring that draws itself in once on load, an icon
 * that fades up inside it, and the gate's label as text. The colour is never
 * the only signal (label + icon shape), and the ring is decorative.
 */
export function VerdictPill({ verdict }: { verdict: VerdictCopy }) {
  const reduce = useReduce();
  const tone = TONE[verdict.tone];
  const Icon = verdict.tone === "proceed" ? Check : TriangleAlert;
  return (
    <span
      data-testid="clinical-verdict"
      className={`inline-flex items-center gap-2 rounded-full border py-1 pr-3 pl-1.5 ${tone.pill}`}
    >
      <span className="relative inline-flex h-6 w-6 items-center justify-center" aria-hidden="true">
        <svg viewBox="0 0 24 24" className="absolute inset-0 h-6 w-6 -rotate-90">
          <circle cx="12" cy="12" r="10" fill="none" strokeWidth="2" className="stroke-surface-seam" />
          {/* pathLength 0 -> 1 draws the stroke; paint-only, no layout. */}
          <motion.circle
            cx="12"
            cy="12"
            r="10"
            fill="none"
            strokeWidth="2"
            strokeLinecap="round"
            className={tone.stroke}
            initial={reduce ? false : { pathLength: 0 }}
            animate={{ pathLength: 1 }}
            transition={tween(reduce, 0.9, 0.25)}
          />
        </svg>
        <motion.span
          className={tone.text}
          initial={reduce ? false : { opacity: 0, scale: 0.7 }}
          animate={{ opacity: 1, scale: 1 }}
          transition={tween(reduce, 0.3, 0.75)}
        >
          <Icon size={12} strokeWidth={2.6} />
        </motion.span>
      </span>
      <span className={`text-[13px] font-semibold ${tone.text}`}>{verdict.label}</span>
    </span>
  );
}
