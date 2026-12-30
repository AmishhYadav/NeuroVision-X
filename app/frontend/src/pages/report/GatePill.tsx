// A clinical job's gate verdict as a pill, in the hero. The label is the
// gate's own word and the colour never carries it alone (text + icon shape).
import { Check, OctagonX, TriangleAlert } from "lucide-react";
import { motion } from "motion/react";
import type { GateDecisionValue } from "../../api";
import { tween, useReduce } from "./motion";

const LOOK = {
  proceed: { label: "PROCEED", Icon: Check, cls: "border-gate-proceed/40 bg-gate-proceed/10 text-gate-proceed" },
  proceed_with_caution: {
    label: "PROCEED WITH CAUTION",
    Icon: TriangleAlert,
    cls: "border-gate-caution/40 bg-gate-caution/10 text-gate-caution",
  },
  // A refused job normally has no report; if one ever does, the verdict must not go missing.
  refuse: { label: "REFUSE", Icon: OctagonX, cls: "border-gate-refuse/40 bg-gate-refuse/10 text-gate-refuse" },
} as const;

export function GatePill({ decision }: { decision: GateDecisionValue | null }) {
  const reduce = useReduce();
  if (decision === null) return null;
  const { label, Icon, cls } = LOOK[decision];
  return (
    <motion.span
      className={`inline-flex items-center gap-2 rounded-full border py-1 pr-3 pl-2.5 text-[13px] font-semibold ${cls}`}
      initial={reduce ? false : { opacity: 0, y: 6 }}
      animate={{ opacity: 1, y: 0 }}
      transition={tween(reduce, 0.4, 0.2)}
    >
      <Icon size={14} strokeWidth={2.6} aria-hidden="true" />
      <span>
        <span className="sr-only">Gate verdict: </span>
        {label}
      </span>
    </motion.span>
  );
}
