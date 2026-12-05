import { motion } from "motion/react";
import type { GateDecisionValue } from "../../../api";
import { tween, useReduce } from "../../../components/workspace/motionKit";
import type { ThresholdRow } from "./signals";
import { VerdictTag, type TagTone } from "./VerdictTag";

const TONE: Record<GateDecisionValue, TagTone> = {
  proceed: "proceed",
  proceed_with_caution: "caution",
  refuse: "refuse",
};
const WORD: Record<GateDecisionValue, string> = {
  proceed: "PROCEED",
  proceed_with_caution: "CAUTION",
  refuse: "REFUSE",
};
const FILL: Record<GateDecisionValue, string> = {
  proceed: "bg-gate-proceed",
  proceed_with_caution: "bg-gate-caution",
  refuse: "bg-gate-caution",
};

/**
 * One measured value against its threshold(s): a bar filled to the value, a
 * tick at each threshold, then the same numbers as a sentence (the bar is
 * decoration for the eye; the sentence is what a screen reader gets).
 * The fill draws in with a clip-path, like the workspace's other bars.
 */
export function ThresholdBar({ row, delay = 0 }: { row: ThresholdRow; delay?: number }) {
  const reduce = useReduce();
  const pct = (n: number) => `${Math.min(100, Math.max(0, (n / row.scaleMax) * 100))}%`;
  return (
    <div className="flex flex-col gap-1.5">
      <div className="flex items-baseline justify-between gap-3">
        <span className="text-sm text-text-primary">{row.label}</span>
        <span className="flex items-baseline gap-3">
          <span className="tabular font-mono text-sm text-text-primary">{row.display}</span>
          <VerdictTag tone={TONE[row.decision]} label={WORD[row.decision]} />
        </span>
      </div>
      <div aria-hidden="true" className="relative h-1.5 rounded-full bg-surface-seam">
        <motion.div
          className={`h-full rounded-full ${FILL[row.decision]}`}
          style={{ width: pct(row.value) }}
          initial={reduce ? false : { clipPath: "inset(0 100% 0 0)" }}
          animate={{ clipPath: "inset(0 0% 0 0)" }}
          transition={tween(reduce, 0.7, 0.2 + delay)}
        />
        {row.marks.map((m) => (
          <span
            key={m.at}
            className="absolute top-1/2 h-3.5 w-0.5 -translate-x-1/2 -translate-y-1/2 rounded-full bg-text-primary"
            style={{ left: pct(m.at) }}
          />
        ))}
      </div>
      <p className="text-xs text-text-dim">
        <span className="sr-only">{row.summary} </span>
        <span aria-hidden="true">{row.marks.map((m) => m.label).join(" · ")}</span>
      </p>
    </div>
  );
}
