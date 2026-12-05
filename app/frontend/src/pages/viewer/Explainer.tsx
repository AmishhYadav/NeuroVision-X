import { AnimatePresence, motion } from "motion/react";
import { Check } from "lucide-react";
import { tween, useReduce } from "../../components/workspace/motionKit";
import { DISAGREEMENT_COLORS } from "../../lib/colors";
import { explainerCopy, outlineAvailable, type Compare, type Lens } from "./compare";

interface ExplainerProps {
  compare: Compare;
  lens: Lens;
  hasLabel: boolean;
  showOutline: boolean;
  onToggleOutline: () => void;
}

const rgb = ([r, g, b]: readonly [number, number, number]) => `rgb(${r} ${g} ${b})`;

/** Two colour keys for the Disagreement mode: they ARE the explanation there, so they sit in the sentence. */
function DisagreementKey() {
  return (
    <span className="mt-1 flex flex-wrap gap-x-4 gap-y-1">
      <span className="inline-flex items-start gap-1.5">
        <span
          aria-hidden="true"
          className="mt-1.5 h-2.5 w-2.5 shrink-0 rounded-sm"
          style={{ backgroundColor: rgb(DISAGREEMENT_COLORS.falseNegative) }}
        />
        <span>
          <span className="text-text-primary">False negative</span>: tumour in the truth that the model missed
        </span>
      </span>
      <span className="inline-flex items-start gap-1.5">
        <span
          aria-hidden="true"
          className="mt-1.5 h-2.5 w-2.5 shrink-0 rounded-sm"
          style={{ backgroundColor: rgb(DISAGREEMENT_COLORS.falsePositive) }}
        />
        <span>
          <span className="text-text-primary">False positive</span>: tumour the model drew that the truth lacks
        </span>
      </span>
    </span>
  );
}

/**
 * One or two sentences under the controls saying what the picture shows, and
 * the ground-truth outline toggle. The text cross-fades when the mode
 * changes; its box has a fixed minimum height so the stage below does not
 * jump as the copy changes.
 */
export function Explainer({ compare, lens, hasLabel, showOutline, onToggleOutline }: ExplainerProps) {
  const reduce = useReduce();
  const copy = explainerCopy(compare, lens);
  const outlineOn = outlineAvailable(compare, hasLabel);
  return (
    <section aria-label="What the picture shows" className="flex flex-wrap items-start gap-x-4 gap-y-2">
      <div className="min-h-[3.25rem] min-w-0 flex-1 basis-72" aria-live="polite">
        <AnimatePresence mode="wait" initial={false}>
          <motion.p
            key={`${compare}-${lens}`}
            className="max-w-3xl text-[13px] leading-relaxed text-text-secondary"
            initial={{ opacity: 0, y: reduce ? 0 : 4 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0 }}
            transition={tween(reduce, 0.18)}
          >
            <span className="text-text-primary">{copy.lead}</span>
            {copy.caveat && <> {copy.caveat}</>}
            {compare === "disagreement" && <DisagreementKey />}
          </motion.p>
        </AnimatePresence>
      </div>
      <button
        type="button"
        disabled={!outlineOn}
        aria-pressed={showOutline && outlineOn}
        onClick={onToggleOutline}
        title={
          !hasLabel
            ? "No ground-truth label for this case."
            : compare !== "prediction"
              ? "The outline is drawn over the prediction only."
              : "Outline the ground-truth whole tumour"
        }
        className={`inline-flex min-h-9 shrink-0 touch-manipulation items-center gap-1.5 rounded-lg border px-2.5 text-[13px] transition-colors pointer-coarse:min-h-touch ${
          !outlineOn
            ? "cursor-not-allowed border-surface-seam text-text-dim"
            : showOutline
              ? "border-brand-primary/40 bg-brand-primary/15 text-text-primary"
              : "border-surface-seam text-text-secondary hover:bg-surface-raised hover:text-text-primary"
        }`}
      >
        <span
          aria-hidden="true"
          className={`inline-flex h-3.5 w-3.5 items-center justify-center rounded-sm border ${
            showOutline && outlineOn ? "border-brand-primary bg-brand-primary text-brand-ink" : "border-text-dim"
          }`}
        >
          {showOutline && outlineOn && <Check size={10} strokeWidth={3} />}
        </span>
        Truth outline
      </button>
    </section>
  );
}
