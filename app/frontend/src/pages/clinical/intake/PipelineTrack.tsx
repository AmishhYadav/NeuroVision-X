import { Check, Hand, X } from "lucide-react";
import { motion } from "motion/react";
import { pipelineStepsFor, type StepStatus } from "../../../lib/pipelineSteps";
import { EASE_OUT, tween, useReduce } from "../../../components/workspace/motionKit";

// A refusal is a correct outcome, so its step reads "declined", not "error".
const STATUS_WORD: Record<StepStatus, string> = {
  pending: "pending",
  active: "in progress",
  done: "done",
  refused: "declined here",
  failed: "failed",
};

const NODE_CLASS: Record<StepStatus | "preview", string> = {
  preview: "border-surface-seam text-text-secondary",
  pending: "border-surface-seam text-text-dim",
  active: "border-brand-primary text-brand-primary",
  done: "border-brand-teal/60 text-brand-teal",
  refused: "border-gate-caution text-gate-caution",
  failed: "border-brand-pink text-brand-pink",
};

interface PipelineTrackProps {
  /** One status per step. Omit for the "what happens next" preview on the upload page. */
  statuses?: StepStatus[];
  /** The job's `segmentation_model`; decides the wording of two step details. */
  model?: string;
}

/**
 * The eight pipeline steps as a track. Horizontal when its own container is
 * wide enough (a container query, so the narrow "Pipeline & QC" sheet gets the
 * vertical form without any prop), vertical otherwise.
 *
 * Without `statuses` it is the upload page's preview: every step neutral, and
 * one light travels along the track once on load. With `statuses` it is live:
 * finished steps tick in and fill the line behind them, the current step has a
 * pulsing ring, future steps are dim. All motion is transform/opacity and is
 * dropped under reduced motion; nothing is hidden until an animation ends.
 */
export function PipelineTrack({ statuses, model }: PipelineTrackProps) {
  const reduce = useReduce();
  const preview = !statuses;
  const steps = pipelineStepsFor(model);
  const last = steps.length - 1;

  return (
    <div className="@container relative">
      {preview && !reduce && <TravellingLight />}
      <ol aria-label="Pipeline" className="flex flex-col @4xl:grid @4xl:grid-cols-8">
        {steps.map((step, i) => {
          const status: StepStatus = statuses?.[i] ?? "pending";
          const filled = status === "done";
          return (
            <li
              key={step.key}
              aria-label={
                preview ? `Step ${i + 1}: ${step.label}` : `Step ${i + 1}, ${step.label}: ${STATUS_WORD[status]}`
              }
              aria-current={status === "active" ? "step" : undefined}
              className="relative flex gap-4 pb-5 last:pb-0 @4xl:flex-col @4xl:items-center @4xl:gap-3 @4xl:pb-0 @4xl:text-center"
            >
              {i < last && (
                <>
                  {/* vertical connector */}
                  <span className="absolute top-8 bottom-0 left-4 w-px -translate-x-1/2 bg-surface-seam @4xl:hidden">
                    <Fill axis="y" on={filled} reduce={reduce} />
                  </span>
                  {/* horizontal connector, node centre to next node centre */}
                  <span className="absolute top-4 left-1/2 hidden h-px w-full bg-surface-seam @4xl:block">
                    <Fill axis="x" on={filled} reduce={reduce} />
                  </span>
                </>
              )}
              <StepNode index={i} status={status} preview={preview} reduce={reduce} />
              <div className="min-w-0 pt-1 @4xl:px-1 @4xl:pt-0">
                <p
                  className={`text-sm leading-tight ${
                    status === "active"
                      ? "font-semibold text-text-primary"
                      : status === "pending"
                        ? "text-text-dim"
                        : "text-text-primary"
                  } ${preview ? "font-medium" : ""}`}
                >
                  {step.label}
                </p>
                <p className="mt-0.5 text-xs leading-snug text-text-dim">{step.detail}</p>
                {(status === "failed" || status === "refused") && (
                  <p className={`mt-1 text-xs ${status === "failed" ? "text-brand-pink" : "text-gate-caution"}`}>
                    {STATUS_WORD[status]}
                  </p>
                )}
              </div>
            </li>
          );
        })}
      </ol>
    </div>
  );
}

/** The line behind a finished step, drawn in with a scale (transform only). */
function Fill({ axis, on, reduce }: { axis: "x" | "y"; on: boolean; reduce: boolean }) {
  return (
    <motion.span
      aria-hidden="true"
      className={`block h-full w-full bg-brand-teal/50 ${axis === "x" ? "origin-left" : "origin-top"}`}
      initial={false}
      animate={axis === "x" ? { scaleX: on ? 1 : 0 } : { scaleY: on ? 1 : 0 }}
      transition={tween(reduce, 0.5)}
    />
  );
}

function StepNode({
  index,
  status,
  preview,
  reduce,
}: {
  index: number;
  status: StepStatus;
  preview: boolean;
  reduce: boolean;
}) {
  const tone = NODE_CLASS[preview ? "preview" : status];
  return (
    <span
      className={`relative z-10 flex h-8 w-8 shrink-0 items-center justify-center rounded-full border bg-surface-page font-mono text-xs ${tone}`}
    >
      {status === "active" && !reduce && (
        <motion.span
          aria-hidden="true"
          className="absolute inset-0 rounded-full border border-brand-primary"
          animate={{ scale: [1, 1.7], opacity: [0.6, 0] }}
          transition={{ duration: 1.6, ease: EASE_OUT, repeat: Infinity }}
        />
      )}
      {preview && !reduce && (
        // One ping as the travelling light passes this node.
        <motion.span
          aria-hidden="true"
          className="absolute inset-0 rounded-full border border-brand-primary"
          initial={{ opacity: 0 }}
          animate={{ scale: [1, 1.6], opacity: [0.7, 0] }}
          transition={{ duration: 0.6, ease: EASE_OUT, delay: 0.35 + index * 0.22 }}
        />
      )}
      {status === "done" ? (
        <motion.span
          initial={reduce ? false : { opacity: 0, scale: 0.6 }}
          animate={{ opacity: 1, scale: 1 }}
          transition={tween(reduce, 0.3, index * 0.05)}
          className="flex"
        >
          <Check size={15} strokeWidth={2.6} aria-hidden="true" />
        </motion.span>
      ) : status === "refused" ? (
        <Hand size={14} aria-hidden="true" />
      ) : status === "failed" ? (
        <X size={15} strokeWidth={2.4} aria-hidden="true" />
      ) : (
        String(index + 1).padStart(2, "0")
      )}
    </span>
  );
}

/**
 * The preview's single travelling light: a short 1px segment that crosses the
 * node centres once. Two copies (horizontal, vertical), one shown per layout.
 */
function TravellingLight() {
  const run = { duration: 1.9, ease: [0.45, 0, 0.25, 1] as const, delay: 0.3 };
  return (
    <>
      <span
        aria-hidden="true"
        className="pointer-events-none absolute top-4 right-[6.25%] left-[6.25%] z-[5] hidden h-px overflow-hidden @4xl:block"
      >
        <motion.span
          className="block h-px w-1/5 bg-brand-primary"
          initial={{ x: "-100%", opacity: 0 }}
          animate={{ x: "500%", opacity: [0, 1, 1, 0] }}
          transition={{ ...run, opacity: { ...run, times: [0, 0.15, 0.85, 1] } }}
        />
      </span>
      <span
        aria-hidden="true"
        className="pointer-events-none absolute top-4 bottom-4 left-4 z-[5] w-px -translate-x-1/2 overflow-hidden @4xl:hidden"
      >
        <motion.span
          className="block h-1/5 w-px bg-brand-primary"
          initial={{ y: "-100%", opacity: 0 }}
          animate={{ y: "500%", opacity: [0, 1, 1, 0] }}
          transition={{ ...run, opacity: { ...run, times: [0, 0.15, 0.85, 1] } }}
        />
      </span>
    </>
  );
}
