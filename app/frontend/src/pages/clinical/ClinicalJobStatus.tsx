import { motion } from "motion/react";
import type { ClinicalJob, ClinicalJobState } from "../../api";
import { tween, useReduce } from "../../components/workspace/motionKit";

interface ClinicalJobStatusProps {
  job: ClinicalJob;
}

const STATE_LABEL: Record<ClinicalJobState, string> = {
  queued: "Queued",
  running: "Running",
  done: "Done",
  refused: "Declined",
  failed: "Failed",
};

// Deliberately NOT alarm-red for "refused" - a refusal is the pipeline
// correctly declining a study, not a system fault (see
// app/backend/clinical_jobs.py's module docstring). It uses gate-caution.
// "failed" is a genuine fault (a bad checkpoint path, a bug) and is the only
// state that gets the fault colour (brand-pink).
const STATE_DOT_CLASS: Record<ClinicalJobState, string> = {
  queued: "bg-text-dim",
  running: "bg-brand-primary motion-safe:animate-pulse",
  done: "bg-brand-teal",
  refused: "bg-gate-caution",
  failed: "bg-brand-pink",
};

/** State badge + stage label + (while it runs) a determinate bar; `job.progress` is already `0..1`. */
export function ClinicalJobStatus({ job }: ClinicalJobStatusProps) {
  const reduce = useReduce();
  const value = Math.min(1, Math.max(0, job.progress));
  const pct = Math.round(value * 100);

  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center gap-3">
        <span
          className={`h-2.5 w-2.5 shrink-0 rounded-full ${STATE_DOT_CLASS[job.state]}`}
          aria-hidden="true"
        />
        <span className="font-heading text-lg font-semibold text-text-primary">
          {STATE_LABEL[job.state]}
        </span>
        <span className="chip">{job.stage}</span>
        <span className="tabular ml-auto shrink-0 font-mono text-[11px] text-text-dim">
          job {job.job_id.slice(0, 8)}
        </span>
      </div>
      {(job.state === "queued" || job.state === "running") && (
        <div className="flex items-center gap-3">
          <span className="h-1 flex-1 overflow-hidden rounded bg-surface-seam">
            <motion.span
              className="block h-1 origin-left rounded bg-brand-primary"
              initial={false}
              animate={{ scaleX: value }}
              transition={tween(reduce, 0.3)}
            />
          </span>
          <span className="tabular w-9 shrink-0 text-right font-mono text-[11px] text-text-secondary">
            {pct}%
          </span>
        </div>
      )}
    </div>
  );
}
