import { Hand } from "lucide-react";
import type { ReactNode } from "react";
import type { ClinicalJob } from "../../api";
import { PIPELINE_STEPS, stepIndexForStage } from "../../lib/pipelineSteps";
import { DrawnRing } from "./intake/DrawnRing";
import { refusalReasons } from "./intake/signals";

interface RefusalBannerProps {
  job: ClinicalJob;
  /** The screen's actions (primary first). Rendered under the explanation. */
  actions?: ReactNode;
}

/**
 * The verdict block for `job.state === "refused"`.
 *
 * A refusal here is the pipeline correctly declining a study it could not
 * safely segment, not a bug or a system failure (see
 * `app/backend/clinical_jobs.py`'s module docstring and `app/README.md`'s
 * clinical-upload section). So: calm amber, never the fault colour, and the
 * copy says outright that this is the intended outcome. The specific reason
 * is read from whichever gate refused (see `refusalReasons`), the first one
 * as the lead sentence and any others listed beneath it.
 */
export function RefusalBanner({ job, actions }: RefusalBannerProps) {
  const [lead, ...others] = refusalReasons(job);
  const stepIndex = stepIndexForStage(job.stage);

  return (
    <div role="status" className="flex flex-col gap-5">
      <div className="flex items-center gap-4">
        <DrawnRing tone="caution">
          <Hand size={20} strokeWidth={1.8} />
        </DrawnRing>
        <div>
          <p className="text-sm font-semibold text-gate-caution">REFUSE</p>
          {stepIndex >= 0 && (
            <p className="text-xs text-text-dim">
              Stopped at step {stepIndex + 1} of {PIPELINE_STEPS.length}: {PIPELINE_STEPS[stepIndex].label}
            </p>
          )}
        </div>
      </div>

      <h1 className="font-heading text-3xl leading-tight font-semibold sm:text-4xl">Study declined by the gate</h1>

      {lead && <p className="text-base leading-relaxed text-text-primary">{lead.message}</p>}
      {others.length > 0 && (
        <ul className="flex flex-col gap-1.5">
          {others.map((r) => (
            <li key={r.key} className="text-sm leading-relaxed text-text-secondary">
              <span className="text-text-primary">{r.source}:</span> {r.message}
            </li>
          ))}
        </ul>
      )}

      <p className="max-w-prose text-sm leading-relaxed text-text-secondary">
        The pipeline determined it could not safely segment this study and stopped before producing a
        result. This is the intended, correct outcome for a study a gate cannot clear - not a system
        error.
      </p>

      {actions && <div className="flex flex-wrap items-center gap-2 pt-1">{actions}</div>}
    </div>
  );
}
