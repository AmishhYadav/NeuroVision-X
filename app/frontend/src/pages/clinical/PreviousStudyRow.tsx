import { ArrowRight, Trash2 } from "lucide-react";
import type { ClinicalJob } from "../../api";
import { canDeleteStudy } from "../../lib/deleteStudy";
import { formatRelativeTime } from "../../lib/relativeTime";
import { studyNameText } from "../../lib/studyName";
import { DeleteConfirm } from "./DeleteConfirm";
import { VerdictTag, type TagTone } from "./intake/VerdictTag";
import { StudyName } from "./StudyName";

/**
 * What to call a job in the list. A job that reached the gate shows the gate's
 * own word (PROCEED / CAUTION / REFUSE); one refused earlier, by input QC, has
 * no decision but is still a REFUSE; the rest show their plain state. Refuse is
 * amber, never the fault colour: it is a correct outcome.
 */
function tagFor(job: ClinicalJob): { tone: TagTone; label: string } {
  const decision = job.gatekeeper_decision?.decision;
  if (decision === "proceed") return { tone: "proceed", label: "PROCEED" };
  if (decision === "proceed_with_caution") return { tone: "caution", label: "CAUTION" };
  if (decision === "refuse" || job.state === "refused") return { tone: "refuse", label: "REFUSE" };
  if (job.state === "failed") return { tone: "fault", label: "Failed" };
  if (job.state === "running") return { tone: "running", label: "Running" };
  if (job.state === "queued") return { tone: "neutral", label: "Queued" };
  return { tone: "neutral", label: "Done" };
}

interface PreviousStudyRowProps {
  job: ClinicalJob;
  confirming: boolean;
  onOpen: () => void;
  onAskDelete: () => void;
  onCancelDelete: () => void;
  onDeleted: () => void;
}

/** One study: the row opens it, the button beside it deletes it (in two steps, below the row). */
export function PreviousStudyRow(props: PreviousStudyRowProps) {
  const { job, confirming, onOpen, onAskDelete, onCancelDelete, onDeleted } = props;
  const tag = tagFor(job);
  const code = job.job_id.slice(0, 8);
  return (
    <>
      <div className="flex items-center gap-1">
        <button
          type="button"
          data-testid="previous-study-row"
          onClick={onOpen}
          className="group grid min-h-12 min-w-0 flex-1 touch-manipulation grid-cols-[minmax(0,1fr)_auto] items-center gap-x-3 gap-y-1.5 rounded-lg px-3 py-3 text-left transition-colors duration-150 hover:bg-surface-raised/60"
        >
          <VerdictTag tone={tag.tone} label={tag.label} />
          <span className="tabular justify-self-end text-xs text-text-dim">{formatRelativeTime(job.created_at)}</span>
          <StudyName job={job} className="col-span-2 text-sm text-text-primary" />
          <span className="flex min-w-0 items-center gap-2">
            <span className="font-mono text-xs text-text-dim" title={`Study ${job.job_id}`}>
              {code}
            </span>
            {job.training_overlap && (
              <span
                data-testid="training-overlap-tag"
                className="chip border-gate-caution/50 font-sans text-gate-caution"
              >
                training patient
              </span>
            )}
          </span>
          {/* Revealed on hover/focus; always shown on touch, where there is no hover. */}
          <span className="flex items-center gap-1 justify-self-end text-xs text-text-secondary opacity-0 transition-opacity duration-150 group-hover:opacity-100 group-focus-visible:opacity-100 pointer-coarse:opacity-100">
            Open
            <ArrowRight size={13} aria-hidden="true" />
          </span>
        </button>
        {canDeleteStudy(job) ? (
          <button
            type="button"
            aria-label={`Delete study ${code}, ${studyNameText(job)}`}
            title="Delete study"
            aria-expanded={confirming}
            onClick={confirming ? onCancelDelete : onAskDelete}
            className="inline-flex h-9 w-9 shrink-0 touch-manipulation items-center justify-center rounded-lg text-text-dim transition-colors hover:bg-surface-raised hover:text-text-primary pointer-coarse:h-touch pointer-coarse:w-touch"
          >
            <Trash2 size={15} aria-hidden="true" />
          </button>
        ) : (
          // Holds the column, so running rows line up with the rest.
          <span className="w-9 shrink-0 pointer-coarse:w-touch" aria-hidden="true" />
        )}
      </div>
      {confirming && (
        <div className="pb-3">
          <DeleteConfirm job={job} onCancel={onCancelDelete} onDeleted={onDeleted} />
        </div>
      )}
    </>
  );
}
