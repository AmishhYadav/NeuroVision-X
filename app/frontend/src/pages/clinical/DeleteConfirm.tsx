import { Trash2 } from "lucide-react";
import { useEffect, useId, useRef, useState } from "react";
import { Rise } from "../../components/workspace/motionKit";
import { deleteStudy } from "../../lib/deleteStudy";
import { studyNameText } from "../../lib/studyName";
import type { ClinicalJob } from "../../api";
import { SECONDARY_BUTTON } from "./intake/ui";

/**
 * The second step of deleting a study, written into the page where it was
 * asked for. It names the study, starts on Cancel (Escape does the same) and
 * keeps any error right here.
 */
export function DeleteConfirm({
  job,
  onCancel,
  onDeleted,
}: {
  job: ClinicalJob;
  onCancel: () => void;
  onDeleted: () => void;
}) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const cancelRef = useRef<HTMLButtonElement>(null);
  // Read at first render, before focus moves to Cancel. (An effect would read it
  // twice in development and remember Cancel itself.)
  const [opener] = useState(() => document.activeElement);
  const questionId = useId();
  const nameId = useId();

  useEffect(() => {
    cancelRef.current?.focus();
  }, []);

  function cancel() {
    if (busy) return;
    if (opener instanceof HTMLElement) opener.focus();
    onCancel();
  }

  async function confirm() {
    setBusy(true);
    setError(null);
    const outcome = await deleteStudy(job.job_id);
    if (outcome.deleted) return onDeleted();
    setError(outcome.message);
    setBusy(false);
  }

  return (
    <Rise>
      <div
        role="group"
        aria-labelledby={questionId}
        data-testid="delete-confirm"
        onKeyDown={(e) => {
          if (e.key === "Escape") cancel();
        }}
        className="flex max-w-xl flex-col gap-2 rounded-lg border border-text-dim/50 bg-surface-panel p-3"
      >
        <p id={questionId} className="text-sm leading-relaxed text-text-primary">
          Delete this study and its images from this computer? This cannot be undone.
        </p>
        <p id={nameId} className="text-xs leading-relaxed wrap-anywhere text-text-secondary">
          {studyNameText(job)} · study <span className="font-mono">{job.job_id.slice(0, 8)}</span>
        </p>
        {error && (
          <p role="alert" className="text-sm leading-relaxed text-gate-caution">
            {error}
          </p>
        )}
        <div className="flex flex-wrap gap-2 pt-1">
          <button ref={cancelRef} type="button" aria-describedby={nameId} className={SECONDARY_BUTTON} onClick={cancel}>
            Cancel
          </button>
          <button type="button" className={SECONDARY_BUTTON} disabled={busy} onClick={() => void confirm()}>
            <Trash2 size={15} aria-hidden="true" />
            {busy ? "Deleting…" : "Delete study"}
          </button>
        </div>
      </div>
    </Rise>
  );
}
