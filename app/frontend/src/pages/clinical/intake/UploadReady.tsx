import { Play } from "lucide-react";
import { Segmented } from "../../../components/workspace/Segmented";
import {
  PRIOR_TREATMENT_OPTIONS,
  PRIOR_TREATMENT_QUESTION,
  priorTreatmentNote,
  toStudyUpload,
  type StudyUpload,
} from "../../../lib/priorTreatment";
import type { PriorTreatment } from "../../../api";
import { GHOST_BUTTON, PRIMARY_BUTTON } from "./ui";

interface UploadReadyProps {
  file: File;
  age: string;
  answer: PriorTreatment | null;
  secondModelAvailable: boolean;
  submitting: boolean;
  onAge: (age: string) => void;
  onAnswer: (answer: PriorTreatment) => void;
  onSubmit: (upload: StudyUpload) => void;
  onBrowse: () => void;
}

/** Bytes as B / KB / MB (1 decimal, base 1024). */
function formatBytes(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / (1024 * 1024)).toFixed(1)} MB`;
}

/**
 * The upload box once a file is chosen: what it is, the two things only the
 * uploader knows (age, earlier treatment), and the one primary button. The
 * treatment question has no default and the button waits for it, so no answer
 * is ever sent that nobody gave.
 */
export function UploadReady(props: UploadReadyProps) {
  const { file, age, answer, secondModelAvailable, submitting, onAge, onAnswer, onSubmit, onBrowse } = props;
  const upload = toStudyUpload(file, age, answer);
  const note = priorTreatmentNote(answer, secondModelAvailable);
  const start = () => {
    if (upload) onSubmit(upload);
  };

  return (
    <>
      <div className="min-w-0 max-w-full">
        <p className="truncate font-mono text-base text-text-primary" title={file.name}>
          {file.name}
        </p>
        <p className="tabular font-mono text-xs text-text-dim">{formatBytes(file.size)}</p>
      </div>

      <div className="flex flex-col items-center gap-1.5">
        <label className="flex items-center gap-2 text-sm text-text-primary">
          Patient age in years
          <input
            type="number"
            inputMode="numeric"
            enterKeyHint="done"
            min={0}
            max={120}
            value={age}
            disabled={submitting}
            aria-describedby="age-hint"
            onChange={(e) => onAge(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter") start();
            }}
            className="tabular min-h-9 w-20 rounded-lg border border-text-dim/40 bg-surface-panel px-2 text-center font-mono text-sm text-text-primary focus-visible:border-brand-primary pointer-coarse:min-h-touch pointer-coarse:text-[16px]"
          />
        </label>
        <p id="age-hint" className="max-w-sm text-xs leading-relaxed text-text-dim">
          Optional. Used only if the scan files carry no age. Without any age the result is marked Caution.
        </p>
      </div>

      <div className="flex flex-col items-center gap-2">
        <p className="max-w-sm text-sm text-text-primary">{PRIOR_TREATMENT_QUESTION}</p>
        <Segmented
          label={PRIOR_TREATMENT_QUESTION}
          layoutId="prior-treatment-pill"
          value={answer}
          onChange={onAnswer}
          options={PRIOR_TREATMENT_OPTIONS.map((o) => ({ ...o, disabled: submitting }))}
          optionClassName="min-w-20"
        />
        {/* Always mounted so the sentence is announced when it appears. */}
        <p aria-live="polite" className="max-w-sm text-sm leading-relaxed text-text-secondary empty:hidden">
          {note}
        </p>
      </div>

      <div className="flex flex-col items-center gap-2">
        <div className="flex flex-wrap items-center justify-center gap-2">
          <button
            type="button"
            className={PRIMARY_BUTTON}
            disabled={submitting || !upload}
            aria-describedby={upload ? undefined : "start-blocked"}
            onClick={start}
          >
            <Play className="h-4 w-4" aria-hidden="true" />
            {submitting ? "Uploading…" : "Start pipeline"}
          </button>
          <button type="button" className={GHOST_BUTTON} disabled={submitting} onClick={onBrowse}>
            Choose a different file
          </button>
        </div>
        {!upload && (
          <p id="start-blocked" className="text-xs text-text-dim">
            Answer the question about surgery or radiotherapy to start.
          </p>
        )}
      </div>
    </>
  );
}
