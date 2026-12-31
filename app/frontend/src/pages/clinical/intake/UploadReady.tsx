import { Play } from "lucide-react";
import { Segmented } from "../../../components/workspace/Segmented";
import {
  DIAGNOSIS_OPTIONS,
  DIAGNOSIS_QUESTION,
  PRIOR_TREATMENT_OPTIONS,
  PRIOR_TREATMENT_QUESTION,
  diagnosisNote,
  missingAnswerNote,
  priorTreatmentNote,
  toStudyUpload,
  type StudyUpload,
} from "../../../lib/uploadQuestions";
import type { Diagnosis, PriorTreatment } from "../../../api";
import { GHOST_BUTTON, PRIMARY_BUTTON } from "./ui";

interface UploadReadyProps {
  file: File;
  age: string;
  answer: PriorTreatment | null;
  diagnosis: Diagnosis | null;
  secondModelAvailable: boolean;
  submitting: boolean;
  onAge: (age: string) => void;
  onAnswer: (answer: PriorTreatment) => void;
  onDiagnosis: (diagnosis: Diagnosis) => void;
  onSubmit: (upload: StudyUpload) => void;
  onBrowse: () => void;
}

/** Bytes as B / KB / MB (1 decimal, base 1024). */
function formatBytes(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / (1024 * 1024)).toFixed(1)} MB`;
}

interface QuestionProps<T extends string> {
  question: string;
  options: { value: T; label: string }[];
  value: T | null;
  onChange: (value: T) => void;
  /** What the answer means for the result. */
  note: string | null;
  disabled: boolean;
  layoutId: string;
}

function Question<T extends string>({
  question,
  options,
  value,
  onChange,
  note,
  disabled,
  layoutId,
}: QuestionProps<T>) {
  return (
    <div className="flex flex-col items-center gap-2">
      <p className="max-w-sm text-sm text-text-primary">{question}</p>
      <Segmented
        label={question}
        layoutId={layoutId}
        value={value}
        onChange={onChange}
        options={options.map((o) => ({ ...o, disabled }))}
        optionClassName="min-w-20"
      />
      {/* Always mounted so the sentence is announced when it appears. */}
      <p aria-live="polite" className="max-w-sm text-sm leading-relaxed text-text-secondary empty:hidden">
        {note}
      </p>
    </div>
  );
}

/**
 * The upload box once a file is chosen: what it is, the three things only the
 * uploader knows (age, earlier treatment, the disease), and the one primary
 * button. The two questions have no default and the button waits for both, so
 * no answer is ever sent that nobody gave.
 */
export function UploadReady(props: UploadReadyProps) {
  const { file, age, answer, diagnosis, secondModelAvailable, submitting } = props;
  const { onAge, onAnswer, onDiagnosis, onSubmit, onBrowse } = props;
  const upload = toStudyUpload(file, age, answer, diagnosis);
  const missing = missingAnswerNote(answer, diagnosis);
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

      <Question
        question={PRIOR_TREATMENT_QUESTION}
        options={PRIOR_TREATMENT_OPTIONS}
        value={answer}
        onChange={onAnswer}
        note={priorTreatmentNote(answer, secondModelAvailable)}
        disabled={submitting}
        layoutId="prior-treatment-pill"
      />
      <Question
        question={DIAGNOSIS_QUESTION}
        options={DIAGNOSIS_OPTIONS}
        value={diagnosis}
        onChange={onDiagnosis}
        note={diagnosisNote(diagnosis)}
        disabled={submitting}
        layoutId="diagnosis-pill"
      />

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
        {missing && (
          <p id="start-blocked" className="text-xs text-text-dim">
            {missing}
          </p>
        )}
      </div>
    </>
  );
}
