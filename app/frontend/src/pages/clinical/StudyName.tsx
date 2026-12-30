import { NOT_READ, studyName } from "../../lib/studyName";
import type { ClinicalJob } from "../../api";

/**
 * A study's name, "ID 12345 · scan 2 Mar 2026", wherever one is shown. A long
 * ID truncates (full text in the title) and the date drops to its own line
 * rather than being cut. Only spans, so it fits inside a button or a heading.
 */
export function StudyName({
  job,
  className = "",
  unread = NOT_READ,
}: {
  job: Pick<ClinicalJob, "patient_id" | "study_date" | "ingest_result">;
  className?: string;
  /** What to say before the files have been read. */
  unread?: string;
}) {
  const name = studyName(job);
  if (!name) {
    // The dim colour sits on its own span, so a caller's text colour cannot override it.
    return (
      <span className={`block ${className}`}>
        <span className="text-text-dim">{unread}</span>
      </span>
    );
  }
  if (!name.scan) return <span className={`block ${className}`}>{name.patient}</span>;
  return (
    <span className={`flex min-w-0 flex-wrap items-baseline gap-x-1.5 ${className}`}>
      <span className="flex max-w-full min-w-0 items-baseline gap-x-1.5">
        <span className="truncate print:whitespace-normal" title={name.patient}>
          {name.patient}
        </span>
        <span aria-hidden="true">·</span>
      </span>
      <span>{name.scan}</span>
    </span>
  );
}
