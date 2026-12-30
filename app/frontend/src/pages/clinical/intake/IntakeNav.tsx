import { ArrowLeft } from "lucide-react";
import type { ReactNode } from "react";
import type { ClinicalJob } from "../../../api";
import { StudyName } from "../StudyName";
import { GHOST_BUTTON } from "./ui";

/** The rows above a job screen: back to the list, the short code and an optional state mark, then who and when. */
export function IntakeNav({ job, onBack, children }: { job: ClinicalJob; onBack: () => void; children?: ReactNode }) {
  const waiting = job.state === "queued" || job.state === "running";
  return (
    <div className="flex flex-col gap-1">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
        <button type="button" onClick={onBack} className={`${GHOST_BUTTON} -ml-3`}>
          <ArrowLeft size={15} aria-hidden="true" />
          All studies
        </button>
        <span className="font-mono text-[13px] text-text-dim" title={`Study ${job.job_id}`}>
          {job.job_id.slice(0, 8)}
        </span>
        {children}
      </div>
      {/* The line is there from the start, so nothing jumps when ingest reads the name. */}
      <StudyName
        job={job}
        className="text-base text-text-primary"
        unread={waiting ? "Patient and scan date appear once the files are read." : undefined}
      />
    </div>
  );
}
