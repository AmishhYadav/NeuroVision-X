// The top of a clinical job's report: whose scan it is, the job code under it
// and the gate verdict. The job is read once; if it cannot be, the heading
// stays generic (the report itself does not depend on it).
import { useEffect, useState } from "react";
import { getClinicalJob, type ClinicalJob } from "../../api";
import { StudyName } from "../clinical/StudyName";
import { GatePill } from "./GatePill";

export function JobHeading({ jobId }: { jobId: string }) {
  const [job, setJob] = useState<ClinicalJob | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    getClinicalJob(jobId, controller.signal)
      .then((found) => {
        if (!controller.signal.aborted) setJob(found);
      })
      .catch(() => {
        /* no name and no pill: both are on the study page too */
      });
    return () => controller.abort();
  }, [jobId]);

  return (
    <>
      <h1 className="mt-1.5 font-heading text-[1.5rem] leading-tight font-semibold text-text-primary sm:text-[1.75rem]">
        {job ? <StudyName job={job} /> : "Study report"}
      </h1>
      {/* The whole code, not the short one: it is what finds this study on disk (and the e2e check reads it). */}
      <p className="mt-2 font-mono text-xs break-all text-text-dim">Study {jobId}</p>
      <div className="mt-3 empty:hidden">
        <GatePill decision={job?.gatekeeper_decision?.decision ?? null} />
      </div>
    </>
  );
}
