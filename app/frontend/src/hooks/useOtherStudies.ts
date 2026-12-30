import { useEffect, useMemo, useState } from "react";
import { listClinicalJobs, type ClinicalJob } from "../api";
import { studiesToCompare } from "../lib/visitChange";

/**
 * The other finished studies of the open study's patient. The job list is read
 * once when the study opens (no polling). If it cannot be read, nothing is
 * offered: comparing is an extra, and the study itself is already on screen.
 */
export function useOtherStudies(job: ClinicalJob): ClinicalJob[] {
  const [jobs, setJobs] = useState<ClinicalJob[]>([]);
  const jobId = job.job_id;
  const patient = job.patient_id?.trim() ?? "";

  useEffect(() => {
    if (!patient) return;
    const controller = new AbortController();
    listClinicalJobs(controller.signal)
      .then((res) => setJobs(res.jobs))
      .catch(() => {
        // Unreachable or aborted: the control stays hidden.
      });
    return () => controller.abort();
  }, [jobId, patient]);

  return useMemo(() => studiesToCompare({ job_id: jobId, patient_id: patient }, jobs), [jobId, patient, jobs]);
}
