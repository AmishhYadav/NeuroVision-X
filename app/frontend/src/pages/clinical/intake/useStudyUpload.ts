import { useState } from "react";
import { ApiError, ApiUnreachableError, createClinicalJob } from "../../../api";
import type { StudyUpload } from "../../../lib/uploadQuestions";

/**
 * Uploading one study `.zip`: the busy flag, the error text, and the call.
 *
 * A rejected upload (empty file, oversized, not a zip, a zip-slip attempt)
 * never creates a job at all - the backend answers with a plain 400 before
 * anything is queued - so the only thing to show on failure is the error
 * message itself, not a job state. Shared by the upload hero and the failed
 * screen's "Try again", so both report errors and block double submits alike.
 */
export function useStudyUpload(onCreated: (jobId: string, upload: StudyUpload) => void) {
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function submit(upload: StudyUpload) {
    if (submitting) return;
    setSubmitting(true);
    setError(null);
    try {
      const job = await createClinicalJob(upload.file, upload.age, upload.priorTreatment, upload.diagnosis);
      onCreated(job.job_id, upload);
    } catch (err) {
      if (err instanceof ApiUnreachableError) {
        setError("The tool's server isn't running. Start it with `app/start.sh`, then try again.");
      } else if (err instanceof ApiError) {
        setError(err.message);
      } else {
        setError(err instanceof Error ? err.message : "Upload failed.");
      }
    } finally {
      setSubmitting(false);
    }
  }

  return { submitting, error, setError, submit };
}
