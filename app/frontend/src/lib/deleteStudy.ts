// Deleting one clinical study: when it is offered, and what to tell the reader
// if it does not happen. No React, so it is tested with a stubbed `fetch`.

import { ApiError, ApiUnreachableError, deleteClinicalJob, getClinicalJob, type ClinicalJob } from "../api";

/** A running study is writing its files; it can be deleted once it stops. */
export function canDeleteStudy(job: Pick<ClinicalJob, "state">): boolean {
  return job.state !== "running";
}

export type DeleteOutcome = { deleted: true } | { deleted: false; message: string };

const isGone = (err: unknown) => err instanceof ApiError && err.status === 404;

/**
 * Asks the server for the job's state first: a list can be minutes old, and
 * the server itself would delete a running study's folder from under it.
 * "Already gone" counts as deleted, which is what the reader asked for.
 */
export async function deleteStudy(jobId: string): Promise<DeleteOutcome> {
  try {
    const current = await getClinicalJob(jobId);
    if (!canDeleteStudy(current)) {
      return { deleted: false, message: "This study is running now. Delete it after it finishes." };
    }
    await deleteClinicalJob(jobId);
    return { deleted: true };
  } catch (err) {
    if (isGone(err)) return { deleted: true };
    if (err instanceof ApiUnreachableError) {
      return {
        deleted: false,
        message: "The tool's server isn't running. Start it with `app/start.sh`, then try again.",
      };
    }
    return { deleted: false, message: "The study could not be deleted. Try again." };
  }
}
