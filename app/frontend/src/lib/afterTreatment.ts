// What the pages need to know about a study segmented by the second model, the
// one for scans after surgery or radiotherapy (app/backend/after_treatment.py).
// Everything keys off the job's `segmentation_model`: missing or "neurovision"
// is an ordinary study, and nothing on screen may differ for it.
import type { ClinicalGateReason, GatekeeperSignalVerdict } from "../api";

const ORDINARY_MODEL = "neurovision";
export const SECOND_MODEL = "nnunet_prepost";

/** The server's sentence for a signal this model does not have (after_treatment.py NOT_AVAILABLE_MESSAGE). */
export const NOT_AVAILABLE_MESSAGE = "Not available for scans after treatment.";

export const CAVITY_LABEL = "Resection cavity (not tumour)";
export const NO_CAVITY_SENTENCE = "No resection cavity found.";

export function isSecondModel(model: string | null | undefined): boolean {
  return Boolean(model) && model !== ORDINARY_MODEL;
}

/** The model's name for a reader; an unknown one is shown as the server wrote it. */
export function modelName(model: string): string {
  return model === SECOND_MODEL ? `nnU-Net (${SECOND_MODEL})` : model;
}

/** The standing notice, in the server's words: the gate's `prior_treatment` reason. Never written here. */
export function treatmentNotice(
  reasons: ClinicalGateReason[] | undefined,
  verdicts: GatekeeperSignalVerdict[] | undefined,
): string | null {
  const reason = reasons?.find((r) => r.signal === "prior_treatment");
  if (reason) return reason.message;
  const verdict = verdicts?.find((v) => v.signal === "prior_treatment" && v.decision !== "proceed");
  return verdict?.message || null;
}

/** True when the standing notice is the only thing holding the verdict below "proceed". */
export function onlyStandingNotice(verdicts: GatekeeperSignalVerdict[] | undefined): boolean {
  const flagged = (verdicts ?? []).filter((v) => v.decision !== "proceed");
  return flagged.length > 0 && flagged.every((v) => v.signal === "prior_treatment");
}

/** What to say about the cavity: a volume, that none was found, or (null) nothing at all. */
export type CavityState = { kind: "volume"; mm3: number } | { kind: "none" } | null;

/**
 * `mm3` is the report's `cavity_mm3` (null or missing on every ordinary study and older report); `mask` the cavity
 * volume if it has arrived. An all-zero mask says the model looked and found none; a missing one says nothing.
 */
export function cavityState(mm3: number | null | undefined, mask: Uint8Array | null): CavityState {
  if (typeof mm3 === "number") return mm3 > 0 ? { kind: "volume", mm3 } : { kind: "none" };
  return mask && !mask.some((v) => v !== 0) ? { kind: "none" } : null;
}
