import type { GateDecisionValue } from "../../../api";

export interface VerdictCopy {
  /** The gate's own label. Always rendered as text beside the colour. */
  label: string;
  /** One plain sentence on what the verdict means for how to read the mask. */
  sentence: string;
  tone: "proceed" | "caution";
}

/**
 * What a finished study's gate verdict means. A "refuse" never reaches the
 * workspace (a refused job is its own state with its own banner), so only the
 * two outcomes that produce a mask are described. The wording mirrors the
 * "How the gate decides" key on the upload page.
 */
export function verdictCopy(decision: GateDecisionValue | null, standingNoticeOnly = false): VerdictCopy | null {
  if (decision === "proceed") {
    return {
      label: "PROCEED",
      sentence: "Every enabled check is within range, so the mask is shown without a warning.",
      tone: "proceed",
    };
  }
  if (decision === "proceed_with_caution") {
    return {
      label: "PROCEED WITH CAUTION",
      // A scan after treatment is a caution with no check borderline: saying one is would be false.
      sentence: standingNoticeOnly
        ? "A scan after treatment is at best a caution. Read the notice in the summary before relying on the mask."
        : "A check is borderline, so the mask is shown with a warning. Read what the report does not claim before relying on it.",
      tone: "caution",
    };
  }
  return null;
}
