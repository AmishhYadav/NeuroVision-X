// Pure classification of a report-fetch failure into the status/message pair
// `StudySidebar` renders. Extracted verbatim from the if/else chain that used
// to live inline in `App.tsx`'s report-fetch effect, so `useClinicalReport`
// (the clinical pipeline's equivalent fetch) can share the exact same rules
// instead of re-deriving them - divergence here would mean the demo viewer
// and the clinical page explain the same kind of failure differently.

import { ApiError, ApiUnreachableError } from "../api";

/** Where a clinical report fetch stands: the status `useClinicalReport` exposes and the sidebar renders. */
export type ReportPanelStatus = "loading" | "loaded" | "not_found" | "server_error" | "unreachable" | "invalid";

export interface ClassifiedReportError {
  status: Exclude<ReportPanelStatus, "loading" | "loaded">;
  /** The server's `detail` message (server_error / not_found) or the client validation message (invalid). Always null for `unreachable` - there is no server response to quote. */
  message: string | null;
}

/**
 * Maps whatever a report fetch (`fetchReport` / `fetchClinicalReport`) threw
 * onto the `ReportPanelStatus` that describes it and the message worth
 * showing, if any.
 *
 * Order matters: `ApiUnreachableError` is checked before `ApiError` because
 * the two are unrelated classes (see `api.ts`), not a subtype relationship -
 * either could in principle be checked first, but `ApiUnreachableError` never
 * carries a `status`, so it is handled as its own case rather than folded
 * into the `ApiError` branch below.
 */
export function classifyReportError(err: unknown): ClassifiedReportError {
  if (err instanceof ApiUnreachableError) {
    return { status: "unreachable", message: null };
  }
  if (err instanceof ApiError && err.status === 404) {
    return { status: "not_found", message: err.message };
  }
  if (err instanceof ApiError) {
    return { status: "server_error", message: err.message };
  }
  return {
    status: "invalid",
    message: err instanceof Error ? err.message : "Failed to load report.",
  };
}

/** Which kind of report page is showing: a research test case, or a clinical job (study). */
export type ReportSourceKind = "case" | "job";

/** What the report page says when it has no report to show. `message` is plain prose for a reader, never a command or a server string. */
export interface ReportStatusCopy {
  title: string;
  message: string;
}

/**
 * The words for a report that did not load. The same 404 means different things
 * for the two sources (a research case has no report; a job id is unknown), so
 * the copy depends on `kind`. For not-found and unreachable the server's own
 * detail is deliberately not shown: it names a file path or a job id that a
 * reader cannot act on. The other two statuses keep their classified message.
 */
export function reportStatusCopy(
  status: Exclude<ReportPanelStatus, "loading" | "loaded">,
  kind: ReportSourceKind,
  classifiedMessage: string | null,
): ReportStatusCopy {
  switch (status) {
    case "not_found":
      return kind === "job"
        ? {
            title: "This study isn't available",
            message:
              "We can't find a report for this study. The link may be wrong, or the study may have been removed.",
          }
        : {
            title: "No report for this case",
            message:
              "We don't have a report for this case. Check the case id, or pick another case in the viewer: reports exist only for the cases in the research test set.",
          };
    case "unreachable":
      return {
        title: "Can't reach the server",
        message:
          "The report can't load because the app couldn't reach its server. Check that it is running, then try again.",
      };
    case "server_error":
      return { title: "The report couldn't be loaded", message: classifiedMessage ?? "Failed to load report." };
    case "invalid":
      return { title: "The report couldn't be read", message: classifiedMessage ?? "Failed to load report." };
  }
}
