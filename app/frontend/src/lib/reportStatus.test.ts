// Tests for classifyReportError's four branches (see reportStatus.ts) plus
// the non-Error-thrown edge case (a rejection that isn't even an Error, e.g.
// a raw string thrown across a boundary that doesn't normalize it).

import { describe, expect, it } from "vitest";
import { ApiError, ApiUnreachableError } from "../api";
import { classifyReportError, reportStatusCopy } from "./reportStatus";

describe("classifyReportError", () => {
  it("maps ApiUnreachableError to unreachable with no message", () => {
    expect(classifyReportError(new ApiUnreachableError())).toEqual({
      status: "unreachable",
      message: null,
    });
  });

  it("maps a 404 ApiError to not_found, carrying the server's message", () => {
    const err = new ApiError(404, "report not found for case X");
    expect(classifyReportError(err)).toEqual({
      status: "not_found",
      message: "report not found for case X",
    });
  });

  it("maps any other ApiError status to server_error, carrying the server's message", () => {
    const err = new ApiError(500, "internal error building report");
    expect(classifyReportError(err)).toEqual({
      status: "server_error",
      message: "internal error building report",
    });
  });

  it("maps a validateReport-style Error to invalid, carrying its message", () => {
    const err = new Error("report.burden is required.");
    expect(classifyReportError(err)).toEqual({
      status: "invalid",
      message: "report.burden is required.",
    });
  });

  it("maps a non-Error thrown value to invalid with the generic fallback message", () => {
    expect(classifyReportError("some string thrown, not an Error")).toEqual({
      status: "invalid",
      message: "Failed to load report.",
    });
  });
});

describe("reportStatusCopy", () => {
  it("words a missing report differently for a research case and for a study", () => {
    const forCase = reportStatusCopy(
      "not_found",
      "case",
      "no report at /x/BOGUS.json; scripts/report.py has not been run",
    );
    const forJob = reportStatusCopy("not_found", "job", "unknown clinical job 'deadbeef'");
    expect(forCase.title).toBe("No report for this case");
    expect(forJob.title).toBe("This study isn't available");
    expect(forCase.message).not.toBe(forJob.message);
  });

  it("never shows a command, a file path or the server's detail for not-found or unreachable", () => {
    for (const kind of ["case", "job"] as const) {
      for (const status of ["not_found", "unreachable"] as const) {
        const { title, message } = reportStatusCopy(status, kind, "no report at /x/BOGUS.json");
        expect(`${title} ${message}`).not.toMatch(/scripts\/|uvicorn|\.json|`/);
      }
    }
  });

  it("keeps the classified message for a server error or an unreadable report", () => {
    expect(reportStatusCopy("server_error", "case", "boom").message).toBe("boom");
    expect(reportStatusCopy("invalid", "job", null).message).toBe("Failed to load report.");
  });
});
