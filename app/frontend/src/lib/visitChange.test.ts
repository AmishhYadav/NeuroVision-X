import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, ApiUnreachableError, getVisitChange, type ClinicalJob, type RegionChange } from "../api";
import {
  comparePath,
  comparisonSentence,
  formatPercentRange,
  onLine,
  parseComparePath,
  parseVisitChange,
  rangeExtent,
  readingWords,
  signedMl,
  signedPercent,
  studiesToCompare,
} from "./visitChange";

const study = (job_id: string, study_date: string) => ({
  job_id,
  patient_id: "PX-1",
  study_date,
  decision: "proceed",
  prior_treatment: "none",
});

const region = (extra: Record<string, unknown> = {}) => ({
  earlier_mm3: 1000,
  later_mm3: 1200,
  change_mm3: 200,
  change_percent: 20,
  range_percent: [5, 36],
  reading: "larger",
  ...extra,
});

const answer = (extra: Record<string, unknown> = {}) => ({
  earlier: study("a", "2025-12-08"),
  later: study("b", "2026-03-02"),
  days_between: 84,
  regions: { WT: region(), TC: region(), ET: region() },
  error: { level: 0.9, n_patients: 40, statement: "A statement.", caveat: "A caveat." },
  no_error_reason: null,
  scale_note: "A note.",
  cautions: ["One."],
  ...extra,
});

const withWT = (extra: Record<string, unknown>) =>
  answer({ regions: { WT: region(extra), TC: region(), ET: region() } });

describe("parseVisitChange", () => {
  it("reads a well-formed answer", () => {
    const change = parseVisitChange(answer());
    expect(change?.regions.WT).toEqual(region());
    expect(change?.error?.statement).toBe("A statement.");
    expect(change?.cautions).toEqual(["One."]);
  });

  it("reads a region without a range among ranged ones", () => {
    const change = parseVisitChange(withWT({ range_percent: null, reading: null }));
    expect(change?.regions.WT.range_percent).toBeNull();
    expect(change?.regions.TC.reading).toBe("larger");
  });

  it("never keeps a range or a reading without the error sentence", () => {
    const change = parseVisitChange(answer({ error: null, no_error_reason: "Different scanners." }));
    expect(change?.regions.WT.range_percent).toBeNull();
    expect(change?.regions.WT.reading).toBeNull();
    expect(change?.no_error_reason).toBe("Different scanners.");
  });

  it("keeps the server's percentage when nothing was measured earlier", () => {
    const fromZero = { earlier_mm3: 0, later_mm3: 2000, change_mm3: 2000, change_percent: 400 };
    expect(parseVisitChange(withWT(fromZero))?.regions.WT.change_percent).toBe(400);
  });

  it.each([
    ["not an object", null],
    ["both error and reason", answer({ no_error_reason: "Why." })],
    ["neither error nor reason", answer({ error: null })],
    ["a region missing", answer({ regions: { WT: region(), TC: region() } })],
    ["a negative volume", withWT({ later_mm3: -1 })],
    ["a number sent as text", withWT({ change_mm3: "200" })],
    ["a range upside down", withWT({ range_percent: [9, 1] })],
    ["a missing percentage", withWT({ change_percent: null })],
    ["a range with no reading", withWT({ reading: null })],
    ["an unknown reading", withWT({ reading: "progression" })],
    ["two patients", answer({ later: { ...study("b", "2026-03-02"), patient_id: "PX-2" } })],
    ["the same study twice", answer({ later: study("a", "2026-03-02") })],
    ["an impossible date", answer({ later: study("b", "2026-02-30") })],
    ["a missing note", answer({ scale_note: "" })],
    ["cautions that are not a list", answer({ cautions: "One." })],
  ])("refuses %s", (_, raw) => {
    expect(parseVisitChange(raw)).toBeNull();
  });
});

describe("getVisitChange", () => {
  afterEach(() => vi.unstubAllGlobals());
  const reply = (status: number, body: unknown) => {
    const fetch = vi.fn().mockResolvedValue(new Response(JSON.stringify(body), { status }));
    vi.stubGlobal("fetch", fetch);
    return fetch;
  };

  it("asks for the two studies", async () => {
    const fetch = reply(200, answer());
    await expect(getVisitChange("a b", "c")).resolves.toMatchObject({ days_between: 84 });
    expect(fetch.mock.calls[0][0]).toBe("/api/clinical/compare?first=a+b&second=c");
  });

  it.each([404, 409])("shows the server's own sentence on %i", async (status) => {
    reply(status, { detail: "These are two different patients." });
    await expect(getVisitChange("a", "b")).rejects.toEqual(new ApiError(status, "These are two different patients."));
  });

  it("throws rather than returning half an answer", async () => {
    reply(200, { earlier: {} });
    await expect(getVisitChange("a", "b")).rejects.toThrow("not in the expected form");
  });

  it("treats a gateway error as the server being down", async () => {
    reply(502, {});
    await expect(getVisitChange("a", "b")).rejects.toBeInstanceOf(ApiUnreachableError);
  });
});

describe("signed numbers", () => {
  it("always signs a change in volume, with a real minus", () => {
    expect(signedMl(3400)).toBe("+3.4 mL");
    expect(signedMl(-3400)).toBe("\u22123.4 mL");
    expect(signedMl(-120_400)).toBe("\u2212120 mL");
    expect(signedMl(0)).toBe("0 mL");
    expect(signedMl(20)).toBe("+ under 0.1 mL");
    expect(signedMl(-20)).toBe("\u2212 under 0.1 mL");
  });

  it("rounds percent to whole numbers from 10 up and one decimal below", () => {
    expect(signedPercent(23.6)).toBe("+24%");
    expect(signedPercent(-10.4)).toBe("\u221210%");
    expect(signedPercent(9.94)).toBe("+9.9%");
    expect(signedPercent(9.96)).toBe("+10%");
    expect(signedPercent(5)).toBe("+5.0%");
  });

  it("never prints a tiny change as minus zero", () => {
    expect(signedPercent(-0)).toBe("0%");
    expect(signedPercent(-0.01)).toBe("\u2212 under 0.1%");
    expect(signedPercent(0.04)).toBe("+ under 0.1%");
    expect(formatPercentRange([-4, 12])).toBe("\u22124.0% to +12%");
  });
});

describe("wording", () => {
  it("words each reading without saying progression or response", () => {
    expect(readingWords("larger")).toBe("Larger than the measurement error");
    expect(readingWords("smaller")).toBe("Smaller, beyond the measurement error");
    expect(readingWords("within_error")).toBe("Not told apart from measurement error");
    expect(readingWords(null)).toBe("No range for this region");
  });

  it("states the dates and the gap, without moving a date across time zones", () => {
    const change = parseVisitChange(answer())!;
    expect(comparisonSentence(change)).toBe("2 Mar 2026 compared with 8 Dec 2025, 84 days apart");
    expect(comparisonSentence({ ...change, days_between: 1 })).toMatch(/1 day apart$/);
    expect(comparisonSentence({ ...change, days_between: 0 })).toMatch(/the same day$/);
  });
});

describe("range lines", () => {
  const r = (change_percent: number, range_percent: [number, number] | null) =>
    ({ ...region(), change_percent, range_percent }) as RegionChange;

  it("uses one scale for all regions, ignoring those without a range", () => {
    expect(rangeExtent([r(20, [5, 36]), r(-50, [-60, -40]), r(900, null)])).toBe(60);
  });

  it("puts no change in the middle and stays on the line", () => {
    expect(onLine(0, 60)).toBe(0.5);
    expect(onLine(60, 60)).toBe(1);
    expect(onLine(-30, 60)).toBe(0.25);
    expect(onLine(99, 60)).toBe(1);
    expect(onLine(0, 0)).toBe(0.5);
  });
});

describe("studiesToCompare", () => {
  const job = (job_id: string, extra: Partial<ClinicalJob> = {}) =>
    ({ job_id, state: "done", patient_id: "PX-1", study_date: "2026-01-01", created_at: 1, ...extra }) as ClinicalJob;
  const ids = (current: ClinicalJob, jobs: ClinicalJob[]) => studiesToCompare(current, jobs).map((j) => j.job_id);

  it("offers finished studies of the same patient, never itself, newest scan first, undated last", () => {
    const current = job("me");
    const jobs = [
      current,
      job("undated", { study_date: null }),
      job("old", { study_date: "2025-01-05" }),
      job("new", { study_date: "2026-05-05", patient_id: "  PX-1 " }),
      job("running", { state: "running" }),
      job("refused", { state: "refused" }),
      job("failed", { state: "failed" }),
      job("other", { patient_id: "PX-10" }),
      job("case", { patient_id: "px-1" }),
    ];
    expect(ids(current, jobs)).toEqual(["new", "old", "undated"]);
  });

  it.each([null, undefined, "", "   "])("never matches a missing ID (%j) with another missing one", (patient_id) => {
    expect(ids(job("me", { patient_id }), [job("you", { patient_id })])).toEqual([]);
  });
});

describe("compare paths", () => {
  it("round-trips two job ids", () => {
    expect(parseComparePath(comparePath("a/1", "b 2"))).toEqual({ first: "a/1", second: "b 2" });
  });

  it.each([
    "/clinical",
    "/clinical/compare/a",
    "/clinical/compare/a/b/c",
    "/clinical/compare//b",
    "/clinical/compare/%/b",
  ])("rejects %s", (path) => {
    expect(parseComparePath(path)).toBeNull();
  });
});
