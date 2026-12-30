import { afterEach, describe, expect, it, vi } from "vitest";
import type { ClinicalIngestResult } from "../api";
import { formatScanDate, studyName, studyNameText } from "./studyName";

const ingest = (conflict: string | null = null): ClinicalIngestResult => ({
  paths: {},
  assignments: {},
  missing_roles: [],
  rejected: [],
  warnings: [],
  identity: { patient_id: null, study_uid: null, study_date: null, conflict, warnings: [] },
});

describe("formatScanDate", () => {
  afterEach(() => vi.unstubAllEnvs());

  it("formats the three numbers as day month year", () => {
    expect(formatScanDate("2026-03-02")).toBe("2 Mar 2026");
    expect(formatScanDate("1999-12-31")).toBe("31 Dec 1999");
  });

  it("gives the same day west and east of Greenwich", () => {
    for (const zone of ["America/Los_Angeles", "Pacific/Kiritimati"]) {
      vi.stubEnv("TZ", zone);
      expect(formatScanDate("2026-01-01")).toBe("1 Jan 2026");
    }
  });

  it("returns null for a missing, malformed or impossible date", () => {
    for (const bad of [null, undefined, "", "20260302", "2026-13-01", "2026-04-31", "2026-03-02T00:00:00"]) {
      expect(formatScanDate(bad)).toBeNull();
    }
  });
});

describe("studyName", () => {
  it("names a study by patient ID and scan date", () => {
    expect(studyNameText({ patient_id: "12345", study_date: "2026-03-02", ingest_result: ingest() })).toBe(
      "ID 12345 · scan 2 Mar 2026",
    );
  });

  it("says which half is missing from the files", () => {
    expect(studyNameText({ patient_id: "A7", study_date: null, ingest_result: ingest() })).toBe(
      "ID A7 · scan date not in the files",
    );
    expect(studyNameText({ patient_id: "  ", study_date: "2026-03-02", ingest_result: ingest() })).toBe(
      "No patient ID in the files · scan 2 Mar 2026",
    );
  });

  it("treats a job from an older backend, which lacks the fields, as absent", () => {
    const old = { ingest_result: { ...ingest(), identity: undefined } };
    expect(studyNameText(old)).toBe("No patient ID in the files · scan date not in the files");
  });

  it("claims nothing before the files have been read", () => {
    expect(studyName({ ingest_result: null })).toBeNull();
    expect(studyNameText({ patient_id: null, study_date: null, ingest_result: null })).toBe(
      "Patient and scan date not read",
    );
  });

  it("does not say there is no ID when the files held two", () => {
    const name = studyName({ patient_id: null, study_date: null, ingest_result: ingest("two patients") });
    expect(name).toEqual({ patient: "More than one patient or scan date in the files", scan: null });
  });
});
