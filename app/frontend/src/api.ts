// Typed client for the NeuroVision-X demo backend.
//
// Every function here mirrors one endpoint of the API contract exactly - no
// reshaping, no re-sorting, no invented fields. Binary endpoints return the
// raw bytes plus the shape read from the `X-Volume-Shape` header, falling
// back to a caller-supplied shape when the header is missing (a proxy can
// strip custom headers).

// `validateReport` is a runtime import; `lib/report.ts` only imports
// `ReportResponse` (and friends) from this file as a `type`, which is erased
// at compile time - so this is not a runtime circular dependency.
import { validateReport } from "./lib/report";
import { filenameFromContentDisposition } from "./lib/download";
import { parseVisitChange } from "./lib/visitChange";

export type Modality = "t1" | "t1ce" | "t2" | "flair";
export type MaskSource = "prediction" | "label";
export type Plane = "sagittal" | "coronal" | "axial";
export type RegionKey = "ET" | "TC" | "WT";

export interface HealthResponse {
  status: string;
  experiment: string;
  eval_dir: string;
  prep_dir: string;
  checkpoint_present: boolean;
  case_count: number;
  has_metrics: boolean;
  report_dir: string;
  has_reports: boolean;
  /** Whether a second model for scans after treatment is switched on. Absent on an older backend = false. */
  after_treatment_available?: boolean;
}

export interface CaseSummary {
  case_id: string;
  dice_mean: number | null;
  dice: Record<RegionKey, number> | null;
  has_label: boolean;
  has_logits: boolean;
  has_report: boolean;
  /** Ground-truth whole-tumour volume in mL. Only present on the `?showcase=N` response. */
  wt_volume_ml?: number;
}

export interface CasesResponse {
  cases: CaseSummary[];
  /** Total number of test cases the server holds. Only present on the `?showcase=N` response. */
  total?: number;
  /** How many cases were requested. Only present on the `?showcase=N` response. */
  showcase?: number;
  /** The server's own description of how the showcase was chosen, shown verbatim. */
  selection?: string;
}

export interface CaseMeta {
  case_id: string;
  shape: [number, number, number];
  original_shape: [number, number, number];
  bbox: number[];
  spacing: [number, number, number];
  has_label: boolean;
  has_prediction: boolean;
  has_logits: boolean;
  planes: { sagittal: number; coronal: number; axial: number };
}

export interface CaseMetrics {
  dice: Record<RegionKey, number | null>;
  hd95: Record<RegionKey, number | null>;
  dice_mean: number | null;
  gt_empty: Record<RegionKey, boolean | null>;
}

export interface RegionStat {
  voxels: number;
  ml: number;
}

export type RegionStats = Record<RegionKey, RegionStat>;

export interface CaseRegions {
  prediction: RegionStats;
  label: RegionStats | null;
}

export interface CaseDetail {
  meta: CaseMeta;
  metrics: CaseMetrics | null;
  regions: CaseRegions;
  has_report: boolean;
}

export interface VolumeBuffer {
  data: Uint8Array;
  shape: [number, number, number];
}

/**
 * Attach voxel bytes to a buffer object as a NON-enumerable `data` property.
 *
 * Why: in development builds React 19 logs every re-render to the browser's
 * Performance panel and, to do so, walks every enumerable key of every
 * changed prop - recursing into plain objects. A case's buffers are ~9 M-entry
 * Uint8Arrays, so any component that received one (even nested inside a
 * bigger object, e.g. the viewer's whole case state) made React iterate tens
 * of millions of indices per case switch: measured 2026-12-05 as 2.5 s + 2.0 s
 * main-thread freezes on /app. A non-enumerable property is skipped by
 * `for...in`, so React sees only `shape`. Reading `buf.data` is unchanged.
 * (lib/opaque.ts solves the same problem per prop; this fixes it at the
 * source, so a new component cannot reintroduce it.) Production builds never
 * run this logging at all.
 */
export function hideVoxels<T extends { shape: [number, number, number] }>(
  meta: T,
  data: Uint8Array,
): T & { data: Uint8Array } {
  return Object.defineProperty(meta, "data", { value: data, enumerable: false, writable: false }) as T & {
    data: Uint8Array;
  };
}

/** The only uncertainty kind the client is allowed to present as such - see UncertaintyBuffer. */
export const PREDICTIVE_ENTROPY_SINGLE_PASS = "predictive-entropy-single-pass";

/** The conformal risk-control band - see `getClinicalJobConformalBand`. */
export const CONFORMAL_BAND = "conformal-band";

/** Seg-Grad-CAM explainability evidence - see `getClinicalJobGradcam`. */
export const GRADCAM = "gradcam";

/** The atlas structure-index volume - see `getClinicalJobAtlas` / `getCaseAtlas`. */
export const ATLAS_STRUCTURE_INDEX = "atlas-structure-index";

/**
 * `VolumeBuffer` plus the `X-Uncertainty-Kind` response header, verbatim.
 * The backend is CORS-exposing that header on purpose so the client cannot
 * mislabel what this quantity is (e.g. present a single-pass entropy map as
 * epistemic/MC-dropout uncertainty). `kind` is the raw header value, or null
 * if the header was absent - callers must not assume a default.
 */
export interface UncertaintyBuffer extends VolumeBuffer {
  kind: string | null;
  /** Conformal-band operating point from the `X-Conformal-*` headers; undefined when none were sent. */
  conformal?: ConformalMeta;
}

/** Which side of the 0.5 point-estimate threshold the fitted conformal threshold sits on. */
export type ConformalSide = "permissive" | "restrictive";

/**
 * The conformal operating point behind a band volume, parsed from the
 * `X-Conformal-Threshold|Reference|Side|Alpha` headers. Any field is null if
 * its header was missing or unparseable. `side` decides what byte 128 means.
 */
export interface ConformalMeta {
  threshold: number | null;
  reference: number | null;
  side: ConformalSide | null;
  alpha: number | null;
}

/**
 * One row of the atlas's structure table - name, laterality, lobe,
 * eloquence, per index. `index` is the 1-based value that structure carries
 * in the `uint8` volume served by `getClinicalJobAtlas` / `getCaseAtlas`
 * (0 is background, never a real structure) - see `getAtlasStructures`.
 */
export interface AtlasStructureRow {
  index: number;
  name: string;
  laterality: string | null;
  lobe: string | null;
  eloquence: string | null;
  matched_term: string | null;
}

/** `GET /api/atlas/structures` - mirrors `app.backend.api.get_atlas_structures` field-for-field. */
export interface AtlasStructuresResponse {
  atlas: string;
  version: string;
  n_structures: number;
  structures: AtlasStructureRow[];
}

/**
 * Wire-identical to `UncertaintyBuffer` (same `{data, shape, kind}` shape) -
 * a distinct name only so callers reading atlas code don't have to reason
 * about entropy/conformal/Grad-CAM semantics. `kind` must equal
 * `ATLAS_STRUCTURE_INDEX`; a caller must check that from the header before
 * treating the buffer as atlas data, never assume it (lesson: label layers
 * only from the header, never assume what a volume is).
 */
export type AtlasBuffer = UncertaintyBuffer;

export interface ProfilePlaneData {
  n: number;
  tumor: number[];
  error: number[] | null;
  entropy: number[] | null;
}

export interface CaseProfile {
  case_id: string;
  planes: Record<Plane, ProfilePlaneData>;
}

// --------------------------------------------------------------------- //
// Phase 4 structured report - mirrors neurovision.reporting.report.build_report
// field-for-field. See src/lib/report.ts for formatting/validation logic;
// this file only names the shape the server actually sends.
// --------------------------------------------------------------------- //

/** A flat burden sub-block: raw measurement name -> value, exactly as `burden_profile` emits it. */
export type BurdenValue = number | string | boolean | null;
export type BurdenBlock = Record<string, BurdenValue>;

export interface ReportBurden {
  volumes: BurdenBlock;
  fractions: BurdenBlock;
  shape: BurdenBlock;
  multifocality: BurdenBlock;
  laterality: BurdenBlock;
  centroid: BurdenBlock;
  other: BurdenBlock;
}

export interface AnatomyStructureRow {
  region: string | null;
  structure: string;
  laterality: string | null;
  lobe: string | null;
  eloquence: string | null;
  matched_term: string | null;
  n_voxels: number | null;
  volume_mm3: number | null;
  frac_of_tumour: number | null;
  frac_of_structure: number | null;
}

export interface ReportAnatomy {
  atlas: { name: string; version: string };
  caveat: string;
  coverage_line: string;
  region: string | null;
  /** Already sorted by frac_of_structure descending and truncated to top_n server-side - render in order received. */
  structures: AnatomyStructureRow[];
  n_structures_involved: number | null;
  frac_unlabelled: number | null;
}

export interface EloquenceInvolvedRow {
  structure: string;
  laterality: string | null;
  frac_of_tumour: number | null;
  frac_of_structure: number | null;
}

export interface ReportEloquence {
  classification: string;
  citation: string;
  evidence: string;
  source_owns_claim: string;
  involved: EloquenceInvolvedRow[];
  distance_mm: number | null;
  near_eloquent_threshold_mm: number;
  near_eloquent: boolean;
  coverage_gaps: string[];
}

/**
 * The optional "Shape and extent (geometric)" block - mirrors
 * `neurovision.reporting.report._build_geometry_block` field-for-field.
 * Regrouped from a flat `shape_profile` dict into four labelled sub-blocks
 * server-side; `caveat` is a required field of the block itself (not README
 * text), same convention as `anatomy.caveat`.
 *
 * `geometry` is OPTIONAL on `ReportResponse` because this block was added in
 * T4.2, after the report schema already shipped: a report file written
 * before that change, and any batch report generated with the geometry flag
 * off, has no `"geometry"` key at all - `validateReport` must not require
 * it, and the panel must render correctly with `report.geometry` absent.
 */
export interface ReportGeometry {
  caveat: string;
  shape: BurdenBlock;
  extent: BurdenBlock;
  rim: BurdenBlock;
  other: BurdenBlock;
}

/** Optional atlas-overlap block (ventricles, deep white matter, tissue class, epicentre). Present in reports built by scripts/report.py from 2026-08-19 on; absent on older reports, so every reader must null-check it. */
export interface ReportInvolvement {
  caveat: string;
  not_vasari: string;
  lower_bound_notes: string[];
  groups: BurdenBlock; // keys like ventricle_overlap_mm3, ventricle_frac_of_tumour, ventricle_frac_of_group, ventricle_contact, deep_wm_* (same four)
  tissue: BurdenBlock; // cortical_frac_of_tumour, white_matter_frac_of_tumour, csf_frac_of_tumour, outside_tissue_frac_of_tumour
  epicentre: BurdenBlock; // epicentre_structure, epicentre_exact, epicentre_distance_mm, epicentre_laterality, epicentre_side, epicentre_lobe
  other: BurdenBlock;
}

export interface ReportProvenance {
  atlas_name: string;
  atlas_version: string;
  atlas_source: string;
  atlas_licence: string;
  knowledge_versions: Record<string, number>;
  segmentation_source: "prediction" | "label";
  segmentation_dir: string | null;
  code_revision: string | null;
  generated_utc: string;
}

/**
 * One marker of `ReportMolecular.markers` (IDH, 1p/19q, MGMT, ATRX, TP53,
 * TERT, EGFR, CDKN2A/B) - mirrors `neurovision.reporting.molecular
 * .empty_molecular_block`'s per-marker dict field-for-field. `label`,
 * `meaning` and `cns5_role` are the source-derived copy from
 * `knowledge/molecular_markers.yaml`; a reader must render them verbatim,
 * never re-typed. `ai_estimate` is `null` for every marker no model was
 * ever trained to predict, and a fixed `{status: "not available - model
 * not trained"}` for IDH specifically (see that module's docstring) - it is
 * never a real prediction.
 */
export interface MolecularMarkerEntry {
  label: string;
  meaning: string;
  cns5_role: string;
  allowed_values: string[];
  confirmed_pathology: string;
  ai_estimate: { status: string } | null;
}

/**
 * The optional "Confirmed pathology (entered by user)" block - mirrors
 * `neurovision.reporting.molecular.empty_molecular_block` / `merge_pathology`
 * field-for-field. NOTHING in this block is derived from imaging: every
 * `confirmed_pathology` value is either `"Not entered"` or something a user
 * typed in via `PUT /clinical/jobs/{id}/pathology`, and `cns5.name` is
 * computed only from those entered values (see `cns5.source`).
 *
 * `molecular` is OPTIONAL on `ReportResponse` because this block was added
 * in T5.3/T5.4, after the report schema already shipped: a demo/batch report
 * built without the clinical pipeline, or a clinical job report generated
 * before that change, has no `"molecular"` key at all - `validateReport`
 * must not require it, and every consumer must null-check it, same
 * precedent as `geometry` and `involvement` above.
 */
export interface ReportMolecular {
  caveat: string;
  citation: string;
  scope: string;
  histology: { confirmed_pathology: string; allowed_values: string[] };
  /** Keyed by marker name, in the server's own declared order - a reader must iterate `Object.keys` rather than sort, to match `knowledge/molecular_markers.yaml`'s order. */
  markers: Record<string, MolecularMarkerEntry>;
  cns5: { label: string; name: string | null; requires: string[]; source: string | null };
}

/** Whose scan it is, as the server recorded it. `null` means the files did not say. */
export interface ClinicalStudyFacts {
  patient_id: string | null;
  /** "YYYY-MM-DD". */
  study_date: string | null;
  study_uid: string | null;
  age_years: number | null;
  age_source: "dicom" | "entered" | null;
  prior_treatment: PriorTreatment;
  /** Null in a report written before the question was asked. */
  diagnosis: Diagnosis | null;
  series: { role: string; description: string | null; n_images: number | null }[];
}

export interface ClinicalGateReason {
  signal: string;
  decision: GateDecisionValue;
  message: string;
}

export interface ClinicalRegionVolume {
  mm3: number;
  /** Lower and upper end of the volume range; null when the case has none. */
  range_mm3: [number, number] | null;
}

/** How the ranges were set. `statement` and `caveat` are shown verbatim. */
export interface ClinicalVolumeRange {
  level: number;
  method: string;
  fit: string;
  n_patients: number;
  sources: string[];
  statement: string;
  caveat: string;
}

/** Exactly one of `range` and `no_range_reason` is set. */
export interface ClinicalVolumes {
  regions: Record<RegionKey, ClinicalRegionVolume>;
  range: ClinicalVolumeRange | null;
  no_range_reason: string | null;
  /** Resection cavity, never part of any tumour volume. Null when not measured (every ordinary study, older reports). */
  cavity_mm3: number | null;
  /** What to check when a very small, or no, core or enhancing tumour was drawn. Null otherwise and in older reports. */
  note: string | null;
}

export interface ClinicalSegmentationObject {
  status: "written" | "not_written";
  reason: string | null;
  native_volumes_mm3: Record<RegionKey, number> | null;
}

export interface ClinicalSoftware {
  name: string | null;
  code_revision: string | null;
  code_modified: boolean | null;
  model: string | null;
  checkpoint_sha256: string | null;
  window_overlap: number | null;
  registration_seed: number | null;
  brain_extraction: string | null;
  libraries: Record<string, string | null>;
}

/** The `clinical` block of a job report (absent on research reports and older job reports). */
export interface ReportClinical {
  study: ClinicalStudyFacts;
  gate: { decision: GateDecisionValue; reasons: ClinicalGateReason[] };
  volumes: ClinicalVolumes;
  segmentation_object: ClinicalSegmentationObject;
  software: ClinicalSoftware;
}

export interface ReportResponse {
  /** Only on clinical job reports that carry it; dropped by `validateReport` when malformed. */
  clinical?: ReportClinical;
  report_version: number;
  case_id: string;
  generated_utc: string;
  disclaimer: string;
  /** (what this artifact refuses to claim, why) pairs. */
  not_claimed: [string, string][];
  burden: ReportBurden;
  anatomy: ReportAnatomy;
  /** Present only when the server built this report with the geometry flag on - see `ReportGeometry`. */
  geometry?: ReportGeometry;
  /** Present only on reports built from 2026-08-19 on - see `ReportInvolvement`. */
  involvement?: ReportInvolvement;
  /** Present only on clinical job reports built from T5.4 on - see `ReportMolecular`. */
  molecular?: ReportMolecular;
  eloquence: ReportEloquence;
  provenance: ReportProvenance;
}

const API_BASE = "/api";

/** Thrown for a reachable-but-erroring response (4xx/5xx) with the status attached. */
export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

/** Thrown when the request never reached the server (network failure, refused connection). */
export class ApiUnreachableError extends Error {
  constructor(message = "No response from the API.") {
    super(message);
    this.name = "ApiUnreachableError";
  }
}

/**
 * Gateway statuses that mean the API itself is not running.
 *
 * In development the Vite dev server proxies `/api`, so a dead backend comes
 * back as an HTTP **502** rather than as a failed fetch -- the proxy answered,
 * the API did not. Treating that as an ordinary API error surfaces
 * "502 Bad Gateway on /health" to the user, when the actual problem is that
 * uvicorn was never started. These are classified as unreachable so the UI
 * can print the command that fixes it.
 */
const GATEWAY_DOWN = new Set([502, 503, 504]);

/**
 * Maps a non-ok response onto the error type that describes what to DO about
 * it. Exported only so the 502-is-unreachable rule can be tested directly;
 * it is not part of the client surface.
 */
export function responseError(res: Pick<Response, "status" | "statusText">, path: string): Error {
  if (GATEWAY_DOWN.has(res.status)) return new ApiUnreachableError();
  return new ApiError(res.status, `${res.status} ${res.statusText} on ${path}`);
}

async function getJson<T>(path: string, signal?: AbortSignal): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path}`, { signal });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") throw err;
    throw new ApiUnreachableError();
  }
  if (!res.ok) {
    throw responseError(res, path);
  }
  return (await res.json()) as T;
}

async function getBinary(
  path: string,
  fallbackShape: [number, number, number],
  signal?: AbortSignal,
): Promise<VolumeBuffer> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path}`, { signal });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") throw err;
    throw new ApiUnreachableError();
  }
  if (!res.ok) {
    throw responseError(res, path);
  }
  const shapeHeader = res.headers.get("X-Volume-Shape");
  const shape: [number, number, number] = shapeHeader
    ? (shapeHeader.split(",").map((s) => parseInt(s.trim(), 10)) as [number, number, number])
    : fallbackShape;
  const buf = await res.arrayBuffer();
  return hideVoxels({ shape }, new Uint8Array(buf));
}

/**
 * Shared implementation behind every "optional, kinded binary" route -
 * uncertainty, the conformal band, Grad-CAM, and the atlas structure-index
 * volume. All four share one wire contract: a 404 is an expected absence (no
 * cached logits, no fitted threshold, a job predating the feature, no saved
 * atlas meta) and resolves to `null` rather than throwing; any other non-2xx
 * status is a real `ApiError`; on success the shape comes from
 * `X-Volume-Shape` (falling back to the caller-supplied shape when a proxy
 * strips the header) and `kind` comes verbatim from `X-Uncertainty-Kind` -
 * never assumed, so a caller can never mislabel what a volume actually is.
 *
 * Extracted because `getUncertainty`, `getClinicalJobUncertainty`,
 * `getClinicalJobConformalBand` and `getClinicalJobGradcam` were byte-for-
 * byte this same body, differing only in the path they built.
 */
async function getOptionalKindedBinary(
  path: string,
  fallbackShape: [number, number, number],
  signal?: AbortSignal,
): Promise<UncertaintyBuffer | null> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path}`, { signal });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") throw err;
    throw new ApiUnreachableError();
  }
  if (res.status === 404) return null;
  if (!res.ok) {
    throw responseError(res, path);
  }
  const shapeHeader = res.headers.get("X-Volume-Shape");
  const shape: [number, number, number] = shapeHeader
    ? (shapeHeader.split(",").map((s) => parseInt(s.trim(), 10)) as [number, number, number])
    : fallbackShape;
  const kind = res.headers.get("X-Uncertainty-Kind");
  const buf = await res.arrayBuffer();
  const out: UncertaintyBuffer = hideVoxels<Omit<UncertaintyBuffer, "data">>({ shape, kind }, new Uint8Array(buf));
  const sideHeader = res.headers.get("X-Conformal-Side");
  const thresholdHeader = res.headers.get("X-Conformal-Threshold");
  if (sideHeader !== null || thresholdHeader !== null) {
    const num = (name: string): number | null => {
      const h = res.headers.get(name);
      if (h === null) return null;
      const v = parseFloat(h);
      return Number.isNaN(v) ? null : v;
    };
    out.conformal = {
      threshold: num("X-Conformal-Threshold"),
      reference: num("X-Conformal-Reference"),
      side: sideHeader === "permissive" || sideHeader === "restrictive" ? sideHeader : null,
      alpha: num("X-Conformal-Alpha"),
    };
  }
  return out;
}

export function getHealth(signal?: AbortSignal): Promise<HealthResponse> {
  return getJson<HealthResponse>("/health", signal);
}

/** Build the `/cases` path; `showcase` asks the server for N evenly-spaced-by-tumour-size cases. */
export function casesPath(showcase?: number): string {
  return showcase === undefined ? "/cases" : `/cases?showcase=${encodeURIComponent(String(showcase))}`;
}

export function getCases(signal?: AbortSignal, showcase?: number): Promise<CasesResponse> {
  return getJson<CasesResponse>(casesPath(showcase), signal);
}

export function getCase(caseId: string, signal?: AbortSignal): Promise<CaseDetail> {
  return getJson<CaseDetail>(`/cases/${encodeURIComponent(caseId)}`, signal);
}

export function getVolume(
  caseId: string,
  modality: Modality,
  fallbackShape: [number, number, number],
  signal?: AbortSignal,
): Promise<VolumeBuffer> {
  return getBinary(`/cases/${encodeURIComponent(caseId)}/volume/${modality}`, fallbackShape, signal);
}

export function getMask(
  caseId: string,
  source: MaskSource,
  fallbackShape: [number, number, number],
  signal?: AbortSignal,
): Promise<VolumeBuffer> {
  return getBinary(`/cases/${encodeURIComponent(caseId)}/mask/${source}`, fallbackShape, signal);
}

/**
 * Returns null on 404 (no saved logits for this case) rather than throwing.
 * Reads `X-Uncertainty-Kind` itself (rather than going through `getBinary`,
 * which only surfaces `X-Volume-Shape`) so the label shown to the user is
 * always what the backend actually measured.
 */
export function getUncertainty(
  caseId: string,
  fallbackShape: [number, number, number],
  signal?: AbortSignal,
): Promise<UncertaintyBuffer | null> {
  return getOptionalKindedBinary(`/cases/${encodeURIComponent(caseId)}/uncertainty`, fallbackShape, signal);
}

/** The atlas's structure table - name, laterality, lobe, eloquence, per index. */
export function getAtlasStructures(signal?: AbortSignal): Promise<AtlasStructuresResponse> {
  return getJson<AtlasStructuresResponse>("/atlas/structures", signal);
}

/**
 * This demo case's atlas structure-index volume, cropped to its own bbox -
 * same "optional, kinded binary" contract as `getUncertainty` (null on 404,
 * an `ApiError` on any other failure). `kind` must be checked against
 * `ATLAS_STRUCTURE_INDEX` by the caller before the buffer is treated as
 * atlas data.
 */
export function getCaseAtlas(
  caseId: string,
  fallbackShape: [number, number, number],
  signal?: AbortSignal,
): Promise<AtlasBuffer | null> {
  return getOptionalKindedBinary(`/cases/${encodeURIComponent(caseId)}/atlas`, fallbackShape, signal);
}

export function getProfile(caseId: string, signal?: AbortSignal): Promise<CaseProfile> {
  return getJson<CaseProfile>(`/cases/${encodeURIComponent(caseId)}/profile`, signal);
}

/**
 * Fetches a structured report from `path` and validates its shape. Shared by
 * `fetchReport` (the demo viewer's `/report/{case_id}`) and
 * `fetchClinicalReport` (a live clinical job's `/clinical/jobs/{id}/report`)
 * - both endpoints return the identical `ReportResponse` JSON shape, so the
 * only difference between the two public functions is the path.
 *
 * Deliberately does not reuse `getJson`: on a 404 or 500 the backend's body
 * carries a `detail` message worth showing verbatim - e.g. the provenance
 * guard's 500 names both the report's own segmentation directory and the one
 * this server is configured to display, which is exactly what a reader needs
 * to fix a misconfigured `NVX_REPORT_DIR`. `getJson` only ever builds a
 * generic "<status> <statusText> on <path>" message from the response line,
 * which would throw that detail away.
 */
async function fetchValidatedReport(path: string, signal?: AbortSignal): Promise<ReportResponse> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path}`, { signal });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") throw err;
    throw new ApiUnreachableError();
  }
  if (!res.ok) {
    if (GATEWAY_DOWN.has(res.status)) throw new ApiUnreachableError();
    let detail: string | undefined;
    try {
      const body = (await res.json()) as unknown;
      if (body && typeof body === "object" && typeof (body as { detail?: unknown }).detail === "string") {
        detail = (body as { detail: string }).detail;
      }
    } catch {
      // Body wasn't JSON (or was empty) - fall through to the generic message.
    }
    throw new ApiError(res.status, detail ?? `${res.status} ${res.statusText} on ${path}`);
  }
  const raw = (await res.json()) as unknown;
  return validateReport(raw);
}

/** Fetches one case's Phase 4 structured report and validates its shape. See `fetchValidatedReport`. */
export async function fetchReport(caseId: string, signal?: AbortSignal): Promise<ReportResponse> {
  return fetchValidatedReport(`/report/${encodeURIComponent(caseId)}`, signal);
}

// --------------------------------------------------------------------- //
// Clinical pipeline (Milestone 4 Phase E) - a REAL DICOM study, uploaded
// live and run through ingest -> input QC -> clinical preprocessing ->
// segmentation -> the gatekeeper. Mirrors `app.backend.clinical_jobs
// .ClinicalJob` (a plain dataclass, serialised field-for-field via
// `dataclasses.asdict` in `app/backend/api.py`'s `_clinical_job_to_json`)
// and the nested report/decision shapes from
// `neurovision.inference.input_qc.InputQCReport.to_dict` and
// `neurovision.inference.gatekeeper.GateDecision.to_dict`. Every field name
// and nesting level below was checked against those three functions'
// current source, not assumed.
// --------------------------------------------------------------------- //

export type ClinicalJobState = "queued" | "running" | "done" | "refused" | "failed";

/** `neurovision.inference.input_qc.Severity` - ordered ok < warn < refuse. */
export type GateSeverity = "ok" | "warn" | "refuse";

/** `neurovision.inference.gatekeeper.Decision` - ordered proceed < proceed_with_caution < refuse. */
export type GateDecisionValue = "proceed" | "proceed_with_caution" | "refuse";

/** `neurovision.inference.input_qc.Finding.to_dict()`'s per-item shape. */
export interface InputQCFinding {
  check: string;
  severity: GateSeverity;
  message: string;
  detail: Record<string, unknown>;
}

/** `neurovision.inference.input_qc.InputQCReport.to_dict()`. */
export interface InputQCReportJson {
  verdict: GateSeverity;
  findings: InputQCFinding[];
}

/** `neurovision.inference.gatekeeper.SignalVerdict`, as serialised by `GateDecision.to_dict()`. */
export interface GatekeeperSignalVerdict {
  signal: string;
  decision: GateDecisionValue;
  available: boolean;
  enabled: boolean;
  message: string;
  detail: Record<string, unknown>;
}

/** `neurovision.inference.gatekeeper.GateDecision.to_dict()`. */
export interface GatekeeperDecisionJson {
  decision: GateDecisionValue;
  verdicts: GatekeeperSignalVerdict[];
}

/**
 * One DICOM series' role assignment, from `neurovision.data.dicom_ingest
 * .RoleAssignment` (`role` is `null` when a series matched none of ours, or
 * was rejected outright, or was too ambiguous to call).
 */
export interface ClinicalSeriesAssignment {
  role: string | null;
  score: number;
  reasons: string[];
  outcome: string;
}

/**
 * A series `assign_roles` could not place. `app/backend/clinical_jobs.py`'s
 * `_ingest_result_to_dict` emits this as an OBJECT, `{series_uid, reason}` -
 * not the `[uid, reason]` tuple pair this file's own docstring conventions
 * might otherwise suggest, so it is typed exactly as the server sends it.
 */
export interface ClinicalRejectedSeries {
  series_uid: string;
  reason: string;
}

/** `neurovision.data.dicom_ingest.StudyIdentity.to_dict()`: who and which examination the chosen series are. */
export interface ClinicalStudyIdentity {
  patient_id: string | null;
  study_uid: string | null;
  /** `YYYY-MM-DD`. */
  study_date: string | null;
  /** Why the series are not one examination, in words; the ID and date are null then. */
  conflict: string | null;
  warnings: string[];
}

/** The answer to "has this patient already had brain surgery or radiotherapy?". */
export type PriorTreatment = "none" | "yes" | "unknown";

/** The answer to "is this a glioma, known or suspected?". */
export type Diagnosis = "glioma" | "other" | "unknown";

/** `app/backend/clinical_jobs.py`'s `_ingest_result_to_dict` of E1's `IngestResult`. */
export interface ClinicalIngestResult {
  paths: Record<string, string>;
  assignments: Record<string, ClinicalSeriesAssignment>;
  missing_roles: string[];
  rejected: ClinicalRejectedSeries[];
  warnings: string[];
  /** Absent on jobs written by an older backend. */
  identity?: ClinicalStudyIdentity | null;
}

/**
 * `app.backend.clinical_jobs.ClinicalJob`, serialised verbatim via
 * `dataclasses.asdict`. See that dataclass's docstring for the field-by-
 * field meaning and the fixed pipeline order that populates them.
 *
 * `state="refused"` is a distinct, successful terminal state, not an error -
 * one of the label-free gates (input QC or the gatekeeper) looked at this
 * exact study and correctly declined it. `error` is set for both `"refused"`
 * and `"failed"`; only `state` tells them apart.
 */
export interface ClinicalJob {
  job_id: string;
  state: ClinicalJobState;
  stage: string;
  progress: number;
  case_id: string;
  error: string | null;
  ingest_result: ClinicalIngestResult | null;
  input_qc_pre: InputQCReportJson | null;
  input_qc_post: InputQCReportJson | null;
  preprocess_warnings: string[] | null;
  gatekeeper_decision: GatekeeperDecisionJson | null;
  /** Age typed in at upload. The gate uses it only when the DICOM files carry no age. Optional: older jobs lack it. */
  entered_age_years?: number | null;
  /* The six fields below are optional: a job written by an older backend lacks them. */
  patient_id?: string | null;
  /** `YYYY-MM-DD`. */
  study_date?: string | null;
  study_uid?: string | null;
  prior_treatment?: PriorTreatment;
  diagnosis?: Diagnosis;
  /** Studies ahead of a waiting job (0 = next); null when the job is not waiting. */
  queue_position?: number | null;
  /**
   * `null` when the study is not a known training patient. Optional so an
   * older backend that does not send the field reads the same as `null`.
   */
  training_overlap?: TrainingOverlap | null;
  created_at: number;
  updated_at: number;
  /** Which model segments this study: "neurovision", or the one for scans after treatment. Absent on old jobs. */
  segmentation_model?: string;
}

/**
 * Set when the uploaded DICOM study is a patient the deployed model was
 * TRAINED ON (`knowledge/known_training_overlap.yaml`, matched by the
 * backend). A PROCEED on such a study shows the pipeline runs on scanner
 * DICOM, not that it is accurate on unseen data.
 */
export interface TrainingOverlap {
  source_id: string;
  brats_id: string;
  split: string;
  /** `confirmed`: matched by series UID; `probable`: matched by other evidence. */
  status: "confirmed" | "probable";
  evidence: string;
  matched_series: string[];
}

/**
 * Uploads a raw DICOM study `.zip` and queues a clinical job.
 *
 * `FormData` sets its own multipart boundary via `Content-Type` - setting
 * that header manually here would omit the boundary parameter and the
 * server would fail to parse the body at all.
 *
 * Mirrors `fetchReport`'s error handling exactly: a non-2xx response's body
 * is read for a `detail` string (the server's actual reason - an empty file,
 * a zip-slip attempt, an oversized upload) and that becomes the
 * thrown `ApiError`'s message, falling back to the generic
 * status-line message when the body is not JSON or carries no `detail`.
 *
 * `patientAgeYears` is sent as typed; the server checks the range, so there is
 * one rule and one message. Blank means "not given" and is left out.
 * `priorTreatment` and `diagnosis` are always sent; their defaults are the server's own.
 */
export async function createClinicalJob(
  dicomZip: Blob,
  patientAgeYears = "",
  priorTreatment: PriorTreatment = "unknown",
  diagnosis: Diagnosis = "unknown",
  signal?: AbortSignal,
): Promise<ClinicalJob> {
  const path = "/clinical/upload";
  const formData = new FormData();
  formData.append("dicom_zip", dicomZip);
  if (patientAgeYears.trim()) formData.append("patient_age_years", patientAgeYears.trim());
  formData.append("prior_treatment", priorTreatment);
  formData.append("diagnosis", diagnosis);

  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path}`, { method: "POST", body: formData, signal });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") throw err;
    throw new ApiUnreachableError();
  }
  if (!res.ok) {
    if (GATEWAY_DOWN.has(res.status)) throw new ApiUnreachableError();
    let detail: string | undefined;
    try {
      const body = (await res.json()) as unknown;
      if (body && typeof body === "object" && typeof (body as { detail?: unknown }).detail === "string") {
        detail = (body as { detail: string }).detail;
      }
    } catch {
      // Body wasn't JSON (or was empty) - fall through to the generic message.
    }
    throw new ApiError(res.status, detail ?? `${res.status} ${res.statusText} on ${path}`);
  }
  return (await res.json()) as ClinicalJob;
}

export function getClinicalJob(jobId: string, signal?: AbortSignal): Promise<ClinicalJob> {
  return getJson<ClinicalJob>(`/clinical/jobs/${encodeURIComponent(jobId)}`, signal);
}

/**
 * Every clinical job the backend has on disk (`job.json` per job, rehydrated
 * at startup - see `app/backend/clinical_jobs.py`), newest first as the
 * server already orders them. This is what lets a finished study be reopened
 * after a reload: the page only ever learns a job's id from the upload that
 * created it, so without this list there is no way back to a job once its
 * id falls out of memory.
 */
export function listClinicalJobs(signal?: AbortSignal): Promise<{ jobs: ClinicalJob[] }> {
  return getJson<{ jobs: ClinicalJob[] }>("/clinical/jobs", signal);
}

/** How a change compares with the measurement error, in the server's words. */
export type ChangeReading = "larger" | "smaller" | "within_error";

/** One of the two studies being compared. */
export interface ComparedStudy {
  job_id: string;
  patient_id: string;
  /** `YYYY-MM-DD`. */
  study_date: string;
  decision: GateDecisionValue;
  prior_treatment: PriorTreatment;
}

export interface RegionChange {
  earlier_mm3: number;
  later_mm3: number;
  /** Later minus earlier, so it can be negative. */
  change_mm3: number;
  /** The server's own figure (see `VisitChange.scale_note`); it is not recomputed here. */
  change_percent: number;
  /** Never set without `VisitChange.error`, and set together with `reading`. */
  range_percent: [number, number] | null;
  reading: ChangeReading | null;
}

export interface MeasurementError {
  level: number;
  n_patients: number;
  statement: string;
  caveat: string;
}

/** `GET /clinical/compare`: the change between two finished studies of one patient. */
export interface VisitChange {
  earlier: ComparedStudy;
  later: ComparedStudy;
  days_between: number;
  regions: Record<RegionKey, RegionChange>;
  /** Exactly one of `error` and `no_error_reason` is set. */
  error: MeasurementError | null;
  no_error_reason: string | null;
  scale_note: string;
  cautions: string[];
}

/**
 * Compares two studies. A non-2xx answer throws an `ApiError` whose message is
 * the server's own sentence (`detail`), to be shown as it is; an answer that is
 * not shaped as the contract says throws too, so no half page is ever drawn.
 */
export async function getVisitChange(first: string, second: string, signal?: AbortSignal): Promise<VisitChange> {
  const path = `/clinical/compare?${new URLSearchParams({ first, second }).toString()}`;
  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path}`, { signal });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") throw err;
    throw new ApiUnreachableError();
  }
  if (!res.ok) {
    if (GATEWAY_DOWN.has(res.status)) throw new ApiUnreachableError();
    const body = (await res.json().catch(() => null)) as { detail?: unknown } | null;
    const detail = typeof body?.detail === "string" ? body.detail : null;
    throw new ApiError(res.status, detail ?? `The server could not compare these studies (status ${res.status}).`);
  }
  const change = parseVisitChange(await res.json().catch(() => null));
  if (signal?.aborted) throw new DOMException("Aborted", "AbortError");
  if (change === null) {
    throw new ApiError(res.status, "The server's answer was not in the expected form, so nothing is shown.");
  }
  return change;
}

/**
 * A `"done"` clinical job's case geometry - the one clinical route that
 * carries voxel `spacing` and `bbox`. The backend returns exactly
 * `volumes.CaseMeta.to_json()`, the same object `/cases/{id}` nests under
 * `meta`, so the existing `CaseMeta` type is reused verbatim rather than
 * declaring a parallel one. The 3D viewer needs `spacing` to convert voxel
 * counts to physical units (mL, real-world geometry) - the binary routes'
 * `X-Volume-Shape` response header carries only a voxel-count shape, never
 * spacing, so this JSON route is the only way to get it.
 */
export function getClinicalJobGeometry(jobId: string, signal?: AbortSignal): Promise<CaseMeta> {
  return getJson<CaseMeta>(`/clinical/jobs/${encodeURIComponent(jobId)}/geometry`, signal);
}

/**
 * A `"done"` clinical job's Phase 4 structured report and validates its
 * shape - identical semantics to `fetchReport`, just against
 * `/clinical/jobs/{id}/report` instead of `/report/{case_id}`. See
 * `fetchValidatedReport` for the shared error handling (404/500 `detail`
 * message, 502/503/504 as `ApiUnreachableError`, then `validateReport`).
 */
export async function fetchClinicalReport(jobId: string, signal?: AbortSignal): Promise<ReportResponse> {
  return fetchValidatedReport(`/clinical/jobs/${encodeURIComponent(jobId)}/report`, signal);
}

/**
 * Deletes a clinical job and everything it wrote to disk.
 *
 * Not built on `getJson` (GET-only) or `getBinary` (binary-only) - a small,
 * one-off `fetch` with `method: "DELETE"`, same non-2xx handling as every
 * other JSON route (`responseError`, so a dead backend behind the dev proxy
 * still classifies as unreachable rather than a bare 502 `ApiError`).
 */
export async function deleteClinicalJob(
  jobId: string,
  signal?: AbortSignal,
): Promise<{ job_id: string; deleted: boolean }> {
  const path = `/clinical/jobs/${encodeURIComponent(jobId)}`;
  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path}`, { method: "DELETE", signal });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") throw err;
    throw new ApiUnreachableError();
  }
  if (!res.ok) {
    throw responseError(res, path);
  }
  return (await res.json()) as { job_id: string; deleted: boolean };
}

/** The response body of `putClinicalPathology` / `PUT .../pathology`. */
export interface PathologyPutResponse {
  job_id: string;
  /** The full merged `{marker_or_"histology": value}` mapping after this write - not just the keys this call sent. */
  pathology: Record<string, string>;
  cns5: { name: string | null; requires: string[]; source: string | null };
}

/**
 * Records entered pathology for a `"done"` clinical job (T5.5's one
 * mutating job route). `entered` is a PARTIAL `{marker_or_"histology":
 * value}` object - keys not sent are left at whatever they already were.
 *
 * Modelled on `deleteClinicalJob`: a small, one-off `fetch`, not built on
 * `getJson` (GET-only). Unlike `deleteClinicalJob`, a non-2xx response's
 * body is read for a `detail` string first, same as `createClinicalJob` -
 * the server's own 400 message already names the offending key or the
 * allowed values for an out-of-vocabulary entry, and that is exactly what
 * the panel needs to show, not a generic status line.
 */
export async function putClinicalPathology(
  jobId: string,
  entered: Record<string, string>,
  signal?: AbortSignal,
): Promise<PathologyPutResponse> {
  const path = `/clinical/jobs/${encodeURIComponent(jobId)}/pathology`;
  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(entered),
      signal,
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") throw err;
    throw new ApiUnreachableError();
  }
  if (!res.ok) {
    if (GATEWAY_DOWN.has(res.status)) throw new ApiUnreachableError();
    let detail: string | undefined;
    try {
      const body = (await res.json()) as unknown;
      if (body && typeof body === "object" && typeof (body as { detail?: unknown }).detail === "string") {
        detail = (body as { detail: string }).detail;
      }
    } catch {
      // Body wasn't JSON (or was empty) - fall through to the generic message.
    }
    throw new ApiError(res.status, detail ?? `${res.status} ${res.statusText} on ${path}`);
  }
  return (await res.json()) as PathologyPutResponse;
}

/** A clinical job's currently entered pathology values (`{}` if none yet) - used to reload the panel's own state, e.g. after a page refresh. */
export function getClinicalPathology(
  jobId: string,
  signal?: AbortSignal,
): Promise<{ job_id: string; pathology: Record<string, string> }> {
  return getJson<{ job_id: string; pathology: Record<string, string> }>(
    `/clinical/jobs/${encodeURIComponent(jobId)}/pathology`,
    signal,
  );
}

/**
 * One modality volume from a `"done"` clinical job - same wire shape as
 * `getVolume`, a 409 (job not done yet, including a `"refused"` job - there
 * is nothing to view) or 404 (unknown modality or job) surfacing as an
 * `ApiError` via `getBinary`'s existing handling.
 */
export function getClinicalJobVolume(
  jobId: string,
  modality: Modality,
  fallbackShape: [number, number, number],
  signal?: AbortSignal,
): Promise<VolumeBuffer> {
  return getBinary(`/clinical/jobs/${encodeURIComponent(jobId)}/volume/${modality}`, fallbackShape, signal);
}

/** The clinical job's segmentation as a `{0,1,2,3}` class map - same wire shape as `getMask`. */
export function getClinicalJobMask(
  jobId: string,
  fallbackShape: [number, number, number],
  signal?: AbortSignal,
): Promise<VolumeBuffer> {
  return getBinary(`/clinical/jobs/${encodeURIComponent(jobId)}/mask/prediction`, fallbackShape, signal);
}

/**
 * Same as `getUncertainty`, but for a clinical job's live-computed entropy.
 * Returns null on 404 (no cached logits for this job) rather than throwing.
 */
export function getClinicalJobUncertainty(
  jobId: string,
  fallbackShape: [number, number, number],
  signal?: AbortSignal,
): Promise<UncertaintyBuffer | null> {
  return getOptionalKindedBinary(`/clinical/jobs/${encodeURIComponent(jobId)}/uncertainty`, fallbackShape, signal);
}

/**
 * The fitted conformal-risk-control band for one region (`WT` or `TC`) of a
 * clinical job's live segmentation - same wire format and same "null on 404"
 * convention as `getClinicalJobUncertainty` (a 404 here means no fitted
 * threshold is available for this region yet, a normal outcome, not an
 * error). Byte values: 255 = in both the point-estimate mask P (prob > 0.5)
 * and the conformal set S (prob >= fitted threshold); 0 = in neither; 128 =
 * in exactly one, and WHICH one depends on `conformal.side`:
 *   - permissive (fitted <= reference): 128 = S minus P, a safety margin
 *     beyond the point estimate.
 *   - restrictive (fitted > reference): 128 = P minus S, point-estimate
 *     voxels outside the conformal set.
 * The side arrives in the `X-Conformal-Side` header (see `ConformalMeta`).
 */
export function getClinicalJobConformalBand(
  jobId: string,
  region: "WT" | "TC",
  fallbackShape: [number, number, number],
  signal?: AbortSignal,
): Promise<UncertaintyBuffer | null> {
  return getOptionalKindedBinary(
    `/clinical/jobs/${encodeURIComponent(jobId)}/conformal-band/${region}`,
    fallbackShape,
    signal,
  );
}

/**
 * The Seg-Grad-CAM explainability heatmap for one region (`WT` or `TC`) of a
 * clinical job's live segmentation - same wire format and same "null on 404"
 * convention as `getClinicalJobConformalBand` (a 404 here means either the
 * job predates this feature or that region's Grad-CAM computation failed and
 * was skipped during the job run, per the backend's per-region failure
 * isolation - a normal outcome, not an error). Byte values are a `[0, 1]`-
 * normalized evidence score scaled to uint8, the same convention as entropy.
 */
export function getClinicalJobGradcam(
  jobId: string,
  region: "WT" | "TC",
  fallbackShape: [number, number, number],
  signal?: AbortSignal,
): Promise<UncertaintyBuffer | null> {
  return getOptionalKindedBinary(
    `/clinical/jobs/${encodeURIComponent(jobId)}/gradcam/${region}`,
    fallbackShape,
    signal,
  );
}

/**
 * The resection cavity of a study segmented by the model for scans after
 * treatment: a `{0,1}` volume in the same form as `/mask/prediction`. All zeros
 * means the model found none; null (404) means this study has no cavity output.
 * Only request it for such a study.
 */
export function getClinicalJobCavity(
  jobId: string,
  fallbackShape: [number, number, number],
  signal?: AbortSignal,
): Promise<UncertaintyBuffer | null> {
  return getOptionalKindedBinary(`/clinical/jobs/${encodeURIComponent(jobId)}/mask/cavity`, fallbackShape, signal);
}

/**
 * This clinical job's atlas structure-index volume, cropped to its own bbox
 * - same "optional, kinded binary" contract as `getClinicalJobGradcam` (null
 * on 404 - no saved case meta for this job; an `ApiError`, including 409 for
 * a job that isn't `"done"` yet, on any other failure). `kind` must be
 * checked against `ATLAS_STRUCTURE_INDEX` by the caller before the buffer is
 * treated as atlas data - see `AtlasBuffer`.
 */
export function getClinicalJobAtlas(
  jobId: string,
  fallbackShape: [number, number, number],
  signal?: AbortSignal,
): Promise<AtlasBuffer | null> {
  return getOptionalKindedBinary(`/clinical/jobs/${encodeURIComponent(jobId)}/atlas`, fallbackShape, signal);
}

/**
 * Downloads a `"done"` clinical job's full export bundle (T6.3's
 * `report.json` / `report.md` / `dicom-seg.dcm` / `dicom-sr.dcm` / `job.json` / `snapshots/`
 * zip). `snapshots` is uploaded as `multipart/form-data`, one part per entry
 * under the repeated field name `"snapshots"` - the same field name the
 * server's `export_clinical_job` reads, and the same "let `FormData` set its
 * own multipart boundary" reasoning as `createClinicalJob` (a manual
 * `Content-Type` header here would omit the boundary and the server could
 * not parse the body).
 *
 * Error handling mirrors `createClinicalJob` exactly: 502/503/504 (the dev
 * proxy answering for a dead backend) become `ApiUnreachableError`; any other
 * non-2xx reads `detail` off the JSON body when present (e.g. a snapshot over
 * the server's size cap, or an unknown/not-yet-done job) and throws
 * `ApiError` with it, falling back to the generic status-line message
 * otherwise.
 *
 * On success the response body is the zip bytes; `filename` is read off
 * `Content-Disposition` via `filenameFromContentDisposition`, falling back to
 * `neurovision-<jobId>.zip` (the exact name the server sends) so a stripped
 * header - e.g. behind a proxy that drops it - still produces a sane
 * downloaded filename rather than a blank one.
 */
export async function exportClinicalJob(
  jobId: string,
  snapshots: { blob: Blob; filename: string }[],
  signal?: AbortSignal,
): Promise<{ blob: Blob; filename: string }> {
  const path = `/clinical/jobs/${encodeURIComponent(jobId)}/export`;
  const formData = new FormData();
  for (const { blob, filename } of snapshots) {
    formData.append("snapshots", blob, filename);
  }

  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path}`, { method: "POST", body: formData, signal });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") throw err;
    throw new ApiUnreachableError();
  }
  if (!res.ok) {
    if (GATEWAY_DOWN.has(res.status)) throw new ApiUnreachableError();
    let detail: string | undefined;
    try {
      const body = (await res.json()) as unknown;
      if (body && typeof body === "object" && typeof (body as { detail?: unknown }).detail === "string") {
        detail = (body as { detail: string }).detail;
      }
    } catch {
      // Body wasn't JSON (or was empty) - fall through to the generic message.
    }
    throw new ApiError(res.status, detail ?? `${res.status} ${res.statusText} on ${path}`);
  }
  const blob = await res.blob();
  const filename = filenameFromContentDisposition(res.headers.get("Content-Disposition"), `neurovision-${jobId}.zip`);
  return { blob, filename };
}
