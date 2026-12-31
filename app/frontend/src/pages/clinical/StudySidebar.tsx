import { humanStructureName } from "../../lib/reportInterpretation";
import type { BurdenBlock, ClinicalJob, ReportResponse } from "../../api";
import { cavityState, isSecondModel, treatmentNotice } from "../../lib/afterTreatment";
import type { Opaque } from "../../lib/opaque";
import type { ReportPanelStatus } from "../../lib/reportStatus";
import { formatPercent, formatVolumeMl } from "../../lib/report";
import { CountUp, GrowIn, Rise } from "../../components/workspace/motionKit";
import { AfterTreatmentNotice } from "./AfterTreatmentNotice";
import { StudyNotes } from "./StudyNotes";
import { CavityVolume, VolumesWithRange } from "./VolumesWithRange";

interface StudySidebarProps {
  job: ClinicalJob;
  /** The cavity volume of a study from the model for scans after treatment, once it has arrived. */
  cavityMask: Opaque<Uint8Array> | null;
  report: ReportResponse | null;
  reportStatus: ReportPanelStatus;
  /** Hover / focus / press on an atlas row lights that structure in the twin; null clears it. */
  onHoverStructure: (name: string | null) => void;
  highlightedStructureName: string | null;
}

const MAX_ATLAS_ROWS = 8;

/** A burden value as a finite number, or null (strings, booleans, null, NaN all become null). */
function num(block: BurdenBlock | undefined, key: string): number | null {
  const v = block?.[key];
  return typeof v === "number" && Number.isFinite(v) ? v : null;
}

function has(block: BurdenBlock | undefined, key: string): boolean {
  return block !== undefined && Object.prototype.hasOwnProperty.call(block, key);
}

function capitalise(s: string): string {
  return s.length > 0 ? s.charAt(0).toUpperCase() + s.slice(1) : s;
}

function plural(n: number, noun: string): string {
  return `${n} ${noun}${n === 1 ? "" : "s"}`;
}

function Skeleton({ rows }: { rows: number }) {
  return (
    <div className="flex flex-col gap-2" aria-hidden="true">
      {Array.from({ length: rows }, (_, i) => (
        <div key={i} className="h-4 animate-pulse rounded bg-surface-raised" />
      ))}
    </div>
  );
}

/** One section of the summary: a heading, then its content. Sections are separated by hairlines, not boxed. */
function Section({ title, delay, children }: { title: string; delay: number; children: React.ReactNode }) {
  return (
    <Rise delay={delay} className="border-t border-surface-seam py-4 first:border-t-0 first:pt-0">
      <h3 className="mb-3 text-sm font-semibold text-text-primary">{title}</h3>
      {children}
    </Rise>
  );
}

/** One stacked bar; segments are fractions (any finite, non-negative), drawn proportionally and revealed left to right. */
function StackedBar({ segments, label }: { segments: { color: string; value: number }[]; label: string }) {
  return (
    <GrowIn delay={0.15}>
      <div className="flex h-2 w-full overflow-hidden rounded-full bg-surface-raised" role="img" aria-label={label}>
        {segments.map((s) => (
          <div key={s.color} className={s.color} style={{ width: `${Math.max(0, s.value) * 100}%` }} />
        ))}
      </div>
    </GrowIn>
  );
}

function VolumeRow({
  swatch,
  label,
  mm3,
  fraction,
}: {
  swatch?: string;
  label: string;
  /** Left out when the row is only a share (the volume is shown elsewhere). */
  mm3?: number | null;
  fraction?: number | null;
}) {
  return (
    <div className="flex items-center gap-2 text-[13px]">
      <span className={`h-2.5 w-2.5 shrink-0 rounded-sm ${swatch ?? ""}`} aria-hidden="true" />
      <span className="text-text-secondary">{label}</span>
      <span className="ml-auto font-mono text-text-primary">{mm3 === undefined ? null : formatVolumeMl(mm3)}</span>
      {fraction !== undefined && (
        <span className="w-14 text-right font-mono text-text-dim">{formatPercent(fraction)}</span>
      )}
    </div>
  );
}

/**
 * The Summary tab: what the report says about this study, in four short
 * sections (volume, sides, components, atlas overlap). Every number comes from
 * the job's structured report (`report.burden`, `report.anatomy`,
 * `report.provenance`); a missing or non-numeric value renders as an em dash,
 * never a guess. Volumes in the report are mm^3; shown as mL. The gate verdict
 * and the export / report actions live in the study header now.
 */
export function StudySidebar(props: StudySidebarProps) {
  const { job, cavityMask, report, reportStatus, onHoverStructure, highlightedStructureName } = props;
  const secondModel = isSecondModel(job.segmentation_model);
  const cavity = secondModel ? cavityState(report?.clinical?.volumes.cavity_mm3, cavityMask?.value ?? null) : null;
  const loading = reportStatus === "loading" && !report;
  const unavailable = !report && !loading;
  const unavailableText =
    reportStatus === "not_found" ? "No report was generated for this study." : "The report could not be loaded.";

  const volumes = report?.burden.volumes;
  const fractions = report?.burden.fractions;
  const laterality = report?.burden.laterality;
  const multifocality = report?.burden.multifocality;

  const volWt = num(volumes, "vol_WT_mm3");
  const fracEt = num(fractions, "frac_enhancing_of_wt");
  const fracNcr = num(fractions, "frac_necrotic_of_wt");
  const fracEd = num(fractions, "frac_edema_of_wt");

  const volLeft = num(laterality, "vol_left_WT_mm3");
  const volRight = num(laterality, "vol_right_WT_mm3");
  const dominant = laterality?.dominant_side_WT;
  const showLaterality =
    has(laterality, "dominant_side_WT") || has(laterality, "vol_left_WT_mm3") || has(laterality, "vol_right_WT_mm3");

  const components = (["WT", "TC", "ET"] as const)
    .filter((r) => has(multifocality, `n_components_${r}`))
    .map((r) => ({ region: r, n: num(multifocality, `n_components_${r}`) }));

  const atlasRows = report
    ? report.anatomy.structures
        .filter((r) => r.region === "WT")
        .sort((a, b) => (b.volume_mm3 ?? -Infinity) - (a.volume_mm3 ?? -Infinity))
        .slice(0, MAX_ATLAS_ROWS)
    : [];

  const atlasFooter =
    report?.provenance?.atlas_name && report.provenance.atlas_version
      ? `Atlas: ${report.provenance.atlas_name} v${report.provenance.atlas_version}`
      : null;

  const compositionBar = fracEt !== null && fracNcr !== null && fracEd !== null && (
    <StackedBar
      label="Composition of whole tumour: enhancing, necrotic core, oedema"
      segments={[
        { color: "bg-data-enhancing", value: fracEt },
        { color: "bg-data-necrotic", value: fracNcr },
        { color: "bg-data-oedema", value: fracEd },
      ]}
    />
  );

  const body = (rows: number, content: React.ReactNode) =>
    loading ? (
      <Skeleton rows={rows} />
    ) : unavailable ? (
      <p className="text-[13px] text-text-secondary">{unavailableText}</p>
    ) : (
      content
    );

  return (
    <div>
      {secondModel && job.segmentation_model && (
        <AfterTreatmentNotice
          model={job.segmentation_model}
          notice={treatmentNotice(report?.clinical?.gate.reasons, job.gatekeeper_decision?.verdicts)}
        />
      )}
      <StudyNotes notes={job.preprocess_warnings} />
      <Section title="Tumour volume" delay={0}>
        {body(
          5,
          report?.clinical ? (
            <>
              <VolumesWithRange volumes={report.clinical.volumes} />
              {/* What the whole tumour is made of. Tumour core and ET volumes are above, not repeated. */}
              <h4 className="mt-5 mb-2 text-xs font-medium text-text-dim">Composition of whole tumour</h4>
              {compositionBar}
              <div className="mt-3 flex flex-col gap-1.5">
                <VolumeRow swatch="bg-data-enhancing" label="Enhancing (ET)" fraction={fracEt} />
                <VolumeRow
                  swatch="bg-data-necrotic"
                  label="Necrotic core"
                  mm3={num(volumes, "vol_NCR_mm3")}
                  fraction={fracNcr}
                />
                <VolumeRow swatch="bg-data-oedema" label="Oedema" mm3={num(volumes, "vol_ED_mm3")} fraction={fracEd} />
              </div>
              <CavityVolume cavity={cavity} />
            </>
          ) : (
            <>
              <p className="text-xs text-text-dim">Whole tumour (WT)</p>
              {volWt === null ? (
                <p className="mt-0.5 font-mono text-3xl text-text-primary">{formatVolumeMl(null)}</p>
              ) : (
                <p className="mt-0.5 font-mono text-3xl text-text-primary">
                  <CountUp value={volWt} format={formatVolumeMl} />
                </p>
              )}
              {compositionBar && <div className="mt-3">{compositionBar}</div>}
              <div className="mt-3 flex flex-col gap-1.5">
                <VolumeRow
                  swatch="bg-data-enhancing"
                  label="Enhancing (ET)"
                  mm3={num(volumes, "vol_ET_mm3")}
                  fraction={fracEt}
                />
                <VolumeRow
                  swatch="bg-data-necrotic"
                  label="Necrotic core"
                  mm3={num(volumes, "vol_NCR_mm3")}
                  fraction={fracNcr}
                />
                <VolumeRow swatch="bg-data-oedema" label="Oedema" mm3={num(volumes, "vol_ED_mm3")} fraction={fracEd} />
                <VolumeRow label="Tumour core (TC)" mm3={num(volumes, "vol_TC_mm3")} />
              </div>
            </>
          ),
        )}
      </Section>

      {(loading || (report && showLaterality)) && (
        <Section title="Left and right" delay={0.05}>
          {body(
            2,
            <>
              {typeof dominant === "string" && dominant.length > 0 && (
                <p className="text-[13px] text-text-primary">Dominant side (whole tumour): {capitalise(dominant)}</p>
              )}
              {(has(laterality, "vol_left_WT_mm3") || has(laterality, "vol_right_WT_mm3")) && (
                <div className="mt-2 flex flex-col gap-2">
                  {volLeft !== null && volRight !== null && volLeft + volRight > 0 && (
                    <StackedBar
                      label="Whole-tumour volume, left versus right"
                      segments={[
                        { color: "bg-brand-primary", value: volLeft / (volLeft + volRight) },
                        { color: "bg-brand-teal", value: volRight / (volLeft + volRight) },
                      ]}
                    />
                  )}
                  <div className="flex justify-between text-[13px] text-text-secondary">
                    <span>
                      L <span className="font-mono">{formatVolumeMl(volLeft)}</span>
                    </span>
                    <span>
                      R <span className="font-mono">{formatVolumeMl(volRight)}</span>
                    </span>
                  </div>
                </div>
              )}
            </>,
          )}
        </Section>
      )}

      {report && components.length > 0 && (
        <Section title="Separate pieces" delay={0.1}>
          <ul className="flex flex-col gap-1">
            {components.map((c) => (
              <li key={c.region} className="flex justify-between text-[13px]">
                <span className="text-text-secondary">{c.region}</span>
                <span className="text-text-primary">{c.n === null ? "—" : plural(c.n, "component")}</span>
              </li>
            ))}
          </ul>
        </Section>
      )}

      <Section title="Atlas overlap" delay={0.15}>
        {body(
          4,
          <>
            {atlasRows.length === 0 ? (
              <p className="text-[13px] text-text-secondary">No whole-tumour structure overlap in the report.</p>
            ) : (
              <>
                <p className="mb-2 text-xs text-text-dim">Hover or press a row to light it up in the 3D twin.</p>
                <ul className="-mx-2 flex flex-col" onMouseLeave={() => onHoverStructure(null)}>
                  {atlasRows.map((row, i) => {
                    const lit = highlightedStructureName === row.structure;
                    const share =
                      typeof row.frac_of_structure === "number" && Number.isFinite(row.frac_of_structure)
                        ? Math.min(1, Math.max(0, row.frac_of_structure))
                        : 0;
                    return (
                      <li key={`${row.structure}-${row.laterality ?? ""}`}>
                        <button
                          type="button"
                          aria-pressed={lit}
                          onMouseEnter={() => onHoverStructure(row.structure)}
                          onFocus={() => onHoverStructure(row.structure)}
                          onBlur={() => onHoverStructure(null)}
                          onClick={() => onHoverStructure(lit ? null : row.structure)}
                          className={`block w-full touch-manipulation rounded-lg px-2 py-2 text-left transition-colors duration-150 ${
                            lit ? "bg-brand-primary/15" : "hover:bg-surface-raised"
                          }`}
                        >
                          <span className="flex items-baseline justify-between gap-2">
                            <span className="truncate text-xs text-text-primary" title={row.structure}>
                              {humanStructureName(row.structure)}
                            </span>
                            {row.laterality && (
                              <span className="shrink-0 text-[11px] text-text-dim">{row.laterality}</span>
                            )}
                          </span>
                          <span className="mt-1 flex justify-between text-xs text-text-secondary">
                            <span className="font-mono">{formatVolumeMl(row.volume_mm3)}</span>
                            <span>
                              <span className="font-mono">{formatPercent(row.frac_of_structure)}</span> of structure
                            </span>
                          </span>
                          <span
                            className="mt-1.5 block h-1 overflow-hidden rounded-full bg-surface-seam"
                            aria-hidden="true"
                          >
                            <GrowIn
                              delay={0.2 + i * 0.04}
                              className="h-1 rounded-full bg-brand-primary/70"
                              style={{ width: `${share * 100}%` }}
                            />
                          </span>
                        </button>
                      </li>
                    );
                  })}
                </ul>
              </>
            )}
            {typeof report?.anatomy.caveat === "string" && report.anatomy.caveat.length > 0 && (
              <p className="mt-3 text-[11px] leading-relaxed text-text-dim">{report.anatomy.caveat}</p>
            )}
            {atlasFooter && <p className="mt-2 text-xs text-text-dim">{atlasFooter}</p>}
          </>,
        )}
      </Section>
    </div>
  );
}
