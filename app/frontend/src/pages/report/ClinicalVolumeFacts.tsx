// A clinical report's volumes on the report page: the table in the chapter
// about size, and the note under each key figure at the top. Every volume says
// how far it can be trusted, or why no range is given.
import type { ClinicalVolumes, RegionKey } from "../../api";
import { CAVITY_LABEL, NO_CAVITY_SENTENCE, cavityState } from "../../lib/afterTreatment";
import { CLINICAL_REGIONS, formatMl, formatVolumeRange } from "../../lib/clinicalFormat";

/** Under a key figure: that region's volume range, if it has one. */
export function FigureRange({ volumes, label }: { volumes: ClinicalVolumes; label: string }) {
  const region = CLINICAL_REGIONS.find((r) => r.name === label);
  if (!region) return null;
  const { mm3, range_mm3: limits } = volumes.regions[region.key];
  if (!limits) return null;
  return (
    <dd className="mt-1 text-xs leading-snug text-text-dim">
      Volume range
      <span className="block font-mono text-text-secondary">{formatVolumeRange(limits[0], limits[1], mm3)}</span>
    </dd>
  );
}

/** The one sentence under the key figures: what the ranges mean, or why there are none. */
export function RangeSentence({ volumes }: { volumes: ClinicalVolumes }) {
  return (
    <p className="mt-4 max-w-[60ch] text-sm leading-relaxed text-text-secondary">
      {volumes.range ? volumes.range.statement : volumes.no_range_reason}
    </p>
  );
}

/** What to check by eye when a very small, or no, core was drawn. Shown verbatim, nothing when there is none. */
export function VolumeNote({ volumes }: { volumes: ClinicalVolumes }) {
  if (!volumes.note) return null;
  return (
    <p
      data-testid="report-volume-note"
      className="mt-4 max-w-[60ch] border-l-2 border-gate-caution pl-3 text-sm leading-relaxed text-text-primary break-inside-avoid"
    >
      {volumes.note}
    </p>
  );
}

const HEAD = "py-2 pl-3 text-right align-bottom text-xs font-medium text-text-dim sm:pl-4";

export function ClinicalVolumeTable({
  volumes,
  notes,
  rowAttrs,
}: {
  volumes: ClinicalVolumes;
  /** Region name -> what the region is, shown under it. */
  notes: Partial<Record<RegionKey, string>>;
  /** Attributes that make a row light the 3D twin (empty for rows without a step). */
  rowAttrs: (regionName: string) => Record<string, unknown>;
}) {
  const { range, no_range_reason: reason } = volumes;
  return (
    <div data-testid="report-volumes">
      <table className="w-full border-collapse text-sm">
        <caption className="sr-only">
          {range ? "Volumes and volume ranges by tumour region" : "Volumes by tumour region"}
        </caption>
        <thead>
          <tr className="border-b border-surface-seam">
            <th scope="col" className="py-2 pr-2 text-left align-bottom text-xs font-medium text-text-dim">
              Region
            </th>
            <th scope="col" className={HEAD}>
              Volume
            </th>
            {range && (
              <th scope="col" className={HEAD}>
                Volume range
              </th>
            )}
          </tr>
        </thead>
        <tbody>
          {CLINICAL_REGIONS.map(({ key, name }) => {
            const { mm3, range_mm3: limits } = volumes.regions[key];
            return (
              <tr
                key={key}
                {...rowAttrs(name)}
                className="border-b border-surface-seam/60 transition-colors duration-200 break-inside-avoid data-[active=true]:bg-surface-raised"
              >
                <th scope="row" className="py-3 pr-2 text-left font-normal text-text-secondary">
                  {name} <span className="font-mono text-xs text-text-dim">{key}</span>
                  {notes[key] && <span className="mt-0.5 block text-xs leading-snug text-text-dim">{notes[key]}</span>}
                </th>
                <td className="py-3 pl-3 text-right font-mono tabular whitespace-nowrap text-text-primary sm:pl-4">
                  {formatMl(mm3)}
                </td>
                {range && (
                  <td className="py-3 pl-3 text-right font-mono tabular whitespace-nowrap text-text-primary sm:pl-4">
                    {limits ? formatVolumeRange(limits[0], limits[1], mm3) : "no range"}
                  </td>
                )}
              </tr>
            );
          })}
        </tbody>
      </table>
      <VolumeNote volumes={volumes} />
      {range ? (
        <>
          <p className="mt-4 max-w-[60ch] text-sm leading-relaxed text-text-secondary">{range.statement}</p>
          <p className="mt-2 max-w-[60ch] text-xs leading-relaxed text-text-dim">{range.caveat}</p>
        </>
      ) : (
        <p className="mt-4 max-w-[60ch] text-sm leading-relaxed text-text-secondary">{reason}</p>
      )}
    </div>
  );
}

/** After every tumour row and behind its own rule, so nobody adds it to the tumour. Nothing when not measured. */
export function CavityRow({ volumes }: { volumes: ClinicalVolumes }) {
  const cavity = cavityState(volumes.cavity_mm3, null);
  if (!cavity) return null;
  return (
    <p
      data-testid="report-cavity"
      className="flex flex-wrap justify-between gap-x-4 border-t border-dashed border-text-dim/50 pt-3 text-sm break-inside-avoid"
    >
      {cavity.kind === "volume" ? (
        <>
          <span className="text-text-secondary">{CAVITY_LABEL}</span>
          <span className="font-mono tabular whitespace-nowrap text-text-primary">{formatMl(cavity.mm3)}</span>
        </>
      ) : (
        <span className="text-text-secondary">{NO_CAVITY_SENTENCE}</span>
      )}
    </p>
  );
}
