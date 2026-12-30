// Region | earlier | later | change, and the range of the change when the
// server gives one. Below `md` each row stacks; on paper it is a table again.
// The roles are spelled out because changing `display` on table elements
// takes their table meaning away in some screen readers.
import type { ReactNode } from "react";
import type { RegionChange, VisitChange } from "../../../api";
import { CLINICAL_REGIONS, formatMl } from "../../../lib/clinicalFormat";
import { formatScanDate } from "../../../lib/studyName";
import {
  formatPercentRange,
  onLine,
  rangeExtent,
  readingWords,
  signedMl,
  signedPercent,
} from "../../../lib/visitChange";

const percent = (fraction: number) => `${fraction * 100}%`;
/** In a narrow column a volume may wrap, but never between the number and its unit. */
const bound = (volume: string) => volume.replace(" mL", "\u00a0mL");

/**
 * The range and the measured change on a line with no change in the middle.
 * Greys only: a change is neither good nor bad here. Hidden from screen
 * readers because the words and numbers beside it say the same.
 */
function RangeLine({ change, range, extent }: { change: number; range: [number, number]; extent: number }) {
  const start = onLine(range[0], extent);
  const end = onLine(range[1], extent);
  return (
    <div className="relative mt-1.5 h-4" aria-hidden="true" data-testid="range-line">
      <div className="absolute inset-x-0 top-1/2 h-px bg-surface-seam" />
      <div
        className="absolute top-1/2 h-1.5 min-w-0.5 -translate-y-1/2 bg-text-dim/60"
        style={{ left: percent(start), width: percent(end - start) }}
      />
      <div className="absolute inset-y-0 left-1/2 w-px -translate-x-1/2 bg-text-secondary" />
      {/* Held inside the line at both ends. */}
      <div
        className="absolute top-1/2 h-2 w-2 -translate-y-1/2 rounded-full bg-text-primary"
        style={{ left: `clamp(0px, calc(${percent(onLine(change, extent))} - 0.25rem), calc(100% - 0.5rem))` }}
      />
    </div>
  );
}

const CELL =
  "block md:table-cell print:table-cell md:border-t md:py-4 md:align-top print:border-t print:align-top print:py-3";
const HEAD = "pb-2 align-bottom text-xs font-medium text-text-dim";

/** A number cell. Its column name shows in it only when the row is stacked. */
function Value({ label, children }: { label: string; children: ReactNode }) {
  return (
    <td role="cell" className={`${CELL} min-w-0 py-1 md:px-3 md:text-right print:px-2 print:text-right`}>
      <span aria-hidden="true" className="block text-xs text-text-dim md:hidden print:hidden">
        {label}
      </span>
      <span className="block font-mono text-sm text-text-primary sm:text-base print:text-sm">{children}</span>
    </td>
  );
}

function Row({ name, code, region, extent, ranged }: RowProps) {
  const range = region.range_percent;
  return (
    <tr
      role="row"
      className="grid grid-cols-3 gap-x-3 border-t border-surface-seam py-3 md:table-row md:py-0 print:table-row print:py-0"
    >
      <th role="rowheader" scope="row" className={`${CELL} col-span-3 pb-1 text-left text-sm font-medium md:pr-3`}>
        {name} <span className="font-mono text-xs font-normal text-text-dim">{code}</span>
      </th>
      <Value label="Earlier">{bound(formatMl(region.earlier_mm3))}</Value>
      <Value label="Later">{bound(formatMl(region.later_mm3))}</Value>
      <Value label="Change">
        {bound(signedMl(region.change_mm3))}
        <span className="block text-[13px] text-text-secondary">{signedPercent(region.change_percent)}</span>
      </Value>
      {ranged && (
        <td role="cell" className={`${CELL} col-span-3 pt-2 md:pl-5 print:pl-3`}>
          <span aria-hidden="true" className="block text-xs text-text-dim md:hidden print:hidden">
            Range of the change
          </span>
          {range && (
            <span className="block font-mono text-[13px] text-text-secondary">{formatPercentRange(range)}</span>
          )}
          {range && <RangeLine change={region.change_percent} range={range} extent={extent} />}
          <span className="mt-1 block text-[13px] leading-snug text-text-primary">{readingWords(region.reading)}</span>
        </td>
      )}
    </tr>
  );
}

interface RowProps {
  name: string;
  code: string;
  region: RegionChange;
  extent: number;
  ranged: boolean;
}

export function ChangeTable({ change }: { change: VisitChange }) {
  const ranged = change.error !== null;
  const regions = CLINICAL_REGIONS.map((r) => ({ ...r, region: change.regions[r.key] }));
  const extent = rangeExtent(regions.map((r) => r.region));
  return (
    <>
      <table role="table" className="mt-3 block w-full border-collapse md:table print:table">
        <caption className="sr-only">
          Tumour volume by region at the earlier and the later scan, and the change between them
          {ranged ? ", with the range of the change" : ""}.
        </caption>
        {/* Stacked rows carry their own labels, so the headings are only read out there. */}
        <thead
          role="rowgroup"
          className="sr-only md:not-sr-only md:table-header-group print:not-sr-only print:table-header-group"
        >
          <tr role="row">
            <th role="columnheader" scope="col" className={`${HEAD} text-left`}>
              Region
            </th>
            {[change.earlier, change.later].map((study, i) => (
              <th key={study.job_id} role="columnheader" scope="col" className={`${HEAD} px-3 text-right print:px-2`}>
                {i === 0 ? "Earlier" : "Later"}
                <span className="block font-normal whitespace-nowrap">{formatScanDate(study.study_date)}</span>
              </th>
            ))}
            <th role="columnheader" scope="col" className={`${HEAD} px-3 text-right print:px-2`}>
              Change
            </th>
            {ranged && (
              <th role="columnheader" scope="col" className={`${HEAD} w-2/5 pl-5 text-left print:pl-3`}>
                Range of the change
              </th>
            )}
          </tr>
        </thead>
        <tbody role="rowgroup" className="block md:table-row-group print:table-row-group">
          {regions.map(({ key, name, region }) => (
            <Row key={key} name={name} code={key} region={region} extent={extent} ranged={ranged} />
          ))}
        </tbody>
      </table>
      {extent > 0 && (
        <p className="mt-2 border-t border-surface-seam pt-2 text-xs text-text-dim">
          On each line the upright mark is no change, the bar is the range and the dot is the measured change. All lines
          share one scale.
        </p>
      )}
    </>
  );
}
