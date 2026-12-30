// The three volumes of a clinical report, each with how far it can be trusted:
// its volume range, or the server's sentence on why there is none.
import type { ClinicalVolumes } from "../../api";
import { CountUp, GrowIn } from "../../components/workspace/motionKit";
import { CLINICAL_REGIONS, formatMl, formatVolumeRange, mlDecimals, trackGeometry } from "../../lib/clinicalFormat";

const percent = (fraction: number) => `${fraction * 100}%`;

/** A track from zero to the upper end: the band is the range, the tick is the measured volume. Neutral greys only,
 * because a range is neither good nor bad. Decorative: the numbers beside it say the same in words. */
function RangeTrack({ mm3, range }: { mm3: number; range: [number, number] }) {
  const { start, end, at } = trackGeometry(mm3, range[0], range[1]);
  return (
    <div className="relative mt-2 h-3" aria-hidden="true">
      <div className="absolute inset-x-0 top-1 h-1 rounded-full bg-surface-raised" />
      <GrowIn delay={0.15} className="absolute inset-x-0 top-1 h-1">
        <div
          className="absolute inset-y-0 rounded-full bg-text-dim/70"
          style={{ left: percent(start), width: percent(end - start) }}
        />
      </GrowIn>
      {/* Held inside the track at both ends. */}
      <div
        className="absolute top-0 h-3 w-0.5 rounded-full bg-text-primary"
        style={{ left: `clamp(0px, calc(${percent(at)} - 1px), calc(100% - 2px))` }}
      />
    </div>
  );
}

export function VolumesWithRange({ volumes }: { volumes: ClinicalVolumes }) {
  const { range, no_range_reason: reason } = volumes;
  return (
    <div data-testid="clinical-volumes">
      <ul className="flex flex-col gap-4">
        {CLINICAL_REGIONS.map(({ key, name }) => {
          const { mm3, range_mm3: limits } = volumes.regions[key];
          const decimals = mlDecimals(mm3);
          return (
            <li key={key}>
              <div className="flex flex-wrap items-baseline justify-between gap-x-3">
                <span className="text-[13px] text-text-secondary">
                  {name} <span className="font-mono text-xs text-text-dim">{key}</span>
                </span>
                <span className={`ml-auto font-mono text-text-primary ${key === "WT" ? "text-3xl" : "text-lg"}`}>
                  <CountUp
                    value={mm3}
                    format={(v) => (v === mm3 ? formatMl(mm3) : `${(v / 1000).toFixed(decimals)} mL`)}
                  />
                </span>
              </div>
              {limits && (
                <>
                  <RangeTrack mm3={mm3} range={limits} />
                  <p className="mt-1 flex flex-wrap justify-between gap-x-3 text-xs">
                    <span className="text-text-dim">Volume range</span>
                    <span className="ml-auto font-mono text-text-secondary">
                      {formatVolumeRange(limits[0], limits[1], mm3)}
                    </span>
                  </p>
                </>
              )}
            </li>
          );
        })}
      </ul>
      {range ? (
        <>
          <p className="mt-4 text-xs leading-relaxed text-text-secondary">{range.statement}</p>
          <p className="mt-1.5 text-[11px] leading-relaxed text-text-dim">{range.caveat}</p>
        </>
      ) : (
        <p className="mt-4 text-xs leading-relaxed text-text-secondary">{reason}</p>
      )}
    </div>
  );
}
