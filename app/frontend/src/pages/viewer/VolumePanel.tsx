import type { CaseRegions, RegionStats } from "../../api";
import { BarRowsSkeleton } from "./BarRow";
import { GrowIn } from "../../components/workspace/motionKit";
import { REGION_NAME, REGION_ORDER, barFraction, fmt, maxOf } from "./metrics";

interface VolumePanelProps {
  regions: CaseRegions | null;
  loading: boolean;
}

function PairRow({
  label,
  ml,
  scale,
  fill,
  delay,
}: {
  label: string;
  ml: number | undefined;
  scale: number;
  fill: string;
  delay: number;
}) {
  const fraction = barFraction(ml, scale);
  return (
    <div className="grid grid-cols-[4.75rem_minmax(0,1fr)_4.5rem] items-center gap-3">
      <span className="text-xs text-text-dim">{label}</span>
      <div aria-hidden="true" className="h-1.5 rounded-full bg-surface-seam">
        {fraction !== null && (
          <GrowIn
            delay={delay}
            className={`h-full rounded-full ${fill}`}
            style={{ width: `${fraction * 100}%`, minWidth: fraction > 0 ? "0.25rem" : undefined }}
          />
        )}
      </div>
      <span className="text-right font-mono text-[13px] text-text-primary tabular">
        {ml === undefined ? "—" : `${fmt(ml, 1)} mL`}
      </span>
    </div>
  );
}

/**
 * Predicted against ground-truth volume, per region, as paired bars on one
 * shared scale. Dice says how well two masks overlap; it does not say whether
 * the model draws too much or too little, and a pair of bars does.
 */
export function VolumePanel({ regions, loading }: VolumePanelProps) {
  if (loading || !regions) {
    return (
      <div role="status" aria-label="Loading volumes">
        <BarRowsSkeleton />
      </div>
    );
  }
  const truth: RegionStats | null = regions.label;
  const scale = maxOf([
    ...REGION_ORDER.map((r) => regions.prediction[r]?.ml),
    ...REGION_ORDER.map((r) => truth?.[r]?.ml),
  ]);

  return (
    <div className="flex flex-col gap-5">
      <p className="text-xs leading-relaxed text-text-dim">
        Dice shows how well two masks overlap, not whether the model draws too much or too little. Each pair compares
        the two volumes; all bars share one scale.
      </p>
      <ul className="flex flex-col gap-5">
        {REGION_ORDER.map((region, i) => (
          <li key={region} className="flex flex-col gap-2">
            <p className="text-[13px] text-text-secondary">
              {REGION_NAME[region]}
              <span className="ml-1.5 font-mono text-xs text-text-dim">{region}</span>
            </p>
            <PairRow
              label="Prediction"
              ml={regions.prediction[region]?.ml}
              scale={scale}
              fill="bg-brand-primary"
              delay={0.1 + i * 0.1}
            />
            {truth && (
              <PairRow label="Truth" ml={truth[region]?.ml} scale={scale} fill="bg-text-dim" delay={0.17 + i * 0.1} />
            )}
          </li>
        ))}
      </ul>
      {!truth && (
        <p className="text-xs leading-relaxed text-text-dim">
          No ground-truth label for this case, so there is no truth volume to compare with.
        </p>
      )}
    </div>
  );
}
