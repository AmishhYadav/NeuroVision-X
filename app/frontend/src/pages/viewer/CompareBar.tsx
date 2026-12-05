import { Brain, Layers } from "lucide-react";
import type { ReactNode } from "react";
import { DisplayPopover } from "../../components/workspace/DisplayPopover";
import { Segmented } from "../../components/workspace/Segmented";
import {
  COMPARE_OPTIONS,
  LENS_OPTIONS,
  compareDisabledReason,
  lensDisabledReason,
  type Compare,
  type Lens,
} from "./compare";

export type StageView = "twin" | "scan";

interface CompareBarProps {
  compare: Compare;
  onCompare: (c: Compare) => void;
  hasLabel: boolean;
  hasPrediction: boolean;
  lens: Lens;
  onLens: (l: Lens) => void;
  hasLogits: boolean;
  view: StageView;
  onView: (v: StageView) => void;
  opacity: number;
  onOpacity: (v: number) => void;
}

function withIcon(icon: ReactNode, text: string): ReactNode {
  return (
    <span className="inline-flex items-center gap-1.5">
      {icon}
      {text}
    </span>
  );
}

/**
 * The control row above the stage: Compare (which mask is drawn), Lens (the
 * model's uncertainty on top), and on the right the View switch (3D twin or
 * the three slices) and Display (mask opacity). Unavailable options stay
 * visible with the reason as a tooltip, as in the clinical workspace.
 */
export function CompareBar(props: CompareBarProps) {
  const { compare, onCompare, hasLabel, hasPrediction, lens, onLens, hasLogits, view, onView, opacity, onOpacity } =
    props;
  return (
    <div className="flex flex-wrap items-center gap-x-3 gap-y-2">
      <Segmented
        label="Compare"
        layoutId="compare-pill"
        value={compare}
        onChange={onCompare}
        options={COMPARE_OPTIONS.map((o) => {
          const reason = compareDisabledReason(o.value, hasLabel, hasPrediction);
          return { value: o.value, label: o.label, disabled: reason !== null, title: reason ?? undefined };
        })}
      />
      <Segmented
        label="Lens"
        layoutId="lens-pill"
        value={lens}
        onChange={onLens}
        options={LENS_OPTIONS.map((o) => {
          const reason = lensDisabledReason(o.value, hasLogits);
          return {
            value: o.value,
            label: o.label,
            disabled: reason !== null,
            title: reason ?? (o.value === "uncertainty" ? "Predictive entropy of the model's output" : undefined),
          };
        })}
      />
      <div className="ml-auto flex items-center gap-2">
        <Segmented
          label="View"
          layoutId="view-pill"
          value={view}
          onChange={onView}
          options={[
            { value: "twin", label: withIcon(<Brain size={14} aria-hidden="true" />, "3D twin") },
            { value: "scan", label: withIcon(<Layers size={14} aria-hidden="true" />, "Scan view") },
          ]}
        />
        <DisplayPopover compact overlayOpacity={opacity} onOpacity={onOpacity} testId="viewer-display-toggle" />
      </div>
    </div>
  );
}
