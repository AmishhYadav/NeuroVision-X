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

/** Phone only: the group grows to fill its row and its options share the extra width in proportion. */
const PHONE_FILL = "max-sm:grow max-sm:[&>button]:flex-auto";

// Below sm the View labels drop their icons: with them, Lens and View no longer fit one row.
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
 *
 * On a phone (below sm) the row becomes two aligned rows instead of three
 * ragged ones: Compare with the Display button at its right, then Lens and
 * View side by side. Each group stretches to fill its row, so the left and
 * right edges line up. This is done with `order` and `grow` only, so the
 * DOM (and tab) order stays Compare, Lens, View, Display everywhere, and
 * from sm up nothing changes.
 */
export function CompareBar(props: CompareBarProps) {
  const { compare, onCompare, hasLabel, hasPrediction, lens, onLens, hasLogits, view, onView, opacity, onOpacity } =
    props;
  return (
    <div className="flex flex-wrap items-center gap-x-3 gap-y-2 max-sm:gap-x-2">
      <Segmented
        label="Compare"
        className={PHONE_FILL + " max-sm:order-1"}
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
        className={PHONE_FILL + " max-sm:order-3"}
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
      <div className="ml-auto flex items-center gap-2 max-sm:contents">
        <Segmented
          label="View"
          className={PHONE_FILL + " max-sm:order-4"}
          layoutId="view-pill"
          value={view}
          onChange={onView}
          options={[
            {
              value: "twin",
              label: withIcon(<Brain size={14} className="max-sm:hidden" aria-hidden="true" />, "3D twin"),
            },
            {
              value: "scan",
              label: withIcon(<Layers size={14} className="max-sm:hidden" aria-hidden="true" />, "Scan view"),
            },
          ]}
        />
        <div className="max-sm:order-2 max-sm:shrink-0">
          <DisplayPopover compact overlayOpacity={opacity} onOpacity={onOpacity} testId="viewer-display-toggle" />
        </div>
      </div>
    </div>
  );
}
