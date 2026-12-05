import { PanelLeftClose } from "lucide-react";
import { motion } from "motion/react";
import { useMemo } from "react";
import type { CaseSummary } from "../../api";
import { prefetchCase } from "../../hooks/useCaseData";
import { GrowIn, tween, useReduce } from "../../components/workspace/motionKit";
import { sizeFractions } from "./caseSize";
import { fmt } from "./metrics";

interface CaseRailProps {
  cases: CaseSummary[];
  selectedCaseId: string | null;
  onSelect: (caseId: string) => void;
  /** Server-reported size of the full test set (showcase response only). */
  total?: number;
  /** The server's own description of how `cases` were chosen, shown verbatim. */
  selection?: string;
  /** A case opened by deep link that is not among `cases`; shown as an extra "linked" card. */
  linkedCase: CaseSummary | null;
  /** The case list is still being fetched: show card-shaped placeholders instead of "No cases". */
  loading: boolean;
  /** Inside the Cases sheet the sheet supplies the title and the close button; the rail drops its own header. */
  embedded?: boolean;
  /** Present only when the rail is a collapsible column. */
  onCollapse?: () => void;
}

const SKELETON_COUNT = 5;

/**
 * The case rail: one card per showcase case. Each card says which case it is
 * (id), how big the ground-truth tumour is (a bar scaled to the largest case,
 * and the volume in mL) and how well the model did (mean Dice). The selected
 * card's highlight is one shared element that slides between cards. Hovering
 * or focusing a card warms the case cache, so choosing it is usually instant.
 */
export function CaseRail({
  cases,
  selectedCaseId,
  onSelect,
  total,
  selection,
  linkedCase,
  loading,
  embedded = false,
  onCollapse,
}: CaseRailProps) {
  const reduce = useReduce();
  const listed = useMemo(() => (linkedCase ? [...cases, linkedCase] : cases), [cases, linkedCase]);
  const sizes = useMemo(() => sizeFractions(listed), [listed]);

  return (
    <div className="flex h-full min-h-0 flex-col">
      {!embedded && (
        <div className="flex shrink-0 items-center gap-2 px-3 pt-3 pb-1">
          <h2 className="text-[13px] font-medium text-text-primary">Cases</h2>
          {onCollapse && (
            <button
              type="button"
              onClick={onCollapse}
              aria-label="Hide cases"
              title="Hide cases"
              className="ml-auto inline-flex h-9 w-9 touch-manipulation items-center justify-center rounded-lg text-text-secondary transition-colors hover:bg-surface-raised hover:text-text-primary pointer-coarse:h-touch pointer-coarse:w-touch"
            >
              <PanelLeftClose size={15} aria-hidden="true" />
            </button>
          )}
        </div>
      )}
      <p className={`shrink-0 px-3 pb-2 text-xs text-text-dim ${embedded ? "pt-1" : ""}`}>
        Bar: ground-truth tumour size. Number: mean Dice.
      </p>

      <ul className="flex min-h-0 flex-1 flex-col gap-1 overflow-y-auto overscroll-contain px-2 pb-2">
        {loading &&
          Array.from({ length: SKELETON_COUNT }, (_, i) => (
            <li
              key={i}
              aria-hidden="true"
              className="flex min-h-[3.75rem] flex-col justify-center gap-2.5 rounded-lg px-3"
            >
              <span className="h-3 w-3/4 animate-pulse rounded bg-surface-raised motion-reduce:animate-none" />
              <span className="h-1 w-full animate-pulse rounded-full bg-surface-raised motion-reduce:animate-none" />
            </li>
          ))}
        {!loading &&
          listed.map((c, index) => {
            const active = c.case_id === selectedCaseId;
            const linked = c === linkedCase;
            const fraction = sizes.get(c.case_id) ?? null;
            const volume = c.wt_volume_ml === undefined ? "—" : `${c.wt_volume_ml.toFixed(1)} mL`;
            const dice = fmt(c.dice_mean, 2);
            return (
              <li key={c.case_id}>
                <button
                  type="button"
                  onClick={() => onSelect(c.case_id)}
                  onPointerEnter={(e) => {
                    if (e.pointerType === "mouse") void prefetchCase(c.case_id);
                  }}
                  onFocus={() => void prefetchCase(c.case_id)}
                  aria-current={active ? "true" : undefined}
                  aria-label={`${c.case_id}${linked ? " (linked)" : ""}, ground-truth tumour ${volume}, mean Dice ${dice}`}
                  className="group relative flex min-h-[3.75rem] w-full touch-manipulation flex-col justify-center gap-2 rounded-lg px-3 py-2 text-left transition-colors hover:bg-surface-raised/60 pointer-coarse:min-h-16"
                >
                  {active && (
                    <motion.span
                      layoutId="case-highlight"
                      aria-hidden="true"
                      className="absolute inset-0 rounded-lg bg-surface-raised ring-1 ring-brand-primary/40"
                      transition={tween(reduce, 0.28)}
                    />
                  )}
                  <span className="relative flex items-baseline gap-2">
                    <span className="min-w-0 flex-1 truncate font-mono text-[13px] text-text-primary">
                      {c.case_id}
                      {linked && <span className="ml-1.5 font-sans text-xs text-text-dim">(linked)</span>}
                    </span>
                    <span className="shrink-0 font-mono text-[13px] text-text-primary tabular">{dice}</span>
                  </span>
                  <span className="relative flex items-center gap-2">
                    <span aria-hidden="true" className="relative h-1 min-w-0 flex-1 rounded-full bg-surface-seam">
                      {fraction !== null && (
                        <GrowIn
                          delay={index * 0.05}
                          className={`h-full rounded-full ${active ? "bg-brand-primary" : "bg-text-dim"}`}
                          style={{ width: `${fraction * 100}%`, minWidth: "0.25rem" }}
                        />
                      )}
                    </span>
                    <span className="w-[4.5rem] shrink-0 text-right font-mono text-xs text-text-secondary tabular">
                      {volume}
                    </span>
                  </span>
                </button>
              </li>
            );
          })}
        {!loading && cases.length === 0 && (
          <li className="px-3 py-2 text-[13px] text-text-secondary">No cases available.</li>
        )}
      </ul>

      {total !== undefined && selection !== undefined && !loading && (
        <p className="shrink-0 border-t border-surface-seam px-3 py-2.5 text-xs leading-snug text-text-dim">
          {`Showing ${cases.length} of ${total} test cases, chosen by ${selection}.`}
        </p>
      )}
    </div>
  );
}
