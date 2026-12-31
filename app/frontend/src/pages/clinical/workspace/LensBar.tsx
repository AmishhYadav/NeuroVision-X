import { AnimatePresence, motion } from "motion/react";
import type { ReactNode } from "react";
import type { ConformalMeta } from "../../../api";
import {
  REGION_LABEL,
  lensCopy,
  lensDisabledReason,
  lensHasRegions,
  lensesFor,
  regionAvailable,
  type Lens,
  type LensAvailability,
  type Region,
} from "./lens";
import { tween, useReduce } from "../../../components/workspace/motionKit";
import { Segmented } from "../../../components/workspace/Segmented";

interface LensBarProps {
  lens: Lens;
  onLens: (lens: Lens) => void;
  region: Region;
  onRegion: (region: Region) => void;
  availability: LensAvailability;
  /** Operating point of the active band buffer, for the error-bound wording. */
  conformal: ConformalMeta | null;
  /** The job's `segmentation_model`; decides which lenses exist and how they are described. */
  model?: string;
  /** Right-aligned controls (layout toggle, Display). */
  trailing: ReactNode;
}

const REGIONS: Region[] = ["WT", "TC"];

/**
 * The lens switcher and its explainer. Four lenses instead of six heat
 * buttons; the two that exist per region get a Whole tumour / Tumour core
 * choice that fades in beside them. Under the control, one or two sentences
 * say what the picture shows and what it does not, and cross-fade when the
 * lens changes. The explainer's box keeps a fixed height so the stage below
 * does not jump as the text changes.
 */
export function LensBar({ lens, onLens, region, onRegion, availability, conformal, model, trailing }: LensBarProps) {
  const reduce = useReduce();
  const copy = lensCopy(lens, conformal, model);
  const showRegions = lensHasRegions(lens);

  return (
    <section aria-label="Lens" className="flex flex-col gap-2">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-2">
        <Segmented
          label="Lens"
          layoutId="lens-pill"
          value={lens}
          onChange={onLens}
          options={lensesFor(model).map((l) => {
            const reason = lensDisabledReason(l.value, availability);
            return {
              value: l.value,
              label: l.label,
              disabled: reason !== null,
              title: reason ?? undefined,
              testId: `clinical-lens-${l.value}`,
            };
          })}
        />
        <AnimatePresence initial={false}>
          {showRegions && (
            <motion.div
              key="regions"
              initial={reduce ? false : { opacity: 0, x: -6 }}
              animate={{ opacity: 1, x: 0 }}
              exit={{ opacity: 0 }}
              transition={tween(reduce, 0.2)}
            >
              <Segmented
                label="Region"
                size="sm"
                layoutId="region-pill"
                value={region}
                onChange={onRegion}
                options={REGIONS.map((r) => ({
                  value: r,
                  label: REGION_LABEL[r],
                  disabled: !regionAvailable(lens, r, availability),
                  title: !regionAvailable(lens, r, availability)
                    ? `Not available for ${REGION_LABEL[r].toLowerCase()} in this study.`
                    : r === "WT"
                      ? "WT: all tumour classes together"
                      : "TC: necrotic core plus enhancing tumour",
                }))}
              />
            </motion.div>
          )}
        </AnimatePresence>
        <div className="ml-auto flex items-center gap-2">{trailing}</div>
      </div>

      <div className="min-h-[3.5rem]" aria-live="polite">
        <AnimatePresence mode="wait" initial={false}>
          <motion.p
            key={`${lens}-${conformal?.side ?? "none"}`}
            className="max-w-3xl text-[13px] leading-relaxed text-text-secondary"
            initial={{ opacity: 0, y: reduce ? 0 : 4 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0 }}
            transition={tween(reduce, 0.18)}
          >
            <span className="text-text-primary">{copy.lead}</span>
            {copy.caveat && <> {copy.caveat}</>}
          </motion.p>
        </AnimatePresence>
      </div>
    </section>
  );
}
