import { TriangleAlert } from "lucide-react";
import { modelName } from "../../lib/afterTreatment";

/**
 * The standing notice on a study from the model for scans after treatment, at
 * the top of the Summary. The sentence is the server's own gate reason; this
 * only frames it and says which model drew the mask.
 */
export function AfterTreatmentNotice({ notice, model }: { notice: string | null; model: string }) {
  return (
    <section
      aria-label="Scan after treatment"
      data-testid="clinical-after-treatment"
      className="mb-4 rounded-lg border border-gate-caution/40 bg-surface-raised p-3"
    >
      <h3 className="flex items-center gap-2 text-sm font-semibold text-text-primary">
        <TriangleAlert size={15} className="shrink-0 text-gate-caution" aria-hidden="true" />
        Scan after treatment
      </h3>
      {notice && <p className="mt-1.5 text-[13px] leading-relaxed text-text-primary">{notice}</p>}
      <p className="mt-1.5 text-xs text-text-secondary">Model used: {modelName(model)}</p>
    </section>
  );
}
