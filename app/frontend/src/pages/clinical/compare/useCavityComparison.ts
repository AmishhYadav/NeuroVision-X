import { useEffect, useState } from "react";
import { fetchClinicalReport, type VisitChange } from "../../../api";

/** What one compared study's report says that the comparison itself does not carry. */
export interface ComparedExtra {
  model: string | null;
  cavityMm3: number | null;
}

export interface CavityComparison {
  earlier: ComparedExtra;
  later: ComparedExtra;
}

/**
 * The cavity volume and model of both studies, read from their reports. Asked
 * only when at least one scan is recorded as after treatment, so comparing two
 * ordinary studies makes no extra request. Null until loaded, when neither
 * study has a cavity volume, and when a report cannot be read: the tumour
 * comparison stands without it.
 */
export function useCavityComparison(change: VisitChange): CavityComparison | null {
  const { job_id: earlier, prior_treatment: before } = change.earlier;
  const { job_id: later, prior_treatment: after } = change.later;
  const wanted = before === "yes" || after === "yes";
  const key = `${earlier}/${later}`;
  const [loaded, setLoaded] = useState<{ key: string; value: CavityComparison } | null>(null);

  useEffect(() => {
    if (!wanted) return;
    const controller = new AbortController();
    const read = async (jobId: string): Promise<ComparedExtra> => {
      const { clinical } = await fetchClinicalReport(jobId, controller.signal);
      return { model: clinical?.software.model ?? null, cavityMm3: clinical?.volumes.cavity_mm3 ?? null };
    };
    Promise.all([read(earlier), read(later)])
      .then(([a, b]) => {
        if (!controller.signal.aborted) setLoaded({ key, value: { earlier: a, later: b } });
      })
      .catch(() => {
        /* no cavity section; the comparison above is complete without it */
      });
    return () => controller.abort();
  }, [earlier, later, key, wanted]);

  const value = wanted && loaded?.key === key ? loaded.value : null;
  return value && (value.earlier.cavityMm3 !== null || value.later.cavityMm3 !== null) ? value : null;
}
