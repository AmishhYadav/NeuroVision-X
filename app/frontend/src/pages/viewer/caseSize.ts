import type { CaseSummary } from "../../api";
import { barFraction, maxOf } from "./metrics";

/**
 * How long each rail card's size bar is: its ground-truth whole-tumour volume
 * as a share of the largest case on the rail. Linear, so a 2.8 mL tumour next
 * to a 236 mL one is a sliver, which is the honest picture. A case with no
 * volume gets no bar.
 */
export function sizeFractions(cases: CaseSummary[]): Map<string, number | null> {
  const max = maxOf(cases.map((c) => c.wt_volume_ml));
  return new Map(cases.map((c) => [c.case_id, barFraction(c.wt_volume_ml, max)]));
}
