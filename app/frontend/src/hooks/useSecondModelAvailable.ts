import { useEffect, useState } from "react";
import { getHealth } from "../api";

/**
 * Whether the server has the second model for scans after treatment switched
 * on. Asked only when `ask` is true (the uploader answered "Yes"), so no other
 * upload makes an extra request. Loading, a failed request and an older server
 * all read as false: the page then says what it has always said.
 */
export function useSecondModelAvailable(ask: boolean): boolean {
  const [available, setAvailable] = useState(false);
  useEffect(() => {
    if (!ask) return;
    const controller = new AbortController();
    getHealth(controller.signal)
      .then((health) => {
        if (!controller.signal.aborted) setAvailable(health.after_treatment_available === true);
      })
      .catch(() => {
        if (!controller.signal.aborted) setAvailable(false);
      });
    return () => controller.abort();
  }, [ask]);
  return ask && available;
}
