import { ArrowLeft } from "lucide-react";
import type { ReactNode } from "react";
import { GHOST_BUTTON } from "./ui";

/** The slim row above a job screen: back to the list, the short id, and an optional state mark. */
export function IntakeNav({ jobId, onBack, children }: { jobId: string; onBack: () => void; children?: ReactNode }) {
  return (
    <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
      <button type="button" onClick={onBack} className={`${GHOST_BUTTON} -ml-3`}>
        <ArrowLeft size={15} aria-hidden="true" />
        All studies
      </button>
      <span className="font-mono text-[13px] text-text-dim" title={`Study ${jobId}`}>
        {jobId.slice(0, 8)}
      </span>
      {children}
    </div>
  );
}
