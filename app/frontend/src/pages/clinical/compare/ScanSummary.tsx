import { ArrowRight } from "lucide-react";
import type { ComparedStudy } from "../../../api";
import { treatmentWords } from "../../../lib/clinicalFormat";
import { formatScanDate } from "../../../lib/studyName";
import { BackLink } from "../../report/BackLink";
import { verdictCopy, type VerdictCopy } from "../workspace/verdict";
import { VerdictPill } from "../workspace/VerdictPill";

/** `verdictCopy` words only the outcomes that reach the workspace; a refusal is amber, never the fault colour. */
const REFUSED: VerdictCopy = { label: "REFUSE", sentence: "", tone: "caution" };

/** One of the two scans: its date, the gate's verdict, the upload answer and the way to the study. */
export function ScanSummary({ title, study }: { title: string; study: ComparedStudy }) {
  const date = formatScanDate(study.study_date);
  const code = study.job_id.slice(0, 8);
  const href = `/clinical?job=${encodeURIComponent(study.job_id)}`;
  return (
    <li className="flex min-w-0 flex-col items-start gap-2 py-4">
      <h2 className="text-sm">
        {title}, {date}
      </h2>
      <VerdictPill verdict={verdictCopy(study.decision) ?? REFUSED} />
      <p className="text-[13px] text-text-secondary">
        Earlier surgery or radiotherapy:{" "}
        <span className="text-text-primary">{treatmentWords(study.prior_treatment)}</span>
      </p>
      <p className="text-xs text-text-dim">
        Study <span className="font-mono">{code}</span>
      </p>
      <BackLink
        back={{ href, label: "Open study" }}
        className="-ml-2 inline-flex min-h-9 touch-manipulation items-center gap-1.5 rounded-lg px-2 text-[13px] font-medium text-text-secondary transition-colors hover:bg-surface-raised hover:text-text-primary pointer-coarse:min-h-touch print:hidden"
      >
        Open the {title.toLowerCase()}
        <ArrowRight size={13} aria-hidden="true" />
      </BackLink>
    </li>
  );
}
