import { ArrowLeft, Download, FileText, ListChecks } from "lucide-react";
import { verdictCopy } from "./verdict";
import { VerdictPill } from "./VerdictPill";
import type { GateDecisionValue } from "../../../api";

interface StudyHeaderProps {
  jobId: string;
  decision: GateDecisionValue | null;
  onBack: () => void;
  onOpenDetails: () => void;
  onExport: () => void;
  exporting: boolean;
  exportError: string | null;
  onOpenReport: () => void;
  /** False when the server says no report exists for this job. */
  reportAvailable: boolean;
}

const GHOST =
  "inline-flex min-h-9 touch-manipulation items-center gap-2 rounded-lg px-3 text-[13px] font-medium text-text-secondary transition-colors hover:bg-surface-raised hover:text-text-primary pointer-coarse:min-h-touch";

/**
 * The study's slim top bar: where am I (back link, short id), what did the
 * gate decide and what does that mean (pill + one sentence), and the three
 * things you can do next - one primary (open the report), Export, and the
 * pipeline detail drawer.
 */
export function StudyHeader(props: StudyHeaderProps) {
  const { jobId, decision, onBack, onOpenDetails, onExport, exporting, exportError, onOpenReport, reportAvailable } =
    props;
  const verdict = verdictCopy(decision);

  return (
    <header className="flex flex-wrap items-center gap-x-3 gap-y-2 border-b border-surface-seam bg-surface-page px-3 py-2.5 sm:px-4">
      <button type="button" onClick={onBack} className={`${GHOST} -ml-2`}>
        <ArrowLeft size={15} aria-hidden="true" />
        All studies
      </button>
      <span className="font-mono text-[13px] text-text-dim" title={`Study ${jobId}`}>
        {jobId.slice(0, 8)}
      </span>

      <div className="order-last flex min-w-0 basis-full flex-wrap items-center gap-x-3 gap-y-1 xl:order-none xl:basis-auto xl:flex-1">
        {verdict ? (
          <>
            <VerdictPill verdict={verdict} />
            <p
              data-testid={verdict.tone === "caution" ? "clinical-caution-strip" : undefined}
              className="max-w-prose min-w-0 flex-1 basis-64 text-[13px] leading-snug text-text-secondary"
            >
              {verdict.sentence}
            </p>
          </>
        ) : (
          <p className="text-[13px] text-text-secondary">Study complete.</p>
        )}
      </div>

      <div className="ml-auto flex items-center gap-1.5">
        {exportError && (
          <span role="alert" className="mr-1 max-w-48 truncate text-xs text-gate-caution" title={exportError}>
            {exportError}
          </span>
        )}
        <button type="button" onClick={onOpenDetails} className={GHOST}>
          <ListChecks size={15} aria-hidden="true" />
          Pipeline &amp; QC
        </button>
        <button
          type="button"
          data-testid="clinical-export"
          disabled={exporting}
          onClick={onExport}
          title="Download report.json, report.md, DICOM-SEG and a twin snapshot as one zip"
          className="btn-secondary min-h-9 touch-manipulation !px-3 !py-1.5 text-[13px] pointer-coarse:min-h-touch"
        >
          <Download size={14} aria-hidden="true" />
          {exporting ? "Exporting…" : "Export"}
        </button>
        <button
          type="button"
          data-testid="clinical-report-toggle"
          disabled={!reportAvailable}
          onClick={onOpenReport}
          title={reportAvailable ? undefined : "No report was generated for this job."}
          className="btn-primary min-h-9 touch-manipulation !px-3.5 !py-1.5 text-[13px] pointer-coarse:min-h-touch"
        >
          <FileText size={14} aria-hidden="true" />
          Open report
        </button>
      </div>
    </header>
  );
}
