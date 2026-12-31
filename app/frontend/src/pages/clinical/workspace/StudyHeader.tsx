import { ArrowLeft, Download, FileText, ListChecks, Trash2 } from "lucide-react";
import { useState } from "react";
import { CompareControl } from "./CompareControl";
import { verdictCopy } from "./verdict";
import { VerdictPill } from "./VerdictPill";
import type { ClinicalJob, GateDecisionValue } from "../../../api";
import { isSecondModel, onlyStandingNotice } from "../../../lib/afterTreatment";
import { canDeleteStudy } from "../../../lib/deleteStudy";
import { DeleteConfirm } from "../DeleteConfirm";
import { StudyName } from "../StudyName";

interface StudyHeaderProps {
  job: ClinicalJob;
  /** The open study was deleted: leave it. */
  onDeleted: () => void;
  decision: GateDecisionValue | null;
  onBack: () => void;
  onOpenDetails: () => void;
  onExport: () => void;
  exporting: boolean;
  exportError: string | null;
  /** Set when the export will lack its DICOM segmentation: the id of the note that says why. */
  exportNoteId?: string;
  onOpenReport: () => void;
  /** False when the server says no report exists for this job. */
  reportAvailable: boolean;
}

const GHOST =
  "inline-flex min-h-9 touch-manipulation items-center gap-2 rounded-lg px-3 text-[13px] font-medium text-text-secondary transition-colors hover:bg-surface-raised hover:text-text-primary pointer-coarse:min-h-touch";

/**
 * The study's slim top bar: whose scan is this (back link, patient ID, scan
 * date, short code), what did the gate decide and what does that mean (pill +
 * one sentence), and what you can do next - one primary (open the report),
 * Export, the pipeline detail drawer, Compare (only when this patient has another
 * finished study) and, quietest, delete.
 */
export function StudyHeader(props: StudyHeaderProps) {
  const { job, decision, onBack, onOpenDetails, onExport, exporting, exportError, onOpenReport, reportAvailable } =
    props;
  const { exportNoteId } = props;
  const [confirmingDelete, setConfirmingDelete] = useState(false);
  const standingOnly = isSecondModel(job.segmentation_model) && onlyStandingNotice(job.gatekeeper_decision?.verdicts);
  const verdict = verdictCopy(decision, standingOnly);

  return (
    // The header is sticky: with the confirmation open on a short screen it scrolls itself, so no button is stranded.
    <header
      className={`flex flex-wrap items-center gap-x-3 gap-y-2 border-b border-surface-seam bg-surface-page px-3 py-2.5 sm:px-4 ${
        confirmingDelete ? "max-h-[70dvh] overflow-y-auto overscroll-contain" : ""
      }`}
    >
      <button type="button" onClick={onBack} className={`${GHOST} -ml-2`}>
        <ArrowLeft size={15} aria-hidden="true" />
        All studies
      </button>
      <div className="flex min-w-0 flex-1 basis-52 flex-col xl:max-w-64 xl:flex-none xl:basis-auto">
        <StudyName job={job} className="text-[13px] leading-snug text-text-primary" />
        <span className="font-mono text-xs text-text-dim" title={`Study ${job.job_id}`}>
          {job.job_id.slice(0, 8)}
        </span>
      </div>

      <div className="order-last flex min-w-0 basis-full flex-wrap items-center gap-x-3 gap-y-1 xl:order-none xl:flex-1 xl:basis-0">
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

      <div className="ml-auto flex flex-wrap items-center justify-end gap-1.5">
        {exportError && (
          <span role="alert" className="mr-1 max-w-48 truncate text-xs text-gate-caution" title={exportError}>
            {exportError}
          </span>
        )}
        <button type="button" onClick={onOpenDetails} className={GHOST}>
          <ListChecks size={15} aria-hidden="true" className="max-sm:hidden" />
          Pipeline &amp; QC
        </button>
        <CompareControl job={job} className={GHOST} />
        <button
          type="button"
          data-testid="clinical-export"
          disabled={exporting}
          onClick={onExport}
          aria-describedby={exportNoteId}
          title={`Download report.json, report.md, ${exportNoteId ? "" : "DICOM-SEG "}and a twin snapshot as one zip`}
          className="btn-secondary min-h-9 touch-manipulation !px-3 !py-1.5 text-[13px] pointer-coarse:min-h-touch"
        >
          <Download size={14} aria-hidden="true" className="max-sm:hidden" />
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
          <FileText size={14} aria-hidden="true" className="max-sm:hidden" />
          Open report
        </button>
        {canDeleteStudy(job) && (
          <button
            type="button"
            aria-expanded={confirmingDelete}
            disabled={exporting}
            onClick={() => setConfirmingDelete((open) => !open)}
            title="Delete study"
            className={`${GHOST} min-w-9 justify-center pointer-coarse:min-w-touch`}
          >
            <Trash2 size={15} aria-hidden="true" />
            <span className="sr-only">Delete study</span>
          </button>
        )}
      </div>

      {confirmingDelete && (
        <div className="order-last basis-full">
          <DeleteConfirm job={job} onCancel={() => setConfirmingDelete(false)} onDeleted={props.onDeleted} />
        </div>
      )}
    </header>
  );
}
