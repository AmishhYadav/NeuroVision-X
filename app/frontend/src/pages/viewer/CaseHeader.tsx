import { ArrowUpRight, FileText, PanelLeft } from "lucide-react";

/** `unknown`: the case failed to load, so nothing can be said about its report. */
export type ReportState = "loading" | "available" | "none" | "unknown";

interface CaseHeaderProps {
  /** The selected case id, or null when nothing is selected yet. */
  caseId: string | null;
  /** "test split" / "val split", from the evaluation directory in use; null until /health answers. */
  split: string | null;
  /** The rail is not shown inline: this opens it as a sheet. */
  onOpenCases: (() => void) | null;
  report: ReportState;
  onOpenReport: () => void;
  /** 0..100 while the case is still arriving, else null. */
  loadingPercent: number | null;
}

const GHOST =
  "inline-flex min-h-9 touch-manipulation items-center gap-2 rounded-lg px-3 text-[13px] font-medium text-text-secondary transition-colors hover:bg-surface-raised hover:text-text-primary pointer-coarse:min-h-touch";

/**
 * The viewer's slim top bar: which case this is and which split it came from,
 * and the one primary action, opening the plain-language report. A case with
 * no report says so in words instead of a dead button.
 */
export function CaseHeader({ caseId, split, onOpenCases, report, onOpenReport, loadingPercent }: CaseHeaderProps) {
  return (
    <header className="flex flex-wrap items-center gap-x-3 gap-y-2 border-b border-surface-seam bg-surface-page px-3 py-2.5 sm:px-4">
      {onOpenCases && (
        <button
          type="button"
          onClick={onOpenCases}
          className={`${GHOST} -ml-2 max-sm:min-w-9 max-sm:justify-center max-sm:px-0 pointer-coarse:min-w-touch`}
        >
          <PanelLeft size={15} aria-hidden="true" />
          <span className="max-sm:sr-only">Cases</span>
        </button>
      )}
      <h1 className="min-w-0 truncate font-mono text-[13px] font-normal tracking-normal text-text-primary">
        {caseId ?? <span className="font-sans text-text-secondary">No case selected</span>}
      </h1>
      {/* Informational chips are hidden on a phone, as in the app shell, to leave room for the action. */}
      {split && <span className="chip max-sm:hidden">{split}</span>}
      {loadingPercent !== null && (
        <span role="status" className="text-xs text-text-dim">
          Loading <span className="font-mono tabular">{loadingPercent}%</span>
        </span>
      )}

      <div className="ml-auto flex items-center gap-3">
        {report === "none" && <span className="text-[13px] text-text-dim">No report for this case.</span>}
        {caseId && (report === "loading" || report === "available") && (
          <button
            type="button"
            disabled={report !== "available"}
            onClick={onOpenReport}
            title={report === "available" ? "Open the plain-language report for this case" : undefined}
            className="btn-primary min-h-9 touch-manipulation !px-3.5 !py-1.5 text-[13px] pointer-coarse:min-h-touch"
          >
            <FileText size={14} aria-hidden="true" />
            Open report
            <ArrowUpRight size={13} aria-hidden="true" />
          </button>
        )}
      </div>
    </header>
  );
}
