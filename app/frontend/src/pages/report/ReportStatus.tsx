// The report page's loading skeleton and its non-loaded states (not found,
// API down, bad file). Text only: the 3D stage is not part of these.
import { ArrowLeft } from "lucide-react";
import { splitCode } from "../../lib/reportLayout";
import { reportStatusCopy, type ReportSourceKind } from "../../lib/reportStatus";
import { BackLink, type BackTarget } from "./BackLink";

export type LoadStatus = "loading" | "loaded" | "not_found" | "server_error" | "unreachable" | "invalid";

/** Renders `code` spans in a status message as <code>. */
function WithCode({ text }: { text: string }) {
  return (
    <>
      {splitCode(text).map((part, i) =>
        i % 2 === 1 ? (
          <code key={i} className="rounded bg-surface-raised px-1.5 py-0.5 font-mono text-[0.9em] text-text-primary">
            {part}
          </code>
        ) : (
          <span key={i}>{part}</span>
        ),
      )}
    </>
  );
}

function Skeleton() {
  const bar = "animate-pulse rounded bg-surface-raised";
  return (
    <div className="mx-auto max-w-[47rem]" aria-hidden="true">
      <div className={`${bar} h-3 w-28`} />
      <div className={`${bar} mt-3 h-8 w-72`} />
      <div className="mt-6 grid grid-cols-2 gap-6 sm:grid-cols-4">
        {[0, 1, 2, 3].map((i) => (
          <div key={i}>
            <div className={`${bar} h-2.5 w-16`} />
            <div className={`${bar} mt-2 h-4 w-24`} />
          </div>
        ))}
      </div>
      <div className={`${bar} mt-8 h-14 w-full`} />
      <div className="mt-10 border-t border-surface-seam pt-10">
        <div className={`${bar} h-5 w-40`} />
        <div className={`${bar} mt-4 h-5 w-full`} />
        <div className={`${bar} mt-2 h-5 w-4/5`} />
      </div>
    </div>
  );
}

export function StatusView({
  status,
  id,
  kind,
  message,
  back,
  onRetry,
}: {
  status: LoadStatus;
  id: string;
  kind: ReportSourceKind;
  message: string | null;
  back: BackTarget;
  /** Offered when trying again can help (the server could not be reached, or failed). */
  onRetry: () => void;
}) {
  if (status === "loading") {
    return (
      <div role="status" aria-live="polite">
        <p className="sr-only">Loading report for {id}…</p>
        <Skeleton />
      </div>
    );
  }
  if (status === "loaded") return null;
  const copy = reportStatusCopy(status, kind, message);
  const canRetry = status === "unreachable" || status === "server_error";
  return (
    <div className="mx-auto max-w-[36rem] py-12" role="alert">
      <p className="eyebrow">
        Structured report · <span className="font-mono break-all">{id}</span>
      </p>
      <h1 className="mt-2 font-heading text-2xl font-semibold text-text-primary">{copy.title}</h1>
      <p className="mt-3 leading-relaxed text-text-secondary">
        <WithCode text={copy.message} />
      </p>
      <div className="mt-6 flex flex-wrap gap-3">
        {canRetry && (
          <button type="button" onClick={onRetry} className="btn-primary touch-manipulation pointer-coarse:min-h-touch">
            Try again
          </button>
        )}
        <BackLink back={back} className="btn-secondary touch-manipulation pointer-coarse:min-h-touch">
          <ArrowLeft size={16} aria-hidden="true" />
          {back.label}
        </BackLink>
      </div>
    </div>
  );
}
