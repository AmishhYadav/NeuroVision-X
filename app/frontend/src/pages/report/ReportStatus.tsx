// The report page's loading skeleton and its non-loaded states (not found,
// API down, bad file). Text only: the 3D stage is not part of these.
import { ArrowLeft } from "lucide-react";
import { splitCode } from "../../lib/reportLayout";
import { BackLink, type BackTarget } from "./BackLink";

export type LoadStatus = "loading" | "loaded" | "not_found" | "server_error" | "unreachable" | "invalid";

/** The message for each non-loaded status. `loading` needs the case id; the rest fall back to the classified message, which is null only for `unreachable`. */
function statusMessage(status: LoadStatus, id: string, classifiedMessage: string | null): string {
  switch (status) {
    case "loading":
      return `Loading report for ${id}…`;
    case "not_found":
      return "No report has been generated for this case — run `scripts/report.py`.";
    case "unreachable":
      return "No response from the API. Start it with `uvicorn app.backend.main:app --reload`.";
    default:
      return classifiedMessage ?? "Failed to load report.";
  }
}

const STATUS_TITLE: Record<Exclude<LoadStatus, "loading" | "loaded">, string> = {
  not_found: "No report for this case yet",
  unreachable: "Can't reach the API",
  server_error: "The report couldn't be loaded",
  invalid: "The report couldn't be read",
};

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
  message,
  back,
}: {
  status: LoadStatus;
  id: string;
  message: string | null;
  back: BackTarget;
}) {
  if (status === "loading") {
    return (
      <div role="status" aria-live="polite">
        <p className="sr-only">{statusMessage(status, id, message)}</p>
        <Skeleton />
      </div>
    );
  }
  if (status === "loaded") return null;
  return (
    <div className="mx-auto max-w-[36rem] py-12" role="alert">
      <p className="eyebrow">
        Structured report · <span className="font-mono">{id}</span>
      </p>
      <h1 className="mt-2 font-heading text-2xl font-semibold text-text-primary">{STATUS_TITLE[status]}</h1>
      <p className="mt-3 leading-relaxed text-text-secondary">
        <WithCode text={statusMessage(status, id, message)} />
      </p>
      <BackLink back={back} className="btn-secondary mt-6">
        <ArrowLeft size={16} aria-hidden="true" />
        {back.label}
      </BackLink>
    </div>
  );
}
