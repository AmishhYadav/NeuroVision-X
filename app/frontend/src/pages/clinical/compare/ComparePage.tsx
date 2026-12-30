// Two studies of one patient side by side: has it changed, or is that the
// measurement error? Route: /clinical/compare/<jobA>/<jobB> (main.tsx). The
// server decides which scan is earlier and whether there is an error range;
// this page only shows it, and never says progression or response.
import { Printer } from "lucide-react";
import { useEffect, useState, type ReactNode } from "react";
import { getVisitChange, type VisitChange } from "../../../api";
import { AppShell } from "../../../components/AppShell";
import { parseComparePath } from "../../../lib/visitChange";
import { BackLink } from "../../report/BackLink";
import { SECONDARY_BUTTON } from "../intake/ui";
import { ComparisonSkeleton, ComparisonView } from "./ComparisonView";
import { PRINT_CSS } from "./printCss";

const LINK =
  "inline-flex min-h-9 touch-manipulation items-center gap-2 rounded-lg px-3 text-[13px] font-medium text-text-secondary transition-colors hover:bg-surface-raised hover:text-text-primary pointer-coarse:min-h-touch";

const studyHref = (jobId: string) => `/clinical?job=${encodeURIComponent(jobId)}`;

type State = { status: "loading" } | { status: "error"; message: string } | { status: "loaded"; change: VisitChange };

/** A heading, what happened, and the ways out. */
function Notice({ title, children, actions }: { title: string; children: ReactNode; actions: ReactNode }) {
  return (
    <div>
      <h1 className="text-xl">{title}</h1>
      <p className="mt-2 max-w-[65ch] text-sm leading-relaxed text-text-secondary">{children}</p>
      <div className="mt-5 flex flex-col items-start gap-2 print:hidden">{actions}</div>
    </div>
  );
}

function Loader({ first, second }: { first: string; second: string }) {
  const [state, setState] = useState<State>({ status: "loading" });
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    getVisitChange(first, second, controller.signal)
      .then((change) => setState({ status: "loaded", change }))
      .catch((err) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        setState({ status: "error", message: err instanceof Error ? err.message : "The comparison failed." });
      });
    return () => controller.abort();
  }, [first, second, attempt]);

  if (state.status === "loading") return <ComparisonSkeleton />;

  if (state.status === "error") {
    return (
      <div role="alert">
        <Notice
          title="These scans could not be compared"
          actions={
            <>
              <button
                type="button"
                className={SECONDARY_BUTTON}
                onClick={() => {
                  setState({ status: "loading" });
                  setAttempt((n) => n + 1);
                }}
              >
                Try again
              </button>
              <div className="-ml-3 flex flex-wrap">
                <BackLink back={{ href: studyHref(first), label: "First study" }} className={LINK}>
                  Open the first study
                </BackLink>
                <BackLink back={{ href: studyHref(second), label: "Second study" }} className={LINK}>
                  Open the second study
                </BackLink>
              </div>
            </>
          }
        >
          {state.message}
        </Notice>
      </div>
    );
  }

  return <ComparisonView change={state.change} />;
}

export function ComparePage({ path }: { path: string }) {
  const ids = parseComparePath(path);

  useEffect(() => {
    const previous = document.title;
    document.title = "Compare two scans";
    return () => {
      document.title = previous;
    };
  }, []);

  const back = ids
    ? { href: studyHref(ids.first), label: "Back to study" }
    : { href: "/clinical", label: "All studies" };

  let body: ReactNode;
  if (!ids) {
    body = (
      <Notice title="This link does not name two studies" actions={null}>
        Open a finished study and choose Compare.
      </Notice>
    );
  } else if (ids.first === ids.second) {
    body = (
      <Notice title="That is the same study twice" actions={null}>
        A comparison needs two different scans of one patient. Go back to the study and choose Compare.
      </Notice>
    );
  } else {
    body = <Loader first={ids.first} second={ids.second} />;
  }

  return (
    <AppShell>
      <style>{PRINT_CSS}</style>
      <div id="compare-doc" className="mx-auto w-full max-w-[64rem] px-4 py-5 sm:px-6 md:py-8">
        <div className="mb-6 flex items-center justify-between gap-4 print:hidden">
          <BackLink back={back} className={`${LINK} -ml-3`}>
            {back.label}
          </BackLink>
          <button type="button" onClick={() => window.print()} className={`${LINK} -mr-3`}>
            <Printer size={15} aria-hidden="true" />
            Print
          </button>
        </div>
        {body}
      </div>
    </AppShell>
  );
}
