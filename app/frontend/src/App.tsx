import { useEffect, useMemo, useState, type ReactNode } from "react";
import { Brain, PanelLeftOpen } from "lucide-react";
import {
  ApiUnreachableError,
  getCases,
  getHealth,
  type CaseSummary,
  type HealthResponse,
} from "./api";
import { dataForSelection } from "./lib/caseConsistency";
import { navigateTo } from "./lib/navigate";
import { splitLabel } from "./lib/splitLabel";
import { prefetchCase, useCaseData } from "./hooks/useCaseData";
import { AppShell } from "./components/AppShell";
import { Entrance } from "./components/workspace/motionKit";
import { Sheet } from "./components/workspace/Sheet";
import { useMinWidth } from "./components/workspace/useMinWidth";
import { CaseHeader, type ReportState } from "./pages/viewer/CaseHeader";
import { CaseRail } from "./pages/viewer/CaseRail";
import { CaseWorkspace } from "./pages/viewer/CaseWorkspace";
import { loadProgress } from "./pages/viewer/loadProgress";
import { EMPTY_SHOWN } from "./pages/viewer/shownCase";

// The author asked for five cases with distinct tumour sizes; the server picks
// them (evenly spaced ranks by ground-truth whole-tumour volume).
const SHOWCASE_CASE_COUNT = 5;

type BootState = "loading" | "ready" | "unreachable" | "error";

/** A full-area message for the two ways the API can be unusable at start-up. */
function BootMessage({ children }: { children: ReactNode }) {
  return (
    <div className="flex h-full items-center justify-center bg-surface-page px-6 text-center">
      <div className="max-w-md">
        <p className="mb-2 text-sm text-text-dim">NeuroVision-X</p>
        {children}
      </div>
    </div>
  );
}

/**
 * The research case viewer at /app: a rail of five showcase cases, and for
 * the selected one a workspace where the model's prediction is read against
 * the ground truth. This component owns boot (health + case list), which case
 * is selected, the idle prefetch and the stale-case guard; the workspace
 * itself is `pages/viewer/CaseWorkspace`.
 */
export default function App() {
  const [bootState, setBootState] = useState<BootState>("loading");
  const [bootError, setBootError] = useState<string | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [cases, setCases] = useState<CaseSummary[]>([]);
  const [casesTotal, setCasesTotal] = useState<number | undefined>(undefined);
  const [casesSelection, setCasesSelection] = useState<string | undefined>(undefined);
  // Initialised from the URL so a link like /app?case=BraTS2021_00123 (e.g.
  // the report page's "back to viewer" link) reopens on that case rather
  // than the empty "pick a case" state.
  const [selectedCaseId, setSelectedCaseId] = useState<string | null>(
    () => new URLSearchParams(window.location.search).get("case"),
  );
  const [railSheetOpen, setRailSheetOpen] = useState(false);
  const [railCollapsed, setRailCollapsed] = useState(false);
  const [reloadToken, setReloadToken] = useState(0);

  // Rail, stage and inspector fit side by side from 1280 px; below that the
  // rail becomes a sheet opened from the header.
  const railInline = useMinWidth(1280);
  const caseData = useCaseData(selectedCaseId, reloadToken);
  // useCaseData keeps the PREVIOUS case's data while the next one loads. Only
  // data that is literally the selected case's may be drawn or labelled with
  // its id; `shown` is the hook state when it matches, else empty.
  const { matches, stale } = dataForSelection(selectedCaseId, caseData);
  const shown = matches ? caseData : EMPTY_SHOWN;

  // Bootstrap: health + case list.
  useEffect(() => {
    const controller = new AbortController();
    let cancelled = false;
    (async () => {
      try {
        const [healthRes, casesRes] = await Promise.all([
          getHealth(controller.signal),
          getCases(controller.signal, SHOWCASE_CASE_COUNT),
        ]);
        if (cancelled) return;
        setHealth(healthRes);
        setCases(casesRes.cases);
        setCasesTotal(casesRes.total);
        setCasesSelection(casesRes.selection);
        setBootState("ready");
      } catch (err) {
        if (cancelled) return;
        if (err instanceof DOMException && err.name === "AbortError") return;
        if (err instanceof ApiUnreachableError) {
          setBootState("unreachable");
        } else {
          setBootError(err instanceof Error ? err.message : "Failed to load.");
          setBootState("error");
        }
      }
    })();
    return () => {
      cancelled = true;
      controller.abort();
    };
  }, []);

  // After the selected case has finished loading, warm the cache with the
  // other showcase cases, one at a time, whenever the browser is idle. Memory
  // budget: 5 cases x ~26 MB ~= 130 MB (see useCaseData's cache). Stops on
  // unmount; a prefetch already on the wire is left to finish (it only fills
  // the cache, never React state).
  const selectedLoaded = selectedCaseId !== null && !caseData.loading && matches;
  useEffect(() => {
    if (!selectedLoaded || cases.length === 0) return;
    let stopped = false;
    let handle: number | undefined;
    const usingIdle = typeof window.requestIdleCallback === "function";
    const schedule = (fn: () => void) => {
      handle = usingIdle ? window.requestIdleCallback(fn) : window.setTimeout(fn, 200);
    };
    const queue = cases.map((c) => c.case_id).filter((id) => id !== selectedCaseId);
    const next = () => {
      if (stopped) return;
      const id = queue.shift();
      if (id === undefined) return;
      prefetchCase(id).then(() => {
        if (!stopped) schedule(next);
      });
    };
    schedule(next);
    return () => {
      stopped = true;
      if (handle !== undefined) {
        if (usingIdle) window.cancelIdleCallback(handle);
        else window.clearTimeout(handle);
      }
    };
  }, [selectedLoaded, selectedCaseId, cases]);

  // A case opened by deep link that the showcase does not include: still
  // load it (fetch is by id) and list it as an extra "linked" card.
  const linkedCase: CaseSummary | null = useMemo(() => {
    if (!selectedCaseId || cases.length === 0) return null;
    if (cases.some((c) => c.case_id === selectedCaseId)) return null;
    const d = caseData.detail;
    const same = d !== null && d.meta.case_id === selectedCaseId;
    return {
      case_id: selectedCaseId,
      dice_mean: same ? (d.metrics?.dice_mean ?? null) : null,
      dice: null,
      has_label: same ? d.meta.has_label : false,
      has_logits: same ? d.meta.has_logits : false,
      has_report: same ? d.has_report : false,
      wt_volume_ml: same ? d.regions.label?.WT.ml : undefined,
    };
  }, [selectedCaseId, cases, caseData.detail]);

  // Keep the URL in sync with the selected case so it is bookmarkable and so
  // the report page (a separate route, not a panel) can link back to this
  // exact case via /app?case=<id>. replaceState, not pushState: browsing
  // cases is one continuous session, not a sequence of back-button stops.
  useEffect(() => {
    const next = selectedCaseId ? `/app?case=${encodeURIComponent(selectedCaseId)}` : "/app";
    window.history.replaceState({}, "", next);
  }, [selectedCaseId]);

  if (bootState === "unreachable") {
    return (
      <BootMessage>
        <p className="text-sm text-text-primary">
          No response from the API. Start it with{" "}
          <code className="font-mono text-text-secondary">uvicorn app.backend.main:app --reload</code>.
        </p>
      </BootMessage>
    );
  }

  if (bootState === "error") {
    return (
      <BootMessage>
        <p className="mb-2 text-sm text-text-primary">The API responded, but not with what the viewer expected.</p>
        <p className="text-xs text-text-secondary">{bootError}</p>
        <p className="mt-3 text-xs text-text-dim">
          Check the paths the server resolved at <code className="font-mono">/api/health</code>.
        </p>
      </BootMessage>
    );
  }

  // Data is still arriving, or what is in memory is another case's.
  const loading = selectedCaseId !== null && !caseData.error && (caseData.loading || stale);
  const report: ReportState = caseData.error
    ? "unknown"
    : shown.detail === null
      ? "loading"
      : shown.detail.has_report
        ? "available"
        : "none";

  function select(id: string) {
    setSelectedCaseId(id);
    setRailSheetOpen(false);
  }

  const rail = (embedded: boolean) => (
    <CaseRail
      cases={cases}
      total={casesTotal}
      selection={casesSelection}
      linkedCase={linkedCase}
      selectedCaseId={selectedCaseId}
      onSelect={select}
      loading={bootState === "loading"}
      embedded={embedded}
      onCollapse={embedded ? undefined : () => setRailCollapsed(true)}
    />
  );

  return (
    <AppShell fullHeight>
      <div className="flex h-full min-h-0 flex-row">
        {railInline &&
          (railCollapsed ? (
            <div className="flex w-12 shrink-0 flex-col items-center border-r border-surface-seam pt-3">
              <button
                type="button"
                onClick={() => setRailCollapsed(false)}
                aria-label="Show cases"
                title="Show cases"
                className="inline-flex h-9 w-9 touch-manipulation items-center justify-center rounded-lg text-text-secondary transition-colors hover:bg-surface-raised hover:text-text-primary"
              >
                <PanelLeftOpen size={15} aria-hidden="true" />
              </button>
            </div>
          ) : (
            <aside aria-label="Cases" className="w-64 shrink-0 border-r border-surface-seam">
              {rail(false)}
            </aside>
          ))}

        {/* Below xl the whole column scrolls (header sticky); from xl the
            stage and inspector fill the height and scroll on their own. */}
        <div className="flex min-w-0 flex-1 flex-col overflow-y-auto xl:overflow-hidden">
          <Entrance order={0} className="sticky top-0 z-30 shrink-0">
            <CaseHeader
              caseId={selectedCaseId}
              split={health ? splitLabel(health.eval_dir) : null}
              onOpenCases={railInline ? null : () => setRailSheetOpen(true)}
              report={report}
              loadingPercent={loading ? Math.round(loadProgress(shown) * 100) : null}
              onOpenReport={() =>
                matches && selectedCaseId && navigateTo(`/report/${encodeURIComponent(selectedCaseId)}`)
              }
            />
          </Entrance>

          {!selectedCaseId ? (
            <div className="flex flex-1 items-center justify-center p-6 text-center">
              <div className="max-w-sm">
                <Brain size={40} strokeWidth={1} className="mx-auto mb-4 text-text-dim" aria-hidden="true" />
                <p className="text-[15px] font-medium text-text-primary">Pick a case to begin.</p>
                <p className="mt-1.5 text-[13px] leading-relaxed text-text-secondary">
                  Each case shows the model's prediction against the ground truth, and where it was unsure.
                </p>
                {!railInline && (
                  <button type="button" onClick={() => setRailSheetOpen(true)} className="btn-secondary mt-4">
                    Choose a case
                  </button>
                )}
                {health && (
                  <p className="mt-5 font-mono text-xs break-all text-text-dim">
                    Evaluation directory: {health.eval_dir}
                  </p>
                )}
              </div>
            </div>
          ) : caseData.error ? (
            <div role="alert" className="flex flex-1 flex-col items-center justify-center gap-1.5 p-6 text-center">
              <p className="text-[15px] font-medium text-text-primary">
                Could not load <span className="font-mono text-[13px]">{selectedCaseId}</span>.
              </p>
              {/* The server's own message, kept as the detail so the cause is not hidden. */}
              <p className="max-w-md text-[13px] leading-relaxed text-text-secondary">{caseData.error}</p>
              <div className="mt-3 flex items-center gap-2">
                <button type="button" onClick={() => setReloadToken((n) => n + 1)} className="btn-secondary">
                  Try again
                </button>
                {!railInline && (
                  <button type="button" onClick={() => setRailSheetOpen(true)} className="btn-secondary">
                    Choose another case
                  </button>
                )}
              </div>
            </div>
          ) : (
            <CaseWorkspace
              data={shown}
              loading={loading}
              keysEnabled={!railSheetOpen}
            />
          )}
        </div>
      </div>

      {!railInline && (
        <Sheet side="left" open={railSheetOpen} onClose={() => setRailSheetOpen(false)} title="Cases">
          {rail(true)}
        </Sheet>
      )}
    </AppShell>
  );
}
