// The report as a scroll-linked reading of one case: the text on the left, the
// digital twin pinned on the right, and as the reader moves from one chapter
// (or one row of a table) to the next the brain turns, fades and lights up to
// show exactly what is being talked about.
//
// Wide screens: two columns, the stage sticky and full height. Phones: the
// stage sticks to the top (42% of the screen) and the chapters scroll under
// it. Print: the stage is gone and the document prints as a plain report.
//
// Who does what:
//  - lib/reportInterpretation.ts words every sentence and number (this page
//    only places and animates them);
//  - lib/reportShots.ts is the script: chapter / row -> camera, fades, caption;
//  - useReportDirector.ts reads the scroll position; useReportTwin.ts loads
//    the volumes, mask and atlas; TwinStage.tsx draws the one BrainTwinScene.
//
// Two routes land here (main.tsx): /report/<caseId> (a research test case) and
// /report/job/<jobId> (a clinical job). Same page, different source.
//
// Contract with e2e/smoke.mjs (section 10), keep it when restyling:
//  - each section is <section id="section-{id}"> whose FIRST direct <p> is
//    the section's headline (checked on the overview);
//  - the limits section lists its items as `ol > li`;
//  - an <a> whose text includes "Back to viewer" returns to /app?case=<id>.
import { Fragment, useCallback, useEffect, useMemo, useState } from "react";
import { ArrowLeft, Info, Printer } from "lucide-react";
import { AppShell } from "../../components/AppShell";
import { fetchClinicalReport, fetchReport, type ReportResponse } from "../../api";
import { classifyReportError } from "../../lib/reportStatus";
import { humanStructureName, interpretReport, type InterpretedSection } from "../../lib/reportInterpretation";
import { shotsForReport, viewNote, visibleClasses } from "../../lib/reportShots";
import { structureName } from "../../lib/atlasSelection";
import { MolecularPanel } from "../clinical/MolecularPanel";
import { BackLink, backTarget } from "./BackLink";
import { DirectorContext, type DirectorContextValue } from "./directorContext";
import { GatePill } from "./GatePill";
import { useReduce } from "./motion";
import { PlainChapter, ReportChapter } from "./ReportChapter";
import { StatusView, type LoadStatus } from "./ReportStatus";
import type { RailItem } from "./StageHud";
import { TechnicalData } from "./TechnicalData";
import { TwinStage } from "./TwinStage";
import { useReportDirector, useWide } from "./useReportDirector";
import { useReportTwin, type TwinSource } from "./useReportTwin";

/** `generated_utc` -> a locale date string; falls back to the raw string if it does not parse. */
function formatGeneratedDate(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString();
}

/** Two-digit chapter numbers: the report is an ordered document, cited by chapter. */
function chapterNumber(i: number): string {
  return String(i + 1).padStart(2, "0");
}

// --------------------------------------------------------------------- //
// Print: re-point the colour tokens at a white page. Print-only, so the
// on-screen theme is untouched. (Raw colours are unavoidable here: paper.)
// --------------------------------------------------------------------- //

const PRINT_CSS = `
@media print {
  @page { margin: 14mm; }
  :root {
    --color-surface-page: #ffffff;
    --color-surface-panel: #ffffff;
    --color-surface-raised: #eceef1;
    --color-surface-seam: #d1d5db;
    --color-text-primary: #111111;
    --color-text-secondary: #374151;
    --color-text-dim: #4b5563;
    --color-brand-primary: #1f6f8b;
  }
  html, body, #root { background: #ffffff !important; }
  #root > div > header { display: none !important; }
  #report-doc { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
  #report-doc h2 { break-after: avoid-page; }
  #section-technical:not([open]) { display: none; }
  /* Reveal animations may have left an element mid-fade; paper has no scroll. */
  [data-reveal] { opacity: 1 !important; transform: none !important; clip-path: none !important; }
}
`;

function Meta({ label, value, mono }: { label: string; value: string; mono?: boolean }) {
  return (
    <div className="min-w-0">
      <dt className="eyebrow">{label}</dt>
      <dd className={`mt-1 text-sm whitespace-nowrap text-text-primary ${mono ? "font-mono tabular" : ""}`}>{value}</dd>
    </div>
  );
}

/** What sits above the overview headline: the way back, the case, its gate verdict (jobs), where the numbers come from. */
function HeroTop({
  source,
  report,
  caseId,
  basisSentence,
  basis,
}: {
  source: TwinSource;
  report: ReportResponse;
  caseId: string;
  basisSentence: string;
  basis: "prediction" | "label";
}) {
  const back = backTarget(source);
  return (
    <div>
      <div className="flex items-center justify-between gap-4 print:hidden">
        <BackLink
          back={back}
          className="-ml-1 inline-flex items-center gap-2 rounded-md px-1 py-1 text-sm text-text-secondary transition-colors duration-150 hover:text-text-primary"
        >
          <ArrowLeft size={15} aria-hidden="true" />
          {back.label}
        </BackLink>
        <button
          type="button"
          onClick={() => window.print()}
          className="inline-flex items-center gap-2 rounded-md px-1 py-1 text-sm text-text-secondary transition-colors duration-150 hover:text-text-primary"
        >
          <Printer size={15} aria-hidden="true" />
          Print
        </button>
      </div>
      <p className="eyebrow mt-10 lg:mt-14">Structured report</p>
      <h1 className="mt-1.5 font-mono text-[1.5rem] leading-tight font-semibold break-all text-text-primary sm:text-[1.75rem]">
        {caseId}
      </h1>
      {source.kind === "job" && (
        <div className="mt-3">
          <GatePill jobId={source.id} />
        </div>
      )}
      <dl className="mt-5 flex flex-wrap gap-x-8 gap-y-3">
        <Meta label="Generated" value={formatGeneratedDate(report.generated_utc)} mono />
        <Meta label="Measured on" value={basis === "prediction" ? "Model segmentation" : "Reference label"} />
        <Meta label="Atlas" value={`${report.anatomy.atlas.name} ${report.anatomy.atlas.version}`} mono />
        <Meta label="Report schema" value={`v${report.report_version}`} mono />
      </dl>
      <p className="mt-4 max-w-[60ch] text-sm leading-relaxed text-text-secondary">{basisSentence}</p>
    </div>
  );
}

/** Under the key figures: the disclaimer (once) and the cue to keep scrolling. */
function HeroBottom({ disclaimer }: { disclaimer: string }) {
  return (
    <>
      <p className="mt-8 flex max-w-[60ch] gap-2.5 rounded-lg border border-surface-seam bg-surface-panel px-4 py-3 text-sm leading-relaxed text-text-secondary">
        <Info size={16} aria-hidden="true" className="mt-0.5 shrink-0 text-text-dim" />
        <span>{disclaimer}</span>
      </p>
      <div className="mt-10 flex items-center gap-3 text-xs text-text-dim print:hidden" aria-hidden="true">
        <span className="relative h-8 w-px overflow-hidden bg-surface-seam">
          <span className="scroll-cue absolute inset-x-0 top-0 h-3 bg-brand-primary motion-reduce:hidden" />
        </span>
        Scroll to read
      </div>
    </>
  );
}

export function ReportPage({ source }: { source: TwinSource }) {
  const [status, setStatus] = useState<LoadStatus>("loading");
  const [message, setMessage] = useState<string | null>(null);
  const [report, setReport] = useState<ReportResponse | null>(null);
  const [hoverStepId, setHoverStepId] = useState<string | null>(null);
  const reduce = useReduce();
  const wide = useWide();

  // Restore the previous document title on unmount so navigating away (a
  // no-router SPA, see main.tsx) doesn't leave a stale title behind.
  useEffect(() => {
    const previousTitle = document.title;
    document.title = `Report · ${source.id}`;
    return () => {
      document.title = previousTitle;
    };
  }, [source.id]);

  useEffect(() => {
    const controller = new AbortController();
    setStatus("loading");
    setMessage(null);
    setReport(null);
    const load = source.kind === "job" ? fetchClinicalReport : fetchReport;
    load(source.id, controller.signal)
      .then((r) => {
        setReport(r);
        setStatus("loaded");
      })
      .catch((err) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        const classified = classifyReportError(err);
        setStatus(classified.status);
        setMessage(classified.message);
      });
    return () => controller.abort();
  }, [source.kind, source.id]);

  const interpreted = useMemo(() => (report ? interpretReport(report) : null), [report]);
  const twin = useReportTwin(source, report);

  // The chapters in reading order: every interpreted section, a job's entered
  // pathology just before the limits, then the raw technical data.
  const sections: InterpretedSection[] = useMemo(() => interpreted?.sections ?? [], [interpreted]);
  const withPathology = source.kind === "job" && Boolean(report?.molecular);
  const rail: RailItem[] = useMemo(() => {
    if (!interpreted) return [];
    const items: Omit<RailItem, "number">[] = [];
    for (const s of sections) {
      if (s.id === "limits" && withPathology) items.push({ id: "pathology", title: "Entered pathology" });
      items.push({ id: s.id, title: s.title });
    }
    items.push({ id: "technical", title: "Full technical data" });
    return items.map((it, i) => ({ ...it, number: chapterNumber(i) }));
  }, [interpreted, sections, withPathology]);
  const numberOf = (id: string) => rail.find((r) => r.id === id)?.number ?? "";

  // The script. Atlas steps exist only if the atlas shells will really be there.
  const table = twin.atlas?.table ?? null;
  const shots = useMemo(
    () => (report && interpreted ? shotsForReport(report, interpreted, table) : []),
    [report, interpreted, table],
  );

  const position = useReportDirector(status === "loaded" && shots.length > 0, wide, shots);
  const chapterShot = shots.find((c) => c.sectionId === position.chapterId) ?? shots[0] ?? null;
  const activeStepId = hoverStepId ?? position.stepId;
  const step = activeStepId ? shots.flatMap((c) => c.steps ?? []).find((s) => s.id === activeStepId) : undefined;
  const shot = step?.shot ?? chapterShot?.shot ?? null;
  const caption = step?.caption ?? chapterShot?.caption ?? "";

  const director = useMemo<DirectorContextValue>(
    () => ({ activeStepId, hover: setHoverStepId, chapters: shots }),
    [activeStepId, shots],
  );

  const jump = useCallback(
    (id: string) => {
      const el = document.getElementById(`section-${id}`);
      if (!el) return;
      el.scrollIntoView({ behavior: reduce ? "auto" : "smooth", block: "start" });
      el.focus({ preventScroll: true });
    },
    [reduce],
  );

  const litStructure =
    shot && typeof shot.highlightStructure === "number"
      ? (() => {
          const raw = structureName(table, shot.highlightStructure);
          return raw ? { index: shot.highlightStructure, name: humanStructureName(raw) } : null;
        })()
      : null;

  return (
    <AppShell>
      <style>{PRINT_CSS}</style>
      {status !== "loaded" || !report || !interpreted || !shot ? (
        <div className="mx-auto max-w-[1180px] px-4 py-10 sm:px-6 md:py-14">
          <StatusView
            status={status === "loaded" ? "loading" : status}
            id={source.id}
            message={message}
            back={backTarget(source)}
          />
        </div>
      ) : (
        <DirectorContext.Provider value={director}>
          {/* lg:-mt-14 slides the two columns up under the 3.5rem app header (it is z-10 and paints over them), so the
              stage can be a full-height sticky column from the very top of the page. */}
          <div className="flex flex-col lg:-mt-14 lg:grid lg:grid-cols-[minmax(0,44fr)_minmax(0,56fr)] print:mt-0 print:block">
            <article
              id="report-doc"
              className="min-w-0 px-4 sm:px-6 lg:col-start-1 lg:row-start-1 lg:px-12 lg:pt-14 xl:px-16"
            >
              {sections.map((section) => (
                <Fragment key={section.id}>
                  {section.id === "limits" && withPathology && report.molecular && (
                    <PlainChapter id="pathology" number={numberOf("pathology")} title="Entered pathology">
                      <MolecularPanel jobId={source.id} molecular={report.molecular} />
                    </PlainChapter>
                  )}
                  <ReportChapter
                    section={section}
                    number={numberOf(section.id)}
                    report={report}
                    heroTop={
                      section.id === "overview" ? (
                        <HeroTop
                          source={source}
                          report={report}
                          caseId={interpreted.caseId}
                          basisSentence={interpreted.basisSentence}
                          basis={interpreted.basis}
                        />
                      ) : undefined
                    }
                    heroBottom={section.id === "overview" ? <HeroBottom disclaimer={report.disclaimer} /> : undefined}
                  />
                </Fragment>
              ))}
              <TechnicalData report={report} number={numberOf("technical")} />
            </article>

            <TwinStage
              twin={twin}
              shot={shot}
              hud={{
                chapter: rail.find((r) => r.id === (position.chapterId ?? shots[0]?.sectionId)) ?? null,
                caption,
                orientation: viewNote(shot),
                classes: visibleClasses(shot),
                structure: litStructure,
                rail,
                onJump: jump,
              }}
            />
          </div>
        </DirectorContext.Provider>
      )}
    </AppShell>
  );
}
