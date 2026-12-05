// One chapter of the reading: a numbered heading, the headline as the first
// direct <p> (the e2e contract), the plain-language explanation, the facts,
// and any caveat. The overview is the hero: the case, its headline set large,
// the key figures counting up, and the disclaimer once.
//
// data-chapter is what the scroll director (useReportDirector) watches; the
// `section-{id}` id is the e2e contract and the rail's jump target.
import { Info } from "lucide-react";
import { motion } from "motion/react";
import type { ReactNode } from "react";
import type { ReportResponse } from "../../api";
import type { InterpretedSection } from "../../lib/reportInterpretation";
import { SectionFacts } from "./ReportFacts";
import { useRevealProps } from "./motion";

const CHAPTER =
  "scroll-mt-6 border-t border-surface-seam py-12 max-lg:scroll-mt-[calc(42dvh+1.5rem)] lg:min-h-[75dvh] lg:py-24 print:min-h-0 print:py-8";

export function Caveat({ text }: { text: string }) {
  return (
    <aside className="mt-6 max-w-[60ch] rounded-lg border border-surface-seam bg-surface-panel px-4 py-3 break-inside-avoid">
      <p className="flex items-center gap-2 text-xs font-semibold text-text-secondary">
        <Info size={14} aria-hidden="true" className="text-text-dim" />
        Caveat
      </p>
      {text.split("\n").map((line, i) => (
        <p key={i} className="mt-1.5 text-sm leading-relaxed text-text-secondary">
          {line}
        </p>
      ))}
    </aside>
  );
}

function ChapterHeading({ id, number, title }: { id: string; number: string; title: string }) {
  return (
    <div className="flex items-baseline gap-3">
      <span className="font-mono tabular text-sm text-text-dim">{number}</span>
      <h2 id={id} className="font-heading text-xl font-semibold text-text-primary">
        {title}
      </h2>
    </div>
  );
}

/** A chapter that is not an interpreted section (the job's entered pathology): same frame, content supplied. */
export function PlainChapter({
  id,
  number,
  title,
  children,
}: {
  id: string;
  number: string;
  title: string;
  children: ReactNode;
}) {
  const headingId = `heading-${id}`;
  return (
    <section
      id={`section-${id}`}
      data-chapter={id}
      tabIndex={-1}
      aria-labelledby={headingId}
      className={`${CHAPTER} outline-none`}
    >
      <ChapterHeading id={headingId} number={number} title={title} />
      <div className="mt-6 max-w-[60ch]">{children}</div>
    </section>
  );
}

export function ReportChapter({
  section,
  number,
  report,
  heroTop,
  heroBottom,
}: {
  section: InterpretedSection;
  number: string;
  report: ReportResponse;
  /** Overview only: the case title block, above the headline. */
  heroTop?: ReactNode;
  /** Overview only: what goes under the figures (the disclaimer, the scroll cue). */
  heroBottom?: ReactNode;
}) {
  const isOverview = section.id === "overview";
  const reveal = useRevealProps();
  const revealLater = useRevealProps(0.12);
  // The limits section's explanation is the disclaimer, already shown once in
  // the hero; don't print it a second time.
  const explanation = section.explanation && section.explanation !== report.disclaimer ? section.explanation : null;
  const headingId = `heading-${section.id}`;
  return (
    <section
      id={`section-${section.id}`}
      data-chapter={section.id}
      tabIndex={-1}
      aria-labelledby={headingId}
      className={`${isOverview ? "pt-6 pb-12 lg:flex lg:min-h-[calc(100dvh-3.5rem)] lg:flex-col lg:justify-center lg:py-16 print:min-h-0" : CHAPTER} outline-none`}
    >
      {isOverview && heroTop}
      <div className={isOverview ? "mt-10 lg:mt-14" : undefined}>
        <ChapterHeading id={headingId} number={number} title={section.title} />
      </div>
      <motion.p
        {...reveal}
        className={
          isOverview
            ? "mt-4 max-w-[34ch] text-[1.625rem] leading-[1.25] font-medium text-text-primary lg:text-[2rem]"
            : "mt-3 max-w-[60ch] text-lg leading-relaxed text-text-primary"
        }
      >
        {section.headline}
      </motion.p>
      {!isOverview && explanation && (
        <motion.p {...revealLater} className="mt-3 max-w-[60ch] text-sm leading-relaxed text-text-secondary">
          {explanation}
        </motion.p>
      )}
      <div className="mt-8 max-w-[34rem] lg:mt-10">
        <SectionFacts section={section} report={report} />
      </div>
      {isOverview && explanation && (
        <p className="mt-6 max-w-[60ch] text-sm leading-relaxed text-text-secondary">{explanation}</p>
      )}
      {section.caveat && <Caveat text={section.caveat} />}
      {isOverview && heroBottom}
    </section>
  );
}
