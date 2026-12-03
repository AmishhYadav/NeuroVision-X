// Scroll position -> which chapter and which row the stage should be showing.
//
// An IntersectionObserver whose root is shrunk to a thin band at a "reading
// line" (45% down the viewport on wide screens; lower on a phone, where the
// stage covers the top 42%) is told about every chapter and every step row.
// It fires when one of them crosses the line - which is exactly when the
// answer can change - and the answer itself is then read from the elements'
// positions (director.ts). No scroll handler, no timers.
import { useEffect, useState, useSyncExternalStore } from "react";
import { chapterAt, stepAt, type Span } from "./director";

export interface DirectorPosition {
  chapterId: string | null;
  stepId: string | null;
}

const WIDE = "(min-width: 1024px)";

/** True at the two-column layout. */
export function useWide(): boolean {
  return useSyncExternalStore(
    (onChange) => {
      const mq = window.matchMedia(WIDE);
      mq.addEventListener("change", onChange);
      return () => mq.removeEventListener("change", onChange);
    },
    () => window.matchMedia(WIDE).matches,
    () => true,
  );
}

function spanOf(el: HTMLElement, id: string): Span {
  const r = el.getBoundingClientRect();
  return { id, top: r.top, bottom: r.bottom };
}

/**
 * `enabled` is false until the chapters exist in the DOM. `layout` is anything
 * whose identity changes when the set of chapters / step rows does (the shot
 * script): rows gain their step markers when the atlas table arrives, so the
 * observer has to look again.
 */
export function useReportDirector(enabled: boolean, wide: boolean, layout: unknown): DirectorPosition {
  const [position, setPosition] = useState<DirectorPosition>({ chapterId: null, stepId: null });

  useEffect(() => {
    if (!enabled || typeof IntersectionObserver === "undefined") return;
    const chapterEls = [...document.querySelectorAll<HTMLElement>("[data-chapter]")];
    const stepEls = [...document.querySelectorAll<HTMLElement>("[data-step-id]")];

    let frame = 0;
    const compute = () => {
      frame = 0;
      const line = window.innerHeight * (wide ? 0.45 : 0.55);
      const chapterId = chapterAt(
        chapterEls.map((el) => spanOf(el, el.dataset.chapter ?? "")),
        line,
      );
      const rows = stepEls.filter((el) => el.closest<HTMLElement>("[data-chapter]")?.dataset.chapter === chapterId);
      const stepId = stepAt(
        rows.map((el) => spanOf(el, el.dataset.stepId ?? "")),
        line,
      );
      setPosition((prev) => (prev.chapterId === chapterId && prev.stepId === stepId ? prev : { chapterId, stepId }));
    };
    // Several elements can cross in one scroll tick; settle once per frame.
    const schedule = () => {
      if (frame === 0) frame = requestAnimationFrame(compute);
    };

    // A 2px band at the line: the root rectangle is the viewport shrunk from the top and the bottom.
    const top = Math.round(window.innerHeight * (wide ? 0.45 : 0.55));
    const bottom = Math.max(0, window.innerHeight - top - 2);
    const observer = new IntersectionObserver(schedule, { rootMargin: `-${top}px 0px -${bottom}px 0px` });
    for (const el of [...chapterEls, ...stepEls]) observer.observe(el);
    window.addEventListener("resize", schedule);
    compute();

    return () => {
      observer.disconnect();
      window.removeEventListener("resize", schedule);
      if (frame !== 0) cancelAnimationFrame(frame);
    };
  }, [enabled, wide, layout]);

  return position;
}
