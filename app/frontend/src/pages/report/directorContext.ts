// What a chapter's rows need to know about the twin's director: which step is
// lit right now, how to light one on hover, and which row belongs to which
// step. A context rather than props because the rows sit three components
// below the page (chapter -> facts -> row).
import { createContext, useContext } from "react";
import type { ChapterShot } from "../../lib/reportShots";

export interface DirectorContextValue {
  /** The step the stage is showing (a hovered row wins over the scroll position), or null. */
  activeStepId: string | null;
  /** Hover on/off for a row. null clears. */
  hover: (stepId: string | null) => void;
  /** Every chapter's shot, to look a row's step up by chapter and row name. */
  chapters: readonly ChapterShot[];
}

const NONE: DirectorContextValue = { activeStepId: null, hover: () => {}, chapters: [] };

export const DirectorContext = createContext<DirectorContextValue>(NONE);

export function useDirector(): DirectorContextValue {
  return useContext(DirectorContext);
}

/** The id of the step a row of `sectionId` called `match` triggers, or null if it has none. */
export function stepIdFor(chapters: readonly ChapterShot[], sectionId: string, match: string): string | null {
  const chapter = chapters.find((c) => c.sectionId === sectionId);
  return chapter?.steps?.find((s) => s.match === match)?.id ?? null;
}
