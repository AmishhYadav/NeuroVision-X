import { Info } from "lucide-react";

/**
 * What the tool noticed while it prepared the images and the reader should know:
 * an age that differs from the one in the files, a study whose skull was already
 * removed. The sentences are the server's own.
 */
export function StudyNotes({ notes }: { notes: string[] | null }) {
  if (!notes || notes.length === 0) return null;
  return (
    <section
      aria-label="Notes on this study"
      data-testid="clinical-study-notes"
      className="mb-4 rounded-lg border border-surface-seam bg-surface-raised p-3"
    >
      <h3 className="flex items-center gap-2 text-sm font-semibold text-text-primary">
        <Info size={15} className="shrink-0 text-text-secondary" aria-hidden="true" />
        About these images
      </h3>
      <ul className="mt-1.5 flex flex-col gap-1.5">
        {notes.map((note) => (
          <li key={note} className="text-[13px] leading-relaxed text-text-primary [overflow-wrap:anywhere]">
            {note}
          </li>
        ))}
      </ul>
    </section>
  );
}
