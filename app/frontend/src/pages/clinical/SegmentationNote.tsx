import { FileWarning } from "lucide-react";

export const SEGMENTATION_NOTE_ID = "export-segmentation-note";

/** Export leaves a missing DICOM segmentation out of the zip without a word, so the study says it, by the button. */
export function SegmentationNote({ reason }: { reason: string | null }) {
  return (
    <p
      id={SEGMENTATION_NOTE_ID}
      data-testid="clinical-segmentation-missing"
      className="flex shrink-0 items-start gap-2 border-b border-surface-seam px-3 py-2 text-xs leading-relaxed text-text-secondary sm:justify-end sm:px-4"
    >
      <FileWarning size={14} aria-hidden="true" className="mt-0.5 shrink-0 text-text-dim" />
      <span className="max-w-3xl min-w-0 [overflow-wrap:anywhere]">
        No DICOM segmentation was written, so Export leaves it out. Reason: {reason ?? "not recorded"}
      </span>
    </p>
  );
}
