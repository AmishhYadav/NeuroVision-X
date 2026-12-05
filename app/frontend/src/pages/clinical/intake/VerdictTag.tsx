import { TriangleAlert } from "lucide-react";

export type TagTone = "proceed" | "caution" | "refuse" | "neutral" | "running" | "fault";

const TONE_TEXT: Record<TagTone, string> = {
  proceed: "text-gate-proceed",
  caution: "text-gate-caution",
  // Amber like caution (a refusal is a correct outcome), told apart by its hollow ring and its word.
  refuse: "text-gate-caution",
  neutral: "text-text-secondary",
  running: "text-brand-primary",
  fault: "text-brand-pink",
};

const DOT: Record<TagTone, string> = {
  proceed: "bg-gate-proceed",
  caution: "bg-gate-caution",
  refuse: "border-2 border-gate-caution",
  neutral: "bg-text-dim",
  running: "bg-brand-primary motion-safe:animate-pulse",
  fault: "",
};

/**
 * A gate outcome as a small word with a mark: PROCEED / CAUTION / REFUSE, or
 * a plain state ("Running", "Failed"). The word is always there, so colour is
 * never the only signal; the mark just makes a list scannable.
 */
export function VerdictTag({ tone, label }: { tone: TagTone; label: string }) {
  return (
    <span className={`inline-flex items-center gap-1.5 text-xs font-semibold ${TONE_TEXT[tone]}`}>
      {tone === "fault" ? (
        <TriangleAlert size={12} strokeWidth={2.6} aria-hidden="true" />
      ) : (
        <span className={`h-2 w-2 shrink-0 rounded-full ${DOT[tone]}`} aria-hidden="true" />
      )}
      {label}
    </span>
  );
}
