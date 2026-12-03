// Which chapter, and which row inside it, the reader is "at". Pure so the rule
// is testable: a chapter is current once its top has passed the reading line;
// a row is current only while the line is inside it.

export interface Span {
  id: string;
  top: number;
  bottom: number;
}

/** The last span whose top is at or above `line` (the first span before any has been reached); null for an empty list. */
export function chapterAt(spans: readonly Span[], line: number): string | null {
  let current: string | null = spans[0]?.id ?? null;
  for (const s of spans) {
    if (s.top <= line) current = s.id;
  }
  return current;
}

/** The span the line is inside, or null (above the first row, or past the last). */
export function stepAt(spans: readonly Span[], line: number): string | null {
  for (const s of spans) {
    if (s.top <= line && line < s.bottom) return s.id;
  }
  return null;
}
