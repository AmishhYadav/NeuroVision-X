import { describe, expect, it } from "vitest";
import { chapterAt, stepAt, type Span } from "./director";

const chapters: Span[] = [
  { id: "a", top: 0, bottom: 400 },
  { id: "b", top: 400, bottom: 900 },
  { id: "c", top: 900, bottom: 1200 },
];

describe("chapterAt", () => {
  it("is the last chapter whose top has passed the line", () => {
    expect(chapterAt(chapters, 100)).toBe("a");
    expect(chapterAt(chapters, 400)).toBe("b");
    expect(chapterAt(chapters, 899)).toBe("b");
    expect(chapterAt(chapters, 5000)).toBe("c");
  });
  it("is the first chapter before any has been reached, and null for none", () => {
    expect(chapterAt([{ id: "x", top: 300, bottom: 600 }], 100)).toBe("x");
    expect(chapterAt([], 100)).toBeNull();
  });
});

describe("stepAt", () => {
  const rows: Span[] = [
    { id: "r1", top: 500, bottom: 560 },
    { id: "r2", top: 560, bottom: 620 },
  ];
  it("is the row the line is inside", () => {
    expect(stepAt(rows, 500)).toBe("r1");
    expect(stepAt(rows, 559)).toBe("r1");
    expect(stepAt(rows, 560)).toBe("r2");
  });
  it("is null above the first row and past the last", () => {
    expect(stepAt(rows, 499)).toBeNull();
    expect(stepAt(rows, 620)).toBeNull();
  });
});
