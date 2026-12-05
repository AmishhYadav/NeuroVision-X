import type { ReactNode } from "react";

/**
 * One instruction worded for the pointer in use ("click" with a mouse, "tap"
 * with a finger), picked by CSS so there is no state and no flash on load.
 * Both spans stay in the DOM, but only the matching one is displayed, so a
 * screen reader reads one word.
 */
export function ByPointer({ fine, coarse }: { fine: ReactNode; coarse: ReactNode }) {
  return (
    <>
      <span className="pointer-coarse:hidden">{fine}</span>
      <span className="hidden pointer-coarse:inline">{coarse}</span>
    </>
  );
}
