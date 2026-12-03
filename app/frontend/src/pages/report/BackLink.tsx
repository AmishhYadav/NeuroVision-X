// The way back from a report: to the viewer for a research case, to the study
// for a clinical job. A plain <a> (middle-click and "copy link" work) that
// navigates without a reload on an ordinary click.
import type { ReactNode } from "react";
import { navigateTo } from "../../lib/navigate";
import { isPlainLeftClick } from "../../lib/shellStatus";
import type { TwinSource } from "./useReportTwin";

export interface BackTarget {
  href: string;
  /** "Back to viewer" (the e2e smoke test looks for exactly this text) or "Back to study". */
  label: string;
}

export function backTarget(source: TwinSource): BackTarget {
  return source.kind === "job"
    ? { href: `/clinical?job=${encodeURIComponent(source.id)}`, label: "Back to study" }
    : { href: `/app?case=${encodeURIComponent(source.id)}`, label: "Back to viewer" };
}

export function BackLink({ back, className, children }: { back: BackTarget; className?: string; children: ReactNode }) {
  return (
    <a
      href={back.href}
      onClick={(e) => {
        if (!isPlainLeftClick(e)) return; // let the browser open it in a new tab
        e.preventDefault();
        navigateTo(back.href);
      }}
      className={className}
    >
      {children}
    </a>
  );
}
