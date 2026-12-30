import { ArrowLeftRight, ChevronDown } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { useEffect, useId, useRef, useState, type MouseEvent } from "react";
import type { ClinicalJob } from "../../../api";
import { tween, useReduce } from "../../../components/workspace/motionKit";
import { useOtherStudies } from "../../../hooks/useOtherStudies";
import { navigateTo } from "../../../lib/navigate";
import { isPlainLeftClick } from "../../../lib/shellStatus";
import { formatScanDate, NO_SCAN_DATE } from "../../../lib/studyName";
import { comparePath } from "../../../lib/visitChange";
import { verdictCopy } from "./verdict";

function follow(e: MouseEvent<HTMLAnchorElement>, href: string) {
  if (!isPlainLeftClick(e)) return; // let the browser open it in a new tab
  e.preventDefault();
  navigateTo(href);
}

const scanWords = (job: ClinicalJob) => {
  const date = formatScanDate(job.study_date);
  return date ? `Scan ${date}` : `Study, ${NO_SCAN_DATE}`;
};

/**
 * "Compare": only there when another finished study carries the same patient
 * ID. One other study is a plain link; several open a short list by scan date.
 */
export function CompareControl({ job, className }: { job: ClinicalJob; className: string }) {
  const others = useOtherStudies(job);
  const reduce = useReduce();
  const [open, setOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);
  const buttonRef = useRef<HTMLButtonElement>(null);
  const listId = useId();

  useEffect(() => {
    if (!open) return;
    function onPointerDown(e: PointerEvent) {
      if (rootRef.current && !rootRef.current.contains(e.target as Node)) setOpen(false);
    }
    function onKeyDown(e: KeyboardEvent) {
      if (e.key === "Escape") {
        setOpen(false);
        buttonRef.current?.focus();
      }
    }
    document.addEventListener("pointerdown", onPointerDown);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("pointerdown", onPointerDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [open]);

  if (others.length === 0) return null;

  const icon = <ArrowLeftRight size={15} aria-hidden="true" className="max-sm:hidden" />;

  if (others.length === 1) {
    const href = comparePath(job.job_id, others[0].job_id);
    const date = formatScanDate(others[0].study_date);
    const label = date ? `Compare with the scan of ${date}` : "Compare with the other study of this patient";
    return (
      <a href={href} onClick={(e) => follow(e, href)} aria-label={label} title={label} className={className}>
        {icon}
        Compare
      </a>
    );
  }

  return (
    // Not positioned on a phone, so the list spans the header instead of running off the screen.
    <div
      ref={rootRef}
      className="sm:relative"
      onBlur={(e) => {
        if (e.relatedTarget && !e.currentTarget.contains(e.relatedTarget)) setOpen(false);
      }}
    >
      <button
        ref={buttonRef}
        type="button"
        aria-expanded={open}
        aria-controls={open ? listId : undefined}
        onClick={() => setOpen((v) => !v)}
        className={className}
      >
        {icon}
        Compare
        <ChevronDown size={14} aria-hidden="true" />
      </button>
      <AnimatePresence>
        {open && (
          <motion.div
            id={listId}
            className="absolute inset-x-3 top-full z-30 mt-1 rounded-xl border border-surface-seam bg-surface-raised p-1.5 shadow-xl sm:inset-x-auto sm:right-0 sm:w-72"
            initial={reduce ? { opacity: 0 } : { opacity: 0, y: -4 }}
            animate={{ opacity: 1, y: 0 }}
            exit={reduce ? { opacity: 0 } : { opacity: 0, y: -4 }}
            transition={tween(reduce, 0.18)}
          >
            <p id={`${listId}-label`} className="eyebrow px-2.5 pt-1 pb-1.5">
              Compare this study with
            </p>
            <ul aria-labelledby={`${listId}-label`} className="max-h-[50dvh] overflow-y-auto overscroll-contain">
              {others.map((other) => {
                const href = comparePath(job.job_id, other.job_id);
                const verdict = verdictCopy(other.gatekeeper_decision?.decision ?? null);
                return (
                  <li key={other.job_id}>
                    <a
                      href={href}
                      onClick={(e) => follow(e, href)}
                      className="flex min-h-11 touch-manipulation flex-col justify-center rounded-lg px-2.5 py-1.5 transition-colors hover:bg-surface-seam/60 pointer-coarse:min-h-touch"
                    >
                      <span className="text-[13px] font-medium text-text-primary">{scanWords(other)}</span>
                      <span className="text-xs text-text-secondary">
                        <span className="font-mono">{other.job_id.slice(0, 8)}</span>
                        {verdict && ` · ${verdict.label}`}
                      </span>
                    </a>
                  </li>
                );
              })}
            </ul>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
