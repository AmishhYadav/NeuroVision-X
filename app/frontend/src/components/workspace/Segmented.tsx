import { motion } from "motion/react";
import { useRef, type KeyboardEvent, type ReactNode } from "react";
import { tween, useReduce } from "./motionKit";

export interface SegmentedOption<T extends string> {
  value: T;
  label: ReactNode;
  /** Unavailable: stays visible and focusable-by-pointer (so its title tooltip works) but cannot be chosen. */
  disabled?: boolean;
  /** Tooltip; for a disabled option this is the reason. */
  title?: string;
  testId?: string;
}

interface SegmentedProps<T extends string> {
  label: string;
  /** Null = nothing chosen yet (a question that must be answered, with no default). */
  value: T | null;
  onChange: (value: T) => void;
  options: SegmentedOption<T>[];
  /** Unique per control on the page: the selected pill slides between options through this id. */
  layoutId: string;
  /** "sm" = chip-sized (modality, region); default = toolbar-sized. */
  size?: "sm" | "md";
  /** Extra classes on the group, for placing it in a parent's layout (order, grow). */
  className?: string;
  /** Extra classes on every option, for wider targets. */
  optionClassName?: string;
}

/**
 * A single-choice segmented control (radio group semantics: one tab stop, the
 * arrow keys move the choice). The selected pill is one shared element that
 * slides between options (motion `layoutId`), so a change reads as movement
 * rather than a swap. Disabled options use `aria-disabled`, not `disabled`, so
 * hovering them still shows why they are unavailable.
 */
export function Segmented<T extends string>({
  label,
  value,
  onChange,
  options,
  layoutId,
  size = "md",
  className = "",
  optionClassName = "",
}: SegmentedProps<T>) {
  const reduce = useReduce();
  const refs = useRef<Map<T, HTMLButtonElement>>(new Map());
  const enabled = options.filter((o) => !o.disabled);
  // Roving tabindex: the checked option, or the first usable one if none is.
  const tabStop = enabled.find((o) => o.value === value)?.value ?? enabled[0]?.value;

  function onKeyDown(e: KeyboardEvent<HTMLDivElement>) {
    const dir =
      e.key === "ArrowRight" || e.key === "ArrowDown" ? 1 : e.key === "ArrowLeft" || e.key === "ArrowUp" ? -1 : 0;
    if (dir === 0 || enabled.length === 0) return;
    e.preventDefault();
    // Arrow keys here must not also step the slice index (that listener is on window).
    e.stopPropagation();
    // Step from the focused option (with nothing chosen there is no other place to start from).
    const focused = enabled.findIndex((o) => refs.current.get(o.value) === e.target);
    const at = focused >= 0 ? focused : enabled.findIndex((o) => o.value === value);
    const from = at >= 0 ? at : dir > 0 ? -1 : 0;
    const next = enabled[(from + dir + enabled.length) % enabled.length];
    onChange(next.value);
    refs.current.get(next.value)?.focus();
  }

  const pad = size === "sm" ? "px-2.5 min-h-8 text-xs" : "px-3 min-h-9 text-[13px]";

  return (
    <div
      role="radiogroup"
      aria-label={label}
      onKeyDown={onKeyDown}
      className={`inline-flex shrink-0 rounded-lg border border-surface-seam bg-surface-raised/50 p-0.5 ${className}`}
    >
      {options.map((o) => {
        const checked = o.value === value;
        return (
          <button
            key={o.value}
            ref={(el) => {
              if (el) refs.current.set(o.value, el);
              else refs.current.delete(o.value);
            }}
            type="button"
            role="radio"
            aria-checked={checked}
            aria-disabled={o.disabled || undefined}
            tabIndex={o.value === tabStop ? 0 : -1}
            title={o.title}
            data-testid={o.testId}
            onClick={() => {
              if (!o.disabled) onChange(o.value);
            }}
            className={`relative inline-flex touch-manipulation items-center justify-center rounded-md font-medium transition-colors duration-150 pointer-coarse:min-h-touch ${pad} ${optionClassName} ${
              o.disabled
                ? "cursor-not-allowed text-text-dim"
                : checked
                  ? "text-text-primary"
                  : "text-text-secondary hover:text-text-primary"
            }`}
          >
            {checked && (
              <motion.span
                layoutId={layoutId}
                aria-hidden="true"
                className="absolute inset-0 bg-brand-primary/15 ring-1 ring-brand-primary/40"
                style={{ borderRadius: 6 }}
                transition={tween(reduce, 0.28)}
              />
            )}
            <span className="relative">{o.label}</span>
          </button>
        );
      })}
    </div>
  );
}
