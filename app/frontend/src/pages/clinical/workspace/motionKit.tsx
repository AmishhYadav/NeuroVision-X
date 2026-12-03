// Small motion helpers shared by the finished-study workspace.
//
// Rules (DESIGN: the "reading room" theme): animate transform and opacity
// (plus clip-path / SVG stroke for the two "draw-in" effects, both paint-only),
// ease-out-quart, nothing bouncy, and every effect has a reduced-motion
// variant that is instant. Content is never hidden behind an animation: each
// reveal starts from a state that is already readable once it ends.

import {
  animate,
  motion,
  useMotionValue,
  useReducedMotion,
  useTransform,
  type Transition,
} from "motion/react";
import { useEffect, type CSSProperties, type ReactNode } from "react";

/** The theme's `--ease-out-quart`, as the cubic-bezier motion wants. */
export const EASE_OUT = [0.25, 1, 0.5, 1] as const;

/** A tween with the theme easing; `0` duration when the user asked for reduced motion. */
export function tween(reduce: boolean, duration = 0.3, delay = 0): Transition {
  return reduce ? { duration: 0 } : { duration, delay, ease: EASE_OUT };
}

/** `useReducedMotion` collapsed to a plain boolean. */
export function useReduce(): boolean {
  return useReducedMotion() ?? false;
}

/**
 * Fade + 8px rise on mount, staggered by `order` (0, 1, 2 ...). The whole
 * cascade (header, stage, inspector) finishes in about 0.55 s. Reduced motion
 * renders the final state at once.
 */
export function Entrance({
  order,
  className,
  children,
}: {
  order: number;
  className?: string;
  children: ReactNode;
}) {
  const reduce = useReduce();
  return (
    <motion.div
      className={className}
      initial={reduce ? false : { opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={tween(reduce, 0.34, order * 0.08)}
    >
      {children}
    </motion.div>
  );
}

/**
 * A number that counts up from 0 to `value`, formatted by `format` on every
 * frame (so units and decimals match the static text exactly). The animated
 * text is hidden from assistive tech; a screen-reader-only copy carries the
 * final value so nobody hears the intermediate numbers.
 */
export function CountUp({
  value,
  format,
  className,
  duration = 0.9,
}: {
  value: number;
  format: (n: number) => string;
  className?: string;
  duration?: number;
}) {
  const reduce = useReduce();
  const progress = useMotionValue(reduce ? value : 0);
  const text = useTransform(progress, (v) => format(v));
  useEffect(() => {
    const controls = animate(progress, value, { duration: reduce ? 0 : duration, ease: EASE_OUT });
    return () => controls.stop();
  }, [progress, value, reduce, duration]);
  return (
    <>
      <motion.span className={className} aria-hidden="true">
        {text}
      </motion.span>
      <span className="sr-only">{format(value)}</span>
    </>
  );
}

/**
 * A bar that draws in from the left. Clip-path (paint only) rather than
 * width, so it never triggers layout, and the bar's own rounded ends stay
 * crisp instead of being squashed like a scaleX would.
 */
export function GrowIn({
  className,
  style,
  delay = 0,
  children,
}: {
  className?: string;
  style?: CSSProperties;
  delay?: number;
  children?: ReactNode;
}) {
  const reduce = useReduce();
  return (
    <motion.div
      className={className}
      style={style}
      initial={reduce ? false : { clipPath: "inset(0 100% 0 0)" }}
      animate={{ clipPath: "inset(0 0% 0 0)" }}
      transition={tween(reduce, 0.7, delay)}
    >
      {children}
    </motion.div>
  );
}

/** A short fade + 6px rise, for rows that arrive one after another. */
export function Rise({
  delay = 0,
  className,
  children,
}: {
  delay?: number;
  className?: string;
  children: ReactNode;
}) {
  const reduce = useReduce();
  return (
    <motion.div
      className={className}
      initial={reduce ? false : { opacity: 0, y: 6 }}
      animate={{ opacity: 1, y: 0 }}
      transition={tween(reduce, 0.3, delay)}
    >
      {children}
    </motion.div>
  );
}
