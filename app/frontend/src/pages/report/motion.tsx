// The report page's small motion kit. Everything animates opacity, transform or
// clip-path only (never layout), uses the theme's ease-out-quart, and has a
// reduced-motion variant that is the final state at once. Content is readable
// from the start: each reveal begins at a state that is only a little off its
// resting one, and the document prints and scripts (innerText) as if finished.
import {
  animate,
  motion,
  useInView,
  useMotionValue,
  useReducedMotion,
  useTransform,
  type Transition,
} from "motion/react";
import { useEffect, useRef, type CSSProperties, type ReactNode } from "react";
import { figureAt, parseFigure } from "./figure";

/** The theme's --ease-out-quart as the cubic-bezier motion wants. */
export const EASE_OUT = [0.25, 1, 0.5, 1] as const;

export function useReduce(): boolean {
  return useReducedMotion() ?? false;
}

export function tween(reduce: boolean, duration: number, delay = 0): Transition {
  return reduce ? { duration: 0 } : { duration, delay, ease: EASE_OUT };
}

/** Marks a node the print stylesheet must show in full whatever the animation left on it. */
const REVEAL_ATTR = { "data-reveal": "" } as const;

/** The props that make any motion element fade and rise 12px when it first scrolls into view. For elements that must stay direct children of their section (the headline <p>), where a Reveal wrapper would change the structure. */
export function useRevealProps(delay = 0) {
  const reduce = useReduce();
  return {
    ...REVEAL_ATTR,
    initial: reduce ? (false as const) : { opacity: 0, y: 12 },
    whileInView: { opacity: 1, y: 0 },
    viewport: { once: true, margin: "0px 0px -8% 0px" },
    transition: tween(reduce, 0.5, delay),
  };
}

/** Fade and rise 12px as it scrolls into view, once. `delay` staggers siblings. */
export function Reveal({
  children,
  delay = 0,
  className,
}: {
  children: ReactNode;
  delay?: number;
  className?: string;
}) {
  const reduce = useReduce();
  return (
    <motion.div
      {...REVEAL_ATTR}
      className={className}
      initial={reduce ? false : { opacity: 0, y: 12 }}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, margin: "0px 0px -8% 0px" }}
      transition={tween(reduce, 0.5, delay)}
    >
      {children}
    </motion.div>
  );
}

/** A bar that draws in from the left when it scrolls into view. Clip-path (paint only), so rounded ends stay crisp and nothing reflows. */
export function GrowIn({
  children,
  delay = 0,
  className,
  style,
}: {
  children?: ReactNode;
  delay?: number;
  className?: string;
  style?: CSSProperties;
}) {
  const reduce = useReduce();
  return (
    <motion.div
      {...REVEAL_ATTR}
      className={className}
      style={style}
      initial={reduce ? false : { clipPath: "inset(0 100% 0 0)" }}
      whileInView={{ clipPath: "inset(0 0% 0 0)" }}
      viewport={{ once: true, margin: "0px 0px -8% 0px" }}
      transition={tween(reduce, 0.8, delay)}
    >
      {children}
    </motion.div>
  );
}

/**
 * A formatted figure that counts up to itself once, when first seen. The
 * count ends on the original string from the report's formatter, never on a
 * re-formatted number. Words and anything unparsable ("left", "—") are shown
 * as they are. A screen-reader copy carries the final value so nobody hears
 * the intermediate numbers.
 */
export function CountUp({ text, className, delay = 0 }: { text: string; className?: string; delay?: number }) {
  const reduce = useReduce();
  const figure = parseFigure(text);
  const ref = useRef<HTMLSpanElement>(null);
  const seen = useInView(ref, { once: true, margin: "0px 0px -8% 0px" });
  const progress = useMotionValue(reduce ? 1 : 0);
  const shown = useTransform(progress, (p) => (figure && p < 1 ? figureAt(figure, p) : text));
  useEffect(() => {
    if (reduce || !figure || !seen) return;
    const controls = animate(progress, 1, { duration: 1.1, delay, ease: EASE_OUT });
    return () => controls.stop();
    // `figure` is rebuilt from `text` each render; `text` is the real dependency.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [reduce, seen, text, delay, progress]);
  if (!figure) return <span className={className}>{text}</span>;
  return (
    <span ref={ref} className={className}>
      {/* Paper does not wait for a count: it gets the final figure, or a figure not yet scrolled to would print as 0. */}
      <motion.span aria-hidden="true" className="print:hidden">
        {shown}
      </motion.span>
      <span className="sr-only print:not-sr-only">{text}</span>
    </span>
  );
}
