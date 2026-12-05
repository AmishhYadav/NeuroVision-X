// The sticky right-hand half of the report page: the digital twin, directed by
// whichever chapter or row the reader is at, with the HUD over it.
//
// ONE BrainTwinScene lives here for the whole page. It is lazy-loaded so the
// report text never waits on three.js, and it is only mounted once its data
// (volumes, mask, atlas) is in; until then the stage shows a placeholder, and
// if the data cannot be had it says so quietly - the report reads the same
// without it.
import { Brain } from "lucide-react";
import { motion } from "motion/react";
import { lazy, Suspense } from "react";
import type { TwinShot } from "../../lib/twinShots";
import { StageHud, type HudProps } from "./StageHud";
import { useReduce } from "./motion";
import type { ReportTwin } from "./useReportTwin";

const BrainTwinScene = lazy(() =>
  import("../../components/BrainTwinScene").then((m) => ({ default: m.BrainTwinScene })),
);

/** The brain outline breathing and one scan line falling, both transform/opacity, still under reduced motion. */
function StagePlaceholder({ message }: { message: string }) {
  const reduce = useReduce();
  return (
    <div role="status" className="absolute inset-0 flex flex-col items-center justify-center gap-3 overflow-hidden">
      {!reduce && (
        <motion.div
          aria-hidden="true"
          className="pointer-events-none absolute inset-0 border-t border-brand-primary/30"
          initial={{ y: "-4%" }}
          animate={{ y: "100%" }}
          transition={{ duration: 3.2, repeat: Infinity, ease: "linear" }}
        />
      )}
      <motion.div
        aria-hidden="true"
        className="text-text-dim"
        animate={reduce ? undefined : { opacity: [0.35, 0.9, 0.35], scale: [0.98, 1, 0.98] }}
        transition={{ duration: 2.8, repeat: Infinity, ease: "easeInOut" }}
      >
        <Brain size={72} strokeWidth={1} />
      </motion.div>
      <p className="text-xs text-text-dim">{message}</p>
    </div>
  );
}

export function TwinStage({ twin, shot, hud }: { twin: ReportTwin; shot: TwinShot; hud: HudProps }) {
  const unavailable = twin.status === "unavailable";
  return (
    <aside
      aria-label="3D view of this case, following the chapter you are reading"
      // Phones: pinned to the top, above the chapters (order-first), 42% of the screen. Wide: the right grid column,
      // sticky and full height. z-20 on phones keeps scrolling text behind it.
      // Unavailable: a one-line strip at every width (on a wide screen the page drops its second column, so the
      // strip runs across the top above a centred report instead of leaving a tall empty pane). `lg:relative`, not static:
      // the strip's content is absolutely positioned and must stay inside it.
      className={`sticky top-0 z-20 order-first isolate overflow-hidden border-b border-surface-seam bg-surface-viewport print:hidden ${
        unavailable
          ? "h-16 lg:relative lg:col-start-1 lg:row-start-1 lg:h-14"
          : "h-[42dvh] lg:z-0 lg:order-none lg:col-start-2 lg:row-start-1 lg:h-dvh lg:self-start lg:border-b-0 lg:border-l"
      }`}
    >
      <div className="absolute inset-0">
        {twin.status === "ready" && twin.input ? (
          <Suspense fallback={<StagePlaceholder message="Building the 3D view…" />}>
            <BrainTwinScene
              input={twin.input}
              atlas={twin.atlas}
              shot={shot}
              chrome="minimal"
              allowZoom={false}
              // Same placeholder as before the data arrived, so the stage does not swap to the scene's plain sentence while it meshes.
              loadingSlot={<StagePlaceholder message="Building the 3D view…" />}
            />
          </Suspense>
        ) : unavailable ? (
          <p
            role="status"
            className="flex h-full items-center justify-center px-6 text-center text-xs text-text-dim lg:text-sm"
          >
            The 3D view could not be built for this case. The report reads the same without it.
          </p>
        ) : (
          <StagePlaceholder message="Building the 3D view…" />
        )}
      </div>
      {!unavailable && <StageHud {...hud} />}
      {/* The caption as a live region, so a screen reader hears what the picture is showing. */}
      <p className="sr-only" role="status" aria-live="polite">
        {hud.chapter ? `${hud.chapter.title}. ` : ""}
        {hud.caption}
      </p>
    </aside>
  );
}
