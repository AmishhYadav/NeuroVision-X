import { Entrance } from "../../../components/workspace/motionKit";
import { GHOST_BUTTON, SECONDARY_BUTTON } from "./ui";

/**
 * Between a job id appearing (an upload just succeeded, or `?job=` was opened)
 * and the first status arriving. Shaped like the screens that follow (a
 * heading line, a bar) so nothing jumps; if the job could not be fetched at
 * all, it says so and offers a way out instead of staying blank.
 */
export function OpeningView({ error, onBack }: { error: string | null; onBack: () => void }) {
  if (error) {
    return (
      <div className="mx-auto flex max-w-3xl flex-col gap-5 px-4 py-12 sm:px-6">
        <div role="alert" className="flex flex-col gap-3">
          <h1 className="font-heading text-2xl font-semibold">This study could not be opened</h1>
          <p className="text-base leading-relaxed text-text-secondary">{error}</p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button type="button" className={SECONDARY_BUTTON} onClick={() => window.location.reload()}>
            Try again
          </button>
          <button type="button" className={GHOST_BUTTON} onClick={onBack}>
            Back to all studies
          </button>
        </div>
      </div>
    );
  }
  return (
    <Entrance order={0} className="mx-auto flex max-w-6xl flex-col gap-6 px-4 py-12 sm:px-6">
      <div role="status" aria-label="Opening study" className="flex flex-col gap-5">
        <span className="h-8 w-64 max-w-full rounded bg-surface-raised motion-safe:animate-pulse" />
        <span className="h-1.5 w-full rounded-full bg-surface-raised motion-safe:animate-pulse" />
      </div>
    </Entrance>
  );
}
