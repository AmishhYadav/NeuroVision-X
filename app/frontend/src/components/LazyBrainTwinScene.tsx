import { lazy, Suspense } from "react";
import type { BrainTwinSceneProps } from "./BrainTwinScene";
import { TwinPlaceholder } from "./workspace/TwinPlaceholder";

// three.js and React Three Fiber are ~190 kB gzipped. Loading the scene on
// demand keeps them off the pages that open without a 3D view (the clinical
// upload screen, the empty case viewer); they download when a study or case
// first mounts its twin. The report page does the same in TwinStage.
const Scene = lazy(() => import("./BrainTwinScene").then((m) => ({ default: m.BrainTwinScene })));

/**
 * BrainTwinScene, fetched on first use. Same props. While the code arrives it
 * shows the workspace's own "reconstructing" placeholder, so the stage is
 * never blank and the later hand-off to the scene's own loading slot looks the
 * same.
 */
export function LazyBrainTwinScene(props: BrainTwinSceneProps) {
  return (
    <Suspense fallback={<TwinPlaceholder />}>
      <Scene {...props} />
    </Suspense>
  );
}
