import { useState } from "react";
import { ClinicalUploadPanel } from "../ClinicalUploadPanel";
import { PreviousStudies } from "../PreviousStudies";
import { SeriesMatrix } from "../SeriesMatrix";
import { Entrance } from "../../../components/workspace/motionKit";
import { GateGuide } from "./GateGuide";
import { PipelineTrack } from "./PipelineTrack";
import { useSecondModelAvailable } from "../../../hooks/useSecondModelAvailable";
import { SECOND_MODEL } from "../../../lib/afterTreatment";
import type { PriorTreatment } from "../../../api";
import type { StudyUpload } from "../../../lib/uploadQuestions";

/**
 * Screen (a): no job yet. One hero action (the drop target), then the quiet
 * reading: what the pipeline will do, what series it needs, how the gate
 * decides. Previous studies sit in a column beside it on a wide screen and
 * right under the drop target on a phone, because reopening a study is the
 * other thing people come here to do.
 */
export function UploadView({
  onCreated,
  onOpen,
}: {
  onCreated: (jobId: string, upload: StudyUpload) => void;
  onOpen: (jobId: string) => void;
}) {
  // Held here because the preview of the steps depends on it too.
  const [answer, setAnswer] = useState<PriorTreatment | null>(null);
  const secondModelAvailable = useSecondModelAvailable(answer === "yes");

  return (
    <div className="mx-auto flex max-w-6xl flex-col gap-14 px-4 py-8 sm:px-6 sm:py-12">
      <div className="grid gap-x-12 gap-y-12 lg:grid-cols-[minmax(0,1fr)_22rem]">
        <div className="flex min-w-0 flex-col gap-8">
          <Entrance order={0}>
            <h1 className="font-heading text-3xl font-semibold sm:text-4xl">DICOM study ingest</h1>
            <p className="mt-3 max-w-2xl text-base leading-relaxed text-text-secondary">
              Upload one patient's DICOM study as a .zip. It is checked, registered to the SRI24 atlas, segmented, and
              then judged by a gate that can refuse it.
            </p>
          </Entrance>
          <Entrance order={1}>
            <ClinicalUploadPanel
              onJobCreated={onCreated}
              answer={answer}
              onAnswer={setAnswer}
              secondModelAvailable={secondModelAvailable}
            />
          </Entrance>
        </div>

        <Entrance order={2} className="min-w-0 lg:border-l lg:border-surface-seam lg:pl-10">
          {/* Mounts only on this screen, so coming back to it refetches. */}
          <PreviousStudies onOpen={onOpen} />
        </Entrance>
      </div>

      <Entrance order={3}>
        <section aria-labelledby="next-heading">
          <h2 id="next-heading" className="font-heading text-base font-semibold">
            What happens next
          </h2>
          <p className="mb-6 text-sm text-text-dim">Eight fixed steps, from upload to report.</p>
          <PipelineTrack model={secondModelAvailable ? SECOND_MODEL : undefined} />
        </section>
      </Entrance>

      <Entrance order={4} className="border-t border-surface-seam pt-8">
        <div className="grid gap-10 sm:grid-cols-2 lg:max-w-4xl">
          <div>
            <SeriesMatrix job={null} />
            <p className="mt-4 text-sm text-text-secondary">
              Atlas space <span className="font-mono">SRI24</span>
            </p>
          </div>
          <GateGuide />
        </div>
      </Entrance>
    </div>
  );
}
