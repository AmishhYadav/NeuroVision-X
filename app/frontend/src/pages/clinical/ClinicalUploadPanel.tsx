import { FileArchive } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { useRef, useState, type DragEvent } from "react";
import { UploadReady } from "./intake/UploadReady";
import { useStudyUpload } from "./intake/useStudyUpload";
import { PRIMARY_BUTTON } from "./intake/ui";
import { tween, useReduce } from "../../components/workspace/motionKit";
import type { Diagnosis, PriorTreatment } from "../../api";
import type { StudyUpload } from "../../lib/uploadQuestions";

interface ClinicalUploadPanelProps {
  onJobCreated: (jobId: string, upload: StudyUpload) => void;
  /** Whether this patient was treated before the scan; null until answered. */
  answer: PriorTreatment | null;
  onAnswer: (answer: PriorTreatment | null) => void;
  /** True when the server has a model for scans after treatment and the answer is "Yes". */
  secondModelAvailable: boolean;
}

/**
 * The upload screen's one big action: a drop target for a DICOM study `.zip`.
 *
 * It answers a drag: the accent border draws itself around the box, the icon
 * lifts and the words become "Release to upload". Without a pointer there is
 * still a real "Browse files" button. Once a file is chosen the same box turns
 * into a ready state (name, size, "Start pipeline") instead of adding a second
 * card, so there is exactly one primary button at any moment. That state also
 * asks for what only the uploader knows (`UploadReady`): the patient's age,
 * optionally, and earlier treatment and the disease, which must be answered.
 *
 * The file input is hidden but labelled; the button opens it. Motion is
 * transform/opacity/clip-path only, and reduced motion drops the lift and the
 * draw (the colour change still shows the drag).
 */
export function ClinicalUploadPanel({
  onJobCreated,
  answer,
  onAnswer,
  secondModelAvailable,
}: ClinicalUploadPanelProps) {
  const reduce = useReduce();
  const [file, setFile] = useState<File | null>(null);
  const [age, setAge] = useState("");
  const [diagnosis, setDiagnosis] = useState<Diagnosis | null>(null);
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);
  const { submitting, error, setError, submit } = useStudyUpload(onJobCreated);

  // A different file may be a different patient, so what was said about the last one is dropped.
  function choose(next: File | null) {
    setFile(next);
    setAge("");
    setDiagnosis(null);
    onAnswer(null);
    setError(null);
  }

  function handleDrop(e: DragEvent<HTMLDivElement>) {
    e.preventDefault();
    setDragging(false);
    const files = Array.from(e.dataTransfer.files);
    if (files.length !== 1 || !files[0].name.toLowerCase().endsWith(".zip")) {
      setError("Drop a single .zip file.");
      return;
    }
    choose(files[0]);
  }

  const browse = () => inputRef.current?.click();

  return (
    <div className="flex flex-col gap-3">
      <div
        role="group"
        aria-label="Upload a DICOM study"
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={(e) => {
          // dragleave also fires when moving onto a child; only count leaving the box.
          const next = e.relatedTarget;
          if (!(next instanceof Node) || !e.currentTarget.contains(next)) setDragging(false);
        }}
        onDrop={handleDrop}
        className={`relative flex min-h-72 flex-col items-center justify-center gap-5 rounded-xl border-2 border-dashed px-6 py-12 text-center transition-colors duration-200 ${
          dragging ? "border-transparent bg-brand-primary/5" : "border-text-dim/40"
        }`}
      >
        {/* The solid accent border that "draws" across on drag-over (clip-path, paint only). */}
        <motion.span
          aria-hidden="true"
          className="pointer-events-none absolute -inset-0.5 rounded-xl border-2 border-brand-primary"
          initial={false}
          animate={{ clipPath: dragging ? "inset(0 0% 0 0)" : "inset(0 100% 0 0)" }}
          transition={tween(reduce, 0.4)}
        />

        <motion.span
          animate={{ y: dragging && !reduce ? -6 : 0, scale: dragging && !reduce ? 1.05 : 1 }}
          transition={tween(reduce, 0.3)}
          className="flex h-16 w-16 items-center justify-center rounded-xl border border-brand-primary/40 bg-brand-primary/10"
        >
          <FileArchive className="h-8 w-8 text-brand-primary" aria-hidden="true" />
        </motion.span>

        <div className="flex min-h-24 flex-col items-center justify-center gap-4">
          <AnimatePresence initial={false} mode="wait">
            <motion.div
              key={dragging ? "drag" : file ? "ready" : "idle"}
              initial={reduce ? false : { opacity: 0, y: 6 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0 }}
              transition={tween(reduce, 0.16)}
              className="flex max-w-full flex-col items-center gap-4"
            >
              {dragging ? (
                <>
                  <p className="font-heading text-2xl font-semibold">Release to upload</p>
                  <p className="text-sm text-text-secondary">One .zip file.</p>
                </>
              ) : file ? (
                <UploadReady
                  file={file}
                  age={age}
                  answer={answer}
                  diagnosis={diagnosis}
                  secondModelAvailable={secondModelAvailable}
                  submitting={submitting}
                  onAge={(next) => {
                    setAge(next);
                    setError(null);
                  }}
                  onAnswer={(next) => {
                    onAnswer(next);
                    setError(null);
                  }}
                  onDiagnosis={(next) => {
                    setDiagnosis(next);
                    setError(null);
                  }}
                  onSubmit={(upload) => void submit(upload)}
                  onBrowse={browse}
                />
              ) : (
                <>
                  <div>
                    <p className="font-heading text-2xl font-semibold">Drop a DICOM study (.zip)</p>
                    <p className="mt-1 text-sm text-text-secondary">One patient's raw DICOM study, zipped.</p>
                  </div>
                  <button type="button" onClick={browse} className={PRIMARY_BUTTON}>
                    Browse files
                  </button>
                </>
              )}
            </motion.div>
          </AnimatePresence>
        </div>

        <p className="text-xs text-text-dim">Accepts one .zip file: a single patient's DICOM study.</p>

        <input
          ref={inputRef}
          type="file"
          accept=".zip"
          aria-label="DICOM study (.zip)"
          className="hidden"
          onChange={(e) => {
            const picked = e.target.files?.[0] ?? null;
            if (picked && !picked.name.toLowerCase().endsWith(".zip")) {
              setError("Choose a .zip file.");
              return;
            }
            if (picked) choose(picked);
            // Picking the same file again after a change of mind must still fire.
            e.target.value = "";
          }}
        />
      </div>

      {error && (
        <p
          role="alert"
          className="rounded-lg border border-gate-caution/40 px-4 py-3 text-sm leading-relaxed text-text-primary"
        >
          {error}
        </p>
      )}
    </div>
  );
}
