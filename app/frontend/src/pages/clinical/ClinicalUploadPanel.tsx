import { FileArchive, Play } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { useRef, useState, type DragEvent } from "react";
import { useStudyUpload } from "./intake/useStudyUpload";
import { PRIMARY_BUTTON, GHOST_BUTTON } from "./intake/ui";
import { tween, useReduce } from "../../components/workspace/motionKit";

interface ClinicalUploadPanelProps {
  onJobCreated: (jobId: string, file: File, age: string) => void;
}

/** Bytes as B / KB / MB (1 decimal, base 1024). */
function formatBytes(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / (1024 * 1024)).toFixed(1)} MB`;
}

/**
 * The upload screen's one big action: a drop target for a DICOM study `.zip`.
 *
 * It answers a drag: the accent border draws itself around the box, the icon
 * lifts and the words become "Release to upload". Without a pointer there is
 * still a real "Browse files" button. Once a file is chosen the same box turns
 * into a ready state (name, size, "Start pipeline") instead of adding a second
 * card, so there is exactly one primary button at any moment. That state also
 * asks for the patient's age, optionally: anonymised DICOM usually has none, and
 * without one the gate can never do better than CAUTION.
 *
 * The file input is hidden but labelled; the button opens it. Motion is
 * transform/opacity/clip-path only, and reduced motion drops the lift and the
 * draw (the colour change still shows the drag).
 */
export function ClinicalUploadPanel({ onJobCreated }: ClinicalUploadPanelProps) {
  const reduce = useReduce();
  const [file, setFile] = useState<File | null>(null);
  const [age, setAge] = useState("");
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);
  const { submitting, error, setError, submit } = useStudyUpload(onJobCreated);

  function handleDrop(e: DragEvent<HTMLDivElement>) {
    e.preventDefault();
    setDragging(false);
    const files = Array.from(e.dataTransfer.files);
    if (files.length !== 1 || !files[0].name.toLowerCase().endsWith(".zip")) {
      setError("Drop a single .zip file.");
      return;
    }
    setError(null);
    setFile(files[0]);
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
                <>
                  <div className="min-w-0 max-w-full">
                    <p className="truncate font-mono text-base text-text-primary" title={file.name}>
                      {file.name}
                    </p>
                    <p className="tabular font-mono text-xs text-text-dim">{formatBytes(file.size)}</p>
                  </div>
                  <div className="flex flex-col items-center gap-1.5">
                    <label className="flex items-center gap-2 text-sm text-text-primary">
                      Patient age in years
                      <input
                        type="number"
                        inputMode="numeric"
                        min={0}
                        max={120}
                        value={age}
                        disabled={submitting}
                        aria-describedby="age-hint"
                        onChange={(e) => {
                          setAge(e.target.value);
                          setError(null);
                        }}
                        onKeyDown={(e) => {
                          if (e.key === "Enter") void submit(file, age);
                        }}
                        className="tabular min-h-9 w-20 rounded-lg border border-text-dim/40 bg-surface-panel px-2 text-center font-mono text-sm text-text-primary focus-visible:border-brand-primary pointer-coarse:min-h-touch"
                      />
                    </label>
                    <p id="age-hint" className="max-w-sm text-xs leading-relaxed text-text-dim">
                      Optional. Used only if the scan files carry no age. Without any age the result is marked Caution.
                    </p>
                  </div>
                  <div className="flex flex-wrap items-center justify-center gap-2">
                    <button
                      type="button"
                      className={PRIMARY_BUTTON}
                      disabled={submitting}
                      onClick={() => submit(file, age)}
                    >
                      <Play className="h-4 w-4" aria-hidden="true" />
                      {submitting ? "Uploading…" : "Start pipeline"}
                    </button>
                    <button type="button" className={GHOST_BUTTON} disabled={submitting} onClick={browse}>
                      Choose a different file
                    </button>
                  </div>
                </>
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
            setFile(picked);
            setError(null);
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
