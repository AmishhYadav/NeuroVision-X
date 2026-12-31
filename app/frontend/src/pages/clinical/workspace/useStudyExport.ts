import { useState, type RefObject } from "react";
import { exportClinicalJob } from "../../../api";
import { triggerBlobDownload } from "../../../lib/download";
import { captureCanvas, findTwinCanvas, snapshotFilename } from "../../../lib/twinSnapshot";

/**
 * Downloads a job's export bundle (report.json, report.md, dicom-seg.dcm, dicom-sr.dcm,
 * job.json and, when possible, one twin snapshot).
 *
 * A failed snapshot must never block the rest of the bundle - the report and
 * DICOM-SEG are the point of an export - so a capture failure (the twin has
 * not painted yet, or the browser dropped the WebGL context) is logged and
 * treated as "no snapshot", never shown as an export error. `twinHostRef`
 * points at the element wrapping the one live twin. The snapshot is taken only
 * while the twin is on the big stage: from the filmstrip its canvas is a
 * thumbnail, and a thumbnail-sized picture would be worse than none.
 */
export function useStudyExport(jobId: string, twinHostRef: RefObject<HTMLDivElement | null>, twinOnStage: boolean) {
  const [exporting, setExporting] = useState(false);
  const [exportError, setExportError] = useState<string | null>(null);

  async function exportStudy() {
    setExporting(true);
    setExportError(null);
    try {
      const snapshots: { blob: Blob; filename: string }[] = [];
      if (twinOnStage && twinHostRef.current) {
        const canvas = findTwinCanvas(twinHostRef.current);
        if (canvas) {
          try {
            snapshots.push({ blob: captureCanvas(canvas), filename: snapshotFilename(jobId, "twin") });
          } catch (captureErr) {
            console.warn("export: twin snapshot capture failed, bundling without one", captureErr);
          }
        }
      }
      const { blob, filename } = await exportClinicalJob(jobId, snapshots);
      triggerBlobDownload(blob, filename);
    } catch (err) {
      setExportError(err instanceof Error ? err.message : "Export failed.");
    } finally {
      setExporting(false);
    }
  }

  return { exporting, exportError, exportStudy };
}
