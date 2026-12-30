// Which software made a clinical report, and what became of its DICOM
// segmentation. Sits in "Full technical data"; a closed <details> does not
// print, so the same two tables have a paper-only copy.
import type { ReportClinical } from "../../api";
import { CLINICAL_REGIONS, NOT_RECORDED, formatMl, softwareRows } from "../../lib/clinicalFormat";
import { KvTable } from "./KvTable";

function segmentationRows(seg: ReportClinical["segmentation_object"]): [string, string][] {
  const written = seg.status === "written";
  const native = seg.native_volumes_mm3;
  return [
    ["Status", written ? "written" : "not written"],
    ...(!written || seg.reason ? [["Reason", seg.reason ?? NOT_RECORDED] as [string, string]] : []),
    ...(native
      ? CLINICAL_REGIONS.map(({ key, name }): [string, string] => [
          `${name}, scanner's own grid`,
          formatMl(native[key]),
        ])
      : [["Volumes on the scanner's own grid", NOT_RECORDED] as [string, string]]),
  ];
}

export function ClinicalProvenance({ clinical }: { clinical: ReportClinical }) {
  return (
    <>
      <KvTable title="Software" rows={softwareRows(clinical.software)} wrap />
      <KvTable title="DICOM segmentation" rows={segmentationRows(clinical.segmentation_object)} wrap />
    </>
  );
}

export function ClinicalPrintProvenance({ clinical }: { clinical: ReportClinical }) {
  return (
    <div data-print-provenance="" className="hidden border-t border-surface-seam py-8 print:grid print:gap-6">
      <ClinicalProvenance clinical={clinical} />
    </div>
  );
}
