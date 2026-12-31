// The top of a clinical job's report: whose scan it is, the job code under it
// and the gate verdict. When the report carries its `clinical` block, all of it
// comes from the report itself, with age, earlier treatment and the reasons for
// the verdict. Older reports take the name and verdict from the job, read once;
// if it cannot be, the heading stays generic.
import { useEffect, useState } from "react";
import { getClinicalJob, type ClinicalJob, type ReportClinical } from "../../api";
import { isSecondModel, modelName } from "../../lib/afterTreatment";
import { diseaseWords, formatAge, treatmentWords } from "../../lib/clinicalFormat";
import { NO_PATIENT_ID, NO_SCAN_DATE } from "../../lib/studyName";
import { StudyName } from "../clinical/StudyName";
import { GatePill } from "./GatePill";

function VerdictReasons({ gate }: { gate: ReportClinical["gate"] }) {
  if (gate.reasons.length === 0) {
    return (
      <p className="mt-2 max-w-[60ch] text-sm leading-relaxed text-text-secondary">
        {gate.decision === "proceed" ? "No check raised a concern." : "No reason is recorded for this verdict."}
      </p>
    );
  }
  return (
    <ul aria-label="Reasons for the verdict" className="mt-2 max-w-[60ch]">
      {gate.reasons.map((r) => (
        <li key={r.signal} className="mt-1 text-sm leading-relaxed text-text-secondary">
          {r.message}
        </li>
      ))}
    </ul>
  );
}

function StudyFacts({ study, model }: { study: ReportClinical["study"]; model: string | null }) {
  return (
    <dl className="mt-4 flex flex-wrap gap-x-8 gap-y-3">
      <div>
        <dt className="eyebrow">Age</dt>
        <dd className="mt-1 text-sm text-text-primary">{formatAge(study)}</dd>
      </div>
      <div>
        <dt className="eyebrow">Earlier surgery or radiotherapy</dt>
        <dd className="mt-1 text-sm text-text-primary">{treatmentWords(study.prior_treatment)}</dd>
      </div>
      {study.diagnosis !== null && (
        <div>
          <dt className="eyebrow">Disease, as told at upload</dt>
          <dd className="mt-1 text-sm text-text-primary">{diseaseWords(study.diagnosis)}</dd>
        </div>
      )}
      {/* Only for the second model: the notice itself is among the verdict's reasons above. */}
      {model !== null && isSecondModel(model) && (
        <div>
          <dt className="eyebrow">Model used</dt>
          <dd className="mt-1 text-sm text-text-primary">{modelName(model)}, for scans after treatment</dd>
        </div>
      )}
    </dl>
  );
}

export function JobHeading({ jobId, clinical }: { jobId: string; clinical?: ReportClinical }) {
  const [job, setJob] = useState<ClinicalJob | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    getClinicalJob(jobId, controller.signal)
      .then((found) => {
        if (!controller.signal.aborted) setJob(found);
      })
      .catch(() => {
        /* no name and no pill: both are on the study page too */
      });
    return () => controller.abort();
  }, [jobId]);

  return (
    <>
      <h1 className="mt-1.5 font-heading text-[1.5rem] leading-tight font-semibold text-text-primary sm:text-[1.75rem]">
        {clinical && !clinical.study.patient_id && !clinical.study.study_date ? (
          // The files were read and hold neither, so this is not StudyName's dimmed "not read".
          `${NO_PATIENT_ID}, ${NO_SCAN_DATE}`
        ) : clinical ? (
          <StudyName job={{ ...clinical.study, ingest_result: null }} />
        ) : job ? (
          <StudyName job={job} />
        ) : (
          "Study report"
        )}
      </h1>
      {/* The whole code, not the short one: it is what finds this study on disk (and the e2e check reads it). */}
      <p className="mt-2 font-mono text-xs break-all text-text-dim">Study {jobId}</p>
      <div className="mt-3 empty:hidden">
        <GatePill decision={clinical?.gate.decision ?? job?.gatekeeper_decision?.decision ?? null} />
      </div>
      {clinical && (
        <>
          <VerdictReasons gate={clinical.gate} />
          <StudyFacts study={clinical.study} model={clinical.software.model} />
        </>
      )}
    </>
  );
}
