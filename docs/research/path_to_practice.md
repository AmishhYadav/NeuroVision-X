# From this prototype to doctors using it

**Written 2026-12-31 (IST) by Claude for the author and their teacher.** Sources are primary documents read for this
page (list at the end). Where a line is my reading and not a ruling, it says so. This is not legal advice.

## The answer first

Today NeuroVision-X is a research and teaching tool. Between it and use on patients stand four things that no further
training run can replace: **a hospital partner, an ethics approval, an audit on that hospital's own studies, and a
licence.** The first real step is small: one neuroradiologist, about 100 past studies, one approval. The program for
the audit exists already (`scripts/audit_studies.py`: a folder of examinations in, two answers out).

## What the rules in India say

The regulator (CDSCO) published its final guidance on medical device software in July 2026 [1].

| Question | What the guidance says | For us |
|---|---|---|
| Is it a medical device? | Software that analyses images to help diagnosis is one. Software "solely intended for medical teaching/training/educational purposes" is not (§5.2) | Today: teaching and research, and it must be described that way. The day it is offered for care, it is a device |
| Which class? | Table 2: how serious the condition is, against what the software's output is used for. Critical and "drives clinical management": C. Critical and "informs": B. Critical and "treatment or diagnosis": D (§7.1) | A brain tumour is a critical condition, so **most likely class C** (my reading; the regulator confirms the class on application) |
| May a hospital try it? | A test licence (form MD-12, granted as MD-13) covers investigation, test, evaluation, demonstration and training. A clinical investigation of a new device needs its own permission (§12.1, §12.2) | Needed before the tool's output reaches anyone who treats the patient. Ask CDSCO whether a silent run needs it too |
| What about data from abroad? | Models trained outside India need a justification for Indian use, evidence across Indian subgroups, and the make-up of every dataset (§12.4 G, H) | All our training data are from abroad. This gap is real and only Indian studies close it |
| What must stay under control? | A quality system (ISO 13485), software life cycle (IEC 62304), risk file (ISO 14971), usability (IEC 62366-1), security (IEC 81001-5-1), a list of all software parts, monitoring after release, a procedure for model changes (§8, §9, §12.5) | No quality system exists. A first draft of the risk file does (`risk_file_draft.md`, 18 risks, most with a measured rate). Versioned code, tests, a fixed model and logged decisions are a start |

The Indian Council of Medical Research adds [2]: an ethics committee must approve even past data; it may waive consent
when the data are anonymised and the risk is minimal; validation must use data independent of training, preferably
prospective, and must include how usable the tool is.

## What the tool can show today, and what it cannot

| Need | State |
|---|---|
| Says no when it should not be used | Refuses children, treated patients, missing sequences, mixed patients, thick slices and masks it does not trust. It still passed 11 of 12 unusable masks from sub-Saharan Africa: **the gate is not a safety net** |
| Works from raw hospital files | It reads them. How well is being measured now on 116 whole examinations (`hospital_studies_protocol.md`). The 90 "real" studies used before had their skull removed by the challenge that published them, which we found out on 2026-12-31 |
| A volume with an honest range | Built and measured on 617 patients from five cohorts. Useful for whole tumour (upper end about 1.4 to 1.7 times the lower), not yet for the core |
| Scans after surgery | Refused today. A model for them is in training |
| Fits the hospital's picture system | Writes DICOM segmentations. No link to a PACS, no user accounts, one study at a time |
| Evidence in Indian patients | **None** |
| Evidence with doctors | **None.** A reading kit is ready: one folder, no installation, the reader's own two diameters first, then two outlines side by side, blinded (`reader_study_protocol_draft.md`) |

## The way there

| Stage | What happens | Size | Go on when |
|---|---|---|---|
| **0. A reading on public scans** | Two radiologists judge the program's outlines against the reference, without knowing which is which, and measure each tumour themselves first. No hospital data. Draft: `reader_study_protocol_draft.md` | 52 cases, about three hours per reader | They accept the program's outlines about as often as the reference; where they do not, we know why |
| **1. Audit on past studies** | One hospital, anonymised past studies, ethics approval with consent waiver. A neuroradiologist first confirms that their idea of "tumour core" matches ours, then outlines or corrects masks. Two commands do the rest: `scripts/audit_studies.py run` reads the hospital's folder, `compare` answers the two questions | 100 consecutive adults | The volume range holds for whole tumour, and fewer than 1 in 10 studies fails without a warning |
| **2. Silent run** | The tool processes every new study for about three months. Nobody treating the patient sees the result. The `run` command of stage 1, called every night on the folder where the archive drops new studies, reads only what is new; no further program is needed | 100 or more, consecutive | Same numbers as stage 1 on new patients; refusals and run time are acceptable |
| **3. Use under supervision** | Radiologists read with and without the tool. Report by DECIDE-AI [3] | set by the study design | It saves time or finds change earlier, and errors are caught by the reader |
| **4. Licence** | Quality system, risk file, clinical evidence, class C application | | Not before stage 3 |

**Why 100 patients.** Our rule calls a 90% range "holds" only if the 95% interval of the miss share stays at or below
10%. With 100 patients that allows 4 misses, and it succeeds in 82 to 95% of audits if the true miss share is 2 to 3%.
With 60 it allows one miss. A range that really fails (one patient in four outside) is caught with 60 patients in 85%
of audits. Labelling costs about an hour per case from scratch and less than half of that when a mask is corrected
(literature values in `recalibration_cost_protocol.md`), so 100 cases are roughly 50 to 100 hours of an expert's time.

**Why a silent run and not straight to use.** A published kidney-ultrasound model fell from an AUC of 0.90 to 0.50 when
it first ran silently on new patients, and was repaired before anyone relied on it [4]. Our own numbers
got worse on most data that came from somewhere new.

A draft protocol for stage 1, to be changed and signed by the people in charge: `hospital_audit_protocol_draft.md`.

## Three steps only the author can take

1. Find one neuroradiologist, through the college or the teacher, and show them the tool. Ask one question first: "Is this what you
   would outline as tumour core?" Then ask whether they and one colleague would do the reading of stage 0.
2. Ask that hospital's ethics committee which form it uses for anonymised past images with a consent waiver.
3. Agree who owns what: the college, the hospital and the author, before any data move.

## What must not be said until then

"Clinically validated", "for clinical use", "approved", or any sentence that puts the tool between a patient and a
decision. The paper, the page and the report all say research use only. Keep it so.

## Sources

1. CDSCO, *Guidance Document on Medical Device Software*, CDSCO/MD/GD/MDSW/01/2026, final version July 2026.
   <https://www.cdsco.gov.in/opencms/export/sites/CDSCO_WEB/Pdf-documents/Guidance-document-on-Medical-Device-Software-under-MDR-2017.pdf>
2. ICMR, *Ethical Guidelines for Application of Artificial Intelligence in Biomedical Research and Healthcare*, 2023.
   <https://www.icmr.gov.in/icmrobject/custom_data/pdf/Ethical-guidelines/Ethical_Guidelines_AI_Healthcare_2023.pdf>
3. Vasey et al., *Reporting guideline for the early stage clinical evaluation of decision support systems driven by
   artificial intelligence: DECIDE-AI*, BMJ 2022;377:e070904.
4. Kwong et al., *The silent trial: the bridge between bench-to-bedside clinical AI applications*, Front Digit Health
   2022;4:929508.
