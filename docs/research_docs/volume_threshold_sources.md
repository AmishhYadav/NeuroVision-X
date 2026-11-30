# Sources for the two "usable" bars (W2.5 source check, 2026-11-30)

For the author to read and decide. Claim concerned: C32 (and note 65). Quotes are verbatim from the
copies named below; line-break hyphens and typographic ligatures are repaired. Nothing here has been
added to the paper or to `refs.bib` except Menze et al. (`menze2015brats`) and Baid et al.
(`baid2021brats`).

## Short answer

| Bar | What the project wants to say | Verdict |
|---|---|---|
| Volume error at most 25% on WT and on ET | justified from response-assessment practice | **Not supported.** RANO's 25% is a different quantity, and RANO states 40% as the volumetric counterpart |
| Dice at least 0.7 | anchored on inter-rater Dice from the BraTS literature | **Not supported as an anchor.** The inter-rater figures give scale only; no source read here proposes a 0.7 pass/fail bar |

## A. The 25% volume bar

### A1. RANO 2010

Wen PY, Macdonald DR, Reardon DA, Cloughesy TF, Sorensen AG, Galanis E, DeGroot J, Wick W, Gilbert MR,
Lassman AB, Tsien C, Mikkelsen T, Wong ET, Chamberlain MC, Stupp R, Lamborn KR, Vogelbaum MA,
van den Bent MJ, Chang SM. Updated response assessment criteria for high-grade gliomas: Response
Assessment in Neuro-Oncology Working Group. *J Clin Oncol* 2010;28(11):1963-1972.
DOI 10.1200/JCO.2009.26.3541. PMID 20231676.

Copy read: the PDF posted on the US National Cancer Institute imaging site, retrieved from an Internet
Archive snapshot of that address (the publisher page refused automated access). The "greater than or
equal" sign is garbled by text extraction and is restored here.

Table 3, "Progression", p. 1969:

> "Defined by any of the following: ≥ 25% increase in sum of the products of perpendicular diameters
> of enhancing lesions compared with the smallest tumor measurement obtained either at baseline (if no
> decrease) or best response, on stable or increasing doses of corticosteroids; significant increase in
> T2/FLAIR nonenhancing lesion on stable or increasing doses of corticosteroids compared with baseline
> scan or best response after initiation of therapy not caused by comorbid events [...]"

"Role of volumetric and advanced MRI assessment", p. 1971:

> "However, the RANO Working Group and colleagues in neuroradiology do not believe that there is
> sufficient standardization and availability to recommend adoption of volumetric assessment of tumor
> volume at present."

### A2. RANO 2.0

Wen PY, van den Bent M, Youssef G, Cloughesy TF, Ellingson BM, Weller M, Galanis E, Barboriak DP,
de Groot J, Gilbert MR, Huang R, Lassman AB, Mehta M, Molinaro AM, Preusser M, Rahman R, Shankar LK,
Stupp R, Villanueva-Meyer JE, Wick W, Macdonald DR, Reardon DA, Vogelbaum MA, Chang SM. RANO 2.0:
update to the Response Assessment in Neuro-Oncology criteria for high- and low-grade gliomas in adults.
*J Clin Oncol* 2023;41(33):5187-5199. DOI 10.1200/JCO.23.01059. PMID 37774317. Full text read:
PMC10860967.

Section "Two-Dimensional Versus Volumetric Assessment":

> "Two-dimensional tumor measurement will remain the recommended primary measurement, but volumetric
> measurements can be used if available. Importantly, for any specific trial, two-dimensional or
> volumetric measurements should be prespecified for all treated patients to optimize consistency. The
> proposed cutoff for partial response (PR) will be a 65% reduction in volume to be consistent with the
> 50% reduction in area with the current criteria, and 40% increase in volume will constitute
> progression to be consistent with the 25% increase in area (Data Supplement, Table S2)."

Section "Definition of Radiologic Response and Progression":

> "PD is defined as ≥25% increase in the sum of products of perpendicular diameters of all measurable
> target lesions or ≥40% in volume compared with the smallest tumor measurements at either pretreatment
> baseline or after initiation of therapy."

Section "Evaluation of Nonenhancing Progression in Patients With Glioblastoma":

> "Given the limited value of evaluating nonenhancing progression in enhancing glioblastoma, we
> recommend removing it from the criteria for determining progression from most trials."

The Data Supplement (Table S2) was not opened.

### A3. Modified RANO

Ellingson BM, Wen PY, Cloughesy TF. Modified criteria for radiographic response assessment in
glioblastoma clinical trials. *Neurotherapeutics* 2017;14(2):307-320.
DOI 10.1007/s13311-016-0507-6. PMID 28108885. Text read: PMC5398984.

Section "Detailed Definitions Used for Modified Radiographic Response Assessment Criteria"
(reference markers removed):

> "Progressive Disease (PD): Defined by any of the following: At least two sequential scans separated
> by at ≥4 weeks both exhibiting ≥25% increase in sum of products of perpendicular diameters or ≥40%
> increase in total volume of enhancing lesions."

> "Partial Response (PR): Requires all of the following: ≥50% decrease in sum of products of
> perpendicular diameters or ≥65% decrease in total volume of all measurable enhancing lesions compared
> with baseline, sustained for at least 4 weeks."

### Verdict on 25%

The sources do not support "25% volume error is justified by response-assessment practice".

1. **Different measure.** RANO's 25% is on the sum of products of perpendicular diameters, a
   two-dimensional quantity.
2. **The volumetric counterpart is given, and it is 40%** (progression) and 65% (partial response).
   Arithmetic (not quoted from a source), assuming the same relative change in every direction: +25% in area is
   +39.8% in volume (1.25^1.5 = 1.398), and a 25% volume change is about 16% in area
   (1.25^(2/3) = 1.160).
3. **Different question.** RANO measures change in one patient between scans. It says nothing about
   how far an automatic mask may be from a reference mask on the same scan.
4. **Different region.** The threshold is applied to measured lesions, not to a whole-tumour label. RANO
   2010 and modified RANO state it for enhancing tumour; RANO 2010 treats T2/FLAIR progression as a
   "significant increase" with no number, and RANO 2.0 recommends removing non-enhancing progression for
   enhancing glioblastoma in most trials. RANO 2.0 does allow measurable non-enhancing target lesions
   ("For studies evaluating both enhancing and nonenhancing tumors, a maximum of two measurable enhancing
   and two measurable nonenhancing lesions can be identified as target lesions."), with the same change
   thresholds, so do not write that RANO has no non-enhancing threshold. No source read here gives a
   threshold for whole-tumour volume including oedema.

Options, in the order I would take them:

- **Call it what it is** (no new analysis): "As a second, descriptive definition we required the
  relative volume error to be at most 25% on WT and on ET. The value is our choice. It is not a
  response criterion: RANO's 25% applies to the increase over time in the product of perpendicular
  diameters of enhancing tumour, for which RANO 2.0 gives 40% as the volumetric counterpart."
- Add a 40% sensitivity row. That is a new analysis, made after the 25% result was seen, and would have
  to be labelled so.
- Do not write "RANO-based", "clinically accepted" or "the RANO threshold". Even "RANO-motivated" is
  weak, because points 2 to 4 all separate the two quantities.

`MasterPlan.md` W2.5 asks for the volume definition to be "justified from response-assessment
practice". On these sources that cannot be done; the wording in the plan, in C32 and at the two
`TODO(author)` comments in the paper (`05_results.tex`, `07_limitations.tex`) needs the author's
decision.

## B. The 0.7 Dice bar

### B1. Menze et al. 2015

Menze BH, Jakab A, Bauer S, et al. The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS).
*IEEE Trans Med Imaging* 2015;34(10):1993-2024. DOI 10.1109/TMI.2014.2377694. PMID 25494501.
Text read: PMC4833122 (page numbers not given there, so sections are cited).

Abstract:

> "Quantitative evaluations revealed considerable disagreement between the human raters in segmenting
> various tumor sub-regions (Dice scores in the range 74%-85%), illustrating the difficulty of this
> task."

Section IV.A, "Inter-Rater Variability of Manual Segmentations":

> "Fig. 5 analyzes the inter-rater variability in the four-label manual segmentations of the training
> scans (30 cases, four different raters), as well as of the final off-site test scans (15 cases, three
> raters)."

> "So we use the inter-rater variation as an unbiased proxy that we compare with the algorithmic
> segmentations in the remainder. This sets the bar that has to be passed by an algorithm to Dice
> scores in the high 80% for the whole tumor region (median 87%), to scores in the high 80% for “core”
> region (median 94% for high-grade, median 82% for low-grade), and to average scores in the high 70%
> for “active” tumor region (median 77%) (Fig. 5, table at the bottom)."

> "We note that on all datasets and in all three segmentation tasks the dispersion of the Dice score
> distributions is quite high, with standard deviations of 10% and more in particular for the most
> difficult tasks (tumor core in low-grade patients, active core in high-grade patients), underlining
> the relevance of comparing the distributions rather than comparing summary statistics [...]"

Section V.A:

> "The rather low scores for inter-rater variability (Dice scores in the range 74%–85%) indicate that
> the segmentation problem was difficult even for expert human raters."

Fig. 5, table (read from the figure image; Dice in %). "Active" is scored on high-grade cases only.

| Comparison | Statistic | Whole (all / LG / HG) | Core (all / LG / HG) | Active |
|---|---|---|---|---|
| Rater vs rater | mean ± std | 85±8 / 84±2 / 88±2 | 75±24 / 67±28 / 93±3 | 74±13 |
| Rater vs rater | median ± mad | 87±6 / 83±1 / 88±3 | 86±11 / 82±7 / 94±3 | 77±9 |
| Rater vs fused | mean ± std | 91±6 / 92±3 / 93±1 | 86±19 / 80±27 / 96±2 | 85±10 |
| Rater vs fused | median ± mad | 93±3 / 93±3 / 94±1 | 94±5 / 90±6 / 96±2 | 88±7 |

### B2. Baid et al. 2021 (the data this project uses)

Baid U, Ghodasara S, Mohan S, et al. The RSNA-ASNR-MICCAI BraTS 2021 Benchmark on Brain Tumor
Segmentation and Radiogenomic Classification. arXiv:2107.02314. Limitations discussion, p. 14 of the
arXiv PDF:

> "the tumor feature segmentations of each case are refined by a single annotator with an iterative
> process with a group of approvers, until approval from the latter, and hence the potential
> inter-rater agreement can not be assessed."

### Verdict on 0.7

- Supported: "in the BraTS 2012-2013 data, mean Dice between expert raters was 0.85 for whole tumour,
  0.75 for core and 0.74 for active tumour". 0.7 lies below those three means.
- Not supported: that 0.7 follows from them, or that Menze et al. propose or validate a 0.7 pass/fail
  bar. The bar they state for algorithms is much higher (medians in the high 80s and high 70s). The
  spread is large: the low-grade core mean, 0.67, is itself below 0.7.
- Not transferable: different release, annotation protocol and case mix from BraTS 2021, where
  inter-rater agreement cannot be assessed (B2).
- The project's own record (`protocols/error_budget_protocol.md`,
  `preregistrations/preregistration_qc.md`) is that 0.7 was carried over from the plan and Gate C and
  not tuned, with a {0.5, ..., 0.9} sensitivity sweep. That is the honest justification.

Suggested wording: "The 0.7 bar is a convention, fixed before this analysis and varied from 0.5 to 0.9.
For scale only, mean Dice between expert raters in the BraTS 2012-2013 data was 0.85 on whole tumour,
0.75 on core and 0.74 on active tumour \cite{menze2015brats}; BraTS 2021 does not allow inter-rater
agreement to be assessed \cite{baid2021brats}." Before using it, check that "fixed before this analysis" holds for
the analysis in the section where it is placed, and that the sweep was in fact reported.

### Not verified

The figure "Dice above 0.7 indicates good overlap" is often attributed to Zou KH et al., *Acad Radiol*
2004;11(2):178-189 (DOI 10.1016/s1076-6332(03)00671-8), citing earlier work by Zijdenbos et al., *IEEE
Trans Med Imaging* 1994;13(4):716-724 (DOI 10.1109/42.363096). Only the Zou abstract and the two
bibliographic records were opened; the abstract gives no threshold. **Neither is verified for the 0.7
statement; do not cite them for it without reading the text.**
