# MELBA template provenance

- Source: https://github.com/melba-journal/submission (cloned 2026-11-30)
- Commit: 44b4072c4eb698816def6645c23173f23fc6f9a2 (2026-09-11, "Add MIDL 2025 special issue")
- Copied: `latex/melba.cls` -> `paper/melba.cls` (class v2.03, 2025/03/17). Nothing else: the template
  has no `.sty` (the README's "melba.sty" is stale) and no `.bst`; the class itself sets
  `\bibliographystyle{plainnat}` (or `abbrvnat` with option `abbrvbib`) and loads natbib.
- Not copied: `melba-sample.tex`, `sample.bib`, sample PDFs, `logo.png`, `orcid.png`, CROSSMARK files, `.tools/`.
- Licence: the repository has no LICENSE file, and neither `melba.cls` nor the README states a licence
  for the template. The only licence text is the README's arXiv upload instruction for accepted papers
  (`CC-BY 4.0`), which is about the paper, not the template. Treat the redistribution terms as unspecified.
- Submission rule (README): the supplied template is mandatory, any other results in a desk reject; do not
  change the class options for submission.
