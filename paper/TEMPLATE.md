# Paper template

- **Format: IEEE journal, `IEEEtran` class, `[journal]` option.** Chosen by the author on 2026-12-03,
  replacing the MELBA class (`melba.cls`, from github.com/melba-journal/submission@44b4072, removed
  the same day; recover with `git show <commit before 2026-12-03>:paper/melba.cls`).
- `IEEEtran.cls` and `IEEEtran.bst` are not vendored: they ship with TeX Live and with tectonic's bundle.
- Bibliography: `\bibliographystyle{IEEEtran}` (numeric). The sections use only `\cite`, so no natbib.
- Consequence: MELBA requires its own template (its README says any other gets a desk reject), so the
  paper can no longer go to MELBA as is. The target journal is open (MasterPlan W5.9).
- Build: `make -C paper pdf` (latexmk, else tectonic).
