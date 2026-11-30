# Environment snapshots (MasterPlan W7.2)

Exact package versions of the three local virtual environments, taken with `uv pip freeze` on
2026-11-24 (macOS, Apple M4, **Python 3.11.15** in all three). Regenerate the same way after any
dependency change and commit the diff with that change.

| File | Environment | Built from | Used for |
|---|---|---|---|
| `venv_freeze.txt` | `.venv` | `requirements.txt` + `app/backend/requirements.txt` + `-e .` | training code, tests, most analysis |
| `venv-analysis_freeze.txt` | `.venv-analysis` | `requirements-analysis.txt` | lesion-wise metrics (`panoptica`), `statsmodels`, `nnunetv2` glue |
| `venv-clinical_freeze.txt` | `.venv-clinical` | `requirements-clinical.txt` | DICOM ingest, registration, HD-BET, the clinical pipeline |

The requirement files stay the source of truth for *what* is needed; the snapshots pin *which
versions*. Use a snapshot as a constraints file to rebuild the recorded versions:

```bash
uv pip install -r requirements.txt -r app/backend/requirements.txt -e . \
  -c docs/research_docs/environments/venv_freeze.txt
```

**Fresh-clone rehearsal, 2026-11-30** (`02a14ed`, Python 3.11.15, CPU): install, plain `pytest`
(3034 passed, 48 skipped), smoke test, `reproduce.sh paper` (no diff) and the Gate A family table
(byte-identical) passed. Unconstrained installs drift: 37 transitive packages differed in `.venv`, and
the clinical requirements leave science packages unpinned (torch 2.13.0 resolved to 2.15.0), so use
the constraints file. With the constraints, the analysis and clinical (plus
`app/backend/requirements.txt`) resolves matched the records; those two were resolved, not installed.
`venv_freeze.txt` also records tools installed by hand (kaggle, jupytext and their dependencies)
that no requirement file names.
