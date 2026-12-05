# Frontend backlog

Logged 2026-12-04, after the revamp wave (twin director mode, clinical study workspace,
scroll-linked report page, landing data re-check). Deferred by the author: do these later.
Plan exception that allows this work: `docs/research/MasterPlan.md` §B3 rule 5.

Status of the revamp itself: unit 465/465, `npm run build` OK, `npm run test:e2e` 90/90
(2026-12-04). Committed and pushed in `295ce4e`.

## 0. Commit and push the revamp — DONE (`295ce4e`, 2026-12-04)

Stage explicit paths only (never `git add docs/`): `e2e/smoke.mjs`, `src/main.tsx`,
`src/components/{BrainTwinScene,TwinMidline,TwinShotRig}.tsx`,
`src/lib/{twinShots,twinAppearance,reportShots}{,.test}.ts`, `src/lib/usePrefersReducedMotion.ts`,
`src/pages/clinical/{ClinicalPage,ClinicalStudyViewer,StudySidebar,TrainingOverlapBanner,UncertaintyCard}.tsx`,
`src/pages/clinical/workspace/`, `src/pages/report/`, `src/pages/landing/Ledger.tsx`,
`docs/` (this folder), and `docs/research/MasterPlan.md`.

## 1. Screens not yet redesigned (specs written)

| # | Item | Spec |
|---|---|---|
| 1.1 | **DONE 2026-12-05** — Clinical intake states: upload, processing (live pipeline), refused (calm, a correct outcome), failed, previous studies | `docs/specs/intake-screens.md` |
| 1.2 | **DONE 2026-12-05** — `/app` research case viewer in the workspace language (case rail, Compare control, Accuracy/Volume/Legend tabs); shared workspace pieces now live in `src/components/workspace/`, the viewer in `src/pages/viewer/` | `docs/specs/case-viewer.md` |

Order: 1.1 then 1.2 (1.2 reuses 1.1's and the workspace's parts). One agent per item.

## 2. Decisions needed from the author

| # | Item | Options / recommendation |
|---|---|---|
| 2.1 | **DONE 2026-12-05** — **Author 2026-12-05: oblique view (recommended).** Report "Where it is" chapter: the epicentre structure (putamen/caudate) sits behind the tumour and reads as a dark blob from the front | Recommended: oblique view toward the structure's side; loses the front view with the midline. Change is only view/opacity in `src/lib/reportShots.ts` |
| 2.2 | **CLOSED 2026-12-05 — author chose look over fidelity: keep ACES tone mapping, no change.** Enhancing tumour renders slightly amber in 3D vs the legend's #D55E00 (R3F's default ACES tone mapping, every twin view) | Turning tone mapping off (`flat`) + lower lights was tried 2026-12-04: colours truer but the whole twin duller; reverted. Decide look vs. fidelity |
| 2.3 | **DONE 2026-12-05** — **Author 2026-12-05: yes, a long approach.** Report hero "fly in from far" is a short move | A long approach needs a start-pose option in `TwinShotRig.tsx` |

## 3. Polish / known defects

| # | Item | Where |
|---|---|---|
| 3.1 | **DONE 2026-12-05** — While the twin meshes, `BrainTwinScene` still shows its own plain "Reconstructing this case's geometry…" text; the workspace's animated placeholder only covers the volume-loading phase | Add a `loadingSlot` prop to `BrainTwinScene` |
| 3.2 | **DONE 2026-12-05** — Clinical workspace: with a lens on, the legend appears twice (over the twin and in the Lens tab) | `pages/clinical/workspace/StageGrid.tsx` / twin `chrome` |
| 3.3 | **DONE 2026-12-05** — Worker and scene call the scene-X<0 hemisphere group "left"; it is the patient's RIGHT (+X = patient left per `twinGeometry.ts`). Cosmetic, nothing user-facing reads it | `workers/twinMesh.worker.ts` `splitMesh`, `BrainTwinScene.tsx` |
| 3.4 | **DONE 2026-12-05** — Build warns one chunk is over 500 kB | `vite.config.ts` manualChunks / check which page grew |
| 3.5 | **DONE 2026-12-05** — Pre-existing: AppShell nav truncates "Case viewer" to "Ca" at 820 px | `components/AppShell.tsx` |
| 3.6 | **DONE 2026-12-05** — Pre-existing: MolecularPanel selects use 12 px text, which zooms iOS Safari | `pages/clinical/MolecularPanel.tsx` (≥16 px on inputs) |
| 3.7 | **DONE 2026-12-05** — ESLint lives in `tools/lint/` with its own TypeScript 6 (typescript-eslint supports < 6.1; the app stays on TS 7). `npm run lint:install` once, then `npm run lint`; Prettier via `npm run format`. 0 errors; 16 warnings left deliberately (15 react-refresh dev-only HMR, 1 exhaustive-deps `planeCounts` in ClinicalStudyViewer - deps not changed without a behaviour check). No `lint` script in `package.json` (no ESLint/Prettier for the frontend) | Ask before adding a dependency |
| 3.8 | **DONE 2026-12-05** — After 1.2, `Viewport`, `ViewportGrid`, `Header`, `useResponsiveLayout` look unused by `/app` (`ViewportGrid` still imported by `ReportPanel.tsx` — check whether that is itself live). Delete what is dead | `src/components/`, `src/hooks/` |
| 3.9 | **DONE 2026-12-05** — `/app` at 390 px: Compare, lens and View controls stack on three ragged rows | `src/pages/viewer/CaseWorkspace.tsx` |

## 4. Not yet checked by eye

- **Checked 2026-12-05 (headless visual QA, section 6):** twin-unavailable state (fixed); clinical workspace at 390/768 (fixed); `prefers-reduced-motion` run (turntable fixed); drag pausing the turntable (fixed, measured by pixel hash).
- Long case id / structure names: no real case has them (longest id 15 chars; longest structure name wraps fine at 390). Not fabricated.
- **Still open: a real touch device** (needs a person).

## Testing notes

- Serve: see `docs/research_docs/reproducibility.md` §5 (backend on :8000 from `.venv-clinical`, `npm run dev` here).
- Real data: research case `BraTS2021_00156`; clinical done job `9c2cc2946d4947dea7c30fd9bbf695c4` (PROCEED, training-set patient); refused job `67b67b1d6dbc4f988369c4766078ca7c`.
- Chrome `--screenshot --virtual-time-budget` hangs on pages with infinite animations; use a CDP script (Node 22 global WebSocket, as `e2e/smoke.mjs` does). Always `pkill -f -- "--headless=new"` afterwards.
- Do not upload a new study to test the processing state: each upload runs the full pipeline for minutes. Mock a `ClinicalJob` in a temporary harness.

## 5. Performance

- **DONE 2026-12-05 (`5633f94`):** `/app` case switch froze the page for seconds in `npm run dev`. Cause: React 19 dev render logging enumerated ~9 M-entry voxel arrays passed (nested) as props. Fix: `api.ts` `hideVoxels`. Measured switch-to-twin 5.3 s → 0.8 s. See `docs/research_docs/lessons.md`.

## 6. Visual QA (2026-12-05)

ui-inspector pass at 390/768/820/1440 + reduced motion: 0 blockers, 3 major, 6 minor. All fixed in `a0d99bf` (reduced-motion turntable, drag pauses turntable, 44 px touch targets via `--spacing-touch` because the 15 px root made rem sizes short, 16 px selects on touch, tip/badge overlap, compact mobile disclaimer, report empty-state copy, twin-unavailable strip, metadata grid, favicon). Follow-up: AppShell logo link 44 px on coarse pointers at md+.

Kept on purpose: the `/app` and `/clinical` "No response from the API. Start it with `uvicorn ...`" messages. The person who sees them is whoever runs the demo locally, and the command is the fix (see `src/lib/errors.test.ts`). The report page, read by others, uses reader-facing copy.

Open, needs a person: a real phone/tablet pass (iOS Safari zoom, touch drag/pinch on the twin). Everything else in this backlog is closed.
