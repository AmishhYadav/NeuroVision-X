import { CONFORMAL_BAND, GRADCAM, PREDICTIVE_ENTROPY_SINGLE_PASS, type ConformalMeta } from "../api";
import { CAVITY_LABEL } from "../lib/afterTreatment";
import { ENTROPY_ONE_CHANNEL } from "../lib/colors";
import type { OverlayMode } from "../lib/render";
import { CavitySwatch } from "./CavitySwatch";

interface LegendProps {
  overlayMode: OverlayMode;
  showUncertainty: boolean;
  hasLabel: boolean;
  /** Raw `X-Uncertainty-Kind` header value from the last uncertainty fetch, or null if absent. */
  uncertaintyKind: string | null;
  /** Conformal operating point for the band overlay; decides what the 128 swatch means. */
  conformal?: ConformalMeta | null;
  /** A resection cavity is being drawn (only a study from the model for scans after treatment). */
  cavity?: boolean;
  /**
   * Overrides the entropy buffer's "single pass" sub-label, which is not true of the model for scans after
   * treatment (it averages over mirrored copies).
   */
  entropyNote?: string;
}

/** Labels for the two conformal-band swatches, by which side the fitted threshold sits on. */
export function bandLabels(side: ConformalMeta["side"] | undefined): { both: string; one: string } {
  if (side === "restrictive")
    return { both: "Point estimate and conformal set", one: "Point estimate only (outside the conformal set)" };
  if (side === "permissive")
    return { both: "Point estimate and conformal set", one: "Conformal set only (margin beyond the point estimate)" };
  return { both: "In both masks", one: "In one mask only (side unknown)" };
}

function operatingPointLine(c: ConformalMeta | null | undefined): string | null {
  if (!c) return null;
  const parts: string[] = [];
  if (c.threshold !== null && c.reference !== null) parts.push(`fitted ${c.threshold.toFixed(3)} vs ${c.reference}`);
  if (c.alpha !== null) parts.push(`α = ${c.alpha}`);
  return parts.length > 0 ? parts.join(" · ") : null;
}

function Swatch({ color, label }: { color: string; label: string }) {
  return (
    <div className="flex items-center gap-2">
      <span className="h-2.5 w-2.5 shrink-0 rounded-sm" style={{ backgroundColor: color }} aria-hidden="true" />
      <span className="text-xs text-text-secondary">{label}</span>
    </div>
  );
}

export function Legend({
  overlayMode,
  showUncertainty,
  hasLabel,
  uncertaintyKind,
  conformal,
  cavity = false,
  entropyNote,
}: LegendProps) {
  const labels = bandLabels(conformal?.side);
  const opLine = operatingPointLine(conformal);
  return (
    <div className="glass-panel flex flex-col gap-2 px-3 py-3">
      <div className="eyebrow">Legend</div>

      {(overlayMode === "prediction" || overlayMode === "truth") && (
        <div className="flex flex-col gap-1.5">
          <Swatch color="#56B4E9" label="Necrotic core" />
          <Swatch color="#009E73" label="Oedema" />
          <Swatch color="#D55E00" label="Enhancing tumour" />
          {cavity && (
            <div className="flex items-center gap-2">
              <CavitySwatch />
              <span className="text-xs text-text-secondary">{CAVITY_LABEL}</span>
            </div>
          )}
          {overlayMode === "prediction" && hasLabel && (
            <div className="mt-1 flex items-center gap-2">
              <span className="h-2.5 w-2.5 shrink-0 rounded-sm border border-white" aria-hidden="true" />
              <span className="text-xs text-text-secondary">Ground-truth outline</span>
            </div>
          )}
        </div>
      )}

      {overlayMode === "disagreement" && (
        <div className="flex flex-col gap-1.5">
          <Swatch color="#F0E442" label="False negative" />
          <Swatch color="#CC79A7" label="False positive" />
        </div>
      )}

      {showUncertainty &&
        (uncertaintyKind === CONFORMAL_BAND ? (
          <div className="flex flex-col gap-1.5 pt-1">
            {/* This buffer is categorical - byte values 0, 128, 255 only - not
                a continuous [0, 1] entropy field, so no gradient bar or
                "N channel" tick mark here. render.ts clamps alpha to full for
                both non-zero values (they both sit above ENTROPY_ALPHA_FULL),
                so hue is the only thing distinguishing them; that's what these
                two swatches show, using entropyColor at the buffer's actual
                normalized values (128/255 and 255/255). */}
            {/* Same colours for every side; only the meaning of 128 changes
                (see bandLabels and getClinicalJobConformalBand). */}
            <Swatch color="#E46A3F" label={labels.one} />
            <Swatch color="#FCFDBF" label={labels.both} />
            {opLine && (
              <div className="text-xs text-text-dim" data-testid="conformal-operating-point">
                {opLine}
              </div>
            )}
            {/* This is an average-case, in-distribution calibration result,
                not a per-patient guarantee - it does not hold on data unlike
                what the model was trained on (measured to fail on the SSA and
                paediatric cohorts, see docs/research_docs/experiments.md). The short line
                stays visible; the full explanation is a native `title`
                tooltip rather than more on-screen text, so the legend does
                not grow every time a caveat is added. */}
            <div
              className="text-center text-xs text-text-dim"
              title="Calibrated so that, averaged over in-distribution studies, mask + band miss at most 10% of tumour voxels (α = 0.10). Not a guarantee for this patient, and it does not hold for scans unlike the training data."
            >
              Bound on missed tumour: an average over scans like the training data. Not a volume range, not per patient.
            </div>
          </div>
        ) : (
          <div className="flex flex-col gap-1.5 pt-1">
            {/* The bar spans the full [0, 1] scale the colours encode. The
                tick mark below (ONE region channel maximally uncertain, 1/3)
                is specific to the 3-channel Bernoulli entropy calculation -
                Grad-CAM has no such property, so it is only drawn for
                entropy. Everything to the right of it needs two of the three
                channels uncertain at once, so marking it tells the reader
                which part of the ramp entropy can realistically reach. */}
            <div className="relative h-2 w-full">
              <div
                className="h-2 w-full rounded-sm"
                style={{
                  background: "linear-gradient(90deg, #3B0F70, #E4693E, #FCFDBF)",
                }}
                aria-hidden="true"
              />
              {uncertaintyKind !== GRADCAM && (
                <div
                  className="absolute top-0 h-2 w-px bg-white/80"
                  style={{ left: `${ENTROPY_ONE_CHANNEL * 100}%` }}
                  aria-hidden="true"
                />
              )}
            </div>
            <div className="flex justify-between text-xs text-text-dim">
              <span className="font-mono">0</span>
              <span>{uncertaintyKind === GRADCAM ? "Grad-CAM evidence" : "Predictive entropy"}</span>
              <span className="font-mono">1</span>
            </div>
            {uncertaintyKind !== GRADCAM && (
              <div className="text-center text-xs text-text-dim">tick = 1 channel fully uncertain</div>
            )}
            {/* Sub-label states exactly what was measured. The backend header
                is the source of truth - never fall back to the reassuring
                "single pass" text for an unrecognized or missing header, since
                this layer must never be presented as epistemic/MC-dropout
                uncertainty when it isn't. */}
            <div className="text-center text-xs text-text-dim">
              {uncertaintyKind === PREDICTIVE_ENTROPY_SINGLE_PASS
                ? (entropyNote ?? "single pass · aleatoric + epistemic combined")
                : uncertaintyKind === GRADCAM
                  ? "Seg-Grad-CAM · evidence for this region's prediction"
                  : `unknown source (${uncertaintyKind ?? "no header"})`}
            </div>
          </div>
        ))}
    </div>
  );
}
