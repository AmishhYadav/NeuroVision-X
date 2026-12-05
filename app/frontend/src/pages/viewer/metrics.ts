// Pure helpers behind the Accuracy and Volume tabs and the case rail's size
// bars: formatting (identical to the old MetricsPanel, so every number reads
// exactly as before) and bar geometry.

import type { RegionKey } from "../../api";

export const REGION_ORDER: RegionKey[] = ["ET", "TC", "WT"];

export const REGION_NAME: Record<RegionKey, string> = {
  ET: "Enhancing tumour",
  TC: "Tumour core",
  WT: "Whole tumour",
};

/** Fixed decimals, or an em dash when the value is missing. Dice 3, HD95 2, volume 1. */
export function fmt(v: number | null | undefined, digits: number): string {
  return v === null || v === undefined ? "—" : v.toFixed(digits);
}

/** A value's length as a 0..1 share of `max`; null when there is nothing to draw. */
export function barFraction(value: number | null | undefined, max: number): number | null {
  if (value === null || value === undefined || !Number.isFinite(value) || max <= 0) return null;
  return Math.min(1, Math.max(0, value / max));
}

/**
 * The right-hand end (in mm) of the HD95 bars: the largest value rounded up to
 * a multiple of 5, but never less than 10, so a case whose three distances are
 * all ~1 mm does not draw three full-width bars.
 */
export function hd95Scale(values: (number | null | undefined)[]): number {
  const largest = Math.max(0, ...values.filter((v): v is number => typeof v === "number" && Number.isFinite(v)));
  return Math.max(10, Math.ceil(largest / 5) * 5);
}

/** The largest of a list of mL values (ignoring missing ones), for a shared bar scale. */
export function maxOf(values: (number | null | undefined)[]): number {
  return Math.max(0, ...values.filter((v): v is number => typeof v === "number" && Number.isFinite(v)));
}
