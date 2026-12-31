// The key to the resection cavity's look on the slices: a light outline with a
// diagonal hatch, neutral, so it cannot be read as a tumour class.
export function CavitySwatch() {
  return (
    <span
      className="h-3 w-3 shrink-0 rounded-sm border border-text-primary/80 bg-[repeating-linear-gradient(45deg,var(--color-text-dim)_0_1px,transparent_1px_3px)]"
      aria-hidden="true"
    />
  );
}
