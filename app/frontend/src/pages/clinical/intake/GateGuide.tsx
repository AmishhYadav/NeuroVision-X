// What each gate outcome means, as fixed text (no data).
const GATE_RULES = [
  { dot: "bg-gate-proceed", name: "PROCEED", text: "All enabled signals within range." },
  {
    dot: "bg-gate-caution",
    name: "PROCEED WITH CAUTION",
    text: "A signal is borderline; the mask is shown with a warning.",
  },
  {
    // Hollow ring: refusal is amber but must not look identical to CAUTION.
    dot: "border-2 border-gate-caution",
    name: "REFUSE",
    text: "The study is declined — this is a correct outcome, not an error.",
  },
];

/** The three gate outcomes and what each means. Secondary reading on the upload page. */
export function GateGuide() {
  return (
    <section aria-labelledby="gate-guide-heading">
      <h2 id="gate-guide-heading" className="font-heading text-base font-semibold">
        How the gate decides
      </h2>
      <ul className="mt-4 flex flex-col gap-3">
        {GATE_RULES.map((r) => (
          <li key={r.name} className="flex items-start gap-3">
            <span className={`mt-1.5 h-2 w-2 shrink-0 rounded-full ${r.dot}`} aria-hidden="true" />
            <div>
              <p className="text-sm text-text-primary">{r.name}</p>
              <p className="text-sm text-text-secondary">{r.text}</p>
            </div>
          </li>
        ))}
      </ul>
    </section>
  );
}
