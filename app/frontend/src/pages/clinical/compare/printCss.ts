// Print: A4 portrait, black on white, the whole comparison and no navigation.
// Re-points the colour tokens, as the report page does; the screen is untouched.
// (Raw colours are unavoidable here: paper.)
export const PRINT_CSS = `
@media print {
  @page { size: A4 portrait; margin: 14mm; }
  :root {
    --color-surface-page: #ffffff;
    --color-surface-panel: #ffffff;
    --color-surface-raised: #ffffff;
    --color-surface-seam: #9ca3af;
    --color-text-primary: #000000;
    --color-text-secondary: #111111;
    --color-text-dim: #333333;
    --color-brand-primary: #000000;
    --color-gate-proceed: #000000;
    --color-gate-caution: #000000;
  }
  html, body, #root { background: #ffffff !important; height: auto !important; }
  #root > div > header { display: none !important; }
  /* Without this the browser drops the fills that draw the range lines. */
  #compare-doc { max-width: none; padding: 0; -webkit-print-color-adjust: exact; print-color-adjust: exact; }
  #compare-doc h2 { break-after: avoid; }
  #compare-doc tr, #compare-doc li { break-inside: avoid; }
}
`;
