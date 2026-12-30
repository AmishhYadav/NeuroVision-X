// The upload form's rules, read off the rendered markup (no DOM in this test
// runner, same approach as GatekeeperPanel.test.ts). What is sent for each
// answer is covered by lib/priorTreatment.test.ts and api.test.ts.

import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { PriorTreatment } from "../../../api";
import { UploadReady } from "./UploadReady";

function render(answer: PriorTreatment | null): string {
  const noop = () => {};
  return renderToStaticMarkup(
    React.createElement(UploadReady, {
      file: new File(["x"], "study.zip"),
      age: "",
      answer,
      submitting: false,
      onAge: noop,
      onAnswer: noop,
      onSubmit: noop,
      onBrowse: noop,
    }),
  );
}

/** The opening tag of the button that holds "Start pipeline". */
const startTag = (html: string) => html.split("Start pipeline")[0].split("<button").at(-1) ?? "";
const isDisabled = (html: string) => /\sdisabled=""/.test(startTag(html));

describe("UploadReady", () => {
  it("preselects nothing, disables Start and says why", () => {
    const html = render(null);
    expect(html.match(/role="radio"/g)).toHaveLength(3);
    expect(html).not.toContain('aria-checked="true"');
    expect(isDisabled(html)).toBe(true);
    expect(html).toContain("Answer the question about surgery or radiotherapy to start.");
  });

  it("enables Start for every answer, Yes and Not sure included", () => {
    for (const answer of ["none", "yes", "unknown"] as const) {
      const html = render(answer);
      expect(isDisabled(html)).toBe(false);
      expect(html.match(/aria-checked="true"/g)).toHaveLength(1);
      expect(html).not.toContain("to start.");
    }
  });

  it("says what Yes and Not sure will mean", () => {
    expect(render("yes")).toContain("the tool will refuse this scan");
    expect(render("unknown")).toContain("at best a caution");
    expect(render("none")).not.toContain("caution.");
  });
});
