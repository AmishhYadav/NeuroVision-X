import { afterEach, describe, expect, it, vi } from "vitest";
import { canDeleteStudy, deleteStudy } from "./deleteStudy";

const reply = (status: number, body: unknown = {}) => ({
  ok: status < 400,
  status,
  statusText: String(status),
  json: async () => body,
});

/** Answers the state check, then the DELETE. */
function server(check: ReturnType<typeof reply>, remove = reply(200, { job_id: "j", deleted: true })) {
  const fetchMock = vi.fn(async (_url: string, init?: RequestInit) => (init?.method === "DELETE" ? remove : check));
  vi.stubGlobal("fetch", fetchMock);
  const deletes = () => fetchMock.mock.calls.filter(([, init]) => init?.method === "DELETE").map(([url]) => url);
  return { deletes };
}

describe("canDeleteStudy", () => {
  it("is offered in every state but running", () => {
    expect(canDeleteStudy({ state: "running" })).toBe(false);
    for (const state of ["queued", "done", "refused", "failed"] as const) {
      expect(canDeleteStudy({ state })).toBe(true);
    }
  });
});

describe("deleteStudy", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("sends DELETE for that job", async () => {
    const { deletes } = server(reply(200, { state: "done" }));
    await expect(deleteStudy("abc")).resolves.toEqual({ deleted: true });
    expect(deletes()).toEqual(["/api/clinical/jobs/abc"]);
  });

  it("does not delete a study that has started running since it was listed", async () => {
    const { deletes } = server(reply(200, { state: "running" }));
    const outcome = await deleteStudy("abc");
    expect(outcome).toEqual({ deleted: false, message: "This study is running now. Delete it after it finishes." });
    expect(deletes()).toEqual([]);
  });

  it("counts a study that is already gone as deleted", async () => {
    server(reply(404));
    await expect(deleteStudy("abc")).resolves.toEqual({ deleted: true });
  });

  it("words a server fault and a stopped server without a raw error", async () => {
    server(reply(200, { state: "done" }), reply(500));
    await expect(deleteStudy("abc")).resolves.toEqual({
      deleted: false,
      message: "The study could not be deleted. Try again.",
    });
    server(reply(502));
    await expect(deleteStudy("abc")).resolves.toMatchObject({ deleted: false, message: /isn't running/ });
  });
});
