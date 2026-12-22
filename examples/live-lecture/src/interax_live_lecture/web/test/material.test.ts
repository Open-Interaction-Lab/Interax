import assert from "node:assert/strict";
import { test } from "node:test";
import { type Material, materialNote, materialReader } from "../src/material.ts";

const read: Material = { name: "浮力讲义.pdf", text: "第三讲 浮力", pages: 3, ocrPages: 0, truncated: false };

test("material: what was read is summed up in one line", () => {
  assert.equal(materialNote(read), "浮力讲义.pdf · 3 页 · 6 字");
  assert.equal(
    materialNote({ ...read, pages: null, ocrPages: 2, truncated: true }),
    "浮力讲义.pdf · 6 字 · 2 页是识别出来的，可能有错字 · 太长，只读了前面一部分",
  );
});

test("material: the server reads a PDF when it offers to, and says why when it cannot", async () => {
  const asked: [string, string][] = [];
  const answers: Record<string, { ok: boolean; status?: number; json: () => Promise<unknown> }> = {
    GET: { ok: true, json: async () => ({ enabled: true, maxBytes: 1000 }) },
    POST: { ok: true, json: async () => read },
  };
  const request = async (url: string, init?: RequestInit) => {
    asked.push([url, init?.method ?? "GET"]);
    return answers[init?.method ?? "GET"] as Response;
  };
  const reader = materialReader("lecture/material", request);
  assert.equal(await reader.offered(), true);
  const file = { name: "浮力 讲义.pdf", size: 400 } as File;
  assert.deepEqual(await reader.read(file), read);
  assert.deepEqual(asked, [
    ["lecture/material", "GET"],
    ["lecture/material?name=%E6%B5%AE%E5%8A%9B%20%E8%AE%B2%E4%B9%89.pdf", "POST"],
  ]);

  await assert.rejects(reader.read({ name: "大.pdf", size: 2000 } as File), /太大/);
  answers.POST = { ok: false, status: 422, json: async () => ({ error: "这份 PDF 里没有读到文字。" }) };
  await assert.rejects(reader.read(file), /没有读到文字/);
  answers.POST = { ok: false, status: 502, json: async () => { throw new Error("not json"); } };
  await assert.rejects(reader.read(file), /读不了/);
});

test("material: a disabled or unreachable endpoint offers nothing", async () => {
  const off = materialReader("lecture/material", async () => ({ ok: true, json: async () => ({ enabled: false }) }) as Response);
  assert.equal(await off.offered(), false);
  const down = materialReader("lecture/material", async () => { throw new Error("down"); });
  assert.equal(await down.offered(), false);
});

test("material: the text-only offer configures the picker and uploads Markdown", async () => {
  const file = new File(["# 浮力"], "浮力.md", { type: "text/markdown" });
  const reader = materialReader("lecture/material", async (_url, init) => {
    if (!init) return Response.json({ enabled: true, accept: ".txt,.md", pdfEnabled: false });
    assert.equal(new Headers(init.headers).get("Content-Type"), "text/markdown");
    assert.equal(init.body, file);
    return Response.json({ name: file.name, text: await file.text(), pages: null });
  });
  assert.equal(await reader.offered(), true);
  assert.equal(reader.accept, ".txt,.md");
  assert.deepEqual(await reader.read(file), {
    name: "浮力.md", text: "# 浮力", pages: null, ocrPages: 0, truncated: false,
  });
});
