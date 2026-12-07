import { expect, spyOn, test } from "bun:test";
import { createHash } from "node:crypto";
import { existsSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { ChatGptWebAdapterError } from "../src/adapters/chatgpt-web/adapter-error";
import type { BrowserTurn } from "../src/adapters/chatgpt-web/browser-worker";
import { ChatGptBrowserWorker } from "../src/adapters/chatgpt-web/browser-worker";
import { createChatGptWebAdapter } from "../src/adapters/chatgpt-web/index";
import {
  ChatGptMessageLimitStore,
  ChatGptMessageLimitSession,
  createChatGptMessageLimitKey,
  runWithMessageLimitRecovery,
  type ChatGptMessageLimits,
} from "../src/adapters/chatgpt-web/message-limit-recovery";
import type { ChatGptWebSendMode } from "../src/adapters/chatgpt-web/model";
import { resolveChatGptWebModelMode } from "../src/adapters/chatgpt-web/model";
import { ChatGptExternalTurnProgress } from "../src/adapters/chatgpt-web/turn-progress";
import { readChatGptUsageAccount } from "../src/adapters/chatgpt-web/limits";
import { parseRequest } from "../src/responses/parser";
import { compileBiggerContextPrompt } from "../src/adapters/chatgpt-web/usage";
import {
  CHATGPT_RECOVERY_MULTIPART_PART_COUNTS,
  compileChatGptWebPrompt,
  formatChatGptWebMultipartStage,
  isChatGptWebMultipartPartCount,
} from "../src/adapters/chatgpt-web/prompt";
import { measureChatGptWebTransport } from "../src/adapters/chatgpt-web/input-tokens";
import {
  resolveChatGptWebMessageTokenBudget,
  resolveChatGptWebMultipartContextWindow,
  resolveChatGptWebStagingTokenBudget,
} from "../src/chatgpt-web-models";
import { SUMMARY_PREFIX } from "../src/responses/compaction";
import type { AdapterEvent, CodexProviderConfig } from "../src/types";

const rejection = (
  size = { chars: 174_000, tokens: 46_000 },
  scope: ChatGptWebSendMode = { effort: "high", modelFamily: "6" },
) => new ChatGptWebAdapterError(
  "Observed size rejection",
  {
    status: 400,
    errorType: "invalid_request_error",
    code: "context_length_exceeded",
    retryable: false,
    inputRejected: true,
    rejectedMessageSize: size,
    rejectedMessageScope: scope,
  },
);

const baseTurn = (): BrowserTurn => ({
  traceId: crypto.randomUUID(),
  modelId: "gpt-5.6-sol",
  modelFamily: "6",
  reasoning: "high",
  capabilities: {
    localToolsEnabled: false,
    solAvailable: true,
    extraHighAvailable: false,
    proAvailable: false,
  },
  prepare: async () => ({ text: "data", images: [], release() {} }),
  onTextDelta() {},
});

const learnedLimits = (limits: ChatGptMessageLimits | undefined) => ({
  resolveMessageLimits: () => limits,
});

function reconstructMultipartRecords(parts: readonly string[]): any[] {
  const wireRecords = parts.flatMap((part, index) => {
    const payload = JSON.parse(part);
    expect(payload.version).toBe(1);
    expect(payload.part_index).toBe(index + 1);
    expect(payload.total_parts).toBe(parts.length);
    expect(Array.isArray(payload.records)).toBeTrue();
    return payload.records as any[];
  });
  const reconstructed: any[] = [];
  for (let index = 0; index < wireRecords.length;) {
    const record = wireRecords[index]!;
    if (record.kind === "record_fragment") {
      const group: any[] = [];
      while (wireRecords[index]?.kind === "record_fragment"
        && wireRecords[index]?.record_index === record.record_index) {
        group.push(wireRecords[index]!);
        index += 1;
      }
      expect(group.map(fragment => fragment.fragment_index)).toEqual(group.map((_fragment, i) => i));
      expect(group.every(fragment => fragment.total_fragments === group.length && typeof fragment.json === "string"))
        .toBeTrue();
      for (const fragment of group) {
        if (fragment.json.length === 0) continue;
        const first = fragment.json.charCodeAt(0);
        const last = fragment.json.charCodeAt(fragment.json.length - 1);
        expect(first >= 0xdc00 && first <= 0xdfff).toBeFalse();
        expect(last >= 0xd800 && last <= 0xdbff).toBeFalse();
      }
      reconstructed.push(JSON.parse(group.map(fragment => fragment.json).join("")));
      continue;
    }
    if (record.kind === "tool_result_fragment") {
      const group: any[] = [];
      while (wireRecords[index]?.kind === "tool_result_fragment"
        && wireRecords[index]?.message_index === record.message_index) {
        group.push(wireRecords[index]!);
        index += 1;
      }
      expect(group.map(fragment => fragment.fragment_index)).toEqual(group.map((_fragment, i) => i));
      expect(group.every(fragment => fragment.total_fragments === group.length && typeof fragment.text === "string"))
        .toBeTrue();
      expect(group[0]?.message).toBeDefined();
      expect(group.slice(1).every(fragment => fragment.message === undefined)).toBeTrue();
      for (const fragment of group) {
        if (fragment.text.length === 0) continue;
        const first = fragment.text.charCodeAt(0);
        const last = fragment.text.charCodeAt(fragment.text.length - 1);
        expect(first >= 0xdc00 && first <= 0xdfff).toBeFalse();
        expect(last >= 0xd800 && last <= 0xdbff).toBeFalse();
      }
      reconstructed.push({
        kind: "message",
        message_index: record.message_index,
        message: { ...group[0].message, content: group.map(fragment => fragment.text).join("") },
      });
      continue;
    }
    reconstructed.push(record);
    index += 1;
  }
  return reconstructed;
}

test("additional recovery uploads keep the six-part aggregate context ceiling", () => {
  for (const family of ["5.6", "6", "6.2"] as const) {
    for (const proAvailable of [false, true]) {
      const caps = { ...baseTurn().capabilities, proAvailable };
      const ceiling = resolveChatGptWebMultipartContextWindow("gpt-5.6-sol", "high", caps, 6, family);
      for (const count of CHATGPT_RECOVERY_MULTIPART_PART_COUNTS) {
        expect(isChatGptWebMultipartPartCount(count)).toBeTrue();
        expect(resolveChatGptWebMultipartContextWindow("gpt-5.6-sol", "high", caps, count, family)).toBe(ceiling);
      }
    }
  }
  for (const invalid of [0, 1, 3, 7, 25, 100, NaN, 8.5]) expect(isChatGptWebMultipartPartCount(invalid)).toBeFalse();
});

test("learned message limits stay in memory under hashed account scopes for 24 hours", () => {
  const root = mkdtempSync(join(tmpdir(), "chatgpt-message-limits-"));
  try {
    let now = 1_800_000_000_000;
    const profileKey = join(root, "runtime");
    const legacyCachePath = join(profileKey, "message-limits.json");
    const userId = "private-authenticated-user-id";
    const accountId = "private-authenticated-account-id";
    const accountKey = createHash("sha256").update(`${userId}\0${accountId}`).digest("hex");
    const scope = {
      accountKey,
      modelId: "gpt-6-sol",
      modelFamily: "6",
      effort: "high",
      planType: "plus",
      personal: true,
    };
    const key = createChatGptMessageLimitKey(scope);
    expect(key).toMatch(/^[a-f0-9]{64}$/);
    for (const changed of [
      { modelId: "gpt-5.6-sol" },
      { modelFamily: "6.2" },
      { effort: "medium" },
      { planType: "pro" },
      { personal: false },
      { accountKey: createHash("sha256").update("another-account").digest("hex") },
    ]) {
      expect(createChatGptMessageLimitKey({ ...scope, ...changed })).not.toBe(key);
    }

    const store = new ChatGptMessageLimitStore(profileKey, () => now);
    expect(store.learn(key, { chars: 100_000, tokens: 40_000 })).toEqual({ chars: 65_000, tokens: 26_000 });
    expect(existsSync(legacyCachePath)).toBeFalse();
    expect(new ChatGptMessageLimitStore(profileKey, () => now).get(key)).toBeUndefined();
    expect(key).not.toContain(userId);
    expect(key).not.toContain(accountId);
    expect(key).not.toContain(accountKey);

    const probe = store.learn(key, { chars: 80_000, tokens: 30_000 }, true);
    expect(probe).toEqual({ chars: 52_000, tokens: 19_500, probeInline: true,
      confirmedInline: { chars: 65_000, tokens: 26_000 } });
    expect(store.get(key)).toEqual(probe);

    const probeKey = createHash("sha256").update("probe-only").digest("hex");
    expect(store.learn(probeKey, { chars: 100_000, tokens: 40_000 }, true)).toEqual({
      chars: 65_000, tokens: 26_000, probeInline: true,
    });
    expect(store.get(probeKey)).toEqual({ chars: 65_000, tokens: 26_000, probeInline: true });
    store.forget(probeKey);
    expect(store.get(probeKey)).toBeUndefined();
    expect(existsSync(legacyCachePath)).toBeFalse();

    now += 24 * 60 * 60_000 + 1;
    expect(store.get(key)).toBeUndefined();
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test("learned message limits evict the least recently used entry at the cache bound", () => {
  const root = mkdtempSync(join(tmpdir(), "chatgpt-message-limits-lru-"));
  try {
    const profileKey = join(root, "runtime");
    const store = new ChatGptMessageLimitStore(profileKey, () => 1_800_000_000_000);
    const keys = Array.from({ length: 129 }, (_, index) => (
      createHash("sha256").update(`account-scope-${index}`).digest("hex")
    ));
    for (const key of keys.slice(0, 128)) store.learn(key, { chars: 100_000, tokens: 40_000 });
    expect(store.get(keys[0]!)).toEqual({ chars: 65_000, tokens: 26_000 });
    store.learn(keys[128]!, { chars: 100_000, tokens: 40_000 });
    expect(store.get(keys[0]!)).toBeDefined();
    expect(store.get(keys[1]!)).toBeUndefined();
    expect(store.get(keys[128]!)).toBeDefined();
    expect(existsSync(join(profileKey, "message-limits.json"))).toBeFalse();
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test("authenticated account identifiers are hashed in the browser before account scope leaves it", async () => {
  const userId = "PRIVATE-authenticated-user-id";
  const accountId = "PRIVATE-authenticated-account-id";
  const originalFetch = globalThis.fetch;
  const page = {
    url: () => "https://chatgpt.com/",
    evaluate: async (callback: () => Promise<unknown>) => {
      globalThis.fetch = (async () => ({
        ok: true,
        url: "https://chatgpt.com/api/auth/session",
        json: async () => ({
          user: { id: userId },
          account: {
            id: accountId,
            planType: "plus",
            structure: "personal",
            accessToken: "PRIVATE-session-credential",
          },
        }),
      }) as unknown as Response) as unknown as typeof fetch;
      try {
        return await callback();
      } finally {
        globalThis.fetch = originalFetch;
      }
    },
  } as never;

  const account = await readChatGptUsageAccount(page);
  expect(account).toEqual({
    accountKey: createHash("sha256").update(`${userId}\0${accountId}`).digest("hex"),
    planType: "plus",
    personal: true,
    needsAttention: false,
  });
  expect(JSON.stringify(account)).not.toContain("PRIVATE");
});

test("a staged rejection limit allows one complete fresh inline probe", () => {
  const parsed = parseRequest({
    model: "gpt-5.6-sol",
    reasoning: { effort: "high" },
    input: [{ type: "message", role: "user", content: "probe ".repeat(4_000) }],
  });
  parsed._chatgptModelFamily = "6";
  const limits = { chars: 4_096, tokens: 2_048, probeInline: true as const };
  const compiled = compileBiggerContextPrompt(parsed, baseTurn().capabilities, undefined, { ...learnedLimits(limits) });
  const measured = measureChatGptWebTransport(compiled, parsed.modelId);
  expect(compiled.multipart).toBeUndefined();
  expect(measured.maxMessageChars).toBeGreaterThan(limits.chars);
  expect(measured.finalMessageTokens).toBeGreaterThan(limits.tokens);
});

test("a multipart retry respects the confirmed inline cap and its own smaller multipart budget", () => {
  const store = new ChatGptMessageLimitStore();
  const inline = store.learn("scope", { chars: 100_000, tokens: 40_000 })!;
  const learned = store.learn("scope", { chars: 80_000, tokens: 30_000 }, true)!;
  const limits = store.get("scope")!;
  expect(limits).toEqual(learned);
  for (const repeats of [9_000, 16_000]) {
    const parsed = parseRequest({
      model: "gpt-5.6-sol",
      reasoning: { effort: "high" },
      input: [{ type: "message", role: "user", content: "probe ".repeat(repeats) }],
    });
    parsed._chatgptModelFamily = "6";
    const compiled = compileBiggerContextPrompt(parsed, baseTurn().capabilities, undefined, { ...learnedLimits(limits) });
    const measured = measureChatGptWebTransport(compiled, parsed.modelId);
    if (repeats === 9_000) {
      expect(Boolean(compiled.multipart)).toBeFalse();
      expect(measured.maxMessageChars).toBeGreaterThan(limits.chars);
      expect(measured.maxMessageChars).toBeLessThanOrEqual(inline.chars);
      expect(measured.finalMessageTokens).toBeLessThanOrEqual(inline.tokens);
    } else {
      expect(compiled.multipart).toBeDefined();
      expect(measured.maxMessageChars).toBeLessThanOrEqual(limits.chars);
      expect(Math.max(measured.maxStageMessageTokens, measured.finalMessageTokens)).toBeLessThanOrEqual(limits.tokens);
    }
  }
  expect(store.get("scope")).toEqual(learned);
});

test("inline and staged evidence survive learning in either order and expire independently", () => {
  const day = 24 * 60 * 60_000;
  for (const stageFirst of [false, true]) {
    let now = 1_800_000_000_000;
    const store = new ChatGptMessageLimitStore(undefined, () => now);
    const key = "scope";
    const inlineRejected = { chars: 100_000, tokens: 40_000 };
    const stageRejected = { chars: 80_000, tokens: 30_000 };
    store.learn(key, stageFirst ? stageRejected : inlineRejected, stageFirst);
    now += 60_000;
    store.learn(key, stageFirst ? inlineRejected : stageRejected, !stageFirst);
    expect(store.get(key)).toEqual({
      chars: 52_000, tokens: 19_500, probeInline: true,
      confirmedInline: { chars: 65_000, tokens: 26_000 },
    });
    now += day - 60_000;
    expect(store.get(key)).toEqual(stageFirst
      ? { chars: 65_000, tokens: 26_000 }
      : { chars: 52_000, tokens: 19_500, probeInline: true });
    now += 60_000;
    expect(store.get(key)).toBeUndefined();
  }
});

test("a successful small fresh inline submission preserves staged rejection evidence", async () => {
  const store = new ChatGptMessageLimitStore();
  const key = "scope";
  store.learn(key, { chars: 120_000, tokens: 50_000 });
  const learned = store.learn(key, { chars: 100_000, tokens: 40_000 }, true);
  const session = new ChatGptMessageLimitSession(baseTurn().modelId, store);
  session.selectAccount({
    accountKey: createHash("sha256").update("session-account").digest("hex"),
    planType: "plus", personal: true,
  });
  const answer = await runWithMessageLimitRecovery(baseTurn(), async candidate => {
    const prepared = await candidate.prepare();
    expect(prepared.multipart).toBeUndefined();
    expect(prepared.text).toBe("data");
    return "Accepted";
  }, session);
  expect(answer).toBe("Accepted");
  expect(store.get(key)).toEqual(learned);
  expect(store.get(key)?.confirmedInline).toEqual({ chars: 78_000, tokens: 32_500 });
});

test("one huge record is reconstructed losslessly across more than six recovery messages", () => {
  const content = 'MARKER 😀 "quoted" \\ \\n []<>*_~():#` ' + "a b c ".repeat(40_000) + "x😀".repeat(1_000);
  const parsed = parseRequest({ model: "gpt-5.6-sol", reasoning: { effort: "high" },
    input: [{ type: "message", role: "user", content }],
  });
  parsed._chatgptModelFamily = "5.6";
  const limits = { chars: 30_000, tokens: 14_000 };
  const compiled = compileBiggerContextPrompt(parsed, baseTurn().capabilities, undefined, { ...learnedLimits(limits) });
  expect(compiled.multipart!.parts.length).toBeGreaterThan(6);
  const fragments = compiled.multipart!.parts.flatMap(part => JSON.parse(part).records)
    .filter((record: { kind: string }) => record.kind === "record_fragment");
  expect(fragments.length).toBeGreaterThan(1);
  expect(fragments.length).toBe(fragments[0].total_fragments);
  const restored = reconstructMultipartRecords(compiled.multipart!.parts);
  expect(restored).toHaveLength(1);
  expect(restored[0].message.content).toBe(content);
  const transport = measureChatGptWebTransport(compiled, parsed.modelId);
  expect(transport.maxMessageChars).toBeLessThanOrEqual(limits.chars);
  expect(Math.max(transport.maxStageMessageTokens, transport.finalMessageTokens)).toBeLessThanOrEqual(limits.tokens);
  expect(transport.estimatedInputTokens).toBeLessThan(240_000);
}, 45_000);

test("multipart limits count protected JSON escapes and the complete formatted stage text", () => {
  const content = '"\\[]<>*_~():#`'.repeat(300);
  const parsed = parseRequest({ model: "gpt-5.6-sol", reasoning: { effort: "high" },
    input: [{ type: "message", role: "user", content }] });
  parsed._chatgptModelFamily = "6";
  const limits = { chars: 10_000, tokens: 30_000 };
  const compiled = compileChatGptWebPrompt(parsed, baseTurn().capabilities, undefined, {
    experimentalMultipartParts: 6, ...learnedLimits(limits),
  });
  const encodedChars = compiled.multipart!.parts.reduce((sum, part) => sum + part.length, 0);
  const decodedChars = compiled.multipart!.parts.reduce((sum, part) => sum + JSON.stringify(JSON.parse(part)).length, 0);
  expect(encodedChars).toBeGreaterThan(decodedChars);
  expect(reconstructMultipartRecords(compiled.multipart!.parts)[0].message.content).toBe(content);
  const transport = measureChatGptWebTransport(compiled, parsed.modelId);
  expect(transport.maxMessageChars).toBeLessThanOrEqual(limits.chars);
  expect(Math.max(transport.maxStageMessageTokens, transport.finalMessageTokens)).toBeLessThanOrEqual(limits.tokens);
});

test("recovery fills per-message gaps by fragmenting the next record without losing order", () => {
  const contents = Array.from({ length: 100 }, (_, index) => `record-${index} ` + "a".repeat(1_900));
  const parsed = parseRequest({ model: "gpt-5.6-sol", reasoning: { effort: "high" },
    input: contents.map(content => ({ type: "message", role: "user", content })) });
  parsed._chatgptModelFamily = "6";
  const limits = { chars: 10_000, tokens: 30_000 };
  const compiled = compileChatGptWebPrompt(parsed, baseTurn().capabilities, undefined, {
    experimentalMultipartParts: CHATGPT_RECOVERY_MULTIPART_PART_COUNTS.at(-1)!, ...learnedLimits(limits),
  });
  const records = compiled.multipart!.parts.flatMap(part => JSON.parse(part).records);
  const fragments = records.filter((record: { kind: string }) => record.kind === "record_fragment");
  expect(fragments.length).toBeGreaterThan(0);
  const restored = reconstructMultipartRecords(compiled.multipart!.parts);
  expect(restored.map(record => record.message.content)).toEqual(contents);
  const measured = measureChatGptWebTransport(compiled, parsed.modelId);
  expect(measured.maxMessageChars).toBeLessThanOrEqual(limits.chars);
  expect(measured.maxStageChars).toBeGreaterThan(limits.chars * 0.9);
  expect(Math.max(measured.maxStageMessageTokens, measured.finalMessageTokens)).toBeLessThanOrEqual(limits.tokens);
  expect(measured.estimatedInputTokens).toBeLessThan(240_000);
  expect(formatChatGptWebMultipartStage(compiled.multipart!.parts[9]!, `ctx_${"a".repeat(32)}`, 10,
    compiled.multipart!.parts.length).text).toContain("part: 10/24");
}, 45_000);

test("recovery fills large gaps even when complete records already fit every part", () => {
  const contents = Array.from({ length: 6 }, (_, index) => `large-record-${index} ` + "x".repeat(60_000));
  const parsed = parseRequest({ model: "gpt-5.6-sol", reasoning: { effort: "high" },
    input: contents.map(content => ({ type: "message", role: "user", content })) });
  parsed._chatgptModelFamily = "6";
  const limits = { chars: 100_000, tokens: 30_000 };
  const compiled = compileChatGptWebPrompt(parsed, baseTurn().capabilities, undefined, {
    experimentalMultipartParts: 6, ...learnedLimits(limits),
  });
  const records = compiled.multipart!.parts.flatMap(part => JSON.parse(part).records);
  expect(records.some((record: { kind: string }) => record.kind === "record_fragment")).toBeTrue();
  expect(reconstructMultipartRecords(compiled.multipart!.parts).map(record => record.message.content)).toEqual(contents);
  const measured = measureChatGptWebTransport(compiled, parsed.modelId);
  expect(measured.maxStageChars).toBeGreaterThan(limits.chars * 0.9);
  expect(measured.maxMessageChars).toBeLessThanOrEqual(limits.chars);
  expect(Math.max(measured.maxStageMessageTokens, measured.finalMessageTokens)).toBeLessThanOrEqual(limits.tokens);
}, 45_000);

test("initial multipart fills all available budgets when one large record is near the aggregate ceiling", () => {
  const content = "a b c ".repeat(55_000);
  const parsed = parseRequest({ model: "gpt-5.6-sol", reasoning: { effort: "high" },
    input: [{ type: "message", role: "user", content }] });
  parsed._chatgptModelFamily = "6.2";
  const compiled = compileChatGptWebPrompt(parsed, baseTurn().capabilities, undefined, {
    experimentalMultipartParts: 6,
  });
  expect(compiled.multipart?.parts).toHaveLength(6);
  const records = reconstructMultipartRecords(compiled.multipart!.parts);
  expect(records).toHaveLength(1);
  expect(records[0].message.content).toBe(content);
  const transport = measureChatGptWebTransport(compiled, parsed.modelId);
  expect(transport.estimatedInputTokens).toBeLessThan(220_000);
  const capabilities = baseTurn().capabilities;
  expect(transport.maxStageMessageTokens).toBeLessThanOrEqual(
    resolveChatGptWebStagingTokenBudget("gpt-5.6-sol", "high", capabilities),
  );
  expect(transport.finalMessageTokens).toBeLessThanOrEqual(
    resolveChatGptWebMessageTokenBudget("gpt-5.6-sol", "high", capabilities),
  );
}, 45_000);

test("more physical uploads still reject context above the model's aggregate ceiling", () => {
  const parsed = parseRequest({ model: "gpt-5.6-sol", reasoning: { effort: "high" },
    input: Array.from({ length: 256 }, () => ({ type: "message", role: "user", content: "a b c ".repeat(370) })),
  });
  parsed._chatgptModelFamily = "6";
  expect(() => compileBiggerContextPrompt(parsed, baseTurn().capabilities, undefined, {
    resolveMessageLimits: () => ({ chars: 80_399, tokens: 23_892 }),
  })).toThrow("240,000-token 24-part ceiling");
}, 45_000);

test("GPT-6 Pro compaction reuses GPT-5.6 Instant stage cap separately from GPT-6 Pro final cap", () => {
  const caps = { ...baseTurn().capabilities, proAvailable: true };
  const parsed = parseRequest({
    model: "gpt-5.6-sol", reasoning: { effort: "max" },
    input: [
      { type: "message", role: "user", content: "checkpoint " + "preserve ".repeat(80_000) },
      { type: "compaction_trigger" },
    ],
  });
  parsed._chatgptModelFamily = "6";
  const seen: Array<{ effort: string; modelFamily?: string }> = [];
  const limits = (mode: ChatGptWebSendMode) => {
      seen.push(mode);
      if (mode.modelFamily === "5.6" && mode.effort === "low") return { chars: 500_000, tokens: 100_000 };
      if (mode.modelFamily === "6" && mode.effort === "max") return { chars: 600_000, tokens: 120_000 };
      return undefined;
  };
  const compiled = compileBiggerContextPrompt(parsed, caps, undefined, { resolveMessageLimits: limits });
  expect(compiled.multipart).toBeDefined();
  expect(compiled.multipart?.stagingEffort).toBe("low");
  expect(seen).toContainEqual({ modelFamily: "5.6", effort: "low" });
  expect(seen).toContainEqual({ modelFamily: "6", effort: "max" });
  expect(seen).not.toContainEqual({ modelFamily: "6", effort: "low" });
  expect(seen).not.toContainEqual({ modelFamily: "5.6", effort: "max" });
}, 45_000);

test.each([
  { historyTokens: 217_800, recordTokens: 18_150, trimsHistory: false },
  { historyTokens: 240_000, recordTokens: 20_000, trimsHistory: true },
])("Sol 6.2 compaction retries within the limits with $historyTokens history tokens", ({ recordTokens, trimsHistory }) => {
  const checkpoint = `${SUMMARY_PREFIX}\nCompleted source edits and pending validation`;
  const parsed = parseRequest({
    model: "gpt-5.6-sol", reasoning: { effort: "high" },
    input: [
      { type: "message", role: "user", content: checkpoint },
      ...Array.from({ length: 12 }, (_, index) => ({
        type: "message", role: "user", content: `old-${index} ${"x ".repeat(recordTokens)}`,
      })),
      { type: "message", role: "user", content: "Produce the cumulative checkpoint now." },
      { type: "compaction_trigger" },
    ],
  });
  parsed._chatgptModelFamily = "6.2";
  const limits = { chars: 65_572, tokens: 26_247 };
  const compiled = compileBiggerContextPrompt(parsed, baseTurn().capabilities, undefined, { ...learnedLimits(limits) });
  const transport = measureChatGptWebTransport(compiled, parsed.modelId);
  expect(compiled.multipart!.parts.length).toBeGreaterThan(6);
  expect((compiled.trimmedCompactionMessages ?? 0) > 0).toBe(trimsHistory);
  expect(transport.estimatedInputTokens).toBeLessThan(240_000);
  expect(transport.maxMessageChars).toBeLessThanOrEqual(limits.chars);
  expect(Math.max(transport.maxStageMessageTokens, transport.finalMessageTokens)).toBeLessThanOrEqual(limits.tokens);
  const records = compiled.multipart!.parts.flatMap(part => JSON.parse(part).records);
  const messageIndices = new Set(records.map(record => record.message_index ?? record.record_index));
  expect(messageIndices.size).toBe(14 - (compiled.trimmedCompactionMessages ?? 0));
  expect(records.some(record => record.message?.content === checkpoint)).toBeTrue();
  expect(records.at(-1).message.content).toBe("Produce the cumulative checkpoint now.");
}, 60_000);

test("an ordinary Sol 6.2 turn near 170k retries six parts without dropping history", async () => {
  const turn = { ...baseTurn(), modelFamily: "6.2" as const };
  const parsed = parseRequest({
    model: turn.modelId, reasoning: { effort: "high" },
    input: Array.from({ length: 144 }, (_, index) => ({
      type: "message", role: "user", content: `record-${index} ${"a b c ".repeat(370)}`,
    })),
  });
  parsed._chatgptModelFamily = turn.modelFamily;
  const original = compileChatGptWebPrompt(parsed, turn.capabilities, undefined, { experimentalMultipartParts: 6 });
  const originalSize = measureChatGptWebTransport(original, parsed.modelId).estimatedInputTokens;
  expect(originalSize).toBeGreaterThan(160_000);
  expect(originalSize).toBeLessThan(180_000);
  const session = new ChatGptMessageLimitSession(turn.modelId);
  const answer = await runWithMessageLimitRecovery(turn, async candidate => {
    if (candidate.traceId === turn.traceId) throw rejection(
      { chars: 100_880, tokens: 40_381 }, { effort: "high", modelFamily: "6.2" },
    );
    const limits = session.resolve({ effort: "high", modelFamily: "6.2" });
    const recovered = compileBiggerContextPrompt(parsed, candidate.capabilities, undefined, {
      resolveMessageLimits: () => limits,
    });
    expect(recovered.multipart!.parts.length).toBeGreaterThan(6);
    expect(recovered.trimmedCompactionMessages).toBeUndefined();
    const records = reconstructMultipartRecords(recovered.multipart!.parts);
    expect(records).toEqual(reconstructMultipartRecords(original.multipart!.parts));
    const measured = measureChatGptWebTransport(recovered, parsed.modelId);
    expect(measured.maxMessageChars).toBeLessThanOrEqual(limits!.chars);
    expect(Math.max(measured.maxStageMessageTokens, measured.finalMessageTokens)).toBeLessThanOrEqual(limits!.tokens);
    return "Recovered ordinary turn";
  }, session);
  expect(answer).toBe("Recovered ordinary turn");
}, 45_000);

test("confirmed size rejection retries once on a fresh conversation with a smaller learned budget", async () => {
  const turn = {
    ...baseTurn(),
    conversationKey: "previous",
    retainConversation: true,
    prepareResume: async () => ({ text: "suffix", images: [], release() {} }),
  };
  let attempts = 0;
  const session = new ChatGptMessageLimitSession(turn.modelId);
  const result = await runWithMessageLimitRecovery(turn, async next => {
    attempts += 1;
    if (attempts === 1) {
      expect(next.recoveryRetry).toBeUndefined();
      throw rejection();
    }
    expect(next.traceId).toBe(`${turn.traceId}_size1`);
    expect(next.recoveryRetry).toBeTrue();
    expect(next.conversationKey).toBeUndefined();
    expect(next.retainConversation).toBeFalse();
    expect(next.prepareResume).toBeUndefined();
    return "Recovered";
  }, session);
  expect(result).toBe("Recovered");
  expect(attempts).toBe(2);
  expect(session.resolve({ effort: "high", modelFamily: "6" })).toEqual({ chars: 113_100, tokens: 29_900 });
});

test.each([
  { kind: "ordinary", compact: false, lines: 830, rejected: { chars: 98_444, tokens: 36_024 } },
  { kind: "compaction", compact: true, lines: 925, rejected: { chars: 110_347, tokens: 44_868 } },
])("Sol 6.2 can retry a rejected $kind upload with large JSON tool results", async ({ compact, lines, rejected }) => {
  const turn = { ...baseTurn(), modelFamily: "6.2" as const };
  const retiredHandle = `request_${"a".repeat(32)}`;
  const checkpoint = `${SUMMARY_PREFIX}\nCompleted source edits and pending validation`;
  const outputs = Array.from({ length: 6 }, (_, index) =>
    `fixture-${index} 😀 ${retiredHandle}\n` + '"field":"/fixture/path", "status":"ok",\n'.repeat(lines));
  const parsed = parseRequest({
    model: turn.modelId, reasoning: { effort: "high" },
    input: [
      ...(compact ? [{ type: "message", role: "user", content: checkpoint }] : []),
      ...outputs.map((output, index) => ({ type: "function_call_output", call_id: `fixture-${index}`, output })),
      { type: "message", role: "user", content: "Compare the tool results." },
      ...(compact ? [{ type: "compaction_trigger" }] : []),
    ],
  });
  parsed._chatgptModelFamily = turn.modelFamily;
  const initial = compileChatGptWebPrompt(parsed, turn.capabilities, undefined, { experimentalMultipartParts: 6 });
  expect(initial.multipart?.parts).toHaveLength(6);
  const original = measureChatGptWebTransport(initial, parsed.modelId);
  expect(original.estimatedInputTokens).toBeGreaterThan(195_000);
  expect(original.estimatedInputTokens).toBeLessThan(240_000);

  const session = new ChatGptMessageLimitSession(turn.modelId);
  const answer = await runWithMessageLimitRecovery(turn, async candidate => {
    if (!candidate.recoveryRetry) throw rejection(rejected, { effort: "high", modelFamily: "6.2" });
    const limits = session.resolve({ effort: "high", modelFamily: "6.2" });
    const retried = compileBiggerContextPrompt(parsed, turn.capabilities, undefined, { resolveMessageLimits: () => limits });
    expect(retried.multipart!.parts.length).toBeGreaterThan(6);
    expect(retried.trimmedCompactionMessages).toBeUndefined();
    const transport = measureChatGptWebTransport(retried, parsed.modelId);
    expect(transport.estimatedInputTokens).toBeLessThan(240_000);
    expect(transport.maxMessageChars).toBeLessThanOrEqual(limits!.chars);
    expect(Math.max(transport.maxStageMessageTokens, transport.finalMessageTokens)).toBeLessThanOrEqual(limits!.tokens);
    const retryRecords = retried.multipart!.parts.flatMap(part => JSON.parse(part).records);
    const fragments = retryRecords.filter(record => record.kind === "tool_result_fragment");
    expect(fragments.length).toBeGreaterThan(outputs.length);
    const initialRecords = initial.multipart!.parts.flatMap(part => JSON.parse(part).records);
    const restored = retryRecords.flatMap(record => {
      if (record.kind !== "tool_result_fragment") return [record];
      if (record.fragment_index !== 0) return [];
      const { message_index } = record;
      const group = fragments.filter(record => record.message_index === message_index);
      expect(group.length).toBeGreaterThan(1);
      expect(group.map(record => record.fragment_index)).toEqual(group.map((_record, index) => index));
      expect(group.every(record => record.total_fragments === group.length)).toBeTrue();
      expect(group.slice(1).every(record => record.message === undefined)).toBeTrue();
      return [{
        kind: "message", message_index,
        message: { ...group[0].message, content: group.map(record => record.text).join("") },
      }];
    });
    expect(restored).toEqual(initialRecords);
    expect(restored.filter(record => record.message?.role === "tool_result").map(record => record.message.content))
      .toEqual(outputs.map(output => output.replace(retiredHandle, "[retired request handle]")));
    return "Recovered";
  }, session);
  expect(answer).toBe("Recovered");
}, 45_000);

test("a fresh Launcher retry preflights its prompt before opening a tab", async () => {
  const provider: CodexProviderConfig = {
    adapter: "chatgpt-web",
    baseUrl: `browser://${crypto.randomUUID()}`,
    chatgptWeb: { browserHost: "launcher", browserHostDescriptorPath: `missing-launcher-${crypto.randomUUID()}.json` },
  };
  const worker = ChatGptBrowserWorker.forProvider(provider);
  const turn = { ...baseTurn(), onPreparedSelected: async (reused: boolean, transactionId?: string) => {
    expect(reused).toBeFalse();
    expect(transactionId).toMatch(/^ctx_[a-f0-9]{32}$/);
    throw new Error("Prompt preflight failed");
  } };
  await expect(worker["runExclusive"](turn)).rejects.toThrow("Prompt preflight failed");
});

test("repeated size rejections stop after three retries and budgets strictly decrease", async () => {
  let attempts = 0;
  const session = new ChatGptMessageLimitSession(baseTurn().modelId);
  await expect(runWithMessageLimitRecovery(baseTurn(), async () => {
    attempts += 1;
    throw rejection();
  }, session)).rejects.toThrow("Observed size rejection");
  expect(attempts).toBe(4);
  expect(session.resolve({ effort: "high", modelFamily: "6" })).toEqual({ chars: 47_784, tokens: 12_632 });
});

test("repeated multipart rejections tighten the in-memory retry budget without replacing the inline limit", async () => {
  const root = mkdtempSync(join(tmpdir(), "chatgpt-multipart-retry-"));
  try {
    const profileKey = join(root, "profile");
    const legacyCachePath = join(profileKey, "message-limits.json");
    const store = new ChatGptMessageLimitStore(profileKey);
    const session = new ChatGptMessageLimitSession(baseTurn().modelId, store);
    const scope = { effort: "high" as const, modelFamily: "6" as const };
    const key = createChatGptMessageLimitKey({
      accountKey: createHash("sha256").update("multipart-retry-scope").digest("hex"),
      modelId: baseTurn().modelId, ...scope, planType: "plus", personal: true,
    });
    const inlineLimit = store.learn(key, { chars: 100_000, tokens: 40_000 });
    session.selectAccount({ accountKey: createHash("sha256").update("multipart-retry-scope").digest("hex"), planType: "plus", personal: true });
    const turn: BrowserTurn = {
      ...baseTurn(),
      prepare: async () => ({
        text: "data", images: [], release() {},
        multipart: { parts: ["first", "second"], commit: "commit" },
      }),
    };
    let attempts = 0;
    await expect(runWithMessageLimitRecovery(turn, async candidate => {
      attempts += 1;
      await candidate.prepare();
      throw new ChatGptWebAdapterError("Observed size rejection", {
        status: 400, errorType: "invalid_request_error", code: "context_length_exceeded", retryable: false,
        inputRejected: true, rejectedMessageSize: { chars: 80_000, tokens: 30_000 },
        rejectedMessageScope: scope,
      });
    }, session)).rejects.toThrow("Observed size rejection");
    expect(attempts).toBe(4);
    expect(session.resolve(scope)).toEqual({ chars: 21_970, tokens: 8_238, probeInline: true, confirmedInline: inlineLimit });
    expect(store.get(key)).toEqual(session.resolve(scope));
    expect(new ChatGptMessageLimitStore(profileKey).get(key)).toBeUndefined();
    expect(existsSync(legacyCachePath)).toBeFalse();
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test("an unconfirmed error does not trigger smaller-message recovery", async () => {
  let attempts = 0;
  await expect(runWithMessageLimitRecovery(baseTurn(), async () => {
    attempts += 1;
    throw new Error("Something has failed");
  }, new ChatGptMessageLimitSession(baseTurn().modelId))).rejects.toThrow("Something has failed");
  expect(attempts).toBe(1);
});

for (const scenario of ["output", "tools", "cancellation"] as const) {
  test(`size recovery refuses replay after ${scenario}`, async () => {
    const turn = baseTurn();
    if (scenario === "cancellation") turn.abortSignal = AbortSignal.abort();
    if (scenario === "tools") {
      const progress = new ChatGptExternalTurnProgress();
      progress.recordToolBatch(1);
      progress.recordToolResult();
      turn.externalProgress = progress;
    }
    let attempts = 0;
    await expect(runWithMessageLimitRecovery(turn, async next => {
      attempts += 1;
      if (scenario === "output") next.onTextDelta("Already visible");
      throw rejection();
    }, new ChatGptMessageLimitSession(turn.modelId))).rejects.toThrow("Observed size rejection");
    expect(attempts).toBe(1);
  });
}

test.each(["output", "tools", "cancellation"] as const)("a later rejection refuses further replay after %s", async scenario => {
  const turn = baseTurn();
  const abort = new AbortController();
  turn.abortSignal = abort.signal;
  const progress = new ChatGptExternalTurnProgress();
  turn.externalProgress = progress;
  let attempts = 0;
  await expect(runWithMessageLimitRecovery(turn, async next => {
    attempts += 1;
    if (attempts === 2) {
      if (scenario === "output") next.onTextDelta("Visible retry output");
      if (scenario === "tools") progress.recordToolBatch(1);
      if (scenario === "cancellation") abort.abort();
    }
    throw rejection();
  }, new ChatGptMessageLimitSession(turn.modelId))).rejects.toThrow("Observed size rejection");
  expect(attempts).toBe(2);
});

test("an unidentified retry does not reuse its transient limit after an account becomes known", async () => {
  const provider: CodexProviderConfig = {
    adapter: "chatgpt-web",
    baseUrl: `browser://${crypto.randomUUID()}`,
    chatgptWeb: {
      localToolsEnabled: false,
      solAvailable: true,
      experimentalBiggerContext: true,
    },
  };
  const worker = ChatGptBrowserWorker.forProvider(provider);
  const original = worker.run;
  const account = {
    accountKey: createHash("sha256").update("authenticated-account-fixture").digest("hex"),
    planType: "plus",
    personal: true,
  };
  let attempts = 0;
  worker.run = async turn => {
    attempts += 1;
    await turn.onPreparedSelected?.(false, `ctx_${"a".repeat(32)}`, attempts === 1 ? undefined : account);
    const prepared = await turn.prepare();
    if (attempts === 1) {
      expect(prepared.multipart).toBeUndefined();
      throw rejection();
    }
    expect(prepared.multipart).toBeUndefined();
    turn.onTextDelta("Recovered answer");
    return "Recovered answer";
  };
  try {
    const events: AdapterEvent[] = [];
    const turnId = crypto.randomUUID();
    const parsed = parseRequest({
      model: "gpt-5.6-sol",
      reasoning: { effort: "high" },
      client_metadata: {
        "x-codex-turn-metadata": JSON.stringify({ thread_id: crypto.randomUUID(), turn_id: turnId }),
      },
      input: [{
        type: "message",
        role: "user",
        content: `PRESERVE_THIS_RECORD ${"padding ".repeat(16_000)}`,
        internal_chat_message_metadata_passthrough: { turn_id: turnId, content_item_kinds: ["user.text"] },
      }],
    });
    parsed._chatgptModelFamily = "6";
    await createChatGptWebAdapter(provider).runTurn!(
      parsed,
      { headers: new Headers() },
      event => events.push(event),
    );
    expect(attempts).toBe(2);
    expect(events.some(event => event.type === "error")).toBeFalse();
    expect(events.at(-1)?.type).toBe("done");
  } finally {
    worker.run = original;
  }
});

test("the Responses adapter keeps learned limits in memory under the authenticated account scope", async () => {
  const root = mkdtempSync(join(tmpdir(), "chatgpt-message-limit-adapter-"));
  const profileKey = join(root, "runtime");
  const legacyCachePath = join(profileKey, "message-limits.json");
  const store = new ChatGptMessageLimitStore(profileKey);
  const storeSpy = spyOn(ChatGptMessageLimitStore, "forProfile").mockReturnValue(store);
  const provider: CodexProviderConfig = {
    adapter: "chatgpt-web",
    baseUrl: `browser://${crypto.randomUUID()}`,
    chatgptWeb: {
      localToolsEnabled: false,
      solAvailable: true,
      experimentalBiggerContext: true,
    },
  };
  const worker = ChatGptBrowserWorker.forProvider(provider);
  const original = worker.run;
  const account = {
    accountKey: createHash("sha256").update("persistent-authenticated-account-fixture").digest("hex"),
    planType: "plus",
    personal: true,
  };
  const scope = createChatGptMessageLimitKey({
    ...account,
    modelId: "gpt-5.6-sol",
    modelFamily: "6",
    effort: "high",
  });
  const expectedContent = `PRESERVE_THIS_RECORD ${"padding ".repeat(16_000)}`;
  let attempts = 0;
  worker.run = async turn => {
    attempts += 1;
    await turn.onPreparedSelected?.(false, `ctx_${"b".repeat(32)}`, account);
    const prepared = await turn.prepare();
    if (attempts === 1) {
      expect(prepared.multipart).toBeUndefined();
      throw rejection();
    }
    expect(prepared.multipart?.parts.length).toBeGreaterThan(1);
    const records = prepared.multipart!.parts.flatMap(part => JSON.parse(part).records);
    const wholeRecord = records.find((record: { kind?: string }) => record.kind === "message");
    expect(wholeRecord.message.content).toBe(expectedContent);
    turn.onTextDelta("Recovered answer");
    return "Recovered answer";
  };
  try {
    const events: AdapterEvent[] = [];
    const turnId = crypto.randomUUID();
    const parsed = parseRequest({
      model: "gpt-5.6-sol",
      reasoning: { effort: "high" },
      client_metadata: {
        "x-codex-turn-metadata": JSON.stringify({ thread_id: crypto.randomUUID(), turn_id: turnId }),
      },
      input: [{
        type: "message",
        role: "user",
        content: expectedContent,
        internal_chat_message_metadata_passthrough: { turn_id: turnId, content_item_kinds: ["user.text"] },
      }],
    });
    parsed._chatgptModelFamily = "6";
    await createChatGptWebAdapter(provider).runTurn!(parsed, { headers: new Headers() }, event => events.push(event));
    expect(attempts).toBe(2);
    expect(store.get(scope)).toEqual({ chars: 113_100, tokens: 29_900 });
    expect(new ChatGptMessageLimitStore(profileKey).get(scope)).toBeUndefined();
    expect(existsSync(legacyCachePath)).toBeFalse();
    expect(events.some(event => event.type === "error")).toBeFalse();
    expect(events.at(-1)?.type).toBe("done");
  } finally {
    worker.run = original;
    storeSpy.mockRestore();
    rmSync(root, { recursive: true, force: true });
  }
});
