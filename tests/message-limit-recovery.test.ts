import { expect, test } from "bun:test";
import { ChatGptWebAdapterError } from "../src/adapters/chatgpt-web/adapter-error";
import type { BrowserTurn } from "../src/adapters/chatgpt-web/browser-worker";
import { ChatGptBrowserWorker } from "../src/adapters/chatgpt-web/browser-worker";
import { createChatGptWebAdapter } from "../src/adapters/chatgpt-web/index";
import { runWithMessageLimitRecovery } from "../src/adapters/chatgpt-web/message-limit-recovery";
import { ChatGptExternalTurnProgress } from "../src/adapters/chatgpt-web/turn-progress";
import { parseRequest } from "../src/responses/parser";
import { compileBiggerContextPrompt } from "../src/adapters/chatgpt-web/usage";
import { CHATGPT_RECOVERY_MULTIPART_PART_COUNTS, isChatGptWebMultipartPartCount } from "../src/adapters/chatgpt-web/prompt";
import { measureChatGptWebTransport } from "../src/adapters/chatgpt-web/input-tokens";
import { resolveChatGptWebMultipartContextWindow } from "../src/chatgpt-web-models";
import type { AdapterEvent, CodexProviderConfig } from "../src/types";

const rejection = (size = { chars: 174_000, tokens: 46_000 }) => new ChatGptWebAdapterError(
  "Observed size rejection",
  {
    status: 400,
    errorType: "invalid_request_error",
    code: "context_length_exceeded",
    retryable: false,
    inputRejected: true,
    rejectedMessageSize: size,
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

test("one huge record is reconstructed losslessly across more than six recovery messages", () => {
  const content = 'MARKER 😀 "quoted" \\ \\n ' + "a b c ".repeat(24_000);
  const parsed = parseRequest({ model: "gpt-5.6-sol", reasoning: { effort: "high" },
    input: [{ type: "message", role: "user", content }],
  });
  parsed._chatgptModelFamily = "5.6";
  const limits = { chars: 30_000, tokens: 14_000 };
  const compiled = compileBiggerContextPrompt(parsed, baseTurn().capabilities, undefined, { messageLimits: limits });
  expect(compiled.multipart!.parts.length).toBeGreaterThan(6);
  const fragments = compiled.multipart!.parts.flatMap(part => JSON.parse(part).records)
    .filter((record: { kind: string }) => record.kind === "record_fragment")
    .sort((a: { fragment_index: number }, b: { fragment_index: number }) => a.fragment_index - b.fragment_index);
  expect(fragments.length).toBe(fragments[0].total_fragments);
  expect(JSON.parse(fragments.map((fragment: { json: string }) => fragment.json).join("")).message.content).toBe(content);
  const transport = measureChatGptWebTransport(compiled, parsed.modelId);
  expect(transport.maxMessageChars).toBeLessThanOrEqual(limits.chars);
  expect(Math.max(transport.maxStageMessageTokens, transport.finalMessageTokens)).toBeLessThanOrEqual(limits.tokens);
}, 15_000);

test("more physical uploads still reject context above the model's aggregate ceiling", () => {
  const parsed = parseRequest({ model: "gpt-5.6-sol", reasoning: { effort: "high" },
    input: Array.from({ length: 128 }, () => ({ type: "message", role: "user", content: "a b c ".repeat(370) })),
  });
  parsed._chatgptModelFamily = "6";
  expect(() => compileBiggerContextPrompt(parsed, baseTurn().capabilities, undefined, {
    messageLimits: { chars: 80_399, tokens: 23_892 },
  })).toThrow("120,000-token 24-part ceiling");
}, 15_000);

test("confirmed size rejection retries once on a fresh conversation with a smaller learned budget", async () => {
  const turn = {
    ...baseTurn(),
    conversationKey: "previous",
    retainConversation: true,
    prepareResume: async () => ({ text: "suffix", images: [], release() {} }),
  };
  let attempts = 0;
  let learned: { chars: number; tokens: number } | undefined;
  const result = await runWithMessageLimitRecovery(turn, async next => {
    attempts += 1;
    if (attempts === 1) throw rejection();
    expect(next.traceId).toBe(`${turn.traceId}_size1`);
    expect(next.conversationKey).toBeUndefined();
    expect(next.retainConversation).toBeFalse();
    expect(next.prepareResume).toBeUndefined();
    return "Recovered";
  }, limits => { learned = limits; });
  expect(result).toBe("Recovered");
  expect(attempts).toBe(2);
  expect(learned).toEqual({ chars: 113_100, tokens: 29_900 });
});

test("repeated size rejections stop after three retries and budgets strictly decrease", async () => {
  let attempts = 0;
  let recompiles = 0;
  let previous = { chars: Infinity, tokens: Infinity };
  await expect(runWithMessageLimitRecovery(baseTurn(), async () => {
    attempts += 1;
    throw rejection();
  }, limits => {
    recompiles += 1;
    expect(limits.chars).toBeLessThan(previous.chars);
    expect(limits.tokens).toBeLessThan(previous.tokens);
    previous = limits;
  })).rejects.toThrow("Observed size rejection");
  expect(attempts).toBe(4);
  expect(recompiles).toBe(3);
});

test("an unconfirmed error does not trigger smaller-message recovery", async () => {
  let attempts = 0;
  await expect(runWithMessageLimitRecovery(baseTurn(), async () => {
    attempts += 1;
    throw new Error("Something has failed");
  }, () => { throw new Error("must not recompile"); })).rejects.toThrow("Something has failed");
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
    }, () => { throw new Error("must not recompile"); })).rejects.toThrow("Observed size rejection");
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
  }, () => {})).rejects.toThrow("Observed size rejection");
  expect(attempts).toBe(2);
});

test("normal Responses adapter recompiles an observed rejection into multipart without exposing the first error", async () => {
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
  let attempts = 0;
  worker.run = async turn => {
    const prepared = await turn.prepare();
    attempts += 1;
    if (attempts === 1) {
      expect(prepared.multipart).toBeUndefined();
      throw rejection();
    }
    expect(prepared.multipart?.parts.length).toBeGreaterThan(1);
    const fragments = prepared.multipart!.parts
      .flatMap(part => JSON.parse(part).records)
      .filter((record: { kind?: string }) => record.kind === "record_fragment")
      .sort((a: { fragment_index: number }, b: { fragment_index: number }) => a.fragment_index - b.fragment_index);
    expect(fragments.length).toBeGreaterThan(1);
    const reconstructed = JSON.parse(fragments.map((fragment: { json: string }) => fragment.json).join(""));
    expect(reconstructed.message.content).toContain("PRESERVE_THIS_RECORD");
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
