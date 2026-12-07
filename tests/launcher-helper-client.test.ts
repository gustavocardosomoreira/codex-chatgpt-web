import { selectedSkillFile } from "../src/adapters/chatgpt-web/skill-attachments";
import { afterEach, expect, spyOn, test } from "bun:test";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { ChatGptCompactionHandoffAccepted, ChatGptWebAdapterError } from "../src/adapters/chatgpt-web/adapter-error";
import { LauncherBrowserHelperClient } from "../src/adapters/chatgpt-web/launcher-helper-client";
import { ChatGptMessageLimitSession, runWithMessageLimitRecovery } from "../src/adapters/chatgpt-web/message-limit-recovery";
import { compileBiggerContextPrompt } from "../src/adapters/chatgpt-web/usage";
import { parseRequest } from "../src/responses/parser";
import type { BrowserTurn, ResolvedBrowserConfig } from "../src/adapters/chatgpt-web/browser-worker";
import { LAUNCHER_BROWSER_HOST_KIND, LAUNCHER_BROWSER_IDLE_URL } from "../src/launcher-browser-host";

const roots: string[] = [];
afterEach(() => {
  for (const root of roots.splice(0)) rmSync(root, { recursive: true, force: true });
});

test.each([false, true])("size recovery crosses real IPC, including a second rejection after six parts (large=%s)", async large => {
  const root = mkdtempSync(join(tmpdir(), "codex-helper-size-recovery-"));
  roots.push(root);
  const helper = join(root, "helper.ts");
  writeFileSync(helper, `
    import { ChatGptBrowserWorker } from ${JSON.stringify(new URL("../src/adapters/chatgpt-web/browser-worker.ts", import.meta.url).href)};
    import { ChatGptWebAdapterError } from ${JSON.stringify(new URL("../src/adapters/chatgpt-web/adapter-error.ts", import.meta.url).href)};
    import { formatChatGptWebMultipartStage, formatChatGptWebMultipartCommit } from ${JSON.stringify(new URL("../src/adapters/chatgpt-web/prompt.ts", import.meta.url).href)};
    import { measureChatGptWebTransport } from ${JSON.stringify(new URL("../src/adapters/chatgpt-web/input-tokens.ts", import.meta.url).href)};
    import { createHash } from "node:crypto";
    let attempts = 0;
    let originalRecordsHash;
    const recordsHash = records => createHash("sha256").update(JSON.stringify(records)).digest("hex");
    ChatGptBrowserWorker.prototype.runBrowserTurn = async function(turn) {
      attempts++;
      const prepared = await turn.prepare();
      if (attempts === 1) {
        if (${large}) {
          if (prepared.multipart?.parts.length !== 2) throw new Error("Expected initial two-part prompt");
          originalRecordsHash = recordsHash(prepared.multipart.parts.flatMap(part => JSON.parse(part).records));
        } else if (prepared.multipart) throw new Error("Expected initial inline prompt");
        throw new ChatGptWebAdapterError("Observed HTTP 413", {
          status: 400, errorType: "invalid_request_error", code: "context_length_exceeded",
          retryable: false, inputRejected: true,
          rejectedMessageSize: ${JSON.stringify(large ? { chars: 257249, tokens: 70837 } : { chars: 208008, tokens: 56746 })},
          rejectedMessageScope: { effort: ${JSON.stringify(large ? "low" : "high")}, modelFamily: "5.6" },
        });
      }
      if (${large} && attempts === 2) {
        if (!prepared.multipart) throw new Error("Expected multipart retry after the scoped stage rejection");
        await turn.onSubmitted();
        throw new ChatGptWebAdapterError("Observed final-part HTTP 413", {
          status: 400, errorType: "invalid_request_error", code: "context_length_exceeded",
          retryable: false, inputRejected: true,
          rejectedMessageSize: { chars: 123691, tokens: 36757 },
          rejectedMessageScope: { effort: "high", modelFamily: "5.6" },
        });
      }
      if (attempts !== ${large ? 3 : 2} || !turn.traceId.endsWith(${JSON.stringify(large ? "_size2" : "_size1")})) throw new Error("Unexpected retry");
      if (turn.conversationKey || turn.retainConversation || turn.prepareResume) throw new Error("Retry reused rejected conversation");
      if (!prepared.multipart) throw new Error("Retry failed to switch to multipart");
      if (${large} && prepared.multipart.parts.length <= 2) throw new Error("Recovery did not repartition after the final-mode rejection");
      const transactionId = "ctx_0123456789abcdef0123456789abcdef";
      for (let index = 0; index < prepared.multipart.parts.length; index++) {
        const text = index === prepared.multipart.parts.length - 1
          ? formatChatGptWebMultipartCommit(prepared.multipart, transactionId)
          : formatChatGptWebMultipartStage(prepared.multipart.parts[index], transactionId, index + 1, prepared.multipart.parts.length).text;
        const characterLimit = ${large
          ? "index === prepared.multipart.parts.length - 1 ? 80399 : 167211"
          : "index === prepared.multipart.parts.length - 1 ? 135205 : 500000"};
        if (prepared.multipart && text.length > characterLimit) throw new Error("Retry exceeded the learned cap for this physical mode");
      }
      const transport = measureChatGptWebTransport(prepared, turn.modelId);
      if (prepared.multipart && (transport.finalMessageTokens > ${large ? 23892 : 36884}
        || transport.maxStageMessageTokens > ${large ? 46044 : 30000})) throw new Error("Retry exceeded the learned cap for this physical mode");
      if (${large}) {
        const fragments = new Map();
        const records = [];
        for (const record of prepared.multipart.parts.flatMap(part => JSON.parse(part).records)) {
          if (record.kind !== "record_fragment") { records.push(record); continue; }
          let group = fragments.get(record.record_index);
          if (!group) { group = []; fragments.set(record.record_index, group); records.push(group); }
          group.push(record);
        }
        const restored = records.map(record => Array.isArray(record)
          ? JSON.parse(record.sort((a,b) => a.fragment_index - b.fragment_index).map(fragment => fragment.json).join("")) : record);
        if (recordsHash(restored) !== originalRecordsHash) throw new Error("Canonical context changed during recovery");
      }
      await turn.onSubmitted();
      turn.onTextDelta("Recovered through IPC");
      return "Recovered through IPC";
    };
    await import(${JSON.stringify(new URL("../src/adapters/chatgpt-web/browser-helper-main.ts", import.meta.url).href)});
  `);
  const lifecycle: Array<Record<string, unknown>> = [];
  const server = Bun.serve({
    hostname: "127.0.0.1", port: 0,
    async fetch(request) {
      const body = await request.json() as Record<string, unknown>;
      if (body.phase !== "heartbeat") lifecycle.push(body);
      if (body.phase === "start") {
        return Response.json({ surfaceId: "launcher_surface_id_0123456789AB", reused: false, connectorBound: false });
      }
      return Response.json({ cancelledByUser: false });
    },
  });
  const descriptorPath = join(root, "launcher.json");
  writeFileSync(descriptorPath, JSON.stringify({
    version: 3, kind: LAUNCHER_BROWSER_HOST_KIND, profile: "production", pid: process.pid,
    endpoint: "http://127.0.0.1:39001",
    control: { endpoint: `http://127.0.0.1:${server.port}`, token: "launcher-control-token-0123456789abcdefghijklmnop" },
    helper: { executable: process.execPath, script: helper },
    partition: "persist:codex-web-gpt-chatgpt", idleUrl: LAUNCHER_BROWSER_IDLE_URL,
    surfaceId: "launcher_surface_id_0123456789AB",
    surfaceTargets: { launcher_surface_id_0123456789AB: "native-owned-target" },
    createdAt: new Date().toISOString(),
  }));
  const client = new LauncherBrowserHelperClient({
    appName: "Codex Native2", browserHost: "launcher", browserHostDescriptorPath: descriptorPath,
    browserHelperScriptPath: helper, storageStatePath: join(root, "unused-state.json"),
    chromeExecutablePath: join(root, "unused-chrome"), turnTimeoutMs: 60_000,
    headed: true, autoApproveToolCalls: false, useTemporaryChats: true,
  });
  const capabilities = { localToolsEnabled: false, solAvailable: true, extraHighAvailable: false, proAvailable: false };
  const parsed = parseRequest({ model: "gpt-5.6-sol", reasoning: { effort: "high" },
    input: large
      ? Array.from({ length: 128 }, (_, index) => ({ type: "message", role: "user", content: `PRESERVE_RECORD_${index} ` + "a b c ".repeat(370) }))
      : [{ type: "message", role: "user", content: "PRESERVE_ALL_DATA " + "padding ".repeat(24_000) }],
  });
  parsed._chatgptModelFamily = "5.6";
  const session = new ChatGptMessageLimitSession(parsed.modelId);
  const deltas: string[] = [];
  const preparedParts: number[] = [];
  try {
    const result = await runWithMessageLimitRecovery({
      traceId: "abcdef654321", modelId: parsed.modelId, modelFamily: "5.6", reasoning: "high", capabilities,
      conversationKey: "a".repeat(64), retainConversation: true,
      prepareResume: async () => ({ text: "suffix", images: [], release() {} }),
      prepare: async () => {
        const compiled = compileBiggerContextPrompt(parsed, capabilities, undefined, {
          resolveMessageLimits: mode => session.resolve(mode),
        });
        preparedParts.push(compiled.multipart?.parts.length ?? 1);
        return { ...compiled, release() {} };
      },
      onTextDelta: text => { deltas.push(text); },
    }, turn => client.run(turn), session);
    expect(result).toBe("Recovered through IPC");
    expect(session.resolve({ effort: "high", modelFamily: "5.6" })).toEqual(large
      ? { chars: 80399, tokens: 23892, probeInline: true }
      : { chars: 135205, tokens: 36884 });
    if (large) expect(session.resolve({ effort: "low", modelFamily: "5.6" }))
      .toEqual({ chars: 167_211, tokens: 46_044, probeInline: true });
    if (large) {
      expect(preparedParts[0]).toBe(2);
      expect(preparedParts[1]).toBeGreaterThanOrEqual(2);
      expect(preparedParts[2]).toBeGreaterThan(preparedParts[1]!);
    }
    expect(deltas).toEqual(["Recovered through IPC"]);
    const retryTraceId = `abcdef654321_size${large ? 2 : 1}`;
    expect(lifecycle.map(event => event.phase)).toEqual([
      "start", "end", ...(large ? ["start", "end"] : []), "start", "end",
    ]);
    const ends = lifecycle.filter(event => event.phase === "end");
    for (const failure of ends.slice(0, -1)) {
      expect(failure).toMatchObject({ status: "failed", sizeRejected: true });
      expect(failure.recoveryCompleted).toBeUndefined();
    }
    expect(ends.at(-1)).toMatchObject({ traceId: retryTraceId, helperPid: lifecycle.at(-2)?.helperPid, status: "completed", recoveryCompleted: true });
    expect(ends.at(-1)?.sizeRejected).toBeUndefined();
    expect(ends.at(-1)?.helperPid).not.toBe(process.pid);
  } finally {
    await client.close();
    await server.stop(true);
  }
}, 30_000);

test.each([[false, false], [false, true], [true, false], [true, true]])("helper verification preserves Temporary Chat=%s and discards retired saved-chat=%s", async (useTemporaryChats, useSavedChats) => {
  const root = mkdtempSync(join(tmpdir(), "codex-verification-chat-mode-"));
  roots.push(root);
  const helper = join(root, "helper.ts");
  writeFileSync(helper, `
    import { ChatGptBrowserWorker } from ${JSON.stringify(new URL("../src/adapters/chatgpt-web/browser-worker.ts", import.meta.url).href)};
    // Keep the launcher request, helper protocol and worker configuration real; replace browser IO.
    ChatGptBrowserWorker.prototype.verifyConnector = async function() {
      if (Object.hasOwn(this.config, "useSavedChats")) throw new Error("Retired setting reached helper worker");
      if (this.config.useTemporaryChats !== ${useTemporaryChats}) throw new Error("Temporary Chat preference lost in verification IPC");
      return this.config.appName;
    };
    await import(${JSON.stringify(new URL("../src/adapters/chatgpt-web/browser-helper-main.ts", import.meta.url).href)});
  `, { mode: 0o700 });
  const { verifyConnectorWithBrowserHelper } = require("../launcher/electron/browser-helper-verifier.cjs");
  expect(await verifyConnectorWithBrowserHelper({
    helper: { executable: process.execPath, script: helper },
    descriptorPath: join(root, "launcher.json"),
    appName: "Codex Native2", useTemporaryChats, useSavedChats,
  })).toEqual({ ok: true, appName: "Codex Native2" });
});

test("daemon streams browser lifecycle through the real helper process", async () => {
  const root = mkdtempSync(join(tmpdir(), "codex-launcher-helper-client-"));
  roots.push(root);
  const helper = join(root, "helper.ts");
  writeFileSync(helper, `
    import { ChatGptBrowserWorker } from ${JSON.stringify(new URL("../src/adapters/chatgpt-web/browser-worker.ts", import.meta.url).href)};
    // Substitute only the browser. Both sides of the production IPC protocol run unchanged.
    ChatGptBrowserWorker.prototype.run = async function(turn) {
      if (Object.hasOwn(this.config, "useSavedChats")) throw new Error("Retired setting reached helper worker");
      if (this.config.useTemporaryChats !== true) throw new Error("Temporary Chat preference lost in turn IPC");
      if (turn.modelFamily !== "5.6") throw new Error("Pinned model family lost in helper IPC");
      await turn.onPreparedSelected(false);
      const prepared = await turn.prepare();
      if (prepared.skillFiles?.[0]?.text !== "<skill>\\n<name>ipc</name>\\n<path>/skills/ipc/SKILL.md</path>\\ncheck IPC\\n</skill>") throw new Error("Skill file lost in IPC");
      if (prepared.multipart.parts.length !== 6) throw new Error("Multipart context was lost");
      for (let index = 1; index < prepared.multipart.parts.length; index++) {
        await turn.onMultipartStageAcknowledged?.(index);
      }
      await turn.onSendActivated();
      turn.onSubmitted();
      turn.onHeartbeat();
      turn.onGenerationProgress();
      turn.onReasoningSummary("Reading project");
      turn.onReasoningSummary(" files", true);
      turn.onTextDelta("done");
      if (turn.captureLunaCheckpoint) turn.onLunaCheckpoint({
        answerHash: "a".repeat(64),
        checkpoint: {
          version: 1,
          objective: "Finish the helper test.",
          state: ["The answer streamed."],
          evidence: ["The helper emitted a checkpoint event."],
          decisions: [],
          pending: [],
        },
      });
      return "done";
    };
    await import(${JSON.stringify(new URL("../src/adapters/chatgpt-web/browser-helper-main.ts", import.meta.url).href)});
  `, { mode: 0o700 });
  const descriptorHelper = join(root, "descriptor-helper.cjs");
  writeFileSync(descriptorHelper, "process.exit(99);\n", { mode: 0o700 });
  const descriptorPath = join(root, "launcher.json");
  writeFileSync(descriptorPath, `${JSON.stringify({
    version: 3,
    kind: LAUNCHER_BROWSER_HOST_KIND,
    profile: "production",
    pid: process.pid,
    endpoint: "http://127.0.0.1:39001",
    control: {
      endpoint: "http://127.0.0.1:39002",
      token: "launcher-control-token-0123456789abcdefghijklmnop",
    },
    helper: { executable: process.execPath, script: descriptorHelper },
    partition: "persist:codex-web-gpt-chatgpt",
    idleUrl: LAUNCHER_BROWSER_IDLE_URL,
    surfaceId: "launcher_surface_id_0123456789AB",
    surfaceTargets: { ["launcher_surface_id_0123456789AB"]: "native-owned-target" },
    createdAt: new Date().toISOString(),
  })}\n`, { mode: 0o600 });
  const config: ResolvedBrowserConfig = {
    appName: "Codex Native2",
    browserHost: "launcher",
    browserHostDescriptorPath: descriptorPath,
    browserHelperScriptPath: helper,
    storageStatePath: join(root, "unused-state.json"),
    chromeExecutablePath: join(root, "unused-chrome"),
    turnTimeoutMs: 60_000,
    headed: true,
    autoApproveToolCalls: false,
    useTemporaryChats: true,
  };
  const reasoning: Array<{ text: string; continuation: boolean }> = [];
  const deltas: string[] = [];
  const checkpoints: unknown[] = [];
  const acknowledgedStages: number[] = [];
  let sendActivated = false;
  let submitted = false;
  let heartbeats = 0;
  let generationProgress = 0;
  let released = false;
  const client = new LauncherBrowserHelperClient(config);
  try {
    const result = await client.run({
      traceId: "abcdef123456",
      modelId: "gpt-5.6-sol",
      reasoning: "high",
      modelFamily: "5.6",
      capabilities: { localToolsEnabled: false, solAvailable: true, extraHighAvailable: false, proAvailable: false },
      prepare: async () => ({
        text: "inspect", images: [],
        skillFiles: [selectedSkillFile({ role: "user", origin: "codex_skill", timestamp: 0,
          content: "<skill>\n<name>ipc</name>\n<path>/skills/ipc/SKILL.md</path>\ncheck IPC\n</skill>",
        })],
        multipart: { parts: ["part one", "part two", "part three", "part four", "part five", "part six"], commit: "inspect" },
        release: () => { released = true; },
      }),
      onMultipartStageAcknowledged: stage => { acknowledgedStages.push(stage); },
      onSendActivated: () => { sendActivated = true; },
      onSubmitted: () => { submitted = true; },
      onHeartbeat: () => { heartbeats++; },
      onGenerationProgress: () => { generationProgress++; },
      onReasoningSummary: (text, continuation) => reasoning.push({ text, continuation: continuation === true }),
      onTextDelta: text => deltas.push(text),
      captureLunaCheckpoint: true,
      onLunaCheckpoint: checkpoint => checkpoints.push(checkpoint),
    });
    expect(result).toBe("done");
    expect(reasoning).toEqual([
      { text: "Reading project", continuation: false },
      { text: " files", continuation: true },
    ]);
    expect(deltas).toEqual(["done"]);
    expect(sendActivated).toBe(true);
    expect(submitted).toBe(true);
    expect(heartbeats).toBe(1);
    expect(generationProgress).toBe(1);
    expect(acknowledgedStages).toEqual([1, 2, 3, 4, 5]);
    expect(checkpoints).toEqual([{
      answerHash: "a".repeat(64),
      checkpoint: {
        version: 1,
        objective: "Finish the helper test.",
        state: ["The answer streamed."],
        evidence: ["The helper emitted a checkpoint event."],
        decisions: [],
        pending: [],
      },
    }]);
    expect(released).toBe(true);
  } finally {
    await client.close();
  }
});

test("compaction completion, cancellation and pre-Send preservation cross real helper IPC", async () => {
  const root = mkdtempSync(join(tmpdir(), "codex-helper-compaction-end-"));
  roots.push(root);
  const helper = join(root, "helper.ts");
  writeFileSync(helper, `
    import { ChatGptBrowserWorker } from ${JSON.stringify(new URL("../src/adapters/chatgpt-web/browser-worker.ts", import.meta.url).href)};
    import { ChatGptWebAdapterError } from ${JSON.stringify(new URL("../src/adapters/chatgpt-web/adapter-error.ts", import.meta.url).href)};
    const runBrowserTurn = ChatGptBrowserWorker.prototype.runBrowserTurn;
    ChatGptBrowserWorker.prototype.runBrowserTurn = async function(...args) {
      if (args[0].traceId !== "compaction_model_check") return runBrowserTurn.apply(this, args);
      args[6]();
      throw new ChatGptWebAdapterError("Model check failed", {
        status: 400, errorType: "invalid_request_error", code: "model_version_unavailable", retryable: false,
      });
    };
    const run = ChatGptBrowserWorker.prototype.run;
    ChatGptBrowserWorker.prototype.run = function(turn) {
      // Substitute the browser wait only. Actual worker catch/finally, IPC and launcher end run.
      this.runStage = async () => {
        const stopped = new Promise((resolve, reject) => {
          turn.abortSignal.addEventListener("abort", () => reject(
            turn.traceId === "compaction_real_failure"
              ? new Error("independent browser failure")
              : new DOMException("ChatGPT web turn aborted", "AbortError")
          ), { once: true });
        });
        turn.onSubmitted();
        return stopped;
      };
      return run.call(this, turn);
    };
    await import(${JSON.stringify(new URL("../src/adapters/chatgpt-web/browser-helper-main.ts", import.meta.url).href)});
  `, { mode: 0o700 });
  const ended = new Map<string, Record<string, unknown>>();
  const server = Bun.serve({
    hostname: "127.0.0.1", port: 0,
    async fetch(request) {
      const body = await request.json() as Record<string, unknown>;
      if (body.phase === "start") return Response.json({
        ok: true, surfaceId: "launcher_surface_id_0123456789AB", reused: true, connectorBound: true,
      });
      if (body.phase === "end") ended.set(body.traceId as string, body);
      return Response.json({
        ok: true, cancelledByUser: false,
        ...(body.status === "compaction_not_sent" ? { retainedConversationPreserved: true } : {}),
      });
    },
  });
  const descriptorPath = join(root, "launcher.json");
  writeFileSync(descriptorPath, JSON.stringify({
    version: 3, kind: LAUNCHER_BROWSER_HOST_KIND, profile: "production", pid: process.pid,
    endpoint: `http://127.0.0.1:${server.port}`,
    control: { endpoint: `http://127.0.0.1:${server.port}`, token: "launcher-control-token-0123456789abcdefghijklmnop" },
    helper: { executable: process.execPath, script: helper },
    partition: "persist:codex-web-gpt-chatgpt", idleUrl: LAUNCHER_BROWSER_IDLE_URL,
    surfaceId: "launcher_surface_id_0123456789AB", createdAt: new Date().toISOString(),
    surfaceTargets: { launcher_surface_id_0123456789AB: "native-owned-target" },
  }), { mode: 0o600 });
  const client = new LauncherBrowserHelperClient({
    appName: "Codex Native2", browserHost: "launcher", browserHostDescriptorPath: descriptorPath,
    browserHelperScriptPath: helper, browserDiagnosticsPath: join(root, "diagnostics"),
    storageStatePath: join(root, "unused-state.json"), chromeExecutablePath: join(root, "unused-chrome"),
    turnTimeoutMs: 60_000, headed: true, autoApproveToolCalls: false, useTemporaryChats: false,
  });
  const logs: string[] = [];
  const logger = spyOn(console, "info").mockImplementation((...args) => { logs.push(args.join(" ")); });
  try {
    for (const [traceId, reason, status] of [
      ["compaction_accepted", new ChatGptCompactionHandoffAccepted(), "completed"],
      ["compaction_cancelled", new DOMException("user cancelled", "AbortError"), "aborted"],
      ["compaction_same_text", new DOMException("Structured compaction handoff accepted", "AbortError"), "aborted"],
      ["compaction_deadline", new Error("compaction deadline exceeded"), "aborted"],
      ["compaction_real_failure", new ChatGptCompactionHandoffAccepted(), "failed"],
    ] as const) {
      const controller = new AbortController();
      let released = false;
      const prepare = async () => ({ text: "checkpoint instruction", images: [], release: () => { released = true; } });
      await expect(client.run({
        traceId, modelId: "gpt-5.6-sol", reasoning: "high",
        capabilities: { localToolsEnabled: false, solAvailable: true, extraHighAvailable: false, proAvailable: false },
        nativeConnector: true, conversationKey: "a".repeat(64), requireRetainedConversation: true,
        prepare, prepareResume: prepare, abortSignal: controller.signal,
        onSubmitted: () => { controller.abort(reason); }, onTextDelta() {},
      })).rejects.toThrow(traceId === "compaction_real_failure"
        ? "independent browser failure"
        : traceId === "compaction_accepted" ? "Structured compaction handoff accepted" : "ChatGPT web turn aborted");
      // Logical outcome is observed only after the real helper's launcher retirement handshake.
      expect(ended.get(traceId)?.status).toBe(status);
      expect(ended.get(traceId)?.retain).toBeUndefined();
      expect(released).toBeTrue();
    }
    const prepare = async () => ({ text: "checkpoint instruction", images: [], release() {} });
    await expect(client.run({
      traceId: "compaction_model_check", modelId: "gpt-5.6-sol", reasoning: "high",
      capabilities: { localToolsEnabled: false, solAvailable: true, extraHighAvailable: false, proAvailable: false },
      nativeConnector: true, conversationKey: "a".repeat(64), requireRetainedConversation: true, compaction: true,
      prepare, prepareResume: prepare, onTextDelta() {},
    })).rejects.toMatchObject({ code: "model_version_unavailable", retainedConversationPreserved: true });
    expect(ended.get("compaction_model_check")?.status).toBe("compaction_not_sent");
    await client.close();
    expect(logs.some(line => line.includes("compaction_accepted ended after accepted structured compaction handoff"))).toBeTrue();
    expect(logs.some(line => line.includes("compaction_accepted failed:"))).toBeFalse();
    for (const traceId of ["compaction_cancelled", "compaction_same_text", "compaction_deadline", "compaction_real_failure"]) {
      expect(logs.some(line => line.includes(`${traceId} failed:`))).toBeTrue();
    }
  } finally {
    await client.close();
    logger.mockRestore();
    await server.stop(true);
  }
});

test("launcher helper protocol preserves multipart context, broker identity and the compaction flag", async () => {
  const sent: Record<string, unknown>[] = [];
  const client = new LauncherBrowserHelperClient({
    appName: "Codex Native2 DEV",
    browserHost: "launcher",
    browserHostDescriptorPath: "/durable/launcher.json",
    storageStatePath: "/durable/unused-state.json",
    chromeExecutablePath: "/durable/unused-chrome",
    turnTimeoutMs: 60_000,
    headed: true,
    autoApproveToolCalls: false,
    useTemporaryChats: false,
  });
  const internal = client as unknown as {
    pending: Map<string, { resolve(value: string): void }>;
    child?: unknown;
    ensureChild(): Promise<void>;
    send(message: Record<string, unknown>): Promise<void>;
    finish(id: string): void;
    handleLine(child: unknown, line: string): void;
  };
  const child = {};
  internal.child = child;
  internal.ensureChild = async () => {};
  internal.send = async message => {
    sent.push(message);
    if (typeof message.id !== "string") return;
    if (message.type === "run") {
      queueMicrotask(() => internal.handleLine(child, JSON.stringify({
        type: "event",
        id: message.id,
        event: "prepared_selected",
        reused: false,
        transactionId: `ctx_${"a".repeat(32)}`,
      })));
    } else if (message.type === "prepared_selected_ack") {
      queueMicrotask(() => internal.handleLine(child, JSON.stringify({
        type: "result",
        id: message.id,
        text: "done",
      })));
    }
  };

  await expect(client.run({
    traceId: "multipart-123",
    modelId: "gpt-5.6-sol",
    reasoning: "high",
    capabilities: { localToolsEnabled: false, solAvailable: true, extraHighAvailable: true, proAvailable: true },
    compaction: true,
    prepare: async transactionId => {
      expect(transactionId).toBe(`ctx_${"a".repeat(32)}`);
      return {
        text: "commit",
        images: [],
        turnToken: "turn_0123456789abcdef0123456789abcdef",
        multipart: { parts: Array.from({ length: 6 }, (_, index) => JSON.stringify({ part: index + 1 })), commit: "commit" },
        trimmedCompactionMessages: 4,
        contextTokenBreakdown: { developer: { records: 1, chars: 400, tokens: 100 } },
        release() {},
      };
    },
    onTextDelta() {},
  })).resolves.toBe("done");

  expect(sent[0]).toMatchObject({
    type: "run",
    turn: {
      compaction: true,
    },
  });
  expect(sent[1]).toMatchObject({
    type: "prepared_selected_ack",
    prepared: {
        text: "commit",
        turnToken: "turn_0123456789abcdef0123456789abcdef",
        multipart: { parts: Array.from({ length: 6 }, (_, index) => JSON.stringify({ part: index + 1 })), commit: "commit" },
        trimmedCompactionMessages: 4,
        contextTokenBreakdown: { developer: { records: 1, chars: 400, tokens: 100 } },
    },
  });
});

test("an abort dispatched during run submission cannot overtake the run frame", async () => {
  const controller = new AbortController();
  const messages: string[] = [];
  let released = false;
  const client = new LauncherBrowserHelperClient({
    appName: "Codex Native",
    browserHost: "launcher",
    browserHostDescriptorPath: "/durable/launcher.json",
    storageStatePath: "/durable/unused-state.json",
    chromeExecutablePath: "/durable/unused-chrome",
    turnTimeoutMs: 60_000,
    headed: true,
    autoApproveToolCalls: false,
    useTemporaryChats: false,
  });
  const internal = client as unknown as {
    ensureChild(): Promise<void>;
    send(message: { type: string; id?: string }): Promise<void>;
    finishWithError(id: string, error: Error): void;
  };
  internal.ensureChild = async () => {};
  internal.send = async message => {
    messages.push(message.type);
    if (message.type === "run") controller.abort();
    if (message.type === "abort" && message.id) {
      queueMicrotask(() => internal.finishWithError(
        message.id!,
        new DOMException("ChatGPT web turn aborted", "AbortError"),
      ));
    }
  };

  await expect(client.run({
    traceId: "abort-order-123",
    modelId: "gpt-5.6-sol",
    reasoning: "high",
    capabilities: { localToolsEnabled: false, solAvailable: true, extraHighAvailable: false, proAvailable: false },
    abortSignal: controller.signal,
    prepare: async () => ({
      text: "inspect",
      images: [],
      release: () => { released = true; },
    }),
    onTextDelta: () => {},
  })).rejects.toMatchObject({ name: "AbortError" });

  expect(messages).toEqual(["run", "abort"]);
  expect(released).toBe(false);
});

test("structured helper errors preserve the ChatGPT adapter failure contract", async () => {
  const client = new LauncherBrowserHelperClient({
    appName: "Codex Native",
    browserHost: "launcher",
    browserHostDescriptorPath: "/durable/launcher.json",
    storageStatePath: "/durable/unused-state.json",
    chromeExecutablePath: "/durable/unused-chrome",
    turnTimeoutMs: 60_000,
    headed: true,
    autoApproveToolCalls: false,
    useTemporaryChats: false,
  });
  const internal = client as unknown as {
    child?: unknown;
    pending: Map<string, {
      turn: BrowserTurn;
      resolve: (value: string) => void;
      reject: (error: Error) => void;
    }>;
    handleLine(child: unknown, line: string): void;
  };
  const child = {};
  internal.child = child;
  const result = new Promise<string>((resolveResult, rejectResult) => {
    internal.pending.set("rate-limit-123", {
      turn: {
        traceId: "rate-limit-123",
        modelId: "chatgpt-web/medium",
        capabilities: { localToolsEnabled: false, solAvailable: true, extraHighAvailable: false, proAvailable: false },
        prepare: async () => ({ text: "inspect", images: [], release() {} }),
        onTextDelta() {},
      },
      resolve: resolveResult,
      reject: rejectResult,
    });
  });

  internal.handleLine(child, JSON.stringify({
    type: "error",
    id: "rate-limit-123",
    name: "ChatGptWebAdapterError",
    message: "ChatGPT rate limit: too many requests are being made too quickly. Wait before retrying.",
    status: 429,
    errorType: "rate_limit_error",
    code: "rate_limit_exceeded",
    retryable: true,
  }));

  const error = await result.then(() => undefined, failure => failure);
  expect(error).toBeInstanceOf(ChatGptWebAdapterError);
  expect(error).toMatchObject({
    status: 429,
    errorType: "rate_limit_error",
    code: "rate_limit_exceeded",
    retryable: true,
  });
});

test("an older helper cannot silently drop selected skill files and releases the prepared turn", async () => {
  const client = new LauncherBrowserHelperClient({
    appName: "Codex Native2", browserHost: "launcher", browserHostDescriptorPath: "/durable/launcher.json",
    storageStatePath: "/durable/unused.json", chromeExecutablePath: "/durable/chrome", headed: true, autoApproveToolCalls: false, useTemporaryChats: false,
  });
  const internal = client as unknown as {
    child: unknown;
    ensureChild(): Promise<void>;
    send(message: Record<string, unknown>): Promise<void>;
    handleLine(child: unknown, line: string): void;
  };
  const child = {};
  internal.child = child;
  internal.ensureChild = async () => {};
  const sent: string[] = [];
  internal.send = async message => {
    sent.push(String(message.type));
    if (message.type === "run") queueMicrotask(() => internal.handleLine(child, JSON.stringify({
      type: "event", id: message.id, event: "prepared_selected", reused: false,
    })));
    if (message.type === "abort") queueMicrotask(() => internal.handleLine(child, JSON.stringify({
      type: "error", id: message.id, message: "aborted",
    })));
  };
  let released = false;
  await expect(client.run({
    traceId: "skill-old-helper", modelId: "gpt-5.6-sol", reasoning: "high",
    capabilities: { localToolsEnabled: false, solAvailable: true, extraHighAvailable: false, proAvailable: false },
    prepare: async () => ({ text: "inspect", images: [],
      skillFiles: [selectedSkillFile({ role: "user", origin: "codex_skill", timestamp: 0,
        content: "<skill>\n<name>test</name>\n<path>/test</path>\ncheck\n</skill>",
      })],
      release() { released = true; },
    }),
    onTextDelta() {},
  })).rejects.toThrow("does not support skill attachments");
  expect(sent).toEqual(["run", "abort"]);
  expect(released).toBe(true);
});
