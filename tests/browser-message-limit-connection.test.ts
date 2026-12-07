import { expect, spyOn, test } from "bun:test";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  ChatGptBrowserObservationTimeoutError,
  ChatGptBrowserWorker,
  type BrowserTurn,
} from "../src/adapters/chatgpt-web/browser-worker";
import * as launcherHost from "../src/launcher-browser-host";

test.each(["rebind", "prepare-failure", "viewport-failure", "pending-rebind", "unscoped"] as const)(
  "launcher turn owns its current connection throughout %s",
  async scenario => {
    const root = mkdtempSync(join(tmpdir(), "browser-limit-connection-"));
    const events: string[] = [];
    const active = new Set<number>();
    let connections = 0;
    const openingStarted = Promise.withResolvers<void>();
    const allowOpening = Promise.withResolvers<void>();
    const promptReleased = Promise.withResolvers<void>();
    const stop = new Error("fixture stops after observation recovery");
    const account = { accountKey: "fixture-account", planType: "plus", personal: true };
    const connect = spyOn(launcherHost, "connectLauncherBrowserHost").mockImplementation(async () => {
      const id = ++connections;
      events.push(`connect:${id}`);
      expect(active.size).toBe(0);
      active.add(id);
      if (scenario === "pending-rebind" && id === 2) {
        openingStarted.resolve();
        await allowOpening.promise;
      }
      const page = {
        id,
        url: () => "https://chatgpt.com/",
        isClosed: () => !active.has(id),
        waitForFunction: async () => {
          if (scenario === "viewport-failure" && id === 2) throw stop;
        },
        evaluate: async () => { throw new Error("fixture has no DOM"); },
        context: () => { throw new Error("fixture has no CDP session"); },
        locator: () => ({}),
      };
      return {
        page,
        browser: { close: async () => {
          events.push(`close:${id}`);
          expect(active.delete(id)).toBeTrue();
        } },
      } as unknown as Awaited<ReturnType<typeof launcherHost.connectLauncherBrowserHost>>;
    });
    const notify = spyOn(launcherHost, "notifyLauncherTurn").mockImplementation(async (_path, activity) => {
      if (activity.phase === "end") {
        events.push("end");
        expect(active.size).toBe(0);
      }
      return { surfaceId: "fixture-surface", reused: false };
    });
    try {
      const worker = Object.assign(Object.create(ChatGptBrowserWorker.prototype), {
        config: { browserHost: "launcher", browserHostDescriptorPath: "fixture", browserDiagnosticsPath: root, appName: "fixture" },
        messageLimitAccount: async (page: { id: number }) => {
          events.push(`account:${page.id}`);
          return account;
        },
        prepareChatSurface: async () => {},
        selectModelAndEffort: async () => ({ effort: "high", localTools: false }),
        captureSubmissionBaseline: async () => ({}),
        attachPromptWithCompactionRetry: async () => {},
        attachFiles: async () => {},
        sendAttachedPrompt: async (page: { id: number }, baseline: unknown, _capture: unknown, signal: AbortSignal,
          _progress: unknown, _callbacks: unknown, _tracker: unknown,
          recover: (attempt: number, cause: Error, baseline: unknown, signal: AbortSignal) => Promise<{ page: { id: number } }>,
        ) => {
          events.push(`send:${page.id}`);
          if (scenario === "pending-rebind") {
            const recovery = recover(1, new ChatGptBrowserObservationTimeoutError(1), baseline, signal);
            await Promise.race([openingStarted.promise, recovery]);
            throw stop;
          }
          const first = await recover(1, new ChatGptBrowserObservationTimeoutError(1), baseline, signal);
          expect(first.page.id).toBe(2);
          const second = await recover(2, new ChatGptBrowserObservationTimeoutError(1), baseline, signal);
          expect(second.page.id).toBe(3);
          throw stop;
        },
      });
      const turn: BrowserTurn = {
        traceId: "connection-fixture",
        modelId: "gpt-5.6-sol",
        modelFamily: "6",
        reasoning: "high",
        capabilities: { localToolsEnabled: false, solAvailable: true, extraHighAvailable: false, proAvailable: false },
        resolveMessageLimitScope: scenario !== "unscoped",
        onPreparedSelected: async (_reused, _transaction, resolved) => {
          events.push("selected");
          expect(resolved).toEqual(scenario === "unscoped" ? undefined : account);
        },
        prepare: async () => {
          events.push("prepare");
          if (scenario === "prepare-failure") throw stop;
          return { text: "data", images: [], release() { promptReleased.resolve(); } };
        },
        onTextDelta() {},
      };
      const running = worker.runExclusive(turn);
      void running.catch(() => {});
      if (scenario === "pending-rebind") {
        await Promise.race([promptReleased.promise, running]);
        await Bun.sleep(0);
        const endedBeforeOpening = events.includes("end");
        allowOpening.resolve();
        expect(endedBeforeOpening).toBeFalse();
      }
      await expect(running).rejects.toThrow(stop.message);
      const prefix = scenario === "unscoped"
        ? ["selected", "prepare", "connect:1"]
        : ["connect:1", "account:1", "selected", "prepare"];
      const suffix = scenario === "prepare-failure" ? ["close:1", "end"]
        : scenario === "viewport-failure" || scenario === "pending-rebind" ? ["send:1", "close:1", "connect:2", "close:2", "end"]
        : ["send:1", "close:1", "connect:2", "close:2", "connect:3", "close:3", "end"];
      expect(events).toEqual([...prefix, ...suffix]);
      expect(active.size).toBe(0);
    } finally {
      allowOpening.resolve();
      connect.mockRestore();
      notify.mockRestore();
      rmSync(root, { recursive: true, force: true });
    }
  },
);
