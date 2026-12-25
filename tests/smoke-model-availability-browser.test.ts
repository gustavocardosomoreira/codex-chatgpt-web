import { expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { chromium } from "playwright-core";
import { ChatGptBrowserWorker } from "../src/adapters/chatgpt-web/browser-worker";

test.skipIf(!process.env.CHATGPT_DOM_TEST_BROWSER)("smoke can send with GPT-6 when GPT-5.6 is absent", async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHATGPT_DOM_TEST_BROWSER, headless: true });
  try {
    const page = await browser.newPage();
    const fixture = readFileSync(new URL("./fixtures/chatgpt-model-picker-explicit-2026-10-28.html", import.meta.url), "utf8");
    await page.setContent(fixture);
    await page.getByRole("menuitemradio", { name: "GPT-5.6 Sol", exact: true, includeHidden: true })
      .evaluate(row => row.remove());
    const worker = Object.create(ChatGptBrowserWorker.prototype) as any;
    worker.ensurePage = async () => page;
    worker.prepareChatSurface = async () => {};
    let turns = 0;
    worker.runBrowserTurn = async (options: any) => {
      turns++;
      expect(options.modelFamily).toBe("6");
      expect(options.reasoning).toBe("high");
      const mode = await worker.selectModelAndEffort(
        page, options.modelId, options.reasoning, options.capabilities, undefined, true, options.modelFamily,
      );
      expect(mode.modelFamily).toBe("6");
      return "CODEX WEB GPT READY";
    };
    expect(await worker.smokeTestExclusive()).toMatchObject({ response: "CODEX WEB GPT READY" });
    expect(turns).toBe(1);
  } finally {
    await browser.close();
  }
}, 20_000);

for (const header of ["6.2 Sol", "6 Sol", "Unknown"])
test.skipIf(!process.env.CHATGPT_DOM_TEST_BROWSER)(`smoke verifies the Latest header (${header})`, async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHATGPT_DOM_TEST_BROWSER, headless: true });
  try {
    const page = await browser.newPage();
    const fixture = readFileSync(new URL("./fixtures/chatgpt-model-picker-explicit-2026-10-28.html", import.meta.url), "utf8");
    await page.setContent(fixture);
    await page.evaluate(header => {
      const rows = [...document.querySelectorAll<HTMLElement>('[role="menuitemradio"]')];
      const latest = rows[1]!;
      latest.textContent = "Latest";
      rows.slice(2).forEach(row => row.remove());
      latest.addEventListener("click", () => {
        document.querySelector("#model")!.textContent = header;
      });
    }, header);
    const worker = Object.create(ChatGptBrowserWorker.prototype) as any;
    worker.ensurePage = async () => page;
    worker.prepareChatSurface = async () => {};
    let turns = 0;
    worker.runBrowserTurn = async (options: any) => {
      turns++;
      expect(options.modelFamily).toBe(header.startsWith("6.2") ? "6.2" : "6");
      return "CODEX WEB GPT READY";
    };
    const result = await worker.smokeTestExclusive().then(
      (value: unknown) => ({ value }), (error: unknown) => ({ error }),
    );
    if (header !== "Unknown") {
      expect(result).toMatchObject({ value: { response: "CODEX WEB GPT READY" } });
      expect(turns).toBe(1);
    } else {
      expect(result).toMatchObject({ error: { code: "model_version_unavailable" } });
      expect(turns).toBe(0);
    }
  } finally {
    await browser.close();
  }
}, 20_000);
