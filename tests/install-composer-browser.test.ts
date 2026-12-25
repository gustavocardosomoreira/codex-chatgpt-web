import { expect, test } from "bun:test";
import { chromium } from "playwright-core";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { ChatGptBrowserWorker } from "../src/adapters/chatgpt-web/browser-worker";
import { chatGptStopButton } from "../src/chatgpt-ui/composer";

test.skipIf(!process.env.CHATGPT_DOM_TEST_BROWSER)("Codex setup can inspect capabilities with an unmarked markdown form", async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHATGPT_DOM_TEST_BROWSER, headless: true });
  const diagnostics = mkdtempSync(join(tmpdir(), "codex-setup-composer-"));
  try {
    const page = await browser.newPage();
    await page.route("https://chatgpt.com/", route => route.fulfill({
      contentType: "text/html",
      body: `<div data-composer-markdown contenteditable="true" role="textbox">Unrelated</div>
        <form><div data-composer-markdown contenteditable="true" role="textbox" style="min-height:40px"></div>
        <button type="button" data-composer-navigation-target="reasoning" data-selected-reasoning-effort="high"
          aria-haspopup="menu" aria-controls="effort-menu" aria-expanded="false"
          onclick="this.setAttribute('aria-expanded','true'); document.getElementById('effort-menu').hidden=false">Reasoning</button></form>
        <div id="effort-menu" role="menu" hidden><div data-model-reasoning-effort-slider style="min-height:30px">
          ${Array.from({ length: 5 }, () => '<span data-selected="false" data-locked="false"></span>').join("")}
          <span role="slider" aria-valuemin="0" aria-valuemax="4" aria-valuenow="2"></span>
        </div></div>`,
    }));
    await page.goto("https://chatgpt.com/");
    const worker = Object.assign(Object.create(ChatGptBrowserWorker.prototype), {
      config: { useTemporaryChats: false, appName: "Codex Native2", browserDiagnosticsPath: diagnostics },
      ensurePage: async () => page,
      activeComposer(page: unknown) {
        return (ChatGptBrowserWorker.prototype as any).activeComposer.call(this, page, 300);
      },
    });
    expect(await worker.inspectSessionExclusive(true, "install-unmarked-form")).toEqual({
      authenticated: true, newChat: true, url: "https://chatgpt.com/",
      solAvailable: true, extraHighAvailable: true, proAvailable: true,
    });
    const stopFixture = readFileSync(new URL("./fixtures/chatgpt-composer-stop.html", import.meta.url), "utf8")
      .replace("<form data-chatgpt-composer>", '<form><div data-composer-markdown contenteditable="true" role="textbox"></div>');
    await page.setContent(stopFixture);
    expect(await chatGptStopButton(page).count()).toBe(1);
    await page.locator("[data-composer-markdown]").evaluate(element => element.remove());
    expect(await chatGptStopButton(page).count()).toBe(0);
  } finally {
    await browser.close();
    rmSync(diagnostics, { recursive: true, force: true });
  }
}, 15_000);
