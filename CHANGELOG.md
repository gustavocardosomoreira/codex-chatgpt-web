# Changelog

Fork releases use the upstream version followed by a revision number. For example, `6.2.1.2` is the second fork release based on upstream `6.2.1`. The package manifests use the three-component upstream version required by the packaging tooling.

## 6.2.1.3

### Smoke Test

- Select a supported model visible in the picker when GPT-5.6 is unavailable.
- Verify the version shown in the Latest header before sending a smoke message.
- Capture picker diagnostics on smoke model selection failures.

### Dependencies

- Update dependency versions flagged by the release audits, including cross-spawn and the launcher build tools.

## 6.2.1.2

### Codex setup

- Recognize the ChatGPT Markdown composer in forms without the previous composer attribute. This fixes the capability inspection that could block Codex integration setup.
- Keep the launcher and browser helper in agreement and recognize the Stop control in the same layout.
- Add a browser regression test for the setup inspection using a reconstructed, local page.

## 6.2.1.1

First fork release based on upstream [6.2.1](https://github.com/miuuyy/codex-chatgpt-web/releases/tag/v6.2.1). The GitHub release, launcher, CLI and downloads use `6.2.1.1`. The launcher checks for updates in this fork. The earlier local `6.2.2` and `6.2.3` builds can migrate their launcher-managed runtime to this release.

### Conversation recovery

- [`994993f`](https://github.com/gustavocardosomoreira/codex-chatgpt-web/commit/994993f) — Recover from message-size rejections in ChatGPT Web.
- [`51021d5`](https://github.com/gustavocardosomoreira/codex-chatgpt-web/commit/51021d5) — Retry oversized prompts within observed limits.
- [`14cd9a9`](https://github.com/gustavocardosomoreira/codex-chatgpt-web/commit/14cd9a9) — Close rejected tabs after a retry completes.
- [`dd353d1`](https://github.com/gustavocardosomoreira/codex-chatgpt-web/commit/dd353d1) — Reduce JSON fragment overhead and capture transient size alerts.
- [`06de324`](https://github.com/gustavocardosomoreira/codex-chatgpt-web/commit/06de324) — Adapt multipart packing to observed limits.
- [`75de07f`](https://github.com/gustavocardosomoreira/codex-chatgpt-web/commit/75de07f) — Keep the source tab when model selection fails before Send.
- [`d733291`](https://github.com/gustavocardosomoreira/codex-chatgpt-web/commit/d733291) — Recover retained chats after model picker timeouts during compaction.

### Models, attachments and tools

- [`53d00cf`](https://github.com/gustavocardosomoreira/codex-chatgpt-web/commit/53d00cf) — Recognize the renamed GPT-5.6 family in the model picker.
- [`9da9098`](https://github.com/gustavocardosomoreira/codex-chatgpt-web/commit/9da9098) — Configure a 240k context window for GPT-6 and GPT-6.2 in the Plus Bigger Context option.
- [`90a2686`](https://github.com/gustavocardosomoreira/codex-chatgpt-web/commit/90a2686) — Continue to Send when uploads are confirmed and the preview is unrecognized.
- [`07051e3`](https://github.com/gustavocardosomoreira/codex-chatgpt-web/commit/07051e3) — Recognize WebP conversions before Send.
- [`6f48ba3`](https://github.com/gustavocardosomoreira/codex-chatgpt-web/commit/6f48ba3) — Preserve compatibility with native `web.run`.
- [`6e697d4`](https://github.com/gustavocardosomoreira/codex-chatgpt-web/commit/6e697d4) — Persist the Responses continuation cache incrementally in SQLite.

### Projects, workspaces and packaging

- [`4e83134`](https://github.com/gustavocardosomoreira/codex-chatgpt-web/commit/4e83134) — Add optional ChatGPT Project routing for new saved chats.
- [`12e48d3`](https://github.com/gustavocardosomoreira/codex-chatgpt-web/commit/12e48d3) and [`3840a3d`](https://github.com/gustavocardosomoreira/codex-chatgpt-web/commit/3840a3d) — Record live routing, clearing and invalid URL checks.
- [`4b850c5`](https://github.com/gustavocardosomoreira/codex-chatgpt-web/commit/4b850c5) — Validate the Windows runtime bundle during packaging.
- [`1b91755`](https://github.com/gustavocardosomoreira/codex-chatgpt-web/commit/1b91755) — Correct workspace-root detection.
