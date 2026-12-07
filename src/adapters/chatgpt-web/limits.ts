import type { Locator, Page } from "playwright-core";
import { parseChatGptModelAnnouncement, readChatGptModelAnnouncements } from "../../chatgpt-ui/model-picker";

export type ChatGptLimitsPlan = "pro_100" | "pro_200" | "unsupported";
export type ChatGptUsageModel = "gpt-6-pro" | "gpt-5.6-pro" | "pro-unknown" | "other";

export interface ChatGptUsageAccount {
  accountKey: string;
  planType: string;
  personal: boolean;
  needsAttention: boolean;
}

export type ChatGptMessageLimitAccount = Pick<ChatGptUsageAccount, "accountKey" | "planType" | "personal">;

/** ChatGPT uses distinct account plan codes for Pro and Pro Light, independent of UI labels. */
export function supportsChatGptUsageTracking(account: { personal: boolean; planType: string }): boolean {
  return account.personal && ["pro", "prolite"].includes(account.planType);
}

/** Hash the authenticated account identity in-page before returning any account scope. */
export async function readChatGptUsageAccount(page: Page): Promise<ChatGptUsageAccount> {
  if (new URL(page.url()).origin !== "https://chatgpt.com") {
    throw new Error("Open ChatGPT and sign in before setting up Limits.");
  }
  const identity = await page.evaluate(async () => {
    const response = await fetch("/api/auth/session", {
      credentials: "same-origin", cache: "no-store", redirect: "error", signal: AbortSignal.timeout(5_000),
    });
    const url = new URL(response.url);
    if (!response.ok || url.origin !== "https://chatgpt.com" || url.pathname !== "/api/auth/session") {
      throw new Error("Limits could not verify the current ChatGPT account.");
    }
    const session = await response.json();
    if ((session?.error != null && session.error !== "") || (session?.expires != null
      && (typeof session.expires !== "string" || !Number.isFinite(Date.parse(session.expires))
        || Date.parse(session.expires) <= Date.now()))) {
      throw new Error("The ChatGPT session has expired. Sign in again before setting up Limits.");
    }
    const userId = session?.user?.id;
    const accountId = session?.account?.id;
    const planType = session?.account?.planType;
    const structure = session?.account?.structure;
    if ([userId, accountId, planType, structure]
      .some(value => typeof value !== "string" || !value || value.length > 256)) {
      throw new Error("Limits could not identify the current ChatGPT account. Sign in and retry.");
    }
    const digest = await globalThis.crypto.subtle.digest(
      "SHA-256", new TextEncoder().encode(`${userId}\0${accountId}`),
    );
    const accountKey = Array.from(new Uint8Array(digest), byte => byte.toString(16).padStart(2, "0")).join("");
    return {
      accountKey,
      planType,
      personal: structure === "personal",
      needsAttention: session?.account?.isDelinquent === true,
    };
  });
  if (!/^[a-f0-9]{64}$/.test(identity.accountKey)
    || typeof identity.planType !== "string" || !identity.planType || identity.planType.length > 256
    || typeof identity.personal !== "boolean" || typeof identity.needsAttention !== "boolean") {
    throw new Error("Limits could not identify the current ChatGPT account. Sign in and retry.");
  }
  return {
    accountKey: identity.accountKey,
    planType: identity.planType,
    personal: identity.personal,
    needsAttention: identity.needsAttention,
  };
}

/** The authenticated account tier is stable across renamed and translated billing headings. */
export async function detectChatGptLimitsPlan(page: Page): Promise<{ accountKey: string; plan: ChatGptLimitsPlan }> {
  const before = await readChatGptUsageAccount(page);
  if (!supportsChatGptUsageTracking(before)) return { accountKey: before.accountKey, plan: "unsupported" };
  if (before.needsAttention) {
    throw new Error("ChatGPT reports a subscription payment problem. Check your plan in ChatGPT settings before enabling Limits.");
  }
  const after = await readChatGptUsageAccount(page);
  if (after.accountKey !== before.accountKey || after.planType !== before.planType
    || !supportsChatGptUsageTracking(after) || after.needsAttention) {
    throw new Error("The ChatGPT account or subscription changed during Limits setup. Retry the check.");
  }
  return { accountKey: after.accountKey, plan: after.planType === "pro" ? "pro_200" : "pro_100" };
}

/** Read the selected family from the slider announcement and its active picker header. */
export async function readChatGptUsageModel(slider: Locator, isPro: boolean): Promise<ChatGptUsageModel> {
  if (!isPro) return "other";
  const announcements = await readChatGptModelAnnouncements(slider);
  return chatGptUsageModelFromAnnouncements(announcements);
}

export function chatGptUsageModelFromAnnouncements(announcements: readonly string[]): ChatGptUsageModel {
  const families = new Set<ChatGptUsageModel>();
  for (const text of announcements) {
    const state = parseChatGptModelAnnouncement(text);
    if (!state) continue;
    if (!/^Pro$/i.test(state.mode)
      && !(state.version === "6" && state.name === "astra" && /^Max$/i.test(state.mode))) return "pro-unknown";
    if (state.version === "6" && (!state.name || state.name === "astra")) families.add("gpt-6-pro");
    else if (state.version === "5.6" && (!state.name || state.name === "sol")) families.add("gpt-5.6-pro");
    else return "pro-unknown";
  }
  return families.size === 1 ? [...families][0]! : "pro-unknown";
}
