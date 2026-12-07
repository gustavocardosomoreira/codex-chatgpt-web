import { createHash } from "node:crypto";
import { ChatGptWebAdapterError } from "./adapter-error";
import type { BrowserTurn } from "./browser-worker";
import type { ChatGptMessageLimitAccount } from "./limits";
import { CHATGPT_WEB_LUNA_MODEL_ID, type ChatGptWebSendMode } from "./model";

export interface ChatGptMessageLimits {
  chars: number;
  tokens: number;
  /** A staged or retained rejection does not establish a fresh inline limit. */
  probeInline?: true;
  /** Confirmed inline cap while chars and tokens describe the multipart retry budget. */
  confirmedInline?: { chars: number; tokens: number };
}

export type ResolveChatGptMessageLimits = (mode: ChatGptWebSendMode) => ChatGptMessageLimits | undefined;

export function chatGptMessageFitsLearnedLimits(
  chars: number, tokens: number, limits: ChatGptMessageLimits | undefined, multipart: boolean,
): boolean {
  const cap = !multipart && limits?.probeInline ? limits.confirmedInline : limits;
  return !cap || (chars <= cap.chars && tokens <= cap.tokens);
}

export interface ChatGptMessageLimitScope {
  accountKey: string;
  modelId: string;
  modelFamily?: string;
  effort: string;
  planType: string;
  personal: boolean;
}

type LearnedLimit = { limits: { chars: number; tokens: number }; expiresAt: number };
type LearnedLimits = { inline?: LearnedLimit; retryOnly?: LearnedLimit };

const TTL_MS = 24 * 60 * 60_000;
const MAX_ENTRIES = 128;
const MAX_MESSAGE_CHARS = 2_000_000;
const MAX_MESSAGE_TOKENS = 240_000;
const MAX_SIZE_RECOVERY_RETRIES = 3;

export function createChatGptMessageLimitKey(scope: ChatGptMessageLimitScope): string {
  if (!/^[a-f0-9]{64}$/.test(scope.accountKey)
    || !scope.modelId || scope.modelId.length > 128
    || (scope.modelFamily !== undefined && scope.modelFamily.length > 64)
    || !scope.effort || scope.effort.length > 32
    || !scope.planType || scope.planType.length > 256
    || typeof scope.personal !== "boolean") {
    throw new Error("ChatGPT message-limit scope is invalid");
  }
  const identity = JSON.stringify([
    "chatgpt-message-limits-v1",
    scope.accountKey,
    scope.modelId,
    scope.modelFamily ?? "unknown",
    scope.effort,
    scope.planType,
    scope.personal,
  ]);
  return createHash("sha256").update(identity).digest("hex");
}

function validLimits(limits: ChatGptMessageLimits): boolean {
  return Number.isSafeInteger(limits.chars) && limits.chars >= 4_096 && limits.chars <= MAX_MESSAGE_CHARS
    && Number.isSafeInteger(limits.tokens) && limits.tokens >= 2_048 && limits.tokens <= MAX_MESSAGE_TOKENS;
}

/** Keeps hashed route keys and bounded message budgets in memory for one runtime profile. */
export class ChatGptMessageLimitStore {
  private static readonly profiles = new Map<string, ChatGptMessageLimitStore>();

  static forProfile(profileKey: string): ChatGptMessageLimitStore {
    const cached = this.profiles.get(profileKey);
    if (cached) return cached;
    const store = new ChatGptMessageLimitStore(profileKey);
    this.profiles.set(profileKey, store);
    return store;
  }

  private readonly learned = new Map<string, LearnedLimits>();

  constructor(private readonly profileKey?: string, private readonly now: () => number = Date.now) {}

  private getEntry(key: string): LearnedLimits | undefined {
    if (this.profileKey && !/^[a-f0-9]{64}$/.test(key)) return undefined;
    const entry = this.learned.get(key);
    if (!entry) return undefined;
    const now = this.now();
    if (entry.inline && entry.inline.expiresAt <= now) delete entry.inline;
    if (entry.retryOnly && entry.retryOnly.expiresAt <= now) delete entry.retryOnly;
    this.learned.delete(key);
    if (!entry.inline && !entry.retryOnly) return undefined;
    this.learned.set(key, entry);
    return entry;
  }

  get(key: string): ChatGptMessageLimits | undefined {
    const entry = this.getEntry(key);
    if (entry?.retryOnly) {
      return {
        ...entry.retryOnly.limits,
        probeInline: true,
        ...(entry.inline ? { confirmedInline: { ...entry.inline.limits } } : {}),
      };
    }
    return entry?.inline ? { ...entry.inline.limits } : undefined;
  }

  learn(
    key: string,
    rejected: ChatGptMessageLimits,
    retryOnly = false,
  ): ChatGptMessageLimits | undefined {
    if ((this.profileKey && !/^[a-f0-9]{64}$/.test(key)) || !validLimits(rejected)) return undefined;
    const entry = this.getEntry(key) ?? {};
    const slot = retryOnly ? "retryOnly" : "inline";
    const previous = entry[slot]?.limits;
    const limits = {
      chars: Math.floor(Math.min(previous?.chars ?? Infinity, rejected.chars) * 0.65),
      tokens: Math.floor(Math.min(previous?.tokens ?? Infinity, rejected.tokens) * 0.65),
    };
    if (!validLimits(limits)) return undefined;
    const now = this.now();
    for (const [entryKey, entry] of this.learned) {
      if ((!entry.inline || entry.inline.expiresAt <= now)
        && (!entry.retryOnly || entry.retryOnly.expiresAt <= now)) this.learned.delete(entryKey);
    }
    this.learned.delete(key);
    if (this.learned.size >= MAX_ENTRIES) this.learned.delete(this.learned.keys().next().value!);
    entry[slot] = { limits, expiresAt: now + TTL_MS };
    this.learned.set(key, entry);
    return this.get(key);
  }

  forget(key: string): void {
    this.learned.delete(key);
  }
}

/** Retry only confirmed size rejections that occur before answer or tool work escapes. */
export class ChatGptMessageLimitSession {
  private account?: ChatGptMessageLimitAccount;
  private transientStore = new ChatGptMessageLimitStore();

  constructor(private readonly modelId: string, private readonly store = new ChatGptMessageLimitStore()) {}

  selectAccount(account?: ChatGptMessageLimitAccount): void {
    if (this.account?.accountKey !== account?.accountKey
      || this.account?.planType !== account?.planType
      || this.account?.personal !== account?.personal) {
      this.transientStore = new ChatGptMessageLimitStore();
    }
    this.account = account;
  }

  private scope(mode: ChatGptWebSendMode) {
    // Luna has no family picker. A Sol selection without verified family cannot establish a cap.
    if (this.modelId !== CHATGPT_WEB_LUNA_MODEL_ID && !mode.modelFamily) return undefined;
    return this.account
      ? { store: this.store, key: createChatGptMessageLimitKey({ ...this.account, modelId: this.modelId, ...mode }) }
      : { store: this.transientStore, key: JSON.stringify([mode.modelFamily, mode.effort]) };
  }

  readonly resolve: ResolveChatGptMessageLimits = mode => {
    const scope = this.scope(mode);
    return scope?.store.get(scope.key);
  };

  learn(mode: ChatGptWebSendMode, size: ChatGptMessageLimits, retryOnly: boolean): ChatGptMessageLimits | undefined {
    const scope = this.scope(mode);
    return scope?.store.learn(scope.key, size, retryOnly);
  }
}

/** Retry only confirmed size rejections that occur before answer or tool work escapes. */
export async function runWithMessageLimitRecovery(
  turn: BrowserTurn,
  run: (turn: BrowserTurn) => Promise<string>,
  session = new ChatGptMessageLimitSession(turn.modelId),
): Promise<string> {
  let outputObserved = false;
  let current = turn;
  const observe = (text: string): void => { if (text.trim()) outputObserved = true; };

  for (let attempt = 0; ; attempt += 1) {
    const attemptTurn = current;
    let prepared = false;
    let multipart = false;
    let reused = false;
    const prepare = (fn: BrowserTurn["prepare"], resume = false): BrowserTurn["prepare"] => async transactionId => {
      const prompt = await fn(transactionId);
      prepared = true;
      multipart = prompt.multipart !== undefined;
      reused ||= resume;
      return prompt;
    };
    try {
      return await run({
        ...attemptTurn,
        prepare: prepare(attemptTurn.prepare),
        ...(attemptTurn.prepareResume ? { prepareResume: prepare(attemptTurn.prepareResume, true) } : {}),
        onPreparedSelected: async (resume, transactionId, account) => {
          reused ||= resume;
          session.selectAccount(account);
          await attemptTurn.onPreparedSelected?.(resume, transactionId, account);
        },
        onTextDelta: text => { observe(text); turn.onTextDelta(text); },
        onCommentary: (text, continuation) => { observe(text); turn.onCommentary?.(text, continuation); },
        onReasoningSummary: (text, continuation) => turn.onReasoningSummary?.(text, continuation),
      });
    } catch (error) {
      const progress = turn.externalProgress?.snapshot();
      if (attempt >= MAX_SIZE_RECOVERY_RETRIES
        || !(error instanceof ChatGptWebAdapterError)
        || !error.inputRejected
        || !error.rejectedMessageSize
        || !error.rejectedMessageScope
        || outputObserved
        || turn.abortSignal?.aborted
        || (progress && (progress.lastToolBatchRevision > 0 || progress.activeToolCalls > 0))) {
        throw error;
      }
      const retryOnly = prepared && (multipart || reused);
      const limits = session.learn(error.rejectedMessageScope, error.rejectedMessageSize, retryOnly);
      if (!limits) throw error;
      console.info(`[chatgpt-web] message_limit_recovery ${JSON.stringify({
        traceId: turn.traceId, attempt: attempt + 1, ...error.rejectedMessageScope, ...limits,
      })}`);
      current = {
        ...turn,
        traceId: `${turn.traceId}_size${attempt + 1}`,
        prepareResume: undefined,
        retainConversation: false,
        requireRetainedConversation: false,
        conversationKey: undefined,
        recoveryRetry: true,
      };
    }
  }
}
