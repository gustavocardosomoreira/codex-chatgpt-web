import { ChatGptWebAdapterError } from "./adapter-error";
import type { BrowserTurn } from "./browser-worker";

export interface ChatGptMessageLimits {
  chars: number;
  tokens: number;
}

const RECOVERY_FACTOR = 0.65;
const MAX_SIZE_RECOVERY_RETRIES = 3;

/**
 * Retry up to three confirmed size rejections before any answer or tool work escapes.
 * Each retry uses a fresh browser conversation and the caller recompiles the canonical
 * request against the smaller per-message budget learned from the rejected physical Send.
 */
export async function runWithMessageLimitRecovery(
  turn: BrowserTurn,
  run: (turn: BrowserTurn) => Promise<string>,
  recompile: (limits: ChatGptMessageLimits) => void,
): Promise<string> {
  let outputObserved = false;
  const observe = (text: string): void => { if (text.trim()) outputObserved = true; };
  const guardedTurn: BrowserTurn = {
    ...turn,
    onTextDelta: text => { observe(text); turn.onTextDelta(text); },
    onCommentary: (text, continuation) => {
      observe(text);
      turn.onCommentary?.(text, continuation);
    },
  };

  let nextTurn = guardedTurn;
  let previousLimits: ChatGptMessageLimits | undefined;
  for (let attempt = 0; ; attempt += 1) {
    try {
      return await run(nextTurn);
    } catch (error) {
      const progress = turn.externalProgress?.snapshot();
      if (attempt >= MAX_SIZE_RECOVERY_RETRIES
        || !(error instanceof ChatGptWebAdapterError)
        || !error.inputRejected
        || !error.rejectedMessageSize
        || outputObserved
        || turn.abortSignal?.aborted
        || (progress && (progress.lastToolBatchRevision > 0 || progress.activeToolCalls > 0))) {
        throw error;
      }
      const limits = {
        chars: Math.floor(Math.min(error.rejectedMessageSize.chars, previousLimits?.chars ?? Infinity) * RECOVERY_FACTOR),
        tokens: Math.floor(Math.min(error.rejectedMessageSize.tokens, previousLimits?.tokens ?? Infinity) * RECOVERY_FACTOR),
      };
      if (limits.chars < 4_096 || limits.tokens < 2_048) throw error;
      recompile(limits);
      previousLimits = limits;
      console.info(`[chatgpt-web] message_limit_recovery ${JSON.stringify({ traceId: turn.traceId, attempt: attempt + 1, ...limits })}`);
      nextTurn = {
        ...guardedTurn,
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
