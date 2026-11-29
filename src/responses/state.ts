import { Database } from "bun:sqlite";
import { chmodSync, existsSync, mkdirSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { getConfigDir } from "../config";

const MAX_STORED_RESPONSES = 1_000;
const RESPONSE_TTL_MS = 60 * 60 * 1_000;
const SNAPSHOT_DEBOUNCE_MS = 2_000;
/** In-memory high-water byte cap across all entries. Forced store:false continuation chains
 * store the full expanded input each turn — ~quadratic bytes per chain —
 * so a count cap alone cannot bound memory. Oldest-first eviction applies past this mark. */
const MAX_STORED_RESPONSE_BYTES = 64 * 1024 * 1024;
/** Entries whose serialized size exceeds this are kept in memory but skipped on disk: inputs can
 * carry base64 `input_image` data URLs, and one screenshot-heavy thread must not balloon the file. */
const SNAPSHOT_ENTRY_MAX_BYTES = 2 * 1024 * 1024;
const SNAPSHOT_TOTAL_MAX_BYTES = 24 * 1024 * 1024;

interface StoredResponseState {
  createdAt: number;
  items: unknown[];
  /** Approximate in-memory size, computed locally at insert time (never trusted from disk). */
  sizeBytes?: number;
}

const states = new Map<string, StoredResponseState>();
// Object identity changes only on replacement; unchanged rows never need serialization or writes.
const persisted = new Map<string, StoredResponseState>();
let persistedPath: string | undefined;
let storedResponseBytes = 0;

/** The ONLY size computation: approximate entry weight from its items payload. */
function measuredEntry(entry: Omit<StoredResponseState, "sizeBytes">): StoredResponseState {
  let sizeBytes = 0;
  try {
    sizeBytes = JSON.stringify(entry.items).length;
  } catch {
    /* unserializable items: weightless rather than fatal */
  }
  return { ...entry, sizeBytes };
}

/** The ONLY insertion point: keeps the byte counter consistent on replacement. */
function setEntry(id: string, entry: Omit<StoredResponseState, "sizeBytes">): void {
  deleteEntry(id);
  const measured = measuredEntry(entry);
  storedResponseBytes += measured.sizeBytes ?? 0;
  states.set(id, measured);
}

/** The ONLY deletion point: TTL, count, byte, and explicit deletes all route here. */
function deleteEntry(id: string): void {
  const existing = states.get(id);
  if (!existing) return;
  storedResponseBytes -= existing.sizeBytes ?? 0;
  if (storedResponseBytes < 0) storedResponseBytes = 0;
  states.delete(id);
}
// Expansion provenance must stay proxy-private: a WeakMap distinguishes replayed history from the
// newly appended input suffix without adding an unknown field that native passthrough could send
// upstream. Consumers use the prefix length to bind trusted history and rolling checkpoints to the
// exact replayed portion of this request.
const replayedInputPrefixLengths = new WeakMap<object, number>();
let loaded = false;
let persistTimer: ReturnType<typeof setTimeout> | null = null;
let pendingPersistPath: string | null = null;

function now(): number {
  return Date.now();
}

function snapshotPath(): string {
  return join(getConfigDir(), "responses-state.sqlite");
}

function legacyEntries(path: string): Array<[string, StoredResponseState]> {
  const raw = JSON.parse(readFileSync(path, "utf-8")) as { version?: unknown; states?: unknown };
  if (raw.version !== 1 || !Array.isArray(raw.states)) throw new Error("Invalid legacy response state");
  const entries: Array<[string, StoredResponseState]> = [];
  for (const entry of raw.states) {
    if (!Array.isArray(entry) || entry.length !== 2) continue;
    const [id, state] = entry as [unknown, unknown];
    if (typeof id !== "string" || !state || typeof state !== "object") continue;
    const rec = state as StoredResponseState;
    if (typeof rec.createdAt !== "number" || !Array.isArray(rec.items)) continue;
    entries.push([id, { createdAt: rec.createdAt, items: rec.items }]);
  }
  return entries;
}

function entrySize(id: string, state: StoredResponseState): number {
  return JSON.stringify([id, { createdAt: state.createdAt, items: [] }]).length - 2 + (state.sizeBytes ?? 0);
}

/** Reconcile all writers' rows while holding the write transaction, not just this process's cache. */
function pruneSnapshot(db: Database): void {
  db.query("DELETE FROM responses WHERE created_at < ?").run(now() - RESPONSE_TTL_MS);
  db.query("DELETE FROM responses WHERE rowid IN (SELECT rowid FROM responses ORDER BY created_at DESC, rowid DESC LIMIT -1 OFFSET ?)").run(MAX_STORED_RESPONSES);
  db.query(`DELETE FROM responses WHERE id IN (
    SELECT id FROM (SELECT id, SUM(size_bytes) OVER (ORDER BY created_at DESC, rowid DESC) AS total FROM responses)
    WHERE total > ?
  )`).run(SNAPSHOT_TOTAL_MAX_BYTES);
}

function openSnapshot(path: string): Database {
  const directory = dirname(path);
  mkdirSync(directory, { recursive: true, mode: 0o700 });
  try { chmodSync(directory, 0o700); } catch { /* Windows ACLs are managed by the installer. */ }
  const db = new Database(path);
  try {
    try { chmodSync(path, 0o600); } catch { /* best-effort */ }
    db.exec("PRAGMA busy_timeout = 1000; PRAGMA journal_mode = WAL; PRAGMA synchronous = NORMAL;");
    const schemaVersion = () => db.query<{ user_version: number }, []>("PRAGMA user_version").get()?.user_version;
    const version = schemaVersion();
    if (version === 0) db.transaction(() => {
      const version = schemaVersion();
      if (version !== 0) return;
      db.exec("CREATE TABLE IF NOT EXISTS responses (id TEXT PRIMARY KEY, created_at INTEGER NOT NULL, items TEXT NOT NULL, size_bytes INTEGER NOT NULL)");
      db.exec("CREATE TABLE IF NOT EXISTS cache_meta (key TEXT PRIMARY KEY)");
      db.exec("PRAGMA user_version = 1");
    }).immediate();
    else if (version === 1) db.transaction(() => {
      const columns = db.query<{ name: string }, []>("PRAGMA table_info(responses)").all().map(column => column.name);
      if (!columns.includes("size_bytes")) {
        db.exec("ALTER TABLE responses ADD COLUMN size_bytes INTEGER NOT NULL DEFAULT 0");
        const updateSize = db.query("UPDATE responses SET size_bytes = ? WHERE id = ?");
        for (const row of db.query<{ id: string; created_at: number; items: string }, []>("SELECT id, created_at, items FROM responses").all()) {
          const items: unknown = JSON.parse(row.items);
          if (Array.isArray(items)) updateSize.run(entrySize(row.id, { createdAt: row.created_at, items, sizeBytes: JSON.stringify(items).length }), row.id);
        }
      }
      db.exec("CREATE TABLE IF NOT EXISTS cache_meta (key TEXT PRIMARY KEY)");
    }).immediate();
    else throw new Error("Unsupported response state database version");
    // Commit the marker only with a successful import. A failed legacy read must neither
    // lose the old cache nor prevent newly completed responses from reaching SQLite.
    const imported = db.query("SELECT key FROM cache_meta WHERE key = 'legacy_imported'");
    if (!imported.get()) try { db.transaction(() => {
      if (imported.get()) return;
      const insert = db.query("INSERT OR IGNORE INTO responses (id, created_at, items, size_bytes) VALUES (?, ?, ?, ?)");
      const legacyPath = join(directory, "responses-state.json");
      if (existsSync(legacyPath)) {
        for (const [id, state] of legacyEntries(legacyPath)) {
          const items = JSON.stringify(state.items);
          const size = entrySize(id, { ...state, sizeBytes: items.length });
          if (size <= SNAPSHOT_ENTRY_MAX_BYTES) insert.run(id, state.createdAt, items, size);
        }
      }
      pruneSnapshot(db);
      db.exec("INSERT INTO cache_meta (key) VALUES ('legacy_imported')");
    }).immediate(); } catch { /* keep using SQLite and retry the legacy import on the next open */ }
    return db;
  } catch (error) {
    db.close();
    throw error;
  }
}

/** Load lazily so previous_response_id chains survive restarts. Disk failures are best-effort. */
function ensureLoaded(): void {
  if (loaded) return;
  loaded = true;
  let db: Database | undefined;
  try {
    const path = snapshotPath();
    db = openSnapshot(path);
    const rows = db.query<{ id: string; created_at: number; items: string }, []>(
      "SELECT id, created_at, items FROM responses ORDER BY created_at, rowid",
    ).all();
    for (const row of rows) {
      try {
        const items: unknown = JSON.parse(row.items);
        if (!Array.isArray(items)) continue;
        setEntry(row.id, { createdAt: row.created_at, items });
        persisted.set(row.id, states.get(row.id)!);
      } catch { /* skip malformed cache rows */ }
    }
    persistedPath = path;
    pruneResponses();
  } catch {
    /* missing/corrupt snapshot: start empty */
  } finally {
    try { db?.close(); } catch { /* best-effort */ }
  }
}

function persistNow(path: string): void {
  if (persistTimer) {
    clearTimeout(persistTimer);
    persistTimer = null;
  }
  pendingPersistPath = null;
  let db: Database | undefined;
  try {
    const entries = new Map<string, StoredResponseState>();
    let total = 0;
    // Newest-first so the most recent chains survive both caps.
    for (const [id, state] of [...states].reverse()) {
      // Reuse the measured payload size instead of serializing every cached conversation.
      const size = entrySize(id, state);
      if (size > SNAPSHOT_ENTRY_MAX_BYTES) continue;
      if (total + size > SNAPSHOT_TOTAL_MAX_BYTES) break;
      total += size;
      entries.set(id, state);
    }
    db = openSnapshot(path);
    const remove = db.query("DELETE FROM responses WHERE id = ? AND created_at = ?");
    const put = db.query("INSERT OR REPLACE INTO responses (id, created_at, items, size_bytes) VALUES (?, ?, ?, ?)");
    const previous = persistedPath === path ? persisted : undefined;
    db.transaction(() => {
      for (const [id, state] of previous ?? []) {
        if (!entries.has(id)) remove.run(id, state.createdAt);
      }
      // Insert oldest first so replay order remains stable after a restart.
      for (const [id, state] of [...entries].reverse()) {
        if (previous?.get(id) !== state) put.run(id, state.createdAt, JSON.stringify(state.items), entrySize(id, state));
      }
      pruneSnapshot(db!);
    }).immediate();
    persisted.clear();
    for (const [id, state] of entries) persisted.set(id, state);
    persistedPath = path;
  } catch {
    /* best-effort: disk trouble must never affect request handling */
  } finally {
    try { db?.close(); } catch { /* best-effort */ }
  }
}

function schedulePersist(): void {
  if (persistTimer) return;
  // Resolve the target path now: tests may swap CODEX_CHATGPT_WEB_HOME before the
  // debounce fires, and a late write must land in the home that owned the recorded state.
  pendingPersistPath = snapshotPath();
  const path = pendingPersistPath;
  persistTimer = setTimeout(() => persistNow(path), SNAPSHOT_DEBOUNCE_MS);
  (persistTimer as { unref?: () => void }).unref?.();
}

/** Flush any pending debounced snapshot write (graceful shutdown / deterministic tests). */
export function flushResponseState(): void {
  if (!persistTimer) return;
  // Use the path captured when the write was scheduled; CODEX_CHATGPT_WEB_HOME may have moved.
  persistNow(pendingPersistPath ?? snapshotPath());
}

function inputItems(input: unknown): unknown[] {
  if (input === undefined) return [];
  if (Array.isArray(input)) return input;
  if (typeof input === "string") return [{ role: "user", content: input }];
  return [input];
}

function pruneResponses(at = now()): void {
  for (const [id, state] of states) {
    if (at - state.createdAt > RESPONSE_TTL_MS) deleteEntry(id);
  }
  while (states.size > MAX_STORED_RESPONSES) {
    const oldest = states.keys().next().value;
    if (!oldest) break;
    deleteEntry(oldest);
  }
  // Byte high-water eviction, oldest-first (Map preserves insertion order).
  while (storedResponseBytes > MAX_STORED_RESPONSE_BYTES && states.size > 1) {
    const oldest = states.keys().next().value;
    if (!oldest) break;
    deleteEntry(oldest);
  }
}

export function expandPreviousResponseInput(body: unknown): unknown {
  if (!body || typeof body !== "object" || Array.isArray(body)) return body;
  const request = body as Record<string, unknown>;
  const previousId = typeof request.previous_response_id === "string" ? request.previous_response_id : undefined;
  if (!previousId) return body;
  ensureLoaded();
  pruneResponses();
  const previous = states.get(previousId);
  if (!previous) return body;
  const expanded = {
    ...request,
    input: [...previous.items, ...inputItems(request.input)],
  };
  replayedInputPrefixLengths.set(expanded, previous.items.length);
  return expanded;
}

/** Number of leading input items restored from previous_response_id state for this exact body. */
export function previousResponseReplayPrefixLength(body: unknown): number {
  if (!body || typeof body !== "object" || Array.isArray(body)) return 0;
  return replayedInputPrefixLengths.get(body) ?? 0;
}

/**
 * Cache completed output and max_output_tokens partial output for previous_response_id replay.
 * Content-filtered incomplete and failed output are not authoritative replay history.
 */
export function rememberResponseState(
  requestBody: unknown,
  response: { id?: unknown; output?: unknown; status?: unknown; incomplete_details?: unknown },
  opts?: { force?: boolean },
): void {
  if (!requestBody || typeof requestBody !== "object" || Array.isArray(requestBody)) return;
  const request = requestBody as Record<string, unknown>;
  // `force` bypasses only the store:false skip: Codex sends `store:false` on every non-Azure
  // HTTP request (and WS inherits it), yet its WS turns still chain with previous_response_id.
  // The passthrough branch records with force so those chains can be expanded locally; the
  // store stays in-memory with a 1h TTL, so this is a proxy-internal continuation cache, not
  // real server-side response storage.
  if (request.store === false && !opts?.force) return;
  if (typeof response.id !== "string" || !Array.isArray(response.output)) return;
  if (response.status === "incomplete") {
    const details = response.incomplete_details;
    if (!details || typeof details !== "object" || Array.isArray(details)
      || (details as { reason?: unknown }).reason !== "max_output_tokens") return;
  } else if (response.status !== undefined && response.status !== "completed") return;
  ensureLoaded();
  setEntry(response.id, {
    createdAt: now(),
    items: [...inputItems(request.input), ...response.output],
  });
  pruneResponses();
  schedulePersist();
}
