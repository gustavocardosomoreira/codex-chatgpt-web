import { expect, test } from "bun:test";
import { Database } from "bun:sqlite";
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const stateModule = "./src/responses/state.ts";

function run(home: string, script: string): void {
  const result = Bun.spawnSync([process.execPath, "-e", `import { rememberResponseState, expandPreviousResponseInput, flushResponseState } from ${JSON.stringify(stateModule)};\n${script}`], {
    cwd: join(import.meta.dir, ".."),
    env: { ...process.env, CODEX_CHATGPT_WEB_HOME: home },
    stdout: "pipe", stderr: "pipe",
  });
  if (result.exitCode !== 0) throw new Error(result.stderr.toString());
}

test("migrates legacy state once and persists only changed response rows", () => {
  const home = mkdtempSync(join(tmpdir(), "response-sqlite-"));
  const legacy = join(home, "responses-state.json");
  const path = join(home, "responses-state.sqlite");
  const original = JSON.stringify({ version: 1, states: [
    ["legacy", { createdAt: Date.now(), items: [{ role: "user", content: "old" }] }],
    ["expired", { createdAt: Date.now() - 3_700_000, items: [{ role: "user", content: "expired" }] }],
  ] });
  try {
    writeFileSync(legacy, original);
    run(home, `
      const expanded = expandPreviousResponseInput({ previous_response_id: "legacy", input: "new" });
      if (expanded.input.length !== 2 || expanded.input[0].content !== "old") throw Error("legacy replay failed");
      rememberResponseState(expanded, { id: "new", output: [{ role: "assistant", content: "reply" }] });
      flushResponseState();
    `);
    const db = new Database(path);
    try {
      expect(db.query("SELECT id FROM responses ORDER BY rowid").all()).toEqual([{ id: "legacy" }, { id: "new" }]);
      db.exec(`CREATE TRIGGER unchanged_row BEFORE INSERT ON responses WHEN NEW.id IN ('legacy', 'new') BEGIN SELECT RAISE(ABORT, 'unchanged row rewritten'); END;`);
    } finally { db.close(); }
    run(home, `
      const expanded = expandPreviousResponseInput({ previous_response_id: "new", input: "third" });
      if (expanded.input.length !== 4 || expanded.input[2].content !== "reply") throw Error("restart replay failed");
      rememberResponseState(expanded, { id: "third", output: [{ role: "assistant", content: "done" }] });
      flushResponseState();
    `);
    const after = new Database(path);
    try {
      expect(after.query("SELECT id FROM responses ORDER BY rowid").all()).toEqual([{ id: "legacy" }, { id: "new" }, { id: "third" }]);
      after.exec("DELETE FROM responses WHERE id = 'legacy'");
    } finally { after.close(); }
    run(home, `
      const request = { previous_response_id: "legacy", input: "new" };
      if (expandPreviousResponseInput(request) !== request) throw Error("legacy JSON imported twice");
    `);
    expect(readFileSync(legacy, "utf8")).toBe(original);
  } finally { rmSync(home, { recursive: true, force: true }); }
});

test("upgrades an existing version-one SQLite cache without losing rows", () => {
  const home = mkdtempSync(join(tmpdir(), "response-sqlite-v1-"));
  const path = join(home, "responses-state.sqlite");
  const legacy = join(home, "responses-state.json");
  const db = new Database(path);
  try {
    db.exec("CREATE TABLE responses (id TEXT PRIMARY KEY, created_at INTEGER NOT NULL, items TEXT NOT NULL)");
    db.exec("PRAGMA user_version = 1");
    db.query("INSERT INTO responses VALUES (?, ?, ?)").run("from-sqlite", Date.now(), JSON.stringify([{ role: "user", content: "kept" }]));
  } finally { db.close(); }
  writeFileSync(legacy, JSON.stringify({ version: 1, states: [
    ["from-json", { createdAt: Date.now(), items: [{ role: "user", content: "also kept" }] }],
  ] }));
  try {
    run(home, `
      for (const [id, text] of [["from-sqlite", "kept"], ["from-json", "also kept"]]) {
        const expanded = expandPreviousResponseInput({ previous_response_id: id });
        if (expanded.input?.[0]?.content !== text) throw Error("existing response was lost during upgrade: " + id);
      }
      rememberResponseState({ input: "new" }, { id: "new-after-upgrade", output: [] });
      flushResponseState();
    `);
    const upgraded = new Database(path, { readonly: true });
    try {
      expect(upgraded.query("PRAGMA user_version").get()).toEqual({ user_version: 1 });
      expect(upgraded.query("SELECT id FROM responses ORDER BY id").all()).toEqual([
        { id: "from-json" }, { id: "from-sqlite" }, { id: "new-after-upgrade" },
      ]);
      expect(upgraded.query("SELECT key FROM cache_meta").all()).toEqual([{ key: "legacy_imported" }]);
    } finally { upgraded.close(); }
  } finally { rmSync(home, { recursive: true, force: true }); }
});

test("keeps oversized entries in memory without writing them to disk", () => {
  const home = mkdtempSync(join(tmpdir(), "response-sqlite-cap-"));
  try {
    run(home, `
      rememberResponseState({ input: "x".repeat(2 * 1024 * 1024) }, { id: "large", output: [] });
      rememberResponseState({ input: "small" }, { id: "small", output: [] });
      const expanded = expandPreviousResponseInput({ previous_response_id: "large" });
      if (expanded.input[0].content.length !== 2 * 1024 * 1024) throw Error("oversized in-memory replay failed");
      flushResponseState();
    `);
    const db = new Database(join(home, "responses-state.sqlite"));
    try { expect(db.query("SELECT id FROM responses").all()).toEqual([{ id: "small" }]); }
    finally { db.close(); }
  } finally { rmSync(home, { recursive: true, force: true }); }
});

test("retries a failed legacy import on the next startup", () => {
  const home = mkdtempSync(join(tmpdir(), "response-sqlite-retry-"));
  try {
    const legacy = join(home, "responses-state.json");
    writeFileSync(legacy, "{incomplete");
    run(home, `
      expandPreviousResponseInput({ previous_response_id: "legacy" });
      rememberResponseState({ input: "new while migration pending" }, { id: "fresh", output: [] });
      flushResponseState();
    `);
    run(home, `
      const expanded = expandPreviousResponseInput({ previous_response_id: "fresh" });
      if (expanded.input?.[0]?.content !== "new while migration pending") throw Error("pending import blocked new persistence");
    `);
    writeFileSync(legacy, JSON.stringify({ version: 1, states: [
      ["legacy", { createdAt: Date.now(), items: [{ role: "user", content: "recovered" }] }],
    ] }));
    run(home, `
      const expanded = expandPreviousResponseInput({ previous_response_id: "legacy" });
      if (expanded.input?.[0]?.content !== "recovered") throw Error("legacy import did not retry");
      const fresh = expandPreviousResponseInput({ previous_response_id: "fresh" });
      if (fresh.input?.[0]?.content !== "new while migration pending") throw Error("import lost new response");
    `);
  } finally { rmSync(home, { recursive: true, force: true }); }
});

for (const [label, count, payloadLength] of [["count", 650, 4], ["size", 230, 60_000]] as const) {
  test(`enforces global ${label} and expiry limits with concurrent writers`, async () => {
    const home = mkdtempSync(join(tmpdir(), "response-sqlite-writers-"));
    const children: Bun.Subprocess<"ignore", "pipe", "pipe">[] = [];
    try {
      run(home, `rememberResponseState({ input: "expire" }, { id: "expired", output: [] }); flushResponseState();`);
      for (const prefix of ["a", "b"]) {
        children.push(Bun.spawn([process.execPath, "-e", `
          import { writeFileSync, existsSync } from "node:fs";
          import { join } from "node:path";
          import { rememberResponseState, expandPreviousResponseInput, flushResponseState } from ${JSON.stringify(stateModule)};
          const home = process.env.CODEX_CHATGPT_WEB_HOME;
          expandPreviousResponseInput({ previous_response_id: "expired" });
          writeFileSync(join(home, "ready-${prefix}"), "ready");
          while (!existsSync(join(home, "go"))) await Bun.sleep(10);
          for (let n = 0; n < ${count}; n++) {
            rememberResponseState({ input: "x".repeat(${payloadLength}) }, { id: "${prefix}-" + n, output: [] });
          }
          flushResponseState();
        `], {
          cwd: join(import.meta.dir, ".."), env: { ...process.env, CODEX_CHATGPT_WEB_HOME: home },
          stdin: "ignore", stdout: "pipe", stderr: "pipe",
        }));
      }
      const deadline = Date.now() + 10_000;
      while (!["a", "b"].every(prefix => existsSync(join(home, `ready-${prefix}`)))) {
        if (Date.now() > deadline) throw Error("writers did not initialize");
        await Bun.sleep(10);
      }
      const db = new Database(join(home, "responses-state.sqlite"));
      try {
        db.query("UPDATE responses SET created_at = ? WHERE id = 'expired'").run(Date.now() - 3_700_000);
        writeFileSync(join(home, "go"), "go");
        for (const child of children) {
          if (await child.exited !== 0) throw Error(await new Response(child.stderr).text());
        }
        const rows = db.query<{ id: string; created_at: number; items: string }, []>("SELECT id, created_at, items FROM responses").all();
        expect(rows.length).toBeLessThanOrEqual(1000);
        expect(rows.some(row => row.id === "expired")).toBe(false);
        const total = rows.reduce((sum, row) => sum + JSON.stringify([row.id, { createdAt: row.created_at, items: JSON.parse(row.items) }]).length, 0);
        expect(total).toBeLessThanOrEqual(24 * 1024 * 1024);
        expect(rows.some(row => row.id.startsWith("a-"))).toBe(true);
        expect(rows.some(row => row.id.startsWith("b-"))).toBe(true);
      } finally { db.close(); }
    } finally {
      for (const child of children) { child.kill(); await child.exited; }
      rmSync(home, { recursive: true, force: true });
    }
  }, 20_000);
}
