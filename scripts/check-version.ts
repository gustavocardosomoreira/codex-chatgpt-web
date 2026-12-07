import { readFileSync } from "node:fs";
import { resolve } from "node:path";

const root = resolve(import.meta.dir, "..");
const packageJson = JSON.parse(readFileSync(resolve(root, "package.json"), "utf8")) as {
  version?: string;
  packageManager?: string;
  devDependencies?: Record<string, string>;
  engines?: Record<string, string>;
};
const packageVersion = packageJson.version;
const launcher = JSON.parse(readFileSync(resolve(root, "launcher/package.json"), "utf8")) as {
  version?: string;
  releaseVersion?: string;
  releaseRepository?: string;
};
const { releaseVersion, releaseRepository } = launcher;
const revision = /^([0-9]+[.][0-9]+[.][0-9]+)[.]([1-9][0-9]*)$/.exec(releaseVersion ?? "");
if (!releaseVersion || !revision || revision[1] !== packageVersion
  || releaseVersion.split(".").some(part => Number(part) > 65535)) {
  throw new Error("The release version must be the upstream package version plus a Windows-compatible revision");
}
if (launcher.version !== packageVersion) {
  throw new Error(`launcher/package.json package version is not synchronized to ${packageVersion}`);
}
if (!releaseRepository || !/^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/.test(releaseRepository)) {
  throw new Error("launcher/package.json must specify the GitHub release repository");
}
const packageManagerMatch = /^bun@(\d+\.\d+\.\d+)$/.exec(packageJson.packageManager ?? "");
if (!packageManagerMatch) throw new Error("package.json must pin an exact Bun packageManager version");
const bunVersion = packageManagerMatch[1];
if (Bun.version !== bunVersion) throw new Error(`Expected Bun ${bunVersion}, received ${Bun.version}`);
if (packageJson.devDependencies?.["@types/bun"] !== bunVersion) {
  throw new Error(`@types/bun is not synchronized to ${bunVersion}`);
}
if (packageJson.engines?.bun !== bunVersion) throw new Error(`engines.bun is not synchronized to ${bunVersion}`);
const expected = [
  ["src/version.ts", `export const VERSION = ${JSON.stringify(releaseVersion)};`],
  ["src/adapters/chatgpt-web/mcp-server.ts", "version: VERSION"],
  ["scripts/install.sh", `VERSION=\"\${CODEX_CHATGPT_WEB_VERSION:-${releaseVersion}}\"`],
  ["scripts/install.sh", `CODEX_CHATGPT_WEB_REPOSITORY:-${releaseRepository}`],
  ["scripts/install-launcher.sh", `CODEX_WEB_GPT_REPOSITORY:-${releaseRepository}`],
  ["scripts/install-launcher.ps1", `else { "${releaseRepository}" }`],
  ["README.md", `requires Bun ${bunVersion}.`],
  ["README.zh-CN.md", `Bun ${bunVersion}`],
  ["scripts/install.sh", `Bun-${bunVersion}.md`],
  ["scripts/generate-third-party-notices.ts", `Bun ${bunVersion}`],
  ["scripts/prepare-windows-baseline-bun.ps1", `bun-v$Version`],
  [".github/workflows/ci.yml", `bun-version: ${bunVersion}`],
  [".github/workflows/ci.yml", `-Version ${bunVersion}`],
  [".github/workflows/release.yml", `Bun-${bunVersion}.md`],
  [".github/workflows/release.yml", `-Version ${bunVersion}`],
] as const;
for (const [path, needle] of expected) {
  if (!readFileSync(resolve(root, path), "utf8").includes(needle)) throw new Error(`${path} is not synchronized to release ${releaseVersion}`);
}
for (const path of ["README.md", "README.zh-CN.md", "README.ja.md", "README.ko.md"]) {
  const readme = readFileSync(resolve(root, path), "utf8");
  for (const target of ["win-x64.exe", "mac-arm64.dmg", "mac-x64.dmg", "linux-x64.AppImage"]) {
    const download = `https://github.com/${releaseRepository}/releases/download/v${releaseVersion}/codex-web-gpt-${releaseVersion}-${target}`;
    if (!readme.includes(download)) throw new Error(`${path} download for ${target} is not synchronized to ${releaseVersion}`);
  }
}
const releaseWorkflow = readFileSync(resolve(root, ".github/workflows/release.yml"), "utf8");
for (const arch of ["amd64", "arm64"]) {
  if (!releaseWorkflow.includes(`runtime_asset: codex-chatgpt-web-linux-${arch}.tar.gz`)) {
    throw new Error(`release.yml must build the native Linux ${arch} runtime`);
  }
}
if (releaseWorkflow.split(`bun-version: ${bunVersion}`).length - 1 !== 2) {
  throw new Error(`release.yml must pin Bun ${bunVersion} in both jobs`);
}
process.stdout.write(`VERSION_SYNC_OK ${releaseVersion} bun@${bunVersion}\n`);
