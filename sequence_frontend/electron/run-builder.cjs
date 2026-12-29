/**
 * Cross-platform wrapper for electron-builder.
 * - Reads appName/version/description from root app.config.json so one file controls builds.
 * - Keeps appId and Debian packageName fixed to prevent duplicate installs on rename.
 * - Automatically enables --experimental-require-module on Node 20 (<20.19)
 *   where app-builder-lib requires ESM @noble/hashes/blake2.js via CJS require().
 */
const { spawnSync } = require("child_process");
const { loadAppConfig } = require("./appConfig.cjs");

const env = { ...process.env };
try {
  require("@noble/hashes/blake2.js");
} catch (err) {
  if (err && err.code === "ERR_REQUIRE_ESM") {
    const existing = env.NODE_OPTIONS || "";
    if (!existing.includes("--experimental-require-module")) {
      env.NODE_OPTIONS = `${existing} --experimental-require-module`.trim();
    }
  }
}

const cfg = loadAppConfig();
const configArgs = [
  `-c.productName=${cfg.appName}`,
  `-c.extraMetadata.name=${cfg.slug}`,
  `-c.extraMetadata.desktopName=${cfg.slug}`,
  `-c.extraMetadata.version=${cfg.version}`,
  `-c.extraMetadata.description=${cfg.description}`,
  `-c.win.executableName=${cfg.slug}`,
  `-c.nsis.shortcutName=${cfg.appName}`,
  `-c.linux.executableName=${cfg.slug}`,
  "-c.deb.packageName=sequence-detection",
];

const builderCli = require.resolve("electron-builder/cli.js");
const res = spawnSync(process.execPath, [builderCli, ...process.argv.slice(2), ...configArgs], {
  stdio: "inherit",
  env,
});

if (res.error) {
  console.error(res.error);
  process.exit(1);
}
process.exit(res.status ?? 1);
