/**
 * Cross-platform wrapper for electron-builder.
 * Automatically enables --experimental-require-module on Node 20 (<20.19)
 * where app-builder-lib requires ESM @noble/hashes/blake2.js via CJS require().
 */
const { spawnSync } = require("child_process");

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

const builderCli = require.resolve("electron-builder/cli.js");
const res = spawnSync(process.execPath, [builderCli, ...process.argv.slice(2)], {
  stdio: "inherit",
  env,
});

if (res.error) {
  console.error(res.error);
  process.exit(1);
}
process.exit(res.status ?? 1);
