const fs = require("fs");
const path = require("path");

function toSlug(name) {
  return (
    String(name || "Sequence Detection")
      .trim()
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/^-+|-+$/g, "") || "sequence-detection"
  );
}

function loadAppConfig(resourcesPath) {
  const defaults = {
    appName: "Sequence Detection",
    version: "1.0.0",
    badge: "PRO",
    description: "Sequence Detection Desktop Application",
    publisher: "Sequence-Detection",
  };
  const candidates = [];
  if (resourcesPath) {
    candidates.push(path.join(resourcesPath, "app.config.json"));
  }
  candidates.push(
    path.resolve(__dirname, "..", "..", "app.config.json"),
    path.resolve(__dirname, "..", "app.config.json")
  );
  for (const cfgPath of candidates) {
    try {
      if (fs.existsSync(cfgPath)) {
        const raw = JSON.parse(fs.readFileSync(cfgPath, "utf8").replace(/^\uFEFF/, ""));
        if (raw && typeof raw === "object") {
          const merged = { ...defaults, ...raw };
          return { ...merged, slug: toSlug(merged.appName) };
        }
      }
    } catch (_) {
      // ignore parse errors and try fallback
    }
  }
  return { ...defaults, slug: toSlug(defaults.appName) };
}

module.exports = { loadAppConfig, toSlug };
