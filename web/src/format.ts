/** Human-readable formatting helpers for durations, engine builds, LoRAs, and model files. */

export function formatDurationMs(
  ms: number | null | undefined,
  lang = "ru",
  opts?: { signed?: boolean },
): string {
  if (typeof ms !== "number" || !Number.isFinite(ms)) return "—";
  const ru = lang.startsWith("ru");
  const sign = ms < 0 ? "−" : opts?.signed && ms > 0 ? "+" : "";
  const abs = Math.abs(ms);
  if (abs < 1000) {
    return `${sign}${Math.round(abs)} ${ru ? "мс" : "ms"}`;
  }
  const totalSec = abs / 1000;
  if (totalSec < 10) {
    return `${sign}${totalSec.toFixed(2)} ${ru ? "с" : "s"}`;
  }
  if (totalSec < 60) {
    return `${sign}${totalSec.toFixed(1)} ${ru ? "с" : "s"}`;
  }
  let mins = Math.floor(totalSec / 60);
  let secs = Math.round(totalSec % 60);
  if (secs === 60) {
    mins += 1;
    secs = 0;
  }
  if (mins < 60) {
    if (secs === 0) return `${sign}${mins} ${ru ? "мин" : "min"}`;
    return ru ? `${sign}${mins} мин ${secs} с` : `${sign}${mins}m ${secs}s`;
  }
  const hours = Math.floor(mins / 60);
  const remMins = mins % 60;
  return ru
    ? `${sign}${hours} ч ${remMins} мин`
    : `${sign}${hours}h ${remMins}m`;
}

export function formatSeconds(
  sec: number | null | undefined,
  lang = "ru",
): string {
  if (typeof sec !== "number" || !Number.isFinite(sec)) return "—";
  return formatDurationMs(sec * 1000, lang);
}

export function formatBuildLabel(build: string | null | undefined): string {
  if (!build) return "";
  const map: Record<string, string> = {
    "vega-current": "Vega-current",
    vanilla: "Vanilla",
    vega: "Vega",
    experimental: "Experimental",
  };
  if (map[build.toLowerCase()]) return map[build.toLowerCase()];
  return build.charAt(0).toUpperCase() + build.slice(1);
}

function stripDirPrefix(raw: string): string {
  return raw.replace(/^@[0-9a-f]+\//i, "");
}

function baseName(raw: string): string {
  const clean = stripDirPrefix(raw);
  const parts = clean.split("/");
  return parts[parts.length - 1] ?? clean;
}

export function formatLoraName(raw: string): string {
  if (!raw) return "";
  if (raw.startsWith("DEMO")) return raw;
  const file = baseName(raw);
  const stem = file.replace(/\.(safetensors|ckpt|pt|bin|gguf)$/i, "");
  const low = stem.toLowerCase();

  if (low.includes("dmd2") && low.includes("sdxl")) {
    const step = low.match(/(\d+)\s*step/)?.[1];
    const prec = low.includes("fp16")
      ? " · FP16"
      : low.includes("bf16")
        ? " · BF16"
        : "";
    return `DMD2 SDXL${step ? ` (${step}-step)` : ""}${prec}`;
  }
  if (low.includes("lightning")) {
    const step = low.match(/(\d+)\s*step/)?.[1];
    return `SDXL Lightning${step ? ` (${step}-step)` : ""}`;
  }
  if (low.includes("omni-turbo") || low.includes("chatrlabs")) {
    const ver = low.match(/v\d+(?:\.\d+)?/)?.[0] ?? "";
    const step = low.match(/(\d+)\s*step/)?.[1];
    return `Qwen Omni Turbo${ver ? " " + ver : ""}${step ? ` (${step}-step)` : ""}`;
  }

  const words = stem
    .replace(/[_-]+/g, " ")
    .replace(/\blora\b/gi, "")
    .trim()
    .split(/\s+/)
    .map((w) => {
      const lw = w.toLowerCase();
      if (["sdxl", "dmd2", "fp16", "fp32", "bf16", "gguf", "qwen"].includes(lw)) {
        return lw === "qwen" ? "Qwen" : lw.toUpperCase();
      }
      return w.charAt(0).toUpperCase() + w.slice(1);
    });
  return words.join(" ") || file;
}

export function formatComponentName(raw: string): string {
  if (!raw) return "";
  if (raw.startsWith("DEMO")) return raw;
  const clean = stripDirPrefix(raw);
  const low = clean.toLowerCase();
  if (low.includes("taesdxl")) return "TAESDXL (taesdxl.safetensors)";
  if (low.includes("taeqi2_1")) return "TAEQI2.1 (taeqi2_1.safetensors)";
  return clean;
}

export function formatProfileName(id: string): string {
  const map: Record<string, string> = {
    wai: "WAI Illustrious v8",
    wai_dmd2: "WAI Illustrious v8",
    janku: "Janku v5",
    janku_dmd2: "Janku v5",
    zimage: "Z-Image Turbo v2",
    qwen: "Qwen-Image 2.1",
    dmd2: "SDXL",
  };
  return map[id] ?? id;
}

export function normalizeProfileId(id: string, visibleIds?: string[]): string {
  if (visibleIds && visibleIds.includes(id)) return id;
  if (id === "wai_dmd2") return "wai";
  if (id === "janku_dmd2") return "janku";
  if (id === "dmd2") {
    if (!visibleIds || visibleIds.includes("wai")) return "wai";
    if (visibleIds.includes("janku")) return "janku";
  }
  return id;
}
