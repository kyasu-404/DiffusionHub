/** Human-readable formatting helpers for durations, sizes, engine builds, LoRAs, and components. */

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

/** Compact generation duration matching "49 с" / "49 s" / "1 мин 26 с". */
export function formatCompactDurationMs(
  ms: number | null | undefined,
  lang = "ru",
): string {
  if (typeof ms !== "number" || !Number.isFinite(ms)) return "";
  const ru = lang.startsWith("ru");
  const abs = Math.abs(ms);
  if (abs < 1000) {
    return `${Math.round(abs)} ${ru ? "мс" : "ms"}`;
  }
  const totalSec = abs / 1000;
  if (totalSec < 10) {
    const rounded = Math.round(totalSec * 10) / 10;
    const text = Number.isInteger(rounded) ? String(rounded) : rounded.toFixed(1);
    return `${text} ${ru ? "с" : "s"}`;
  }
  if (totalSec < 59.5) {
    return `${Math.round(totalSec)} ${ru ? "с" : "s"}`;
  }
  let mins = Math.floor(totalSec / 60);
  let secs = Math.round(totalSec % 60);
  if (secs === 60) {
    mins += 1;
    secs = 0;
  }
  if (mins < 60) {
    if (secs === 0) return `${mins} ${ru ? "мин" : "min"}`;
    return ru ? `${mins} мин ${secs} с` : `${mins}m ${secs}s`;
  }
  const hours = Math.floor(mins / 60);
  const remMins = mins % 60;
  return ru ? `${hours} ч ${remMins} мин` : `${hours}h ${remMins}m`;
}

export function formatStepsCount(
  steps: number | null | undefined,
  lang = "ru",
): string {
  if (typeof steps !== "number" || !Number.isFinite(steps)) return "";
  const n = Math.round(steps);
  if (!lang.startsWith("ru")) {
    return `${n} ${n === 1 ? "step" : "steps"}`;
  }
  const mod10 = Math.abs(n) % 10;
  const mod100 = Math.abs(n) % 100;
  if (mod10 === 1 && mod100 !== 11) return `${n} шаг`;
  if (mod10 >= 2 && mod10 <= 4 && (mod100 < 12 || mod100 > 14))
    return `${n} шага`;
  return `${n} шагов`;
}

export function formatBytes(
  bytes: number | null | undefined,
  lang = "ru",
): string {
  if (typeof bytes !== "number" || !Number.isFinite(bytes) || bytes < 0)
    return "";
  const ru = lang.startsWith("ru");
  if (bytes < 1024) return `${Math.round(bytes)} ${ru ? "Б" : "B"}`;
  if (bytes < 1024 ** 2) return `${(bytes / 1024).toFixed(0)} KiB`;
  if (bytes < 1024 ** 3) {
    const mib = bytes / 1024 ** 2;
    return `${mib < 100 ? mib.toFixed(1) : Math.round(mib)} MiB`;
  }
  const gib = bytes / 1024 ** 3;
  return `${gib < 10 ? gib.toFixed(2) : gib.toFixed(1)} GiB`;
}

export function formatSwapRate(
  bytesPerSec: number | null | undefined,
  lang = "ru",
): string | null {
  if (typeof bytesPerSec !== "number" || !Number.isFinite(bytesPerSec))
    return null;
  const ru = lang.startsWith("ru");
  if (bytesPerSec < 1) return ru ? "0 Б/с" : "0 B/s";
  if (bytesPerSec < 1024)
    return `${Math.round(bytesPerSec)} ${ru ? "Б/с" : "B/s"}`;
  if (bytesPerSec < 1024 ** 2)
    return `${(bytesPerSec / 1024).toFixed(1)} ${ru ? "KiB/с" : "KiB/s"}`;
  return `${(bytesPerSec / 1024 ** 2).toFixed(1)} ${ru ? "MiB/с" : "MiB/s"}`;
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
    mock: "DEMO",
    external: "External",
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

const CATEGORY_PREFIX =
  /^(?:diffusion_models|checkpoints|text_encoders|clip_vision|vae_approx|vae|loras|controlnet|embeddings)\//i;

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
  const clean = stripDirPrefix(raw).replace(CATEGORY_PREFIX, "");
  const low = clean.toLowerCase();
  if (low.includes("taesdxl")) return "TAESDXL";
  if (low.includes("taeqi2_1") || low.includes("taeqi2.1")) return "TAEQI2.1";
  if (low.includes("taef1")) return "TAEF1 (FLUX)";
  if (low === "flux-ae.safetensors") return "FLUX Autoencoder";
  const stem = clean.replace(/\.(safetensors|gguf|ckpt|pt|bin)$/i, "");
  const parts = stem.split("/");
  if (parts.length === 2) {
    const [folder, file] = parts;
    const generic: Record<string, string> = {
      unet: "UNet",
      vae: "VAE",
      clip_l: "CLIP-L",
      clip_g: "CLIP-G",
    };
    const label = generic[file.toLowerCase()];
    if (label) {
      const brand =
        folder.toLowerCase() === "wai"
          ? "WAI"
          : folder.charAt(0).toUpperCase() + folder.slice(1);
      return `${brand} · ${label}`;
    }
  }
  return stem;
}

export function formatProfileName(id: string): string {
  const map: Record<string, string> = {
    wai: "WAI Illustrious v8",
    wai_dmd2: "WAI Illustrious v8",
    "recipe_wai-illustrious-v17": "WAI Illustrious v17.0",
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
