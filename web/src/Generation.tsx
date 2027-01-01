import { useState, useRef, useEffect, useMemo } from "react";
import { useTranslation } from "react-i18next";
import {
  SlidersHorizontal,
  RotateCcw,
  ArrowLeftRight,
  Dice5,
  Lock,
  LockOpen,
  Sparkles,
  Plus,
  X,
  ChevronDown,
  Layers,
  Settings2,
  Lightbulb,
  CircleHelp,
  AlertTriangle,
  Wand2,
} from "lucide-react";
import { Button } from "./components/ui/button";
import { Art } from "./Art";
import { formatBytes, formatComponentName, formatLoraName } from "./format";

type Settings = {
  width: number;
  height: number;
  steps: number;
  cfg: number;
  sampler: string;
  scheduler: string;
  negative_prompt: string;
  clip_skip: number | null;
  flow_shift: number | null;
  vae_tiling: boolean;
};
type Adapter = { path: string; multiplier: number };
type Parameters = {
  settings: Settings;
  components: Record<string, string>;
  loras: Adapter[];
};
type DecoderChoice = "auto" | "vae" | "tae";
type Draft = Parameters & {
  prompt: string;
  count: number;
  seed: number | null;
  decoderMode?: DecoderChoice;
  showAllComponents?: boolean;
};
export type LatentProfile = {
  models: Record<string, string>;
  lora: string;
  sizes: number[];
  sampler: string;
  scheduler: string;
};
export type Submission = Parameters & {
  keep_latent?: boolean;
  prompt: string;
  count: number;
  seed: number | null;
  profile: string;
  allow_incompatible?: boolean;
};
export type ComponentOption = {
  id: string;
  name: string;
  quantization: string | null;
  sizeBytes: number | null;
  architecture: string;
  role: string;
  compatible: boolean;
  compatibilityStatus?: "compatible" | "unknown" | "incompatible";
  recommended: boolean;
  reason: string | null;
  embeddingLength?: number;
  projectionDim?: number;
  llmVariant?: string;
  llmSizeLabel?: string;
};
export type LoraOption = {
  id: string;
  path: string;
  name: string;
  quantization: string | null;
  sizeBytes: number | null;
  architecture: string;
  role: string;
  loraRole?: string | null;
  accelKind?: string | null;
  accelSteps?: number | null;
  compatible: boolean;
  compatibilityStatus?: "compatible" | "unknown" | "incompatible";
  recommended: boolean;
  reason: string | null;
};
export type Template = {
  id: string;
  name: string;
  architecture?: string;
  recipe: string;
  slots: {
    id: string;
    required: boolean;
    choices: string[];
    allChoices?: string[];
    options?: ComponentOption[];
    recommended?: string | null;
    missingCompatible?: boolean;
  }[];
  requiredAny: string[][];
  decoder?: {
    default: DecoderChoice;
    autoSlot: "builtin" | "vae" | "tae" | null;
    builtinVae?: boolean;
    vae: string | null;
    tae: string | null;
  };
  samplers: string[];
  schedulers: string[];
  negative: boolean;
  tiling: boolean;
  tilingLocked?: boolean;
  flow: boolean;
  clip: boolean;
  needsLora: boolean;
  loras: string[];
  allLoras?: string[];
  loraOptions?: LoraOption[];
  accelerators?: Record<string, string | null>;
  missingComponents?: { slot: string; reason: string }[];
  recommended?: {
    components: Record<string, string>;
    loras: Adapter[];
    decoderMode?: DecoderChoice;
  };
  multiple: number;
  minWidth: number;
  maxWidth: number;
  minHeight: number;
  maxHeight: number;
  pixels: number;
  initial: Parameters;
};

type AspectPreset = {
  id: "1:1" | "2:3" | "3:2" | "16:9" | "9:16" | "3:4" | "4:3";
  width: number;
  height: number;
};

function alignDown(value: number, step: number): number {
  return Math.floor(value / step) * step;
}

function alignNearest(value: number, step: number): number {
  return Math.round(value / step) * step;
}

function clampAspect(
  wRaw: number,
  hRaw: number,
  p: Template,
): { width: number; height: number } {
  const step = Math.max(1, p.multiple || 8);
  let w = Math.min(p.maxWidth, Math.max(p.minWidth, alignNearest(wRaw, step)));
  let h = Math.min(
    p.maxHeight,
    Math.max(p.minHeight, alignNearest(hRaw, step)),
  );
  while (w * h > p.pixels && (w > p.minWidth || h > p.minHeight)) {
    const scale = Math.sqrt(p.pixels / (w * h));
    w = Math.max(p.minWidth, alignDown(w * scale, step));
    h = Math.max(p.minHeight, alignDown(h * scale, step));
    if (w * h > p.pixels) {
      if (w >= h && w - step >= p.minWidth) w -= step;
      else if (h - step >= p.minHeight) h -= step;
      else break;
    }
  }
  return { width: w, height: h };
}

export function aspectPresetsForTemplate(
  p: Template,
  base = 1024,
): AspectPreset[] {
  const shape = (
    id: AspectPreset["id"],
    w: number,
    h: number,
  ): AspectPreset => {
    const scale = Math.min(1, p.maxWidth / w, p.maxHeight / h);
    return { id, ...clampAspect(w * scale, h * scale, p) };
  };
  const short = base === 1024 ? 832 : Math.round(base * Math.sqrt(2 / 3));
  const long =
    base === 1024
      ? p.multiple >= 64
        ? 1216
        : 1248
      : Math.round(base * Math.sqrt(3 / 2));
  const wide = base === 1024 ? 1344 : (base * 4) / 3;
  return [
    shape("1:1", base, base),
    shape("2:3", short, long),
    shape("3:2", long, short),
    shape("3:4", base * Math.sqrt(0.75), base / Math.sqrt(0.75)),
    shape("4:3", base / Math.sqrt(0.75), base * Math.sqrt(0.75)),
    shape("9:16", base * 0.75, wide),
    shape("16:9", wide, base * 0.75),
  ];
}

function drawSeed() {
  return crypto.getRandomValues(new Uint32Array(1))[0];
}

function Hint({ text }: { text: string }) {
  return (
    <span className="hint" tabIndex={0} role="note" aria-label={text}>
      <CircleHelp size={14} />
      <span role="tooltip">{text}</span>
    </span>
  );
}

function choices(
  items: string[],
  current: string,
  formatLabel?: (value: string) => string,
) {
  const missing = current && !items.includes(current);
  const label = (v: string) => (formatLabel ? formatLabel(v) : v);
  return (
    <>
      {missing && (
        <option value={current} disabled title={current}>
          ⚠ {label(current)}
        </option>
      )}
      {items.map((o) => (
        <option key={o} value={o} title={o}>
          {label(o)}
        </option>
      ))}
    </>
  );
}

function buildFallbackSlotOptions(
  slot: Template["slots"][number],
): ComponentOption[] {
  if (slot.options && slot.options.length > 0) return slot.options;
  const compatSet = new Set(slot.choices);
  const all = slot.allChoices ?? slot.choices;
  return all.map((id, idx) => ({
    id,
    name: formatComponentName(id),
    quantization: null,
    sizeBytes: null,
    architecture: "unknown",
    role: slot.id,
    compatible: compatSet.has(id),
    compatibilityStatus: compatSet.has(id) ? "unknown" : "incompatible",
    recommended:
      slot.recommended != null
        ? id === slot.recommended
        : idx === 0 && compatSet.has(id),
    reason: compatSet.has(id) ? null : "wrongArchitecture",
  }));
}

function buildFallbackLoraOptions(p: Template): LoraOption[] {
  if (p.loraOptions && p.loraOptions.length > 0) return p.loraOptions;
  const compatSet = new Set(p.loras);
  const all = p.allLoras ?? p.loras;
  return all.map((path) => ({
    id: path,
    path,
    name: formatLoraName(path),
    quantization: null,
    sizeBytes: null,
    architecture: "unknown",
    role: "lora",
    compatible: compatSet.has(path),
    compatibilityStatus: compatSet.has(path) ? "unknown" : "incompatible",
    recommended: false,
    reason: compatSet.has(path) ? null : "wrongLoraArch",
  }));
}

function evaluateVisionAgainstLlm(
  opt: ComponentOption,
  selectedLlm: ComponentOption | undefined,
  isDefaultLlm: boolean,
): ComponentOption {
  if (
    opt.role !== "vision_projector" ||
    opt.reason === "textEncoderInVisionSlot" ||
    opt.reason === "wrongArchitecture"
  ) {
    return opt;
  }
  if (!selectedLlm) return opt;
  if (
    selectedLlm.embeddingLength != null &&
    opt.projectionDim != null &&
    selectedLlm.embeddingLength !== opt.projectionDim
  ) {
    return {
      ...opt,
      compatible: false,
      compatibilityStatus: "incompatible",
      recommended: false,
      reason: "dimMismatch",
    };
  }
  if (
    selectedLlm.llmVariant &&
    opt.llmVariant &&
    selectedLlm.llmVariant.split("_")[0] !== opt.llmVariant.split("_")[0]
  ) {
    return {
      ...opt,
      compatible: false,
      compatibilityStatus: "incompatible",
      recommended: false,
      reason: "wrongEncoderArch",
    };
  }
  if (
    !opt.compatible &&
    (opt.reason === "dimMismatch" || opt.reason === "wrongEncoderArch")
  ) {
    const verified =
      opt.architecture !== "unknown" || opt.projectionDim != null;
    return {
      ...opt,
      compatible: true,
      compatibilityStatus: verified ? "compatible" : "unknown",
      recommended: false,
      reason: null,
    };
  }
  if (!isDefaultLlm) {
    return { ...opt, recommended: false };
  }
  return opt;
}

function pickBestVisionForLlm(
  visOpts: ComponentOption[],
  selectedLlm: ComponentOption | undefined,
): ComponentOption | undefined {
  const compat = visOpts.filter((o) => o.compatible);
  if (!compat.length) return undefined;
  if (selectedLlm?.embeddingLength != null) {
    const dimExact = compat.find(
      (o) => o.projectionDim === selectedLlm.embeddingLength,
    );
    if (dimExact) return dimExact;
  }
  return (
    compat.find((o) => o.compatibilityStatus === "compatible") ?? compat[0]
  );
}

function shortTaeLabel(id: string | null): string {
  if (!id) return "TAE";
  const low = id.toLowerCase();
  if (low.includes("taesdxl")) return "TAESDXL";
  if (low.includes("taeqi2_1") || low.includes("taeqi2.1")) return "TAEQI2.1";
  if (low.includes("taef1")) return "TAEF1";
  return formatComponentName(id);
}

function reconcileDraft(
  saved: Draft | null,
  p: Template,
  initial: Draft,
): Draft {
  if (!saved?.settings || !saved.components || !Array.isArray(saved.loras)) {
    return initial;
  }
  const components = { ...saved.components };
  const recComps = p.recommended?.components ?? p.initial.components;
  // Auto-fill missing empty required slots from recommended without clobbering user choices
  for (const slot of p.slots) {
    const req =
      slot.required ||
      (slot.id === "llm_vision" &&
        (components.llm || recComps.llm || "").toLowerCase().endsWith(".gguf"));
    if (req && !components[slot.id] && recComps[slot.id]) {
      components[slot.id] = recComps[slot.id];
    }
  }
  for (const group of p.requiredAny) {
    if (!group.some((k) => components[k])) {
      for (const k of group) {
        if (recComps[k]) {
          components[k] = recComps[k];
          break;
        }
      }
    }
  }
  // If an old draft saved an incompatible file while showAllComponents wasn't explicitly set,
  // detect it so the warning is clearly visible and user can inspect or reset.
  const hasSavedIncompatible =
    p.slots.some((slot) => {
      const val = components[slot.id];
      if (!val) return false;
      const all = slot.allChoices ?? slot.choices;
      return all.includes(val) && !slot.choices.includes(val);
    }) ||
    saved.loras.some((l) => {
      const all = p.allLoras ?? p.loras;
      return all.includes(l.path) && !p.loras.includes(l.path);
    });
  return {
    ...saved,
    components,
    showAllComponents: saved.showAllComponents ?? hasSavedIncompatible,
  };
}

function readDraft(key: string, p: Template, initial: Draft): Draft {
  try {
    const saved = JSON.parse(
      localStorage.getItem(key) ?? "null",
    ) as Draft | null;
    return reconcileDraft(saved, p, initial);
  } catch {
    /* Storage can be disabled. */
  }
  return initial;
}

export function Generation({
  latent,
  profiles,
  profile: p,
  mode,
  choose,
  disabled,
  submit,
  lastSeed,
  refresh,
  error,
}: {
  profiles: Template[];
  latent?: LatentProfile;
  profile: Template;
  mode: string;
  choose: (id: string) => void;
  disabled: boolean;
  submit: (data: Submission) => void;
  lastSeed?: number;
  refresh: () => void;
  error: string;
}) {
  const { t, i18n } = useTranslation();
  const key = "dh.draft.1." + mode + "." + p.id;
  const initial: Draft = {
    ...p.initial,
    prompt: "",
    count: 1,
    seed: null,
    decoderMode: "auto",
    showAllComponents: false,
  };
  const [draft, setDraft] = useState<Draft>(() => readDraft(key, p, initial));
  const [storageFailed, setStorageFailed] = useState(false);
  const [modelOpen, setModelOpen] = useState(false);
  const modelPickerRef = useRef<HTMLDivElement>(null);
  const supportsBaseSelect =
    typeof CSS !== "undefined" &&
    typeof CSS.supports === "function" &&
    CSS.supports("appearance", "base-select");

  useEffect(() => {
    if (!modelOpen) return;
    function onDocClick(e: MouseEvent) {
      if (
        modelPickerRef.current &&
        !modelPickerRef.current.contains(e.target as Node)
      ) {
        setModelOpen(false);
      }
    }
    document.addEventListener("mousedown", onDocClick);
    return () => document.removeEventListener("mousedown", onDocClick);
  }, [modelOpen]);

  const { settings: s, components, loras, seed } = draft;
  const showAll = !!draft.showAllComponents;

  const rawSlotOptionsMap = useMemo(() => {
    const map: Record<string, ComponentOption[]> = {};
    for (const slot of p.slots) {
      map[slot.id] = buildFallbackSlotOptions(slot);
    }
    return map;
  }, [p.slots]);

  const defaultRecommendedLlm = useMemo(
    () =>
      p.slots.find((slot) => slot.id === "llm")?.recommended ??
      p.recommended?.components?.llm ??
      null,
    [p.slots, p.recommended],
  );

  // Dynamically re-evaluate llm_vision compatibility against the CURRENTLY selected llm
  const slotOptionsMap = useMemo(() => {
    const visRaw = rawSlotOptionsMap.llm_vision;
    if (!visRaw) return rawSlotOptionsMap;
    const selectedLlm = components.llm
      ? rawSlotOptionsMap.llm?.find((o) => o.id === components.llm)
      : undefined;
    const isDefaultLlm =
      !components.llm || components.llm === defaultRecommendedLlm;
    const evaluated = visRaw.map((opt) =>
      evaluateVisionAgainstLlm(opt, selectedLlm, isDefaultLlm),
    );
    if (!isDefaultLlm) {
      const best = pickBestVisionForLlm(evaluated, selectedLlm);
      if (best && best.compatibilityStatus === "compatible") {
        const idx = evaluated.findIndex((o) => o.id === best.id);
        if (idx >= 0) evaluated[idx] = { ...evaluated[idx], recommended: true };
      }
    }
    return { ...rawSlotOptionsMap, llm_vision: evaluated };
  }, [rawSlotOptionsMap, components.llm, defaultRecommendedLlm]);

  const loraOptions = useMemo(() => buildFallbackLoraOptions(p), [p]);
  const loraOptionByPath = useMemo(() => {
    const map: Record<string, LoraOption> = {};
    for (const opt of loraOptions) map[opt.path] = opt;
    return map;
  }, [loraOptions]);

  const vaeSlot = p.slots.find((slot) => slot.id === "vae");
  const taeSlot = p.slots.find((slot) => slot.id === "tae");
  const hasBuiltinVae = !!p.decoder?.builtinVae;
  const defaultVae =
    p.decoder?.vae ?? vaeSlot?.recommended ?? vaeSlot?.choices[0] ?? null;
  const defaultTae =
    p.decoder?.tae ?? taeSlot?.recommended ?? taeSlot?.choices[0] ?? null;
  const hasFullVae = hasBuiltinVae || !!defaultVae;
  const showDecoder = !!(vaeSlot || taeSlot || hasBuiltinVae);
  const activeDecoder: DecoderChoice =
    draft.decoderMode ??
    (components.tae ? "tae" : components.vae ? "vae" : "auto");
  const isExperimental =
    p.id === "dmd2" || p.id === "wai_dmd2" || p.id === "janku_dmd2";
  const effectiveTiling = p.tilingLocked ? true : s.vae_tiling;

  // Determine model architecture strictly from template metadata (never assume unknown == SDXL)
  const effectiveArch =
    p.architecture ??
    (p.id === "qwen"
      ? "qwen_image"
      : p.id === "zimage"
        ? "z_image"
        : p.id === "wai" ||
            p.id === "janku" ||
            p.id === "wai_dmd2" ||
            p.id === "janku_dmd2" ||
            p.id === "dmd2"
          ? "sdxl"
          : "unknown");
  const isSdxl = effectiveArch === "sdxl";
  const isQwen = effectiveArch === "qwen_image";
  const isZImage = effectiveArch === "z_image";
  const supportsPresets = isSdxl || isQwen || isZImage;

  const fallbackAccel = (
    kind: "dmd2" | "lightning" | "qwen_4step" | "qwen_8step",
  ) => {
    if ((kind === "dmd2" || kind === "lightning") && !isSdxl) {
      return null;
    }
    if ((kind === "qwen_4step" || kind === "qwen_8step") && !isQwen) {
      return null;
    }
    for (const item of p.loras) {
      const low = item.toLowerCase();
      const compact = low.replace(/[-_\s]+/g, "");
      if (
        kind === "dmd2" &&
        low.includes("dmd2") &&
        !/(qwen|flux|zimage)/.test(low)
      )
        return item;
      if (
        kind === "lightning" &&
        low.includes("lightning") &&
        !/(qwen|flux|zimage)/.test(low)
      )
        return item;
      const isQwenHint =
        !low.includes("sdxl") &&
        !low.includes("dmd2") &&
        !low.includes("lightning") &&
        /(qwen|omni|turbo|^demo)/.test(low.split("/").pop() ?? low);
      if (kind === "qwen_4step" && isQwenHint && compact.includes("4step"))
        return item;
      if (kind === "qwen_8step" && isQwenHint && compact.includes("8step"))
        return item;
    }
    return null;
  };
  const dmd2Lora = isSdxl
    ? p.accelerators && "dmd2" in p.accelerators
      ? p.accelerators.dmd2
      : fallbackAccel("dmd2")
    : null;
  const lightningLora = isSdxl
    ? p.accelerators && "lightning" in p.accelerators
      ? p.accelerators.lightning
      : fallbackAccel("lightning")
    : null;
  const qwen4Lora = isQwen
    ? p.accelerators && "qwen_4step" in p.accelerators
      ? p.accelerators.qwen_4step
      : fallbackAccel("qwen_4step")
    : null;
  const qwen8Lora = isQwen
    ? p.accelerators && "qwen_8step" in p.accelerators
      ? p.accelerators.qwen_8step
      : fallbackAccel("qwen_8step")
    : null;
  const hasDmd2 = !!dmd2Lora && loras.some((l) => l.path === dmd2Lora);
  const hasLightning =
    !!lightningLora && loras.some((l) => l.path === lightningLora);
  const activeAccel: "none" | "dmd2" | "lightning" = hasDmd2
    ? "dmd2"
    : hasLightning
      ? "lightning"
      : "none";
  const usingTae = !!components.tae && !components.vae;
  const [keepLatent, setKeepLatent] = useState(false);
  const localId = (id = "") => id.replace(/^@[0-9a-f]{16}\//, "");
  const canKeep =
    latent &&
    usingTae &&
    effectiveTiling &&
    latent.sizes.includes(s.width) &&
    s.width === s.height &&
    s.steps === 4 &&
    s.cfg === 1 &&
    s.sampler === latent.sampler &&
    s.scheduler === latent.scheduler &&
    !s.negative_prompt &&
    s.clip_skip == null &&
    s.flow_shift == null &&
    loras.length === 1 &&
    loras[0].multiplier === 1 &&
    localId(loras[0].path).replace(/^loras\//, "") === latent.lora &&
    Object.entries(latent.models).every(
      ([k, v]) => localId(components[k]) === v,
    ) &&
    Object.entries(components).every(([k, v]) => !v || !!latent.models[k]);

  const bases = [512, 640, 768, 896, 1024, 1152, 1280, 1536].filter(
    (n) =>
      n >= Math.max(p.minWidth, p.minHeight) &&
      n <= Math.min(p.maxWidth, p.maxHeight) &&
      n * n <= p.pixels &&
      n % p.multiple === 0,
  );
  if (!bases.length) bases.push(p.initial.settings.width);
  const [base, setBase] = useState(
    () =>
      bases.find((n) =>
        aspectPresetsForTemplate(p, n).some(
          (a) => a.width === s.width && a.height === s.height,
        ),
      ) ?? bases.at(-1)!,
  );
  const aspectPresets = aspectPresetsForTemplate(p, base);

  type ResolvedPreset = {
    available: boolean;
    unavailableReason: string | null;
    hint: string;
    decoderMode: "vae" | "tae";
    decoderSlot: "builtin" | "vae" | "tae" | null;
    decoderFile: string | null;
    steps: number;
    cfg: number;
    sampler: string;
    scheduler: string;
    loras: Adapter[];
  };

  type Preset = "quality" | "balanced" | "speed" | "draft" | "six";
  const kinds: Preset[] = ["quality", "balanced"];
  if (isZImage) kinds.push("six");
  kinds.push("speed");
  if (isQwen) kinds.push("draft");

  function resolvePreset(kind: Preset): ResolvedPreset {
    const pickSampler = (pref: string[]) =>
      pref.find((x) => p.samplers.includes(x)) ?? s.sampler;
    const pickScheduler = (pref: string[]) =>
      pref.find((x) => p.schedulers.includes(x)) ?? s.scheduler;

    if (isZImage) {
      const flux =
        vaeSlot?.choices.find((file) => /flux/i.test(file)) ?? defaultVae;
      const decoderSlot = flux ? "vae" : hasBuiltinVae ? "builtin" : null;
      const unavailableReason =
        showDecoder && !decoderSlot ? t("presetNeedsFullVae") : null;
      const steps = kind === "speed" ? 4 : kind === "six" ? 6 : 8;
      const decoderPrefix = showDecoder ? "Full VAE · " : "";
      return {
        available: unavailableReason === null,
        unavailableReason,
        hint: `${decoderPrefix}${t("presetSteps", { n: steps })}`,
        decoderMode: "vae",
        decoderSlot,
        decoderFile: flux,
        steps,
        cfg: 1,
        sampler: pickSampler(["euler"]),
        scheduler: pickScheduler(["discrete"]),
        loras: [],
      };
    }

    if (isQwen) {
      if (kind === "speed" || kind === "draft") {
        const tae =
          taeSlot?.choices.find((file) => /taeqi2[._-]?1/i.test(file)) ??
          (kind === "draft" ? null : defaultTae);
        const unavailableReason = !qwen4Lora
          ? t("presetNeedsQwen4")
          : !tae
            ? t("decoderNoTae")
            : null;
        return {
          available: unavailableReason === null,
          unavailableReason,
          hint: `${shortTaeLabel(tae)} · ${t("presetSteps", { n: 4 })}`,
          decoderMode: "tae",
          decoderSlot: "tae",
          decoderFile: tae,
          steps: 4,
          cfg: 1,
          sampler: pickSampler(["euler"]),
          scheduler: pickScheduler(["simple"]),
          loras: qwen4Lora ? [{ path: qwen4Lora, multiplier: 1 }] : [],
        };
      }
      const needLora = kind === "quality" ? qwen8Lora : qwen4Lora;
      const steps = kind === "quality" ? 8 : 4;
      const unavailableReason =
        showDecoder && !hasFullVae
          ? t("presetNeedsFullVae")
          : !needLora
            ? t(kind === "quality" ? "presetNeedsQwen8" : "presetNeedsQwen4")
            : null;
      return {
        available: unavailableReason === null,
        unavailableReason,
        hint: `${showDecoder ? "Full VAE · " : ""}${t("presetSteps", { n: steps })}`,
        decoderMode: "vae",
        decoderSlot: hasBuiltinVae ? "builtin" : defaultVae ? "vae" : null,
        decoderFile: hasBuiltinVae ? null : defaultVae,
        steps,
        cfg: 1,
        sampler: pickSampler(["euler"]),
        scheduler: pickScheduler(["simple"]),
        loras: needLora ? [{ path: needLora, multiplier: 1 }] : [],
      };
    }

    if (!isSdxl) {
      return {
        available: false,
        unavailableReason: t("presetNeedsAccelMissing"),
        hint: "",
        decoderMode: "vae",
        decoderSlot: null,
        decoderFile: null,
        steps: s.steps,
        cfg: s.cfg,
        sampler: s.sampler,
        scheduler: s.scheduler,
        loras: [],
      };
    }

    // SDXL profiles (built-in wai/janku and dynamically discovered SDXL checkpoints like WAI v17)
    const fullVaeLabel = hasBuiltinVae ? t("decoder_builtin") : "Full VAE";
    const fullDecoderSlot: "builtin" | "vae" | null = hasBuiltinVae
      ? "builtin"
      : defaultVae
        ? "vae"
        : null;
    const fullDecoderFile = hasBuiltinVae ? null : defaultVae;

    if (kind === "quality") {
      const unavailableReason =
        showDecoder && !hasFullVae ? t("presetNeedsFullVae") : null;
      return {
        available: unavailableReason === null,
        unavailableReason,
        hint: `${showDecoder ? `${fullVaeLabel} · ` : ""}${t("presetSteps", { n: 20 })} · ${t("presetNoLora")}`,
        decoderMode: "vae",
        decoderSlot: fullDecoderSlot,
        decoderFile: fullDecoderFile,
        steps: 20,
        cfg: 5,
        sampler: pickSampler(["euler_a", "euler"]),
        scheduler: pickScheduler(["discrete", "karras"]),
        loras: [],
      };
    }

    const accel = dmd2Lora ?? lightningLora;
    const isDmd2 = !!dmd2Lora && accel === dmd2Lora;
    const accelLabel = isDmd2 ? "DMD2" : "Lightning";
    const accelSteps = isDmd2 ? 4 : 8;
    const sampler = pickSampler(
      isDmd2 ? ["lcm", "euler"] : ["euler", "euler_a"],
    );
    const scheduler = pickScheduler(
      isDmd2 ? ["discrete", "sgm_uniform"] : ["sgm_uniform", "discrete"],
    );

    if (kind === "balanced") {
      const unavailableReason =
        showDecoder && !hasFullVae
          ? t("presetNeedsFullVae")
          : !accel
            ? t("presetNeedsSdxlAccel")
            : null;
      return {
        available: unavailableReason === null,
        unavailableReason,
        hint: `${showDecoder ? `${fullVaeLabel} · ` : ""}${accelLabel} · ${t("presetSteps", { n: accelSteps })}`,
        decoderMode: "vae",
        decoderSlot: fullDecoderSlot,
        decoderFile: fullDecoderFile,
        steps: accelSteps,
        cfg: 1,
        sampler,
        scheduler,
        loras: accel ? [{ path: accel, multiplier: 1 }] : [],
      };
    }

    const unavailableReason = !accel
      ? t("presetNeedsSdxlAccel")
      : !defaultTae
        ? t("decoderNoTae")
        : null;
    return {
      available: unavailableReason === null,
      unavailableReason,
      hint: `${shortTaeLabel(defaultTae)} · ${accelLabel} · ${t("presetSteps", { n: accelSteps })}`,
      decoderMode: "tae",
      decoderSlot: "tae",
      decoderFile: defaultTae,
      steps: accelSteps,
      cfg: 1,
      sampler,
      scheduler,
      loras: accel ? [{ path: accel, multiplier: 1 }] : [],
    };
  }

  const resolvedPresets = {
    quality: resolvePreset("quality"),
    balanced: resolvePreset("balanced"),
    speed: resolvePreset("speed"),
    draft: resolvePreset("draft"),
    six: resolvePreset("six"),
  };

  const [pickedPreset, pickPreset] = useState<Preset>();
  const activePreset: Preset | null = (() => {
    if (!supportsPresets) return null;
    for (const kind of pickedPreset ? [pickedPreset, ...kinds] : kinds) {
      const rp = resolvedPresets[kind];
      if (!rp.available) continue;
      const decoderOk =
        rp.decoderSlot === "tae"
          ? usingTae
          : rp.decoderSlot === "builtin"
            ? !usingTae && !components.vae
            : rp.decoderSlot === "vae"
              ? !usingTae && (!showDecoder || !!components.vae)
              : true;
      if (!decoderOk) continue;
      if (
        rp.decoderSlot &&
        rp.decoderFile &&
        components[rp.decoderSlot] !== rp.decoderFile
      )
        continue;
      if (
        rp.loras.length !== loras.length ||
        rp.loras.some(
          (l, i) =>
            l.path !== loras[i].path || l.multiplier !== loras[i].multiplier,
        )
      )
        continue;
      if (isZImage || isQwen) {
        if (
          s.steps === rp.steps &&
          s.cfg === rp.cfg &&
          s.sampler === rp.sampler &&
          s.scheduler === rp.scheduler
        )
          return kind;
        continue;
      }
      if (kind === "quality") {
        if (s.cfg >= 3 && s.steps >= 16) return "quality";
      } else if (s.steps === rp.steps && s.cfg <= 2) {
        return kind;
      }
    }
    return null;
  })();

  function update(patch: Partial<Draft>) {
    const next = { ...draft, ...patch };
    setDraft(next);
    try {
      localStorage.setItem(key, JSON.stringify(next));
    } catch {
      setStorageFailed(true);
    }
  }

  function settings(patch: Partial<Settings>) {
    update({ settings: { ...s, ...patch } });
  }

  function applyAcceleration(kind: "none" | "dmd2" | "lightning") {
    const pickSampler = (pref: string[]) =>
      pref.find((x) => p.samplers.includes(x)) ?? s.sampler;
    const pickScheduler = (pref: string[]) =>
      pref.find((x) => p.schedulers.includes(x)) ?? s.scheduler;
    const nextSettings: Settings = { ...s };
    let nextLoras: Adapter[] = [];
    if (kind === "dmd2" && dmd2Lora) {
      nextSettings.steps = 4;
      nextSettings.cfg = 1;
      nextSettings.sampler = pickSampler(["lcm", "euler"]);
      nextSettings.scheduler = pickScheduler(["discrete", "sgm_uniform"]);
      nextLoras = [{ path: dmd2Lora, multiplier: 1 }];
    } else if (kind === "lightning" && lightningLora) {
      nextSettings.steps = 8;
      nextSettings.cfg = 1;
      nextSettings.sampler = pickSampler(["euler", "euler_a"]);
      nextSettings.scheduler = pickScheduler(["sgm_uniform", "discrete"]);
      nextLoras = [{ path: lightningLora, multiplier: 1 }];
    } else {
      nextSettings.steps = 20;
      nextSettings.cfg = 5;
      nextSettings.sampler = pickSampler(["euler_a", "euler"]);
      nextSettings.scheduler = pickScheduler(["discrete", "karras"]);
      nextLoras = [];
    }
    update({ settings: nextSettings, loras: nextLoras });
  }

  const modelDesc = (item: Template) => {
    const fallbackArch =
      item.architecture && item.architecture !== "unknown"
        ? item.architecture.replace("_", "-").toUpperCase()
        : item.recipe || "Custom";
    return t("modelDesc_" + item.id, {
      defaultValue: fallbackArch,
    });
  };

  function selectDecoder(modeChoice: DecoderChoice) {
    const next = { ...components };
    let nextSettings = s;
    if (modeChoice === "tae" && defaultTae) {
      next.tae =
        components.tae && (taeSlot?.choices.includes(components.tae) || showAll)
          ? components.tae
          : defaultTae;
      delete next.vae;
    } else if (modeChoice === "vae" && hasFullVae) {
      delete next.tae;
      if (hasBuiltinVae) {
        delete next.vae;
      } else if (defaultVae) {
        next.vae =
          components.vae &&
          (vaeSlot?.choices.includes(components.vae) || showAll)
            ? components.vae
            : defaultVae;
      }
      if (p.tiling) nextSettings = { ...s, vae_tiling: true };
    } else {
      const autoSlot =
        p.decoder?.autoSlot ??
        (hasBuiltinVae ? "builtin" : defaultVae ? "vae" : "tae");
      if (autoSlot === "builtin") {
        delete next.vae;
        delete next.tae;
      } else if (autoSlot === "tae" && defaultTae) {
        next.tae = defaultTae;
        delete next.vae;
      } else if (defaultVae) {
        next.vae = defaultVae;
        delete next.tae;
      }
    }
    update({
      components: next,
      settings: nextSettings,
      decoderMode: modeChoice,
    });
  }

  function applyPreset(kind: Preset) {
    pickPreset(kind);
    const rp = resolvedPresets[kind];
    if (!rp.available) return;
    const nextComp = { ...components };
    if (rp.decoderSlot === "tae" && rp.decoderFile) {
      nextComp.tae = rp.decoderFile;
      delete nextComp.vae;
    } else if (rp.decoderSlot === "builtin") {
      delete nextComp.vae;
      delete nextComp.tae;
    } else if (rp.decoderSlot === "vae" && rp.decoderFile) {
      nextComp.vae = rp.decoderFile;
      delete nextComp.tae;
    }
    const nextSettings: Settings = {
      ...s,
      steps: rp.steps,
      cfg: rp.cfg,
      sampler: rp.sampler,
      scheduler: rp.scheduler,
    };
    if (p.tiling) {
      nextSettings.vae_tiling = p.tilingLocked
        ? true
        : rp.decoderSlot !== "tae";
    }
    update({
      components: nextComp,
      loras: rp.loras,
      settings: nextSettings,
      decoderMode: rp.decoderMode,
    });
  }

  function changeComponent(id: string, value: string) {
    const next = { ...components };
    if (value) next[id] = value;
    else delete next[id];
    let nextDecoder = draft.decoderMode;
    if (value && id === "vae") {
      delete next.tae;
      nextDecoder = "vae";
    }
    if (value && id === "tae") {
      delete next.vae;
      nextDecoder = "tae";
    }
    // Reconcile vision projector pair compatibility whenever the text encoder changes
    if (id === "llm" && rawSlotOptionsMap.llm_vision) {
      const newLlm = value
        ? rawSlotOptionsMap.llm?.find((o) => o.id === value)
        : undefined;
      const evaluatedVis = rawSlotOptionsMap.llm_vision.map((o) =>
        evaluateVisionAgainstLlm(o, newLlm, false),
      );
      const bestVis = pickBestVisionForLlm(evaluatedVis, newLlm);
      const currentVisOpt = next.llm_vision
        ? evaluatedVis.find((o) => o.id === next.llm_vision)
        : undefined;
      if (next.llm_vision && currentVisOpt && !currentVisOpt.compatible) {
        if (bestVis) next.llm_vision = bestVis.id;
        else if (!showAll) delete next.llm_vision;
      } else if (
        value.toLowerCase().endsWith(".gguf") &&
        !next.llm_vision &&
        bestVis
      ) {
        next.llm_vision = bestVis.id;
      }
    }
    update({ components: next, decoderMode: nextDecoder });
  }

  function editAdapter(i: number, patch: Partial<Adapter>) {
    update({ loras: loras.map((l, n) => (n === i ? { ...l, ...patch } : l)) });
  }

  function restoreRecommended() {
    const recComps = { ...(p.recommended?.components ?? p.initial.components) };
    let recLoras = [...(p.recommended?.loras ?? p.initial.loras)];
    // Respect active acceleration choice on SDXL if user explicitly picked DMD2 or Lightning
    if (isSdxl) {
      if (activeAccel === "dmd2" && dmd2Lora) {
        recLoras = [{ path: dmd2Lora, multiplier: 1 }];
      } else if (activeAccel === "lightning" && lightningLora) {
        recLoras = [{ path: lightningLora, multiplier: 1 }];
      }
    }
    update({
      components: recComps,
      loras: recLoras,
      decoderMode: "auto",
      showAllComponents: false,
    });
  }

  const slotName = (id: string) => t("slot_" + id, { defaultValue: id });
  const required = (slot: Template["slots"][number]) =>
    slot.required ||
    (slot.id === "llm_vision" &&
      components.llm?.toLowerCase().endsWith(".gguf"));

  const formatOptLabel = (opt: ComponentOption | LoraOption) => {
    const sizeText = formatBytes(opt.sizeBytes, i18n.language);
    const meta = [opt.name, opt.quantization, sizeText]
      .filter(Boolean)
      .join(" · ");
    if (!opt.compatible) {
      const reasonText = opt.reason
        ? t("compatReason_" + opt.reason, { defaultValue: opt.reason })
        : t("incompatibleComponent");
      return `⚠ ${meta} — ${reasonText}`;
    }
    if (opt.recommended) return `${meta} ★ ${t("recommendedTag")}`;
    if (opt.compatibilityStatus === "unknown")
      return `${meta} (${t("unknownCompatTag")})`;
    return meta;
  };

  // Detect incompatible manual overrides
  const incompatibleSelections: { label: string; reason: string }[] = [];
  for (const slot of p.slots) {
    const val = components[slot.id];
    if (!val) continue;
    const opt = slotOptionsMap[slot.id]?.find((o) => o.id === val);
    if (opt && !opt.compatible) {
      incompatibleSelections.push({
        label: `${slotName(slot.id)}: ${opt.name}`,
        reason: opt.reason
          ? t("compatReason_" + opt.reason, { defaultValue: opt.reason })
          : t("incompatibleComponent"),
      });
    }
  }
  for (const l of loras) {
    if (!l.path) continue;
    const opt = loraOptionByPath[l.path];
    if (opt && !opt.compatible) {
      incompatibleSelections.push({
        label: `LoRA: ${opt.name}`,
        reason: opt.reason
          ? t("compatReason_" + opt.reason, { defaultValue: opt.reason })
          : t("incompatibleComponent"),
      });
    }
  }

  const recBase = p.recommended?.components ?? p.initial.components;
  const componentsCustomized =
    showAll ||
    Object.keys({ ...recBase, ...components }).some(
      (k) => (components[k] ?? "") !== (recBase[k] ?? ""),
    );

  const missing = p.slots
    .filter((slot) => {
      const opts = slotOptionsMap[slot.id] ?? [];
      const allowed = (showAll ? opts : opts.filter((o) => o.compatible)).map(
        (o) => o.id,
      );
      return (
        (required(slot) || components[slot.id]) &&
        !allowed.includes(components[slot.id])
      );
    })
    .map((slot) => {
      const val = components[slot.id];
      if (val) return formatComponentName(val);
      return slotName(slot.id);
    });
  for (const group of p.requiredAny)
    if (!group.some((k) => components[k]))
      missing.push(group.map(slotName).join(" / "));

  const allowedLoras = showAll ? (p.allLoras ?? p.loras) : p.loras;
  const badLora = loras.find((l) => !allowedLoras.includes(l.path));
  const needLora = p.needsLora && !loras.length;
  const componentPanel = useRef<HTMLDetailsElement>(null);
  const needsAttention =
    missing.length > 0 ||
    !!badLora ||
    needLora ||
    incompatibleSelections.length > 0;
  useEffect(() => {
    if (needsAttention && componentPanel.current)
      componentPanel.current.open = true;
  }, [needsAttention]);

  const sizeOK =
    s.width >= p.minWidth &&
    s.width <= p.maxWidth &&
    s.height >= p.minHeight &&
    s.height <= p.maxHeight &&
    !(s.width % p.multiple) &&
    !(s.height % p.multiple) &&
    s.width * s.height <= p.pixels;
  const incompatible =
    (s.sampler && !p.samplers.includes(s.sampler)) ||
    (s.scheduler && !p.schedulers.includes(s.scheduler)) ||
    (!p.negative && s.negative_prompt) ||
    (!p.clip && s.clip_skip != null) ||
    (!p.flow && s.flow_shift != null) ||
    (!p.tiling && s.vae_tiling) ||
    Object.keys(components).some((k) => !p.slots.some((slot) => slot.id === k));
  const problems = [
    missing.length ? t("missingFiles") + missing.join(", ") : "",
    badLora || needLora ? t("missingLora") + " " + (badLora?.path ?? "") : "",
    !sizeOK ? t("invalidSize", { n: p.multiple, max: p.pixels }) : "",
    incompatible ? t("unsupported") : "",
  ].filter(Boolean);
  const blocked = disabled || !draft.prompt.trim() || !!problems.length;

  function numeric(
    id: "width" | "height" | "steps" | "cfg",
    min: number,
    max: number,
    step: number,
  ) {
    return (
      <div className="field">
        <label htmlFor={id}>{t(id)}</label>
        {id === "cfg" && <Hint text={t("cfgHelp")} />}
        <input
          id={id}
          type="number"
          required
          min={min}
          max={max}
          step={step}
          value={Number.isFinite(s[id]) ? s[id] : ""}
          onChange={(e) => settings({ [id]: e.target.valueAsNumber })}
        />
      </div>
    );
  }

  return (
    <form
      onSubmit={(e) => {
        e.preventDefault();
        if (!blocked) {
          const {
            decoderMode: _unusedDec,
            showAllComponents: _unusedAll,
            ...cleanDraft
          } = draft;
          const allowIncompat = showAll && incompatibleSelections.length > 0;
          submit({
            ...cleanDraft,
            ...(canKeep && keepLatent ? { keep_latent: true } : {}),
            settings: p.tilingLocked
              ? { ...cleanDraft.settings, vae_tiling: true }
              : cleanDraft.settings,
            profile: p.id,
            ...(allowIncompat ? { allow_incompatible: true } : {}),
          });
        }
      }}
      onKeyDown={(e) => {
        if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
          e.preventDefault();
          e.currentTarget.requestSubmit();
        }
      }}
    >
      <div className="heading">
        <h2>
          <SlidersHorizontal />
          {t("settings")}
        </h2>
        <button
          className="link"
          type="button"
          onClick={() => {
            setBase(
              bases.includes(initial.settings.width)
                ? initial.settings.width
                : bases.at(-1)!,
            );
            pickPreset(undefined);
            update({
              ...initial,
              prompt: draft.prompt,
              settings: {
                ...initial.settings,
                negative_prompt: p.negative ? s.negative_prompt : "",
              },
            });
          }}
          title={t("resetHelp")}
        >
          <RotateCcw />
          {t("reset")}
        </button>
      </div>
      <div>
        <label htmlFor="model">{t("profile")}</label>
        {supportsBaseSelect ? (
          <div className="modelField richSelectWrap">
            <select
              className="profile modelSelect"
              id="model"
              name="model"
              value={p.id}
              onChange={(e) => choose(e.target.value)}
            >
              <button type="button">
                <selectedcontent />
              </button>
              {profiles.map((item) => (
                <option value={item.id} key={item.id}>
                  <span className="modelOptArt" aria-hidden="true">
                    <Art name={item.id} />
                  </span>
                  <span className="modelOptText">
                    <span className="modelOptTitle">
                      {item.name}
                      <span className="sr-only">. </span>
                    </span>
                    <span className="modelOptDesc">{modelDesc(item)}</span>
                  </span>
                </option>
              ))}
            </select>
          </div>
        ) : (
          <div className="modelPicker" ref={modelPickerRef}>
            <button
              id="model"
              type="button"
              className="profile modelPickerTrigger"
              role="combobox"
              aria-haspopup="listbox"
              aria-expanded={modelOpen}
              aria-controls="model-listbox"
              onClick={() => setModelOpen((v) => !v)}
              onKeyDown={(e) => {
                if (e.key === "Escape") setModelOpen(false);
                if (e.key === "ArrowDown" || e.key === "ArrowUp") {
                  e.preventDefault();
                  const idx = profiles.findIndex((x) => x.id === p.id);
                  const step = e.key === "ArrowDown" ? 1 : -1;
                  const next =
                    profiles[(idx + step + profiles.length) % profiles.length];
                  if (next) choose(next.id);
                }
              }}
            >
              <span className="modelOptArt" aria-hidden="true">
                <Art name={p.id} />
              </span>
              <span className="modelOptText">
                <span className="modelOptTitle">{p.name}</span>
                <span className="modelOptDesc">{modelDesc(p)}</span>
              </span>
              <ChevronDown className={modelOpen ? "rotated" : ""} />
            </button>
            {modelOpen && (
              <div
                id="model-listbox"
                role="listbox"
                className="modelPickerMenu"
                aria-label={t("profile")}
              >
                {profiles.map((item) => (
                  <button
                    key={item.id}
                    type="button"
                    role="option"
                    aria-selected={item.id === p.id}
                    className={
                      item.id === p.id
                        ? "modelPickerOption selected"
                        : "modelPickerOption"
                    }
                    onClick={() => {
                      choose(item.id);
                      setModelOpen(false);
                    }}
                  >
                    <span className="modelOptArt" aria-hidden="true">
                      <Art name={item.id} />
                    </span>
                    <span className="modelOptText">
                      <span className="modelOptTitle">{item.name}</span>
                      <span className="modelOptDesc">{modelDesc(item)}</span>
                    </span>
                  </button>
                ))}
              </div>
            )}
          </div>
        )}
        {isExperimental && <small className="warning">{t("dmdWarning")}</small>}
      </div>
      {supportsPresets && (
        <div className="presetRow">
          <div className="heading">
            <small>{t("presets")}</small>
            <Hint text={t("presetNote")} />
          </div>
          <div className="presetButtons">
            {kinds.map((kind) => {
              const isSelected = activePreset === kind;
              const rp = resolvedPresets[kind];
              return (
                <button
                  key={kind}
                  type="button"
                  disabled={!rp.available}
                  title={rp.unavailableReason ?? undefined}
                  aria-pressed={isSelected}
                  className={isSelected ? "presetBtn active" : "presetBtn"}
                  onClick={() => applyPreset(kind)}
                >
                  <span className="presetTitle">{t("preset_" + kind)}</span>
                  <span className="presetSub">
                    {rp.unavailableReason ?? rp.hint}
                  </span>
                </button>
              );
            })}
          </div>
          {isSdxl && (dmd2Lora || lightningLora) && (
            <div className="accelRow">
              <small>{t("accelProfile")}</small>
              <div className="accelPills">
                <button
                  type="button"
                  aria-pressed={activeAccel === "none"}
                  className={
                    activeAccel === "none" ? "accelPill active" : "accelPill"
                  }
                  onClick={() => applyAcceleration("none")}
                >
                  {t("accel_none")}
                </button>
                {dmd2Lora && (
                  <button
                    type="button"
                    aria-pressed={activeAccel === "dmd2"}
                    className={
                      activeAccel === "dmd2" ? "accelPill active" : "accelPill"
                    }
                    onClick={() => applyAcceleration("dmd2")}
                  >
                    {t("accel_dmd2")}
                  </button>
                )}
                {lightningLora && (
                  <button
                    type="button"
                    aria-pressed={activeAccel === "lightning"}
                    className={
                      activeAccel === "lightning"
                        ? "accelPill active"
                        : "accelPill"
                    }
                    onClick={() => applyAcceleration("lightning")}
                  >
                    {t("accel_lightning")}
                  </button>
                )}
              </div>
            </div>
          )}
        </div>
      )}
      <div>
        <div className="heading">
          <label htmlFor="prompt">{t("prompt")}</label>
          <button
            className="link"
            type="button"
            onClick={() => update({ prompt: t("example") })}
          >
            <Lightbulb />
            {t("sample")}
          </button>
        </div>
        <textarea
          id="prompt"
          required
          maxLength={2000}
          value={draft.prompt}
          placeholder={t("hint")}
          onChange={(e) => update({ prompt: e.target.value })}
        />
      </div>
      {p.negative && (
        <div>
          <label htmlFor="negative">{t("negative")}</label>
          <textarea
            id="negative"
            rows={1}
            placeholder={t("negativeHint")}
            value={s.negative_prompt}
            maxLength={2000}
            onChange={(e) => settings({ negative_prompt: e.target.value })}
          />
        </div>
      )}
      <label className="baseChoice">
        {t("baseSize")}
        <select
          value={base}
          onChange={(e) => {
            const n = Number(e.target.value);
            setBase(n);
            const closest = aspectPresets.reduce((a, b) =>
              Math.abs(a.width / a.height - s.width / s.height) <
              Math.abs(b.width / b.height - s.width / s.height)
                ? a
                : b,
            );
            const { width, height } = aspectPresetsForTemplate(p, n).find(
              (a) => a.id === closest.id,
            )!;
            settings({ width, height });
          }}
        >
          {bases.map((n) => (
            <option key={n} value={n}>
              {n} px
            </option>
          ))}
        </select>
      </label>
      {s.width * s.height >= Math.min(1024 ** 2, p.pixels * 0.95) && (
        <small className="warning">{t("highLoad")}</small>
      )}
      <div className="aspectRow" role="group" aria-label={t("aspectRatios")}>
        <small>{t("aspectRatios")}</small>
        <div className="aspectPills">
          {aspectPresets.map((preset) => {
            const matched =
              s.width === preset.width && s.height === preset.height;
            return (
              <button
                key={preset.id}
                type="button"
                className={matched ? "aspectBtn active" : "aspectBtn"}
                aria-pressed={matched}
                title={`${preset.id} · ${preset.width}×${preset.height}`}
                onClick={() =>
                  settings({ width: preset.width, height: preset.height })
                }
              >
                <span>{preset.id}</span>
                <small>
                  {preset.width}×{preset.height}
                </small>
              </button>
            );
          })}
        </div>
      </div>
      <div className="dimensions">
        {numeric("width", p.minWidth, p.maxWidth, p.multiple)}
        <button
          className="icon swap"
          type="button"
          title={t("swap")}
          aria-label={t("swap")}
          onClick={() => settings({ width: s.height, height: s.width })}
        >
          <ArrowLeftRight />
        </button>
        {numeric("height", p.minHeight, p.maxHeight, p.multiple)}
        {numeric("steps", 1, 500, 1)}
        {numeric("cfg", 0, 50, 0.1)}
      </div>
      {(p.samplers.length > 0 || p.schedulers.length > 0) && (
        <div className="pair">
          {(["sampler", "scheduler"] as const).map((id) => {
            const list = id === "sampler" ? p.samplers : p.schedulers;
            return (
              list.length > 0 && (
                <div key={id}>
                  <label htmlFor={id}>{t(id)}</label>
                  <Hint text={t(id + "Help")} />
                  <select
                    id={id}
                    value={s[id]}
                    onChange={(e) => settings({ [id]: e.target.value })}
                  >
                    <option value="">{t("auto")}</option>
                    {choices(list, s[id])}
                  </select>
                </div>
              )
            );
          })}
        </div>
      )}
      {showDecoder && (
        <div className="decoderField">
          <label htmlFor="decoder-mode">
            {t("decoder")}
            <Hint text={t("decoderHelp")} />
          </label>
          <select
            id="decoder-mode"
            value={activeDecoder}
            onChange={(e) => selectDecoder(e.target.value as DecoderChoice)}
          >
            <option value="auto">{t("decoder_auto")}</option>
            <option value="vae" disabled={!hasFullVae}>
              {hasBuiltinVae ? t("decoder_builtin") : t("decoder_vae")}
            </option>
            <option value="tae" disabled={!defaultTae}>
              {t("decoder_tae")}
            </option>
          </select>
          {hasBuiltinVae && !components.tae && !components.vae && (
            <small>{t("decoderBuiltinNote")}</small>
          )}
          {activeDecoder === "tae" && defaultTae && (
            <small className="warning" title={components.tae ?? defaultTae}>
              {t("decoderTaeNote")} (
              {formatComponentName(components.tae ?? defaultTae)})
            </small>
          )}
          {latent && usingTae && (
            <label>
              <input
                type="checkbox"
                disabled={!canKeep}
                checked={!!canKeep && keepLatent}
                onChange={(event) => setKeepLatent(event.target.checked)}
              />
              {t("keepLatent")}
              {!canKeep && <small>{t("latentUnsupported")}</small>}
            </label>
          )}
          {!defaultTae && <small>{t("decoderNoTae")}</small>}
        </div>
      )}
      <div className="seedRow">
        <div>
          <label htmlFor="seed">Seed</label>
          <Hint text={t("seedHelp")} />
          <div className="seedControls">
            <input
              id="seed"
              placeholder={t("random")}
              min={0}
              max={4294967295}
              type="number"
              value={seed ?? ""}
              onChange={(e) =>
                update({ seed: e.target.value ? e.target.valueAsNumber : null })
              }
            />
            <button
              className="icon"
              type="button"
              title={t("roll")}
              aria-label={t("roll")}
              onClick={() => update({ seed: drawSeed() })}
            >
              <Dice5 />
            </button>
            <button
              className="icon"
              type="button"
              title={t(seed == null ? "lock" : "unlock")}
              aria-label={t(seed == null ? "lock" : "unlock")}
              aria-pressed={seed != null}
              onClick={() =>
                update({ seed: seed == null ? (lastSeed ?? drawSeed()) : null })
              }
            >
              {seed == null ? <LockOpen /> : <Lock />}
            </button>
          </div>
        </div>
        <label>
          {t("series")}
          <select
            id="count"
            value={draft.count}
            onChange={(e) => update({ count: Number(e.target.value) })}
          >
            {Array.from({ length: 16 }, (_, i) => (
              <option key={i + 1}>{i + 1}</option>
            ))}
          </select>
        </label>
      </div>
      <div className="disclosures">
        <details ref={componentPanel}>
          <summary>
            <Layers />
            {t("components")}
            <span>
              {incompatibleSelections.length > 0
                ? t("componentStatusIncompatible")
                : componentsCustomized
                  ? t("componentStatusCustom")
                  : t("componentStatusAuto")}
              {loras.length ? ` · ${loras.length} LoRA` : ""}
            </span>
            <ChevronDown />
          </summary>
          <div className="expanded">
            <div className="componentToolbar">
              <label className="showAllToggle">
                <input
                  id="show-all-components"
                  type="checkbox"
                  checked={showAll}
                  onChange={(e) =>
                    update({ showAllComponents: e.target.checked })
                  }
                />
                {t("showAllComponents")}
              </label>
              <div className="componentActions">
                <button
                  type="button"
                  className="link"
                  onClick={restoreRecommended}
                  title={t("restoreRecommendedHelp")}
                >
                  <Wand2 size={14} />
                  {t("restoreRecommended")}
                </button>
                {mode === "external" && (
                  <button type="button" className="link" onClick={refresh}>
                    {t("recheck")}
                  </button>
                )}
              </div>
            </div>
            {showAll && (
              <div className="incompatBanner" role="note">
                <AlertTriangle size={15} />
                <span>{t("showAllComponentsWarning")}</span>
              </div>
            )}
            {incompatibleSelections.length > 0 && (
              <div className="incompatBanner danger" role="alert">
                <AlertTriangle size={15} />
                <div>
                  <strong>{t("incompatibleSelectionTitle")}</strong>
                  {incompatibleSelections.map((item, idx) => (
                    <small key={idx}>
                      {item.label} — {item.reason}
                    </small>
                  ))}
                </div>
              </div>
            )}
            {p.slots.map((slot) => {
              const allOpts = slotOptionsMap[slot.id] ?? [];
              const compatOpts = allOpts.filter((o) => o.compatible);
              const incompatOpts = allOpts.filter((o) => !o.compatible);
              const current = components[slot.id] ?? "";
              const visibleOpts = showAll ? allOpts : compatOpts;
              const currentMissing =
                !!current && !visibleOpts.some((o) => o.id === current);
              const currentIncompat = allOpts.find(
                (o) => o.id === current && !o.compatible,
              );
              const isReq = required(slot);
              return (
                <div key={slot.id} className="slotField">
                  <label htmlFor={"slot-" + slot.id}>
                    {slotName(slot.id)}
                    {isReq ? " *" : ""}
                  </label>
                  <select
                    id={"slot-" + slot.id}
                    value={current}
                    className={
                      currentIncompat ? "selectIncompatible" : undefined
                    }
                    onChange={(e) => changeComponent(slot.id, e.target.value)}
                  >
                    <option value="">
                      {!visibleOpts.length
                        ? t("noCompatibleFound")
                        : isReq
                          ? t("choose")
                          : t("auto")}
                    </option>
                    {currentMissing && (
                      <option value={current} disabled title={current}>
                        ⚠ {formatComponentName(current)}
                      </option>
                    )}
                    {compatOpts.map((opt) => (
                      <option key={opt.id} value={opt.id} title={opt.id}>
                        {formatOptLabel(opt)}
                      </option>
                    ))}
                    {showAll && incompatOpts.length > 0 && (
                      <optgroup label={t("incompatibleGroup")}>
                        {incompatOpts.map((opt) => (
                          <option key={opt.id} value={opt.id} title={opt.id}>
                            {formatOptLabel(opt)}
                          </option>
                        ))}
                      </optgroup>
                    )}
                  </select>
                  {!compatOpts.length && (
                    <small className={isReq ? "warning" : undefined}>
                      {incompatOpts.length > 0
                        ? t("noCompatibleSlotWithOthers", {
                            count: incompatOpts.length,
                          })
                        : t("noCompatibleSlotEmpty")}
                    </small>
                  )}
                </div>
              );
            })}
            {(p.needsLora ||
              p.loras.length > 0 ||
              (showAll && loraOptions.length > 0) ||
              loras.length > 0) && (
              <>
                <div className="heading">
                  <span>
                    LoRA{p.needsLora ? " *" : ""}
                    <Hint text={t("loraHelp")} />
                  </span>
                  {loras.length < Math.min(allowedLoras.length, 8) && (
                    <button
                      type="button"
                      className="link"
                      onClick={() =>
                        update({
                          loras: [...loras, { path: "", multiplier: 1 }],
                        })
                      }
                    >
                      <Plus />
                      {t("add")}
                    </button>
                  )}
                </div>
                {p.needsLora && (
                  <small>{t(p.id === "qwen" ? "fourSteps" : "dmdHint")}</small>
                )}
                {!p.loras.length && loraOptions.length > 0 && !showAll && (
                  <small className={p.needsLora ? "warning" : undefined}>
                    {t("noCompatibleLoraWithOthers", {
                      count: loraOptions.length,
                    })}
                  </small>
                )}
                {loras.map((l, i) => {
                  const taken = new Set(
                    loras
                      .filter((_, idx) => idx !== i)
                      .map((item) => item.path),
                  );
                  const compatLoras = loraOptions.filter(
                    (o) => o.compatible && !taken.has(o.path),
                  );
                  const incompatLoras = loraOptions.filter(
                    (o) => !o.compatible && !taken.has(o.path),
                  );
                  const visibleLoras = showAll
                    ? [...compatLoras, ...incompatLoras]
                    : compatLoras;
                  const missingCurrent =
                    !!l.path && !visibleLoras.some((o) => o.path === l.path);
                  const currentOpt = loraOptionByPath[l.path];
                  return (
                    <div className="adapter" key={i}>
                      <select
                        aria-label={"LoRA " + (i + 1)}
                        value={l.path}
                        className={
                          currentOpt && !currentOpt.compatible
                            ? "selectIncompatible"
                            : undefined
                        }
                        onChange={(e) =>
                          editAdapter(i, { path: e.target.value })
                        }
                      >
                        <option value="">{t("choose")}</option>
                        {missingCurrent && (
                          <option value={l.path} disabled title={l.path}>
                            ⚠ {formatLoraName(l.path)}
                          </option>
                        )}
                        {compatLoras.map((opt) => (
                          <option
                            key={opt.path}
                            value={opt.path}
                            title={opt.path}
                          >
                            {formatOptLabel(opt)}
                          </option>
                        ))}
                        {showAll && incompatLoras.length > 0 && (
                          <optgroup label={t("incompatibleGroup")}>
                            {incompatLoras.map((opt) => (
                              <option
                                key={opt.path}
                                value={opt.path}
                                title={opt.path}
                              >
                                {formatOptLabel(opt)}
                              </option>
                            ))}
                          </optgroup>
                        )}
                      </select>
                      <input
                        aria-label={t("weight") + " " + (i + 1)}
                        type="number"
                        required
                        min="-4"
                        max="4"
                        step=".01"
                        value={
                          Number.isFinite(l.multiplier) ? l.multiplier : ""
                        }
                        onChange={(e) =>
                          editAdapter(i, { multiplier: e.target.valueAsNumber })
                        }
                      />
                      <button
                        type="button"
                        className="icon"
                        title={t("remove")}
                        aria-label={t("remove") + " " + (i + 1)}
                        onClick={() =>
                          update({ loras: loras.filter((_, n) => n !== i) })
                        }
                      >
                        <X />
                      </button>
                    </div>
                  );
                })}
              </>
            )}
          </div>
        </details>
        {(p.tiling || p.flow || p.clip) && (
          <details>
            <summary>
              <Settings2 />
              {t("advanced")}
              <span />
              <ChevronDown />
            </summary>
            <div className="expanded">
              {p.tiling && (
                <div>
                  <label>
                    <input
                      id="tiling"
                      type="checkbox"
                      checked={effectiveTiling}
                      disabled={!!p.tilingLocked}
                      onChange={(e) => {
                        if (!p.tilingLocked)
                          settings({ vae_tiling: e.target.checked });
                      }}
                    />{" "}
                    VAE tiling
                  </label>
                  <small>
                    {t(p.tilingLocked ? "tilingLockedHelp" : "tilingHelp")}
                  </small>
                </div>
              )}
              {(["clip_skip", "flow_shift"] as const).map((id) => {
                const clip = id === "clip_skip";
                return (
                  (clip ? p.clip : p.flow) && (
                    <label key={id}>
                      {clip ? "CLIP skip" : "Flow shift"}
                      <input
                        type="number"
                        id={id}
                        min={clip ? 1 : 0}
                        max={clip ? 12 : 100}
                        step={clip ? 1 : 0.1}
                        placeholder={t("auto")}
                        value={s[id] ?? ""}
                        onChange={(e) =>
                          settings({
                            [id]: e.target.value
                              ? e.target.valueAsNumber
                              : null,
                          })
                        }
                      />
                      <small>{t(id + "Help")}</small>
                    </label>
                  )
                );
              })}
            </div>
          </details>
        )}
      </div>
      {storageFailed && <small role="alert">{t("storageFailed")}</small>}
      <div className="launch">
        {(problems.length > 0 || error) && (
          <div role="alert" className="warning">
            {problems.join(" ") || t(error, { n: p.multiple, max: p.pixels })}
          </div>
        )}
        <Button
          className="generate"
          disabled={blocked}
          aria-keyshortcuts="Control+Enter"
        >
          <Sparkles />
          {t("start")}
          <kbd>Ctrl ↵</kbd>
        </Button>
      </div>
    </form>
  );
}
