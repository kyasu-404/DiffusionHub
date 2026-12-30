import { useState, useRef, useEffect } from "react";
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
} from "lucide-react";
import { Button } from "./components/ui/button";
import { Art } from "./Art";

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
};
export type Submission = Parameters & {
  prompt: string;
  count: number;
  seed: number | null;
  profile: string;
};
export type Template = {
  id: string;
  name: string;
  recipe: string;
  slots: { id: string; required: boolean; choices: string[] }[];
  requiredAny: string[][];
  decoder?: {
    default: DecoderChoice;
    autoSlot: "vae" | "tae" | null;
    vae: string | null;
    tae: string | null;
  };
  samplers: string[];
  schedulers: string[];
  negative: boolean;
  tiling: boolean;
  flow: boolean;
  clip: boolean;
  needsLora: boolean;
  loras: string[];
  multiple: number;
  minWidth: number;
  maxWidth: number;
  minHeight: number;
  maxHeight: number;
  pixels: number;
  initial: Parameters;
};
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
function choices(items: string[], current: string) {
  const missing = current && !items.includes(current);
  return (
    <>
      {missing && (
        <option value={current} disabled>
          ⚠ {current}
        </option>
      )}
      {items.map((o) => (
        <option key={o} value={o}>
          {o}
        </option>
      ))}
    </>
  );
}
function readDraft(key: string, initial: Draft) {
  try {
    const saved = JSON.parse(localStorage.getItem(key) ?? "null");
    if (saved?.settings && saved.components && Array.isArray(saved.loras))
      return saved as Draft;
  } catch {
    /* Storage can be disabled. */
  }
  return initial;
}
export function Generation({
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
  profile: Template;
  mode: string;
  choose: (id: string) => void;
  disabled: boolean;
  submit: (data: Submission) => void;
  lastSeed?: number;
  refresh: () => void;
  error: string;
}) {
  const { t } = useTranslation();
  const key = "dh.draft.1." + mode + "." + p.id;
  const initial: Draft = {
    ...p.initial,
    prompt: "",
    count: 1,
    seed: null,
    decoderMode: "auto",
  };
  const [draft, setDraft] = useState<Draft>(() => readDraft(key, initial));
  const [storageFailed, setStorageFailed] = useState(false);
  const { settings: s, components, loras, seed } = draft;
  const vaeSlot = p.slots.find((slot) => slot.id === "vae");
  const taeSlot = p.slots.find((slot) => slot.id === "tae");
  const defaultVae = p.decoder?.vae ?? vaeSlot?.choices[0] ?? null;
  const defaultTae = p.decoder?.tae ?? taeSlot?.choices[0] ?? null;
  const showDecoder = !!(vaeSlot || taeSlot);
  const activeDecoder: DecoderChoice =
    draft.decoderMode ??
    (components.tae ? "tae" : components.vae ? "auto" : "auto");
  const isExperimental =
    p.id === "dmd2" || p.id === "wai_dmd2" || p.id === "janku_dmd2";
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
  function selectDecoder(modeChoice: DecoderChoice) {
    const next = { ...components };
    let nextSettings = s;
    if (modeChoice === "tae" && defaultTae) {
      next.tae = components.tae || defaultTae;
      delete next.vae;
    } else if (modeChoice === "vae" && defaultVae) {
      next.vae = components.vae || defaultVae;
      delete next.tae;
      if (p.tiling) nextSettings = { ...s, vae_tiling: true };
    } else {
      const autoSlot = p.decoder?.autoSlot ?? (defaultVae ? "vae" : "tae");
      if (autoSlot === "tae" && defaultTae) {
        next.tae = defaultTae;
        delete next.vae;
      } else if (defaultVae) {
        next.vae = defaultVae;
        delete next.tae;
      }
    }
    update({ components: next, settings: nextSettings, decoderMode: modeChoice });
  }
  function applyPreset(kind: "quality" | "balanced" | "speed") {
    const nextComp = { ...components };
    let nextLoras = [...loras];
    const nextSettings: Settings = { ...s };
    const pickSampler = (pref: string[]) =>
      pref.find((x) => p.samplers.includes(x)) ?? s.sampler;
    const pickScheduler = (pref: string[]) =>
      pref.find((x) => p.schedulers.includes(x)) ?? s.scheduler;
    const findLora = (needle: string) =>
      p.loras.find((l) => l.toLowerCase().includes(needle));
    const useTae = kind === "speed" && !!defaultTae;
    if (useTae && defaultTae) {
      nextComp.tae = defaultTae;
      delete nextComp.vae;
    } else if (defaultVae) {
      nextComp.vae = defaultVae;
      delete nextComp.tae;
    }
    if (p.tiling) nextSettings.vae_tiling = !useTae;
    if (p.id === "qwen") {
      const qwenLoras = p.loras.filter(
        (l) => !/(sdxl|dmd2|lightning)/i.test(l),
      );
      const l8 = qwenLoras.find((l) => l.toLowerCase().includes("8step"));
      const l4 =
        qwenLoras.find((l) => l.toLowerCase().includes("4step")) ??
        qwenLoras[0];
      nextSettings.width = 1024;
      nextSettings.height = 1024;
      nextSettings.cfg = 1;
      nextSettings.sampler = pickSampler(["euler"]);
      if (kind === "quality" && l8) {
        nextSettings.steps = 8;
        nextLoras = [{ path: l8, multiplier: 1 }];
      } else {
        nextSettings.steps = 4;
        nextLoras = l4 ? [{ path: l4, multiplier: 1 }] : nextLoras;
      }
    } else {
      const lightning = findLora("lightning");
      const dmd2 = findLora("dmd2");
      nextSettings.width = 1024;
      nextSettings.height = 1024;
      if (kind === "quality") {
        nextSettings.steps = 20;
        nextSettings.cfg = 5;
        nextSettings.sampler = pickSampler(["euler_a", "euler"]);
        nextSettings.scheduler = pickScheduler(["discrete", "karras"]);
        nextLoras = [];
      } else if (kind === "balanced") {
        const accel = dmd2 ?? lightning;
        const isDmd2 = !!dmd2 && accel === dmd2;
        nextSettings.steps = accel ? (isDmd2 ? 4 : 8) : 12;
        nextSettings.cfg = accel ? 1 : 5;
        nextSettings.sampler = pickSampler(
          isDmd2 ? ["lcm", "euler"] : ["euler", "euler_a"],
        );
        nextSettings.scheduler = pickScheduler(
          isDmd2 ? ["discrete", "sgm_uniform"] : ["sgm_uniform", "discrete"],
        );
        nextLoras = accel ? [{ path: accel, multiplier: 1 }] : [];
      } else {
        const accel = dmd2 ?? lightning;
        const isDmd2 = !!dmd2 && accel === dmd2;
        nextSettings.steps = accel ? (isDmd2 ? 4 : 8) : 4;
        nextSettings.cfg = accel ? 1 : 4;
        nextSettings.sampler = pickSampler(
          isDmd2 ? ["lcm", "euler"] : ["euler"],
        );
        nextSettings.scheduler = pickScheduler(
          isDmd2 ? ["discrete", "sgm_uniform"] : ["sgm_uniform", "discrete"],
        );
        nextLoras = accel ? [{ path: accel, multiplier: 1 }] : [];
      }
    }
    update({
      components: nextComp,
      loras: nextLoras,
      settings: nextSettings,
      decoderMode: useTae ? "tae" : "vae",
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
    update({ components: next, decoderMode: nextDecoder });
  }
  function editAdapter(i: number, patch: Partial<Adapter>) {
    update({ loras: loras.map((l, n) => (n === i ? { ...l, ...patch } : l)) });
  }
  const slotName = (id: string) => t("slot_" + id, { defaultValue: id });
  const required = (slot: Template["slots"][number]) =>
    slot.required ||
    (slot.id === "llm_vision" &&
      components.llm?.toLowerCase().endsWith(".gguf"));
  const missing = p.slots
    .filter(
      (slot) =>
        (required(slot) || components[slot.id]) &&
        !slot.choices.includes(components[slot.id]),
    )
    .map((slot) => components[slot.id] || slotName(slot.id));
  for (const group of p.requiredAny)
    if (!group.some((k) => components[k]))
      missing.push(group.map(slotName).join(" / "));
  const badLora = loras.find((l) => !p.loras.includes(l.path));
  const needLora = p.needsLora && !loras.length;
  const componentPanel = useRef<HTMLDetailsElement>(null);
  const needsAttention = missing.length > 0 || !!badLora || needLora;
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
          const { decoderMode: _unused, ...cleanDraft } = draft;
          submit({ ...cleanDraft, profile: p.id });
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
          onClick={() =>
            update({
              ...initial,
              prompt: draft.prompt,
              settings: {
                ...initial.settings,
                negative_prompt: p.negative ? s.negative_prompt : "",
              },
            })
          }
          title={t("resetHelp")}
        >
          <RotateCcw />
          {t("reset")}
        </button>
      </div>
      <div>
        <label htmlFor="model">{t("profile")}</label>
        <div className="modelField">
          <Art name={p.id} />
          <select
            className="profile"
            id="model"
            value={p.id}
            onChange={(e) => choose(e.target.value)}
          >
            {profiles.map((item) => (
              <option value={item.id} key={item.id}>
                {item.name}
                {item.id === "qwen"
                  ? " · GGUF"
                  : item.id === "dmd2" ||
                      item.id === "wai_dmd2" ||
                      item.id === "janku_dmd2"
                    ? " · " + t("experimental")
                    : " · SDXL"}
              </option>
            ))}
          </select>
          <ChevronDown />
        </div>
        {isExperimental && (
          <small className="warning">{t("dmdWarning")}</small>
        )}
      </div>
      {(p.id === "wai" || p.id === "janku" || p.id === "qwen") && (
        <div className="presetRow">
          <div className="heading">
            <small>{t("presets")}</small>
            <Hint text={t("presetNote")} />
          </div>
          <div className="presetButtons">
            {(["quality", "balanced", "speed"] as const).map((kind) => (
              <button
                key={kind}
                type="button"
                className="presetBtn"
                onClick={() => applyPreset(kind)}
              >
                {t("preset_" + kind)}
              </button>
            ))}
          </div>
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
            <option value="vae" disabled={!defaultVae}>
              {t("decoder_vae")}
            </option>
            <option value="tae" disabled={!defaultTae}>
              {t("decoder_tae")}
            </option>
          </select>
          {activeDecoder === "tae" && defaultTae && (
            <small className="warning">
              {t("decoderTaeNote")} ({components.tae ?? defaultTae})
            </small>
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
            <span>{loras.length ? loras.length + " LoRA" : ""}</span>
            <ChevronDown />
          </summary>
          <div className="expanded">
            {mode === "external" && (
              <div className="heading">
                <small>{p.recipe}</small>
                <button type="button" className="link" onClick={refresh}>
                  {t("recheck")}
                </button>
              </div>
            )}
            {p.slots.map((slot) => (
              <label key={slot.id}>
                {slotName(slot.id)}
                {required(slot) ? " *" : ""}
                <select
                  id={"slot-" + slot.id}
                  value={components[slot.id] ?? ""}
                  onChange={(e) => changeComponent(slot.id, e.target.value)}
                >
                  <option value="">
                    {!slot.choices.length
                      ? t("noneFound")
                      : required(slot)
                        ? t("choose")
                        : t("auto")}
                  </option>
                  {choices(slot.choices, components[slot.id] ?? "")}
                </select>
              </label>
            ))}
            {(p.needsLora || p.loras.length > 0 || loras.length > 0) && (
              <>
                <div className="heading">
                  <span>
                    LoRA{p.needsLora ? " *" : ""}
                    <Hint text={t("loraHelp")} />
                  </span>
                  {loras.length < Math.min(p.loras.length, 8) && (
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
                {loras.map((l, i) => (
                  <div className="adapter" key={i}>
                    <select
                      aria-label={"LoRA " + (i + 1)}
                      value={l.path}
                      onChange={(e) => editAdapter(i, { path: e.target.value })}
                    >
                      <option value="">{t("choose")}</option>
                      {choices(
                        p.loras.filter(
                          (v) =>
                            v === l.path ||
                            !loras.some((item) => item.path === v),
                        ),
                        l.path,
                      )}
                    </select>
                    <input
                      aria-label={t("weight") + " " + (i + 1)}
                      type="number"
                      required
                      min="-4"
                      max="4"
                      step=".01"
                      value={Number.isFinite(l.multiplier) ? l.multiplier : ""}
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
                ))}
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
                      checked={s.vae_tiling}
                      onChange={(e) =>
                        settings({ vae_tiling: e.target.checked })
                      }
                    />{" "}
                    VAE tiling
                  </label>
                  <small>{t("tilingHelp")}</small>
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
