import { notify, copyText } from "./Toast";
import { api } from "./api";
import { Fragment, useEffect, useState, useRef } from "react";
import { useTranslation } from "react-i18next";
import PhotoSwipe from "photoswipe";
import "photoswipe/style.css";
import {
  Heart,
  Trash2,
  Undo2,
  ArrowLeftRight,
  Maximize2,
  Download,
  ChevronLeft,
  ChevronRight,
  ChevronDown,
  RefreshCw,
  Plus,
  X,
  Search,
  Images,
  Cpu,
} from "lucide-react";
import type { Submission, Template } from "./Generation";
import type { JobTimings } from "./Queue";
import {
  formatCompactDurationMs,
  formatComponentName,
  formatDurationMs,
  formatLoraName,
  formatStepsCount,
  normalizeProfileId,
} from "./format";
import "./gallery.css";

type Item = {
  series?: string;
  expires?: number | null;
  source_available?: boolean;
  keep_latent?: boolean;
  decode_from?: string;
  id: string;
  mode: string;
  created: string;
  model: string;
  model_version: string | null;
  engine_version: string | null;
  duration_ms: number | null;
  engine_ms: number | null;
  timings?: JobTimings | null;
  bytes: number;
  recipe: string | null;
  requested: Submission["settings"] | null;
  steps: number | null;
  size: [number, number];
  confirmed: Partial<Submission["settings"]> & {
    width: number;
    height: number;
    seed: number | null;
  };
  favorite: boolean;
  collections: number[];
  imported?: boolean;
  incomplete?: boolean;
} & Pick<Submission, "prompt" | "seed" | "profile" | "components" | "loras">;

type Page = {
  server_time: number;
  received: number;
  items: Item[];
  total: number;
  collections: { id: number; name: string }[];
};

const base = "/api/gallery/";
const url = (r: Item, kind = "png") => base + r.id + "/" + kind;
const seed = (r: Item) => r.confirmed.seed ?? r.seed;
const pageSize = 24;

type ThumbPreset = { id: "s" | "m" | "l" | "xl"; label: string; px: number };
const THUMB_PRESETS: ThumbPreset[] = [
  { id: "s", label: "S", px: 150 },
  { id: "m", label: "M", px: 205 },
  { id: "l", label: "L", px: 270 },
  { id: "xl", label: "XL", px: 340 },
];

function readThumbSize(): ThumbPreset["id"] {
  try {
    const v = localStorage.getItem("dh.gallery.thumbSize");
    if (v === "s" || v === "m" || v === "l" || v === "xl") return v;
  } catch {
    /* ignore */
  }
  return "m";
}

function Compare({ pair, close }: { pair: Item[]; close: () => void }) {
  const { t } = useTranslation();
  const [cut, set] = useState(50);
  return (
    <section className="card comparison">
      <div className="heading">
        <h2>
          <ArrowLeftRight />
          {t("compare")}
        </h2>
        <button
          type="button"
          className="icon"
          title={t("close")}
          onClick={close}
        >
          <X />
        </button>
      </div>
      <div className="split">
        {pair.map((r, i) => (
          <img
            key={r.id}
            src={url(r)}
            alt={r.prompt}
            style={i ? { clipPath: "inset(0 0 0 " + cut + "%)" } : undefined}
          />
        ))}
        <i style={{ left: cut + "%" }}>
          <ArrowLeftRight />
        </i>
        <input
          type="range"
          aria-label={t("compare")}
          value={cut}
          onChange={(e) => set(+e.target.value)}
        />
      </div>
      <div className="heading">
        {pair.map((r) => (
          <small key={r.id}>
            {r.model} · {seed(r)}
          </small>
        ))}
      </div>
    </section>
  );
}

type ActionProps = {
  mode: string;
  profiles: Template[];
  busy: boolean;
  decode?: (id: string) => void;
  apply: (data: Submission, run: boolean) => Promise<void>;
};

function ImageActions({
  r,
  mode,
  profiles,
  busy,
  decode,
  apply,
  result = false,
  hidden = [],
}: ActionProps & { r: Item; result?: boolean; hidden?: string[] }) {
  const { t } = useTranslation();

  const normalizedId = normalizeProfileId(r.profile);
  const p =
    mode === r.mode
      ? (profiles.find((x) => x.id === normalizedId) ??
        profiles.find((x) => x.id === r.profile))
      : undefined;
  if (!p) return <small className="warning">{t("wrongProfile")}</small>;
  const baseComponents =
    mode === "mock" && !Object.keys(r.components).length
      ? p.initial.components
      : r.components;
  const resolvedComponents = Object.fromEntries(
    Object.entries(baseComponents).filter(([id]) =>
      p.slots.some((slot) => slot.id === id),
    ),
  );
  const missing = Object.entries(resolvedComponents)
    .filter(([k, v]) => {
      const slot = p.slots.find((s) => s.id === k);
      const allowed = slot?.allChoices ?? slot?.choices ?? [];
      return !allowed.includes(v);
    })
    .map(([, v]) => v);
  const allLoras = p.allLoras ?? p.loras;
  for (const l of r.loras) if (!allLoras.includes(l.path)) missing.push(l.path);
  const remap =
    missing.length > 0 ||
    p.slots.some((s) => s.required && !resolvedComponents[s.id]) ||
    p.requiredAny.some(
      (group) => !group.some((id) => resolvedComponents[id]),
    ) ||
    (p.needsLora && !r.loras.length) ||
    (!!r.recipe && p.recipe !== r.recipe);
  const usesIncompat =
    Object.entries(resolvedComponents).some(([k, v]) => {
      const slot = p.slots.find((s) => s.id === k);
      return slot && !slot.choices.includes(v);
    }) || r.loras.some((l) => !p.loras.includes(l.path));
  const draft: Submission = {
    profile: p.id,
    prompt: r.prompt,
    seed: seed(r),
    count: 1,
    components: resolvedComponents,
    loras: r.loras,
    ...(usesIncompat ? { allow_incompatible: true } : {}),
    settings: r.requested ?? {
      ...p.initial.settings,
      width: r.size[0],
      height: r.size[1],
      steps: r.steps ?? p.initial.settings.steps,
    },
  };
  return (
    <>
      {r.imported && (
        <small className={r.incomplete ? "warning" : undefined}>
          {t(r.incomplete ? "importedIncomplete" : "importedRecord")}
        </small>
      )}
      {remap && (
        <small className="warning">
          {t("remap")} {missing.join(", ")}
        </small>
      )}
      {!r.requested && <small>{t("legacy")}</small>}
      {!hidden.includes("editSettings") && (
        <button
          type="button"
          className="primary"
          onClick={() => apply(draft, false)}
        >
          {remap
            ? t("mapFiles")
            : t(result ? "editSettings" : "restoreSettings")}
        </button>
      )}
      {!remap && r.requested && (
        <>
          {!hidden.includes("repeat") && (
            <button
              type="button"
              disabled={busy}
              onClick={() => apply(draft, true)}
            >
              {t(result ? "repeat" : "sameSeed")}
            </button>
          )}
          {!hidden.includes("variation") && (
            <button
              type="button"
              disabled={busy}
              onClick={() => apply({ ...draft, seed: null }, true)}
            >
              {t(result ? "variation" : "newSeed")}
            </button>
          )}
        </>
      )}
    </>
  );
}

function LatentInfo({
  r,
  page,
  decode,
  busy,
}: {
  r: Item;
  page: Page;
  decode?: ActionProps["decode"];
  busy: boolean;
}) {
  const { t, i18n } = useTranslation();
  const [now, tick] = useState(Date.now);
  const deadline = page.received + ((r.expires ?? 0) - page.server_time) * 1000;
  useEffect(() => {
    if (!r.expires) return;
    const timer = setTimeout(
      () => tick(Date.now()),
      Math.max(0, deadline - Date.now()) + 10,
    );
    return () => clearTimeout(timer);
  }, [deadline, r.expires]);
  if (!r.keep_latent && !r.decode_from) return null;
  const valid = !!r.expires && deadline > Math.max(now, Date.now());
  return (
    <div className="latentInfo">
      {r.decode_from && r.source_available && (
        <a href={url(r)} target="_blank" rel="noreferrer">
          <img src={url(r, "thumb")} alt="Full VAE" />
          Full VAE
        </a>
      )}
      {r.decode_from &&
        (r.source_available ? (
          <a
            href={base + r.decode_from + "/png"}
            target="_blank"
            rel="noreferrer"
          >
            <img src={base + r.decode_from + "/thumb"} alt={t("decodedFrom")} />
            {t("decodedFrom")}
          </a>
        ) : (
          <small>{t("missingImage")}</small>
        ))}
      <div>
        <small>
          {valid
            ? t("untilLatent", {
                date: new Date(r.expires! * 1000).toLocaleString(i18n.language),
              })
            : t("latentExpired")}
        </small>
        {valid && r.keep_latent && decode && (
          <button
            type="button"
            className="link"
            disabled={busy}
            onClick={() => decode(r.id)}
          >
            {t("decodeFull")}
          </button>
        )}
      </div>
    </div>
  );
}

function Copies({ r }: { r: Item }) {
  const { t } = useTranslation();
  return (
    <>
      <button type="button" onClick={() => copyText(r.prompt)}>
        {t("copyPrompt")}
      </button>
      <button type="button" onClick={() => copyText(String(seed(r)), true)}>
        {t("copySeed")}
      </button>
    </>
  );
}

export function ResultActions({
  zoom,
  id,
  revision,
  ...props
}: ActionProps & { id: string; revision: number; zoom: () => void }) {
  const { t } = useTranslation();
  const [page, set] = useState<Page>();
  const [refresh, bump] = useState(0);
  useEffect(() => {
    if (!props.mode) return;
    const controller = new AbortController();
    api(
      base.slice(0, -1) +
        "?" +
        new URLSearchParams({ mode: props.mode, image: id }),
      { signal: controller.signal },
    )
      .then(async (res) => {
        if (!res.ok) throw Error();
        const data = await res.json();
        if (!controller.signal.aborted) set({ ...data, received: Date.now() });
      })
      .catch(() => {
        if (!controller.signal.aborted) notify(t("failed"), true);
      });
    return () => controller.abort();
  }, [id, props.mode, revision, refresh, t]);
  const r = page?.items[0];
  useEffect(() => {
    if (!r?.expires) return;
    const id = setInterval(() => bump((n) => n + 1), 30000);
    return () => clearInterval(id);
  }, [r?.expires]);
  if (!page || !r || r.id !== id) return null;
  return (
    <>
      <LatentInfo r={r} page={page} busy={props.busy} decode={props.decode} />
      <div className="galleryButtons resultTools">
        <button type="button" title={t("zoom")} onClick={zoom}>
          <Maximize2 />
          {t("zoom")}
        </button>
        <button
          type="button"
          aria-pressed={r.favorite}
          title={t("favorites")}
          onClick={async () => {
            try {
              const res = await api(base + r.id, {
                method: "PATCH",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ favorite: !r.favorite }),
              });
              if (!res.ok) throw Error();
              bump((n) => n + 1);
              notify(t("updatedToast"));
            } catch {
              notify(t("commandError"), true);
            }
          }}
        >
          <Heart fill={r.favorite ? "currentColor" : "none"} />
          {t("favorites")}
        </button>
        <Copies r={r} />
        <ImageActions {...props} r={r} result />
      </div>
    </>
  );
}

export function Gallery({
  decode,
  onSelect,
  refreshSignal = 0,
  mode,
  profiles,
  apply,
  busy,
  error,
}: {
  mode: string;
  onSelect: (id?: string) => void;
  refreshSignal?: number;
  profiles: Template[];
  decode?: (id: string) => void;
  apply: (data: Submission, run: boolean) => Promise<void>;
  busy: boolean;
  error: string;
}) {
  const { t, i18n } = useTranslation();
  const [scope, setScope] = useState(
    mode === "mock" ? "mock" : mode === "managed" ? "managed" : "external",
  );
  const [filters, setFilters] = useState({
    q: "",
    profile: "",
    collection: "",
    view: "all",
    sort: "date",
    ascending: false,
    series: false,
  });
  const [page, setPage] = useState(1);
  const [revision, reload] = useState(0);
  const [result, set] = useState<Page>();
  const [selected, select] = useState("");
  const [pair, pick] = useState<Item[]>([]);
  const [problem, setProblem] = useState("");
  function fail(code: string) {
    setProblem(code);
    if (code) notify(t(code), true);
  }
  const [checked, check] = useState<string[]>([]);
  const [working, work] = useState(false);
  const defaults = {
    pinInfo: true,
    compactInfo: false,
    showTech: true,
    width: 370,
    hidden: [] as string[],
  };
  const [prefs, configure] = useState<typeof defaults>(() => {
    try {
      return {
        ...defaults,
        ...JSON.parse(localStorage.getItem("dh.info") || "{}"),
      };
    } catch {
      return defaults;
    }
  });
  useEffect(() => {
    localStorage.setItem("dh.info", JSON.stringify(prefs));
  }, [prefs]);
  async function bulk(ids: string[], action: "archive" | "move" | "restore") {
    if (ids.length > 100) {
      fail("archiveLimit");
      return;
    }
    work(true);
    try {
      const res = await api(
        base +
          (action === "archive"
            ? "archive"
            : "move?trash=" + (action === "move")),
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ ids }),
        },
      );
      if (!res.ok) {
        fail(
          res.status === 404
            ? "missingImage"
            : res.status === 409
              ? "conflict"
              : res.status === 413
                ? "archiveLimit"
                : "commandError",
        );
        return;
      }
      if (action === "archive") {
        const link = document.createElement("a");
        link.href = URL.createObjectURL(await res.blob());
        link.download = "DiffusionHub.zip";
        link.click();
        setTimeout(() => URL.revokeObjectURL(link.href), 30000);
      } else {
        check([]);
        pick([]);
        reload((v) => v + 1);
        if (action === "move")
          notify(
            t("movedToast"),
            false,
            t("cancel"),
            () => void bulk(ids, "restore"),
          );
        else notify(t("restoredToast"));
      }
      fail("");
    } catch {
      fail("commandError");
    } finally {
      work(false);
    }
  }
  const [name, rename] = useState("");
  const [thumbSize, setThumbSize] = useState<ThumbPreset["id"]>(readThumbSize);
  const detail = useRef<HTMLElement>(null);
  const top = useRef<HTMLDivElement>(null);
  const lightbox = useRef<PhotoSwipe | null>(null);
  useEffect(() => () => lightbox.current?.destroy(), []);

  function changeThumbSize(id: ThumbPreset["id"]) {
    setThumbSize(id);
    try {
      localStorage.setItem("dh.gallery.thumbSize", id);
    } catch {
      /* ignore */
    }
  }

  const thumbPx = THUMB_PRESETS.find((p) => p.id === thumbSize)?.px ?? 205;

  const trash = filters.view === "trash";
  function change(patch: Partial<typeof filters>) {
    check([]);
    if (patch.view) set(undefined);
    setPage(1);
    setFilters({ ...filters, ...patch });
    select("");
  }

  function query() {
    const params = new URLSearchParams({
      mode: scope,
      sort: filters.sort,
      series: String(filters.series),
      ascending: String(filters.ascending),
      q: filters.q,
      profile: filters.profile,
      favorite: String(filters.view === "favorites"),
      trash: String(trash),
      page: String(page),
      limit: String(pageSize),
    });
    if (filters.collection) params.set("collection", filters.collection);
    return params;
  }
  useEffect(() => {
    const controller = new AbortController();
    const params = query();
    const timer = setTimeout(async () => {
      try {
        const res = await api(base.slice(0, -1) + "?" + params, {
          signal: controller.signal,
        });
        if (!res.ok) throw Error();
        const data: Page = await res.json();
        if (controller.signal.aborted) return;
        if (page > 1 && !data.items.length) {
          setPage(page - 1);
          return;
        }
        set({ ...data, received: Date.now() });
        fail("");
      } catch {
        if (!controller.signal.aborted) fail("failed");
      }
    }, 120);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [scope, filters, page, revision, refreshSignal, trash]);

  async function edit(item: Item, patch: Record<string, unknown>) {
    if ("trash" in patch)
      return bulk([item.id], patch.trash ? "move" : "restore");
    try {
      const res = await api(base + item.id, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(patch),
      });
      if (!res.ok) throw Error();
      notify(t("updatedToast"));
      reload((v) => v + 1);
    } catch {
      fail("commandError");
    }
  }

  async function deleteForever(item: Item) {
    if (!window.confirm(t("confirmDeleteForever"))) return;
    try {
      const res = await api(base + item.id, { method: "DELETE" });
      if (res.status === 409) {
        fail("notInTrash");
        reload((v) => v + 1);
        return;
      }
      if (res.status === 503) {
        fail("purgeIncomplete");
        reload((v) => v + 1);
        return;
      }
      if (res.status === 404) {
        fail("missingImage");
        return;
      }
      if (!res.ok) throw Error();
      pick([]);
      if (selected === item.id) select("");
      check([]);
      notify(t("deletedToast"));
      fail("");
      reload((v) => v + 1);
    } catch {
      fail("commandError");
    }
  }

  async function emptyTrash() {
    if (!window.confirm(t("confirmEmptyTrash"))) return;
    try {
      const res = await api(base + "trash?mode=" + encodeURIComponent(scope), {
        method: "DELETE",
      });
      if (res.status === 503) {
        fail("purgeIncomplete");
        reload((v) => v + 1);
        return;
      }
      if (res.status === 404) {
        fail("missingImage");
        return;
      }
      if (!res.ok) throw Error();
      pick([]);
      select("");
      check([]);
      notify(t("deletedToast"));
      fail("");
      reload((v) => v + 1);
    } catch {
      fail("commandError");
    }
  }

  async function zoom(item: Item) {
    try {
      const params = query();
      params.set("slides", "true");
      const res = await api(base.slice(0, -1) + "?" + params);
      if (!res.ok) throw Error();
      const slides: { id: string; width: number; height: number }[] =
        await res.json();
      const index = slides.findIndex((s) => s.id === item.id);
      if (index < 0) {
        fail("missingImage");
        return;
      }
      if (!top.current || lightbox.current) return;
      const viewer = new PhotoSwipe({
        dataSource: slides.map((s) => ({ ...s, src: base + s.id + "/png" })),
        index,
        arrowKeys: true,
        arrowPrevTitle: t("previous"),
        arrowNextTitle: t("next"),
        zoom: true,
        showHideAnimationType: "none",
        closeTitle: t("close"),
        zoomTitle: t("zoom"),
        errorMsg: t("invalidImage"),
        secondaryZoomLevel: (level) => Math.min(3, level.initial * 2.5),
        maxZoomLevel: 5,
      });
      lightbox.current = viewer;
      viewer.on("destroy", () => {
        lightbox.current = null;
        const slide = slides[viewer.currIndex];
        if (slide) {
          select(slide.id);
          setPage(Math.floor(viewer.currIndex / pageSize) + 1);
        }
      });
      viewer.init();
    } catch {
      fail("failed");
    }
  }

  const items = result?.items ?? [];
  const hasCached = items.some((r) => r.expires);
  useEffect(() => {
    if (!hasCached) return;
    const id = setInterval(() => reload((v) => v + 1), 30000);
    return () => clearInterval(id);
  }, [hasCached]);
  const current = items.find((r) => r.id === selected) ?? items[0];
  useEffect(() => onSelect(current?.id), [current?.id, onSelect]);
  const groups = result?.collections ?? [];

  function compare(r: Item) {
    const next = pair.some((x) => x.id === r.id)
      ? pair.filter((x) => x.id !== r.id)
      : [...pair.slice(-1), r];
    pick(next);
    if (next.length === 2)
      requestAnimationFrame(() =>
        document.querySelector(".comparison")?.scrollIntoView(),
      );
  }

  const modelFilterOptions = (() => {
    const baseModels: Record<string, string> = {
      qwen: "Qwen-Image 2.1",
      wai: "WAI Illustrious v8",
      janku: "Janku v5",
      zimage: "Z-Image Turbo v2",
      dmd2: "SDXL · DMD2",
    };
    for (const p of profiles) {
      if (!(p.id in baseModels) && !["wai_dmd2", "janku_dmd2"].includes(p.id)) {
        baseModels[p.id] = p.name;
      }
    }
    return Object.entries(baseModels);
  })();

  function details(r: Item) {
    const s = r.requested,
      a = r.confirmed;
    const values = (o: Partial<Submission["settings"]>) =>
      [
        o.width + " × " + o.height,
        o.steps != null ? t("steps") + " " + o.steps : null,
        o.cfg != null ? "CFG " + o.cfg : null,
        o.sampler,
        o.scheduler,
        o.clip_skip != null ? "CLIP " + o.clip_skip : null,
        o.flow_shift != null ? "Flow " + o.flow_shift : null,
        o.vae_tiling ? "VAE tiling" : null,
      ]
        .filter(Boolean)
        .join(" · ");

    const quickSteps = a.steps ?? s?.steps ?? r.steps;
    const quickDur =
      r.duration_ms != null
        ? formatCompactDurationMs(r.duration_ms, i18n.language)
        : "";
    const quickSummary = [
      `${a.width}×${a.height}`,
      quickSteps != null ? formatStepsCount(quickSteps, i18n.language) : null,
      quickDur || null,
      `Seed ${seed(r)}`,
    ]
      .filter(Boolean)
      .join(" · ");

    const compEntries = Object.entries(r.components);
    const techSummaryMeta = [
      compEntries.length
        ? `${compEntries.length} ${t("componentsShort")}`
        : null,
      r.loras.length ? `${r.loras.length} LoRA` : null,
    ]
      .filter(Boolean)
      .join(" · ");

    return (
      <aside
        className={
          "card info" +
          (prefs.pinInfo ? "" : " loose") +
          (prefs.compactInfo ? " compact" : "")
        }
        key={r.id}
        ref={detail}
      >
        <button
          type="button"
          className="link backToGrid"
          onClick={() =>
            document
              .querySelector<HTMLButtonElement>(".selected .tile")
              ?.focus()
          }
        >
          <ChevronLeft />
          {t("gallery")}
        </button>
        <div className="heading">
          <h2>{r.model}</h2>
          <div className="infoHeaderBtns">
            <button
              type="button"
              className="icon"
              title={t(trash ? "untrash" : "toTrash")}
              onClick={() => edit(r, { trash: !trash })}
            >
              {trash ? <Undo2 /> : <Trash2 />}
            </button>
          </div>
        </div>
        <small>
          {new Date(r.created).toLocaleString(i18n.language)} ·{" "}
          {Math.ceil(r.bytes / 1024)} KiB
        </small>
        <details className="panelConfig">
          <summary>{t("panelSettings")}</summary>
          {(["pinInfo", "compactInfo", "showTech"] as const).map((k) => (
            <label key={k}>
              <input
                type="checkbox"
                checked={prefs[k]}
                onChange={() => configure({ ...prefs, [k]: !prefs[k] })}
              />
              {t(k)}
            </label>
          ))}
          <label className="panelWidth">
            {t("panelWidth")} · {prefs.width} px
            <input
              type="range"
              min={300}
              max={540}
              step={10}
              value={prefs.width}
              onChange={(e) =>
                configure({ ...prefs, width: Number(e.target.value) })
              }
            />
          </label>
          {[
            "editSettings",
            "repeat",
            "variation",
            "copyPrompt",
            "JSON",
            "clean",
          ].map((k) => (
            <label key={k}>
              <input
                type="checkbox"
                checked={!prefs.hidden.includes(k)}
                onChange={(e) =>
                  configure({
                    ...prefs,
                    hidden: e.target.checked
                      ? prefs.hidden.filter((x) => x !== k)
                      : [...prefs.hidden, k],
                  })
                }
              />
              {k === "copyPrompt" ? t(k) + " / seed" : t(k)}
            </label>
          ))}
        </details>
        <div className="infoQuickMeta">{quickSummary}</div>
        <p>{r.prompt}</p>
        {s?.negative_prompt && (
          <p>
            <b>{t("negative")}</b> {s.negative_prompt}
          </p>
        )}

        {result && !trash && (
          <LatentInfo r={r} page={result} busy={busy} decode={decode} />
        )}
        {prefs.showTech && (
          <details className="techDetails">
            <summary>
              <Cpu size={15} />
              {t("techDetails")}
              <span>{techSummaryMeta}</span>
              <ChevronDown />
            </summary>
            <div className="facts">
              <b>{t("requested")}</b>
              <p>
                Seed {r.seed} ·{" "}
                {values(
                  s ?? {
                    width: r.size[0],
                    height: r.size[1],
                    steps: r.steps ?? undefined,
                  },
                )}
              </p>
              <small>{[r.model, r.recipe].filter(Boolean).join(" · ")}</small>
              {compEntries.map(([k, v]) => (
                <small key={k} title={v}>
                  {t("slot_" + k, { defaultValue: k })} ·{" "}
                  {formatComponentName(v)}
                </small>
              ))}
              {r.loras.map((l) => (
                <small key={l.path} title={l.path}>
                  LoRA · {formatLoraName(l.path)} × {l.multiplier}
                </small>
              ))}
              <b>{t("confirmed")}</b>
              <p>
                {a.seed != null ? "Seed " + a.seed + " · " : ""}
                {values(a)}
              </p>
              <small>
                {t("duration")} {formatDurationMs(r.duration_ms, i18n.language)}
                {r.engine_ms != null &&
                  " · " +
                    t("engineTime") +
                    " " +
                    formatDurationMs(r.engine_ms, i18n.language)}
                {r.timings?.queue_wait_ms != null &&
                  " · " +
                    t("timingQueueWait") +
                    " " +
                    formatDurationMs(r.timings.queue_wait_ms, i18n.language)}
              </small>
              {r.timings && (
                <div className="galleryTimings">
                  {(
                    [
                      ["preparing_ms", "timingPreparing"],
                      ["loading_ms", "timingLoading"],
                      ["prompt_ms", "timingPrompt"],
                      ["sampling_ms", "timingSampling"],
                      ["decoding_ms", "timingDecoding"],
                      ["saving_ms", "timingSaving"],
                      ["unmeasured_ms", "timingUnmeasured"],
                    ] as const
                  )
                    .filter(
                      ([k]) =>
                        k !== "unmeasured_ms" ||
                        (typeof r.timings?.[k] === "number" &&
                          (r.timings[k] as number) > 50),
                    )
                    .map(([k, lbl]) => {
                      const val = r.timings?.[k];
                      if (val == null && r.timings?.source === "mock")
                        return null;
                      return (
                        <small
                          key={k}
                          className={val == null ? "muted" : undefined}
                        >
                          {t(lbl)}:{" "}
                          {typeof val === "number"
                            ? formatDurationMs(val, i18n.language)
                            : t("timingNotMeasured")}
                        </small>
                      );
                    })}
                </div>
              )}
              <small>
                {t("version")} · {r.engine_version ?? t("unknownVersion")}
              </small>
            </div>
          </details>
        )}

        <div className="galleryButtons">
          <button type="button" onClick={() => zoom(r)}>
            <Maximize2 />
            {t("zoom")}
          </button>
          <a href={url(r)} download={r.id + ".png"}>
            <Download />
            PNG
          </a>
          {!prefs.hidden.includes("copyPrompt") && <Copies r={r} />}
          {!prefs.hidden.includes("JSON") && (
            <a href={url(r, "json")} download={r.id + ".json"}>
              JSON
            </a>
          )}
          {!prefs.hidden.includes("clean") && (
            <a href={url(r, "clean")} download={r.id + "-clean.png"}>
              {t("clean")}
            </a>
          )}
        </div>
        {trash ? (
          <div className="galleryButtons">
            <button type="button" onClick={() => edit(r, { trash: false })}>
              <Undo2 size={15} />
              {t("untrash")}
            </button>
            <button
              type="button"
              className="dangerBtn"
              onClick={() => void deleteForever(r)}
            >
              <Trash2 size={15} />
              {t("deleteForever")}
            </button>
          </div>
        ) : (
          <>
            <div className="galleryButtons">
              <ImageActions
                r={r}
                {...{ mode, profiles, busy, apply, decode }}
                hidden={prefs.hidden}
              />
            </div>
            <label htmlFor="collectionName">{t("collections")}</label>
            <div className="galleryButtons">
              {groups
                .filter((g) => r.collections.includes(g.id))
                .map((g) => (
                  <button
                    type="button"
                    key={g.id}
                    onClick={() => edit(r, { remove: g.id })}
                  >
                    {g.name}
                    <X />
                  </button>
                ))}
            </div>
            <form
              className="addGroup"
              onSubmit={(e) => {
                e.preventDefault();
                if (name.trim()) {
                  void edit(r, { collection: name.trim() });
                  rename("");
                }
              }}
            >
              <input
                id="collectionName"
                list="groups"
                placeholder={t("groupName")}
                maxLength={64}
                value={name}
                onChange={(e) => rename(e.target.value)}
              />
              <datalist id="groups">
                {groups.map((g) => (
                  <option key={g.id} value={g.name} />
                ))}
              </datalist>
              <button title={t("add")} disabled={!name.trim()}>
                <Plus />
              </button>
            </form>
          </>
        )}
      </aside>
    );
  }

  return (
    <div className="library" ref={top}>
      <div className="heading galleryToolbar">
        <h2>
          <Images />
          {t("gallery")} · {result?.total ?? "…"}
        </h2>
        <div className="galleryControls">
          {trash && (
            <button
              type="button"
              className="dangerLink"
              onClick={() => void emptyTrash()}
            >
              <Trash2 size={15} />
              {t("emptyTrash")}
            </button>
          )}
          <div
            className="thumbSizeGroup"
            role="group"
            aria-label={t("thumbSize")}
            title={t("thumbSize")}
          >
            {THUMB_PRESETS.map((preset) => (
              <button
                key={preset.id}
                type="button"
                aria-pressed={thumbSize === preset.id}
                onClick={() => changeThumbSize(preset.id)}
              >
                {preset.label}
              </button>
            ))}
          </div>
          <button
            type="button"
            className="icon"
            onClick={() => reload((v) => v + 1)}
            title={t("recheckGallery")}
          >
            <RefreshCw />
          </button>
        </div>
      </div>
      <div className="filters">
        <label>
          <Search />
          <input
            type="search"
            maxLength={200}
            aria-label={t("search")}
            placeholder={t("search")}
            value={filters.q}
            onChange={(e) => change({ q: e.target.value })}
          />
        </label>
        <select
          aria-label={t("source")}
          value={scope}
          onChange={(e) => {
            setScope(e.target.value);
            set(undefined);
            change({ profile: "", collection: "" });
            pick([]);
          }}
        >
          <option value="external">sd-server (external)</option>
          <option value="managed">sd-server (managed)</option>
          <option value="mock">DEMO</option>
        </select>
        <select
          aria-label={t("filter")}
          value={filters.view}
          onChange={(e) => {
            change({ view: e.target.value });
            pick([]);
          }}
        >
          {["all", "favorites", "trash"].map((v) => (
            <option key={v} value={v}>
              {t(v)}
            </option>
          ))}
        </select>
        <select
          aria-label={t("profile")}
          value={filters.profile}
          onChange={(e) => change({ profile: e.target.value })}
        >
          <option value="">{t("allModels")}</option>
          {modelFilterOptions.map(([k, v]) => (
            <option key={k} value={k}>
              {v}
            </option>
          ))}
        </select>
        <select
          aria-label={t("collections")}
          value={filters.collection}
          onChange={(e) => change({ collection: e.target.value })}
        >
          <option value="">{t("collections")}</option>
          {groups.map((g) => (
            <option value={g.id} key={g.id}>
              {g.name}
            </option>
          ))}
        </select>
      </div>
      <div className="galleryButtons batchTools">
        <select
          aria-label={t("sortBy")}
          value={filters.sort}
          onChange={(e) => change({ sort: e.target.value })}
        >
          <option value="date">{t("byDate")}</option>
          <option value="bytes">{t("byBytes")}</option>
          <option value="duration">{t("byDuration")}</option>
        </select>
        <button
          title={t("sortDirection")}
          onClick={() => change({ ascending: !filters.ascending })}
        >
          {filters.ascending ? "↑" : "↓"}
        </button>
        <button
          aria-pressed={filters.series}
          onClick={() => change({ series: !filters.series })}
        >
          {t("groupSeries")}
        </button>
        <button
          disabled={!items.length}
          onClick={() =>
            check([...new Set([...checked, ...items.map((r) => r.id)])])
          }
        >
          {t("selectPage")}
        </button>
        {!!checked.length && (
          <>
            <button onClick={() => check([])}>
              {t("clearSelection")} · {checked.length}
            </button>
            <button disabled={working} onClick={() => bulk(checked, "archive")}>
              <Download /> ZIP
            </button>
            <button
              disabled={working}
              onClick={() => bulk(checked, trash ? "restore" : "move")}
            >
              {t(trash ? "untrash" : "toTrash")}
            </button>
          </>
        )}
      </div>
      {(problem || error) && (
        <p role="alert" className="warning">
          {t(problem || error, { n: "—", max: "—" })}
        </p>
      )}
      {pair.length === 2 ? (
        <Compare pair={pair} close={() => pick([])} />
      ) : (
        pair.length === 1 && (
          <button type="button" className="link" onClick={() => pick([])}>
            {t("selectSecond")}
            <X />
          </button>
        )
      )}
      {result && !items.length && <p className="card">{t("noResults")}</p>}
      {current && (
        <div
          className="browse"
          style={{ ["--info-width" as string]: prefs.width + "px" }}
        >
          <section>
            <div
              className="tiles"
              style={{ ["--thumb-size" as string]: `${thumbPx}px` }}
            >
              {items.map((r, i) => (
                <Fragment key={r.id}>
                  {filters.series &&
                    (!i || items[i - 1].series !== r.series) && (
                      <strong className="batchTitle">
                        {t("batchLabel")} ·{" "}
                        {new Date(r.created).toLocaleString(i18n.language)} ·{" "}
                        {r.model}
                      </strong>
                    )}
                  <article
                    key={r.id}
                    className={current.id === r.id ? "selected" : ""}
                  >
                    <input
                      className="markImage"
                      type="checkbox"
                      aria-label={t("selectImage") + " " + (i + 1)}
                      checked={checked.includes(r.id)}
                      onChange={(e) =>
                        check(
                          e.target.checked
                            ? [...checked, r.id]
                            : checked.filter((id) => id !== r.id),
                        )
                      }
                    />
                    <button
                      type="button"
                      className="tile"
                      onClick={() => {
                        select(r.id);
                        rename("");
                        if (matchMedia("(max-width: 850px)").matches)
                          requestAnimationFrame(() =>
                            detail.current?.scrollIntoView(),
                          );
                      }}
                    >
                      <img
                        src={url(r, "thumb")}
                        loading="lazy"
                        alt={r.prompt}
                        onError={(e) => {
                          e.currentTarget.alt = t("invalidImage");
                        }}
                      />
                      <strong>{r.model}</strong>
                      <small>Seed {seed(r)}</small>
                    </button>
                    <button
                      type="button"
                      className="heart"
                      title={t("favorites")}
                      aria-pressed={r.favorite}
                      onClick={() => edit(r, { favorite: !r.favorite })}
                    >
                      <Heart />
                    </button>
                    <button
                      type="button"
                      className="enlarge"
                      title={t("zoom")}
                      onClick={() => zoom(r)}
                    >
                      <Maximize2 />
                    </button>
                    <button
                      type="button"
                      className="choosePair"
                      title={t("compare")}
                      aria-pressed={pair.some((x) => x.id === r.id)}
                      onClick={() => compare(r)}
                    >
                      <ArrowLeftRight />
                    </button>
                  </article>
                </Fragment>
              ))}
            </div>
            <div className="pages">
              <button
                type="button"
                className="icon"
                title={t("previous")}
                disabled={page === 1}
                onClick={() => {
                  setPage(page - 1);
                  top.current?.scrollIntoView();
                }}
              >
                <ChevronLeft />
              </button>
              {page} / {Math.ceil((result?.total ?? 0) / pageSize)}
              <button
                type="button"
                className="icon"
                title={t("next")}
                disabled={page * pageSize >= (result?.total ?? 0)}
                onClick={() => {
                  setPage(page + 1);
                  top.current?.scrollIntoView();
                }}
              >
                <ChevronRight />
              </button>
            </div>
          </section>
          {details(current)}
        </div>
      )}
    </div>
  );
}
