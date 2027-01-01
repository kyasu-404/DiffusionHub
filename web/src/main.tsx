import { api } from "./api";
import { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { useTranslation } from "react-i18next";
import {
  Layers,
  FlaskConical,
  Server,
  Sun,
  Moon,
  Image as ImageIcon,
  Download,
  Maximize2,
  X,
  Sparkles,
  LoaderCircle,
  Gauge,
  Images,
  SlidersHorizontal,
  ListOrdered,
  Pause,
  Clock,
  ChevronDown,
} from "lucide-react";
import { Gallery } from "./Gallery";
import { Performance } from "./Performance";
import { ServerStatus } from "./ServerStatus";
import { Generation, type Template } from "./Generation";
import { Estimates, Queue, useQueue, type JobTimings } from "./Queue";
import { Art } from "./Art";
import {
  formatBuildLabel,
  formatCompactDurationMs,
  formatDurationMs,
  formatSeconds,
  formatStepsCount,
  normalizeProfileId,
} from "./format";
import "./i18n";
import "@fontsource-variable/manrope";
import "./style.css";

import { Gate, Account } from "./Owner";
import { Monitor } from "./Monitor";
import "./owner.css";

type Config = {
  latentProfiles?: Record<string, import("./Generation").LatentProfile>;
  mode: string;
  engineBuild?: string | null;
  templates: Template[];
  available: boolean;
  queueEnabled: boolean;
  cancel: boolean;
  problem: string | null;
};

type PageId = "generate" | "gallery" | "performance" | "server";

function parseHash(): PageId {
  if (location.hash === "#gallery") return "gallery";
  if (location.hash === "#performance") return "performance";
  if (location.hash === "#server") return "server";
  return "generate";
}

function App({ configured }: { configured: boolean }) {
  const { t, i18n } = useTranslation();
  const [dark, setDark] = useState(
    () => localStorage.getItem("theme") !== "light",
  );
  const [config, setConfig] = useState<Config>();
  const [offline, setOffline] = useState(false);
  const [selected, select] = useState("");
  const [draftRevision, setDraftRevision] = useState(0);
  const [failed, setFailed] = useState("");
  const [timingOpen, setTimingOpen] = useState(false);
  const queue = useQueue();
  const { job } = queue;
  const [galleryJob, setGalleryJob] = useState<string>();
  const [panel, setPanel] = useState("");
  const [page, setPage] = useState<PageId>(parseHash);
  const gallery = page === "gallery";
  const performance = page === "performance";
  const serverPage = page === "server";

  useEffect(() => {
    function navigate() {
      setPage(parseHash());
      window.scrollTo(0, 0);
    }
    window.addEventListener("hashchange", navigate);
    return () => window.removeEventListener("hashchange", navigate);
  }, []);

  const probing = useRef(false);
  const result = useRef<HTMLElement>(null);
  const viewer = useRef<HTMLDialogElement>(null);
  const hiddenAccelProfiles = new Set(["wai_dmd2", "janku_dmd2", "dmd2"]);
  const baseTemplates =
    config?.templates.filter((item) => !hiddenAccelProfiles.has(item.id)) ?? [];
  const visibleTemplates = baseTemplates.length
    ? baseTemplates
    : (config?.templates ?? []);
  const visibleIds = visibleTemplates.map((item) => item.id);
  const normalizedSelected = normalizeProfileId(selected, visibleIds);
  const profile =
    visibleTemplates.find((item) => item.id === normalizedSelected) ??
    config?.templates.find((item) => item.id === selected) ??
    visibleTemplates[0];
  const mode = config?.mode ?? "";
  const [tick, setTick] = useState(() => Date.now());

  async function connect() {
    if (probing.current) return;
    probing.current = true;
    try {
      const response = await api("/api/config", {
        signal: AbortSignal.timeout(35000),
      });
      if (!response.ok) throw Error();
      const current: Config = await response.json();
      setConfig(current);
      select(
        (prev) => prev || localStorage.getItem("model." + current.mode) || "",
      );
      setOffline(false);
    } catch {
      setOffline(true);
    } finally {
      probing.current = false;
    }
  }

  useEffect(() => {
    void connect();
    const timer = setInterval(connect, 15000);
    return () => clearInterval(timer);
  }, []);

  useEffect(() => {
    document.documentElement.dataset.theme = dark ? "dark" : "light";
    localStorage.setItem("theme", dark ? "dark" : "light");
  }, [dark]);

  function show() {
    if (window.matchMedia("(max-width: 850px)").matches) {
      result.current?.focus({ preventScroll: true });
      result.current?.scrollIntoView();
    }
  }

  const localDisabled =
    offline || !queue.state || queue.disconnected || queue.busy;
  const disabled = !config?.queueEnabled || localDisabled;
  const src = "/api/jobs/" + job?.id + "/image";
  const size = job?.size;
  const done =
    job?.status === "done" &&
    job.hasImage !== false &&
    !job.trashed &&
    failed !== job.id;
  const themeLabel = t(dark ? "light" : "dark");
  const active = job?.status === "running" || job?.status === "cancelling";

  useEffect(() => {
    if (!active) return;
    setTick(Date.now());
    const id = window.setInterval(() => setTick(Date.now()), 1000);
    return () => window.clearInterval(id);
  }, [active, job?.id]);

  const buildLabel = formatBuildLabel(config?.engineBuild);
  const engineOnline =
    !offline && !!config?.available && !queue.disconnected;
  const showBanner =
    mode === "mock" ||
    offline ||
    (!!config?.problem && !config.available) ||
    (!!config?.available && !config.cancel) ||
    (!!config && !["mock", "external", "managed"].includes(mode));

  const elapsedSec =
    active && job?.startedAt
      ? Math.max(0, Math.floor(tick / 1000 - job.startedAt))
      : null;


  const timingRows = (timings: JobTimings | null | undefined) => {
    if (!timings) return [];
    const lang = i18n.language;
    const fmtOrMissing = (val: number | null | undefined) =>
      typeof val === "number" && Number.isFinite(val)
        ? formatDurationMs(val, lang)
        : t("timingNotMeasured");
    const rows: { key: string; label: string; value: string; muted?: boolean }[] = [];
    if (timings.queue_wait_ms != null) {
      rows.push({
        key: "queue_wait",
        label: t("timingQueueWait"),
        value: formatDurationMs(timings.queue_wait_ms, lang),
      });
    }
    if (timings.execution_ms != null) {
      rows.push({
        key: "execution",
        label: t("timingExecution"),
        value: formatDurationMs(timings.execution_ms, lang),
      });
    }
    const execStages: [keyof JobTimings, string][] = [
      ["engine_queue_ms", "timingEngineQueue"],
      ["preparing_ms", "timingPreparing"],
      ["loading_ms", "timingLoading"],
      ["prompt_ms", "timingPrompt"],
      ["sampling_ms", "timingSampling"],
      ["decoding_ms", "timingDecoding"],
      ["saving_ms", "timingSaving"],
    ];
    for (const [field, labelKey] of execStages) {
      const val = timings[field] as number | null | undefined;
      if (val != null || timings.source !== "mock") {
        rows.push({
          key: String(field),
          label: t(labelKey),
          value: fmtOrMissing(val),
          muted: val == null,
        });
      }
    }
    if (typeof timings.unmeasured_ms === "number" && timings.unmeasured_ms > 50) {
      rows.push({
        key: "unmeasured",
        label: t("timingUnmeasured"),
        value: formatDurationMs(timings.unmeasured_ms, lang),
        muted: true,
      });
    }
    if (typeof timings.step_avg_ms === "number" && timings.step_avg_ms > 0) {
      rows.push({
        key: "step_avg",
        label: t("timingStepAvg"),
        value: formatDurationMs(timings.step_avg_ms, lang),
      });
    }
    return rows;
  };

  const activeCount = queue.active ? 1 : 0;
  const pendingTotal = activeCount + queue.waitingCount;
  const queuePaused = !!queue.state?.paused;
  const queueBadgeLabel = queue.active
    ? queue.active.progress >= 0
      ? `${pendingTotal} · ${queue.active.progress}%`
      : `${pendingTotal}`
    : `${pendingTotal}`;

  const resultSummary = (() => {
    if (!done || !job) return "";
    const parts = [
      (job.mode === "mock" ? "DEMO · " : "") + job.model,
      size ? `${size[0]}×${size[1]}` : null,
      job.steps != null ? formatStepsCount(job.steps, i18n.language) : null,
      job.durationMs != null
        ? formatCompactDurationMs(job.durationMs, i18n.language)
        : null,
    ].filter(Boolean);
    return parts.join(" · ");
  })();

  const navItems: { id: PageId; href: string; label: string; icon: React.ReactNode }[] = [
    {
      id: "generate",
      href: "#generate",
      label: t("generation"),
      icon: <SlidersHorizontal />,
    },
    {
      id: "gallery",
      href: "#gallery",
      label: t("gallery"),
      icon: <Images />,
    },
    {
      id: "performance",
      href: "#performance",
      label: t("performance"),
      icon: <Gauge />,
    },
    {
      id: "server",
      href: "#server",
      label: t("serverSection"),
      icon: <Server />,
    },
  ];

  return (
    <>
      <header
        onKeyDown={(e) => {
          if (e.key === "Escape") setPanel("");
        }}
      >
        <div className="wrap">
          <div className="brandGroup">
            <h1>
              <span>
                <Layers />
              </span>
              DiffusionHub
            </h1>
            <a
              href="#server"
              className="engineStatus"
              title={
                mode === "managed"
                  ? t("managedInfo")
                  : mode === "external"
                    ? t("externalInfo")
                    : t("mock")
              }
            >
              <i className={engineOnline ? "dot online" : "dot offline"} />
              <span className="engineMode">
                {mode === "mock"
                  ? "DEMO"
                  : mode === "external"
                    ? "sd-server · ext"
                    : mode === "managed"
                      ? "sd-server"
                      : t("loading")}
              </span>
              {buildLabel && (
                <span className="buildBadge" aria-label={t("engineBuild")}>
                  {buildLabel}
                </span>
              )}
            </a>
          </div>
          <nav className="primaryNav" aria-label={t("navigation")}>
            {navItems.map((item) => (
              <a
                key={item.id}
                className="link navLink"
                href={item.href}
                aria-label={item.label}
                aria-current={page === item.id ? "page" : undefined}
                onClick={queue.clearError}
              >
                {item.icon}
                <span className="navText">{item.label}</span>
              </a>
            ))}
          </nav>
          <div className="actions">
            <a
              href="#generate"
              className={
                queue.active
                  ? "queueIndicator active"
                  : queuePaused && pendingTotal > 0
                    ? "queueIndicator paused"
                    : "queueIndicator"
              }
              title={
                queue.active
                  ? t("queueIndicatorActive", {
                      active: activeCount,
                      queued: queue.waitingCount,
                    })
                  : queuePaused
                    ? t("paused")
                    : pendingTotal > 0
                      ? t("queueIndicatorWaiting", { count: pendingTotal })
                      : t("emptyQueue")
              }
              aria-label={t("queue") + ": " + pendingTotal}
              onClick={queue.clearError}
            >
              {queue.active ? (
                <LoaderCircle size={15} className="animate-spin" />
              ) : queuePaused ? (
                <Pause size={15} />
              ) : (
                <ListOrdered size={15} />
              )}
              <span>{queueBadgeLabel}</span>
            </a>
            <Monitor
              job={gallery ? galleryJob : job?.id}
              open={panel === "monitor"}
              expand={(open) => setPanel(open ? "monitor" : "")}
              online={!offline && !!config && !queue.disconnected}
            />
            <Account
              configured={configured}
              open={panel === "account"}
              toggle={(open) => setPanel(open ? "account" : "")}
            />
            <div className="langs">
              {["ru", "en"].map((l) => (
                <button
                  key={l}
                  type="button"
                  lang={l}
                  aria-pressed={i18n.language === l}
                  onClick={() => i18n.changeLanguage(l)}
                >
                  {l.toUpperCase()}
                </button>
              ))}
            </div>
            <button
              type="button"
              className="icon"
              aria-label={themeLabel}
              title={themeLabel}
              onClick={() => setDark(!dark)}
            >
              {dark ? <Sun /> : <Moon />}
            </button>
          </div>
        </div>
      </header>
      <main className="wrap" onPointerDown={() => setPanel("")}>
        {showBanner && (
          <div role="status" className="banner">
            {mode === "external" || mode === "managed" ? (
              <Server />
            ) : (
              <FlaskConical />
            )}
            <div>
              {mode === "mock" ? (
                <>
                  <b>{t("mock")}</b> {t("info")}
                </>
              ) : mode === "external" || mode === "managed" ? (
                <>
                  <b>sd-server</b>{" "}
                  {config?.available && !config.cancel && t("noCancel")}
                </>
              ) : config ? (
                t("unavailable", { mode })
              ) : (
                !offline && t("loading")
              )}
              {config?.problem && !config.available && (
                <span className="warning"> {t(config.problem)}</span>
              )}
              {offline && (
                <>
                  {" "}
                  {t("failed")}{" "}
                  <button type="button" className="link" onClick={connect}>
                    {t("retry")}
                  </button>
                </>
              )}
            </div>
          </div>
        )}
        {queue.disconnected && (
          <div role="alert" className="warning">
            {t("reconnecting")}
          </div>
        )}
        {serverPage ? (
          <ServerStatus />
        ) : performance ? (
          <Performance />
        ) : gallery ? (
          <Gallery
            decode={
              Object.keys(config?.latentProfiles ?? {}).length
                ? async (id) => {
                    if (await queue.send({ action: "decode", id }))
                      location.hash = "#generate";
                  }
                : undefined
            }
            onSelect={setGalleryJob}
            refreshSignal={queue.galleryTick}
            key={mode}
            mode={mode}
            profiles={config?.templates ?? []}
            busy={disabled}
            error={queue.error}
            apply={async (data, run) => {
              if (run) {
                if (!(await queue.send(data))) {
                  void connect();
                  return;
                }
              } else {
                queue.clearError();
                const { profile: rawProfile, ...draft } = data;
                const targetProfile = normalizeProfileId(
                  rawProfile,
                  visibleIds,
                );
                const decoderMode = draft.components.tae
                  ? "tae"
                  : draft.components.vae
                    ? "vae"
                    : "auto";
                localStorage.setItem(
                  "dh.draft.1." + mode + "." + targetProfile,
                  JSON.stringify({ ...draft, decoderMode }),
                );
                localStorage.setItem("model." + mode, targetProfile);
                select(targetProfile);
                setDraftRevision((v) => v + 1);
                void connect();
              }
              location.hash = "#generate";
            }}
          />
        ) : (
          <div className="panels">
            {config && profile ? (
              <Generation
                latent={config.latentProfiles?.[profile.recipe]}
                key={mode + "." + profile.id + "." + draftRevision}
                mode={mode}
                profile={profile}
                profiles={visibleTemplates}
                choose={(id) => {
                  queue.clearError();
                  select(id);
                  localStorage.setItem("model." + mode, id);
                }}
                refresh={() => {
                  queue.clearError();
                  void connect();
                }}
                lastSeed={job?.seed}
                error={queue.error}
                disabled={disabled || !config.available}
                submit={async (payload) => {
                  if (await queue.send(payload)) show();
                }}
              />
            ) : (
              <div className="card fallback">
                {config ? (
                  <button type="button" className="link" onClick={connect}>
                    {t("recheck")}
                  </button>
                ) : (
                  t("loading")
                )}
              </div>
            )}
            <section
              className="display"
              ref={result}
              tabIndex={-1}
              aria-label={t("result")}
            >
              <div className="card preview">
                <div className="heading">
                  <h2>
                    <ImageIcon />
                    {t("result")}
                  </h2>
                  <div className="actions">
                    {job && <small>{size?.join(" × ")} · PNG</small>}
                    {done && (
                      <button
                        type="button"
                        className="icon"
                        title={t("zoom")}
                        aria-label={t("zoom")}
                        onClick={() => viewer.current?.showModal()}
                      >
                        <Maximize2 />
                      </button>
                    )}
                  </div>
                </div>
                <div className="canvas" aria-live="polite">
                  {job && failed === job.id ? (
                    <p role="alert">{t("error")}</p>
                  ) : job && active ? (
                    <div className="progress">
                      <LoaderCircle className="animate-spin" />
                      <div className="progressHeader">
                        <strong>
                          {t(
                            job.status === "running" && job.stage
                              ? "phase_" + job.stage
                              : "state_" + job.status,
                          )}
                          {job.status === "running" &&
                            job.substage &&
                            ` (${t("substage_" + job.substage, { defaultValue: job.substage })})`}
                        </strong>
                        {job.progress >= 0 && (
                          <span className="progressPct">{job.progress}%</span>
                        )}
                      </div>
                      <div
                        className="progressTrack"
                        role="progressbar"
                        aria-valuemin={0}
                        aria-valuemax={100}
                        aria-valuenow={
                          job.progress >= 0 ? job.progress : undefined
                        }
                      >
                        <div
                          className={
                            job.progress < 0
                              ? "progressFill indeterminate"
                              : "progressFill"
                          }
                          style={
                            job.progress >= 0
                              ? {
                                  width: `${Math.min(100, Math.max(job.progress > 0 ? 3 : 0, job.progress))}%`,
                                }
                              : undefined
                          }
                        />
                      </div>
                      <div className="progressStats">
                        {job.pass != null && job.pass > 1 && (
                          <span className="progressChip">
                            {t("passLabel", { n: job.pass })}
                          </span>
                        )}
                        {job.step != null && job.totalSteps != null && (
                          <span className="progressChip">
                            {t("stepProgress", {
                              step: job.step,
                              total: job.totalSteps,
                            })}
                          </span>
                        )}
                        {job.step == null &&
                          job.detailCompleted != null &&
                          job.detailTotal != null &&
                          job.detailUnit === "tiles" && (
                            <span className="progressChip">
                              {t("tilesProgress", {
                                done: job.detailCompleted,
                                total: job.detailTotal,
                              })}
                            </span>
                          )}
                        {job.step == null &&
                          job.detailCompleted != null &&
                          job.detailTotal != null &&
                          job.detailUnit === "tensors" && (
                            <span className="progressChip">
                              {t("tensorsProgress", {
                                done: job.detailCompleted,
                                total: job.detailTotal,
                              })}
                            </span>
                          )}
                        {elapsedSec != null && (
                          <span>
                            {t("elapsedTime")}:{" "}
                            <b>{formatSeconds(elapsedSec, i18n.language)}</b>
                          </span>
                        )}
                        <Estimates job={job} />
                      </div>
                      <small>
                        {job.model} · Seed {job.seed}
                      </small>
                    </div>
                  ) : job && done ? (
                    <img
                      key={job.id}
                      src={src}
                      alt={t(job.mode === "mock" ? "alt" : "result")}
                      onError={() => setFailed(job.id)}
                    />
                  ) : (
                    <div>
                      <div className="art">
                        <div>
                          <Art name="empty" />
                        </div>
                        <Sparkles />
                      </div>
                      <h3>{t("empty")}</h3>
                      <p>{t("help")}</p>
                    </div>
                  )}
                </div>
                {done && job && (
                  <>
                    <div className="heading resultbar">
                      <div className="resultSummary">
                        <span className="resultMetaLine">{resultSummary}</span>
                        <small className="resultSeed">Seed {job.seed}</small>
                        {job.keep_latent &&
                          !!Object.keys(config?.latentProfiles ?? {})
                            .length && (
                            <button
                              type="button"
                              className="link"
                              disabled={disabled}
                              onClick={() =>
                                queue.send({ action: "decode", id: job.id })
                              }
                            >
                              {t("decodeFull")}
                            </button>
                          )}
                        {job.decode_from && (
                          <small>
                            <a href={`/api/jobs/${job.decode_from}/image`} target="_blank" rel="noreferrer">
                              {t("decodedFrom")} · {job.decode_from.slice(0, 8)}
                            </a>
                          </small>
                        )}
                        {job.timings && (
                          <button
                            type="button"
                            className="link timingToggle"
                            aria-expanded={timingOpen}
                            onClick={() => setTimingOpen((v) => !v)}
                          >
                            <Clock size={14} />
                            {t("timingBreakdown")}
                            <ChevronDown
                              size={14}
                              className={timingOpen ? "rotated" : ""}
                            />
                          </button>
                        )}
                      </div>
                      <a
                        href={src}
                        download={
                          (job.mode === "mock" ? "demo-" : "image-") +
                          job.seed +
                          ".png"
                        }
                        className="link"
                      >
                        <Download />
                        {t("save")}
                      </a>
                    </div>
                    {timingOpen && job.timings && (
                      <div
                        className="timingPanel"
                        role="region"
                        aria-label={t("timingBreakdown")}
                      >
                        <div className="timingGrid">
                          {timingRows(job.timings).map((row) => (
                            <div
                              key={row.key}
                              className={
                                row.muted ? "timingCell muted" : "timingCell"
                              }
                            >
                              <span>{row.label}</span>
                              <b>{row.value}</b>
                            </div>
                          ))}
                        </div>
                        <small className="timingSourceNote">
                          {t(
                            "timingSource_" + (job.timings.source ?? "polled"),
                          )}
                          {(job.timings.nested_loading_ms != null ||
                            job.timings.nested_preparing_ms != null) &&
                            " · " +
                              t("timingNestedNote", {
                                load:
                                  job.timings.nested_loading_ms != null
                                    ? formatDurationMs(
                                        job.timings.nested_loading_ms,
                                        i18n.language,
                                      )
                                    : "0",
                                prep:
                                  job.timings.nested_preparing_ms != null
                                    ? formatDurationMs(
                                        job.timings.nested_preparing_ms,
                                        i18n.language,
                                      )
                                    : "0",
                              })}
                        </small>
                      </div>
                    )}
                  </>
                )}
              </div>
              <div className="card">
                <Queue
                  queue={queue}
                  mode={mode}
                  cancel={!!config?.cancel}
                  disabled={disabled}
                  localDisabled={localDisabled}
                  show={show}
                />
              </div>
            </section>
          </div>
        )}
      </main>
      <dialog
        ref={viewer}
        aria-label={t("result")}
        onClick={(e) => {
          if (e.target === viewer.current) viewer.current.close();
        }}
      >
        <button
          type="button"
          className="icon"
          aria-label={t("close")}
          onClick={() => viewer.current?.close()}
        >
          <X />
        </button>
        {!gallery && done && (
          <div style={{ backgroundImage: "url(" + src + ")" }} />
        )}
      </dialog>
    </>
  );
}
createRoot(document.getElementById("root")!).render(
  <Gate>{(configured) => <App configured={configured} />}</Gate>,
);
