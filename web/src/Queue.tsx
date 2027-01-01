import { notify } from "./Toast";
import i18n from "i18next";
import { api, lock } from "./api";
import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import {
  ArrowUp,
  ArrowDown,
  Pause,
  Play,
  ListOrdered,
  RotateCcw,
  Trash2,
  X,
} from "lucide-react";

import type { Submission } from "./Generation";
import { formatCompactDurationMs, formatSeconds } from "./format";

export type JobTimings = {
  source?: "engine" | "polled" | "mock";
  queue_wait_ms?: number | null;
  execution_ms?: number | null;
  total_ms?: number | null;
  engine_queue_ms?: number | null;
  preparing_ms?: number | null;
  loading_ms?: number | null;
  prompt_ms?: number | null;
  sampling_ms?: number | null;
  decoding_ms?: number | null;
  saving_ms?: number | null;
  unmeasured_ms?: number | null;
  nested_loading_ms?: number | null;
  nested_preparing_ms?: number | null;
  steps_completed?: number | null;
  steps_total?: number | null;
  passes?: number | null;
  step_avg_ms?: number | null;
};

export type Job = {
  size: [number, number];
  id: string;
  status:
    | "running"
    | "queued"
    | "done"
    | "failed"
    | "cancelled"
    | "cancelling"
    | "review";
  seed: number;
  progress: number;
  model: string;
  prompt: string;
  error: string | null;
  stage: string | null;
  can_cancel: number;
  mode: string;
  steps?: number | null;
  durationMs?: number | null;
  timings?: JobTimings | null;
  trashed?: boolean;
  hasImage?: boolean;
  keep_latent?: boolean;
  decode_from?: string;
  step?: number;
  totalSteps?: number;
  startedAt?: number;
  stageStartedAt?: number;
  etaSec?: number;
  stageEndsAt?: number;
  readyAt?: number;
  queueWaitSec?: number;
  serverTime?: number;
  substage?: string | null;
  pass?: number;
  detailCompleted?: number;
  detailTotal?: number;
  detailUnit?: string;
};
type State = {
  paused: boolean;
  revision?: number;
  galleryRevision?: number;
  jobs: Job[];
};
type Command =
  | {
      action:
        | "pause"
        | "resume"
        | "cancel"
        | "retry"
        | "decode"
        | "up"
        | "down"
        | "remove"
        | "clear_history";
      id?: string;
    }
  | Submission;

function isJobViewable(j: Job): boolean {
  if (j.status === "running" || j.status === "cancelling") return true;
  return j.status === "done" && j.hasImage !== false && !j.trashed;
}

export function useQueue() {
  const [state, setState] = useState<State>();
  const [disconnected, setDisconnected] = useState(false);
  const [selected, select] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [galleryTick, setGalleryTick] = useState(0);
  const pending = useRef(false);
  const tracked = useRef(new Map<string, string>());
  const initialized = useRef(false);
  const seenGalleryRevRef = useRef<number | null>(null);

  useEffect(() => {
    let source: EventSource;
    let timer: number;
    function reconnect() {
      source.close();
      clearTimeout(timer);
      setDisconnected(true);
      timer = window.setTimeout(open, 1500);
    }
    function watchdog() {
      // Some proxies keep the downstream socket open after an API crash.
      clearTimeout(timer);
      timer = window.setTimeout(reconnect, 6500);
    }
    function open() {
      source = new EventSource("/api/events");
      watchdog();
      source.addEventListener("heartbeat", watchdog);
      source.onmessage = (event) => {
        watchdog();
        const next: State = JSON.parse(event.data);
        if (typeof next.galleryRevision === "number") {
          if (
            seenGalleryRevRef.current !== null &&
            next.galleryRevision !== seenGalleryRevRef.current
          ) {
            setGalleryTick(next.galleryRevision);
          }
          seenGalleryRevRef.current = next.galleryRevision;
        }
        for (const j of next.jobs) {
          const previous = tracked.current.get(j.id);
          const terminal = j.status === "done" || j.status === "failed";
          if (
            terminal &&
            initialized.current &&
            previous !== j.status &&
            (previous || !j.trashed)
          ) {
            if (j.status === "failed")
              notify(
                i18n.t("state_failed") +
                  " · " +
                  j.model +
                  " · " +
                  i18n.t(j.error || "error"),
                true,
              );
            else if (isJobViewable(j)) {
              const time = formatCompactDurationMs(j.durationMs, i18n.language);
              notify(
                i18n.t("finishedToast", {
                  time: time ? i18n.t("inTime", { time }) : "",
                }),
                false,
                i18n.t("openResult"),
                () => {
                  select(j.id);
                  location.hash = "#generate";
                  requestAnimationFrame(() =>
                    document.querySelector(".display")?.scrollIntoView(),
                  );
                },
              );
            }
          }
          tracked.current.set(j.id, j.status);
        }
        initialized.current = true;
        setState(next);
        setDisconnected(false);
      };
      source.addEventListener("revoked", lock);
      source.onerror = reconnect;
    }
    open();
    return () => {
      clearTimeout(timer);
      source.close();
    };
  }, []);

  async function send(command: Command) {
    if (pending.current) return;
    pending.current = true;
    setBusy(true);
    setError("");
    try {
      const body = JSON.stringify(command);
      // Keep the key across ambiguous failures, including a tab reload.
      const slot = "pending:" + body;
      const key =
        sessionStorage.getItem(slot) ??
        crypto.getRandomValues(new Uint32Array(4)).join("-");
      sessionStorage.setItem(slot, key);
      const response = await api(
        "action" in command ? "/api/queue" : "/api/jobs",
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "Idempotency-Key": key,
          },
          body,
          signal: AbortSignal.timeout(38000),
        },
      );
      if (response.ok || response.status < 500) sessionStorage.removeItem(slot);
      if (!response.ok) {
        if (response.status === 422) {
          const { detail } = await response.json();
          setError(typeof detail === "string" ? detail : "checkForm");
          return false;
        }
        setError(
          response.status === 503
            ? "serviceUnavailable"
            : response.status === 507
              ? "space"
              : response.status === 409
                ? "conflict"
                : "commandError",
        );
        return;
      }
      if (
        !("action" in command) ||
        command.action === "retry" ||
        command.action === "decode" ||
        command.action === "clear_history" ||
        (command.action === "remove" && command.id === selected)
      ) {
        select("");
      }
      if (
        !("action" in command) ||
        ["decode", "retry"].includes(command.action)
      )
        notify(
          i18n.t("queuedToast", {
            count: "count" in command ? command.count : 1,
          }),
        );
      return true;
    } catch {
      setError("commandError");
    } finally {
      // Also absorb the second click when the HTTP response is very fast.
      window.setTimeout(() => {
        pending.current = false;
        setBusy(false);
      }, 550);
    }
  }

  useEffect(() => {
    if (error) notify(i18n.t(error, { n: "—", max: "—" }), true);
  }, [error]);
  const jobs = state?.jobs ?? [];
  const active = jobs.find(
    (j) => j.status === "running" || j.status === "cancelling",
  );
  const waitingCount = jobs.filter((j) => j.status === "queued").length;
  const job =
    jobs.find((j) => j.id === selected && isJobViewable(j)) ??
    active ??
    jobs.find((j) => j.status === "done" && isJobViewable(j));
  return {
    state,
    send,
    job,
    active,
    waitingCount,
    galleryTick,
    select,
    busy,
    error,
    disconnected,
    clearError: () => setError(""),
  };
}

export function Estimates({ job }: { job: Job }) {
  const { t, i18n } = useTranslation();
  const [now, setNow] = useState(job.serverTime ?? Date.now() / 1000);
  useEffect(() => {
    const start = performance.now();
    const base = job.serverTime ?? Date.now() / 1000;
    setNow(base);
    const timer = window.setInterval(
      () => setNow(base + (performance.now() - start) / 1000),
      1000,
    );
    return () => clearInterval(timer);
  }, [job.serverTime]);
  if (job.status !== "running") return null;
  const estimate = (label: string, end?: number) => {
    if (!end || end <= now) return null;
    const seconds = Math.ceil((end - now) / 5) * 5;
    return (
      <span>
        {" "}
        · {label} <b>~{formatSeconds(seconds, i18n.language)}</b>
      </span>
    );
  };
  return (
    <>
      {estimate(t("remainingTime"), job.stageEndsAt)}
      {estimate(t("untilReady"), job.readyAt)}
      {!!job.queueWaitSec && job.queueWaitSec >= 1 && (
        <span>
          {" "}
          · {t("waited")}{" "}
          {formatSeconds(Math.round(job.queueWaitSec), i18n.language)}
        </span>
      )}
    </>
  );
}

export function Queue({
  queue,
  disabled,
  localDisabled,
  mode,
  cancel,
  show,
}: {
  queue: ReturnType<typeof useQueue>;
  disabled: boolean;
  localDisabled?: boolean;
  mode?: string;
  cancel: boolean;
  show: () => void;
}) {
  const { t, i18n } = useTranslation();
  const { state, send, active, job, select } = queue;
  if (!state) return null;
  const safeLocalDisabled = localDisabled ?? disabled;
  const waiting = state.jobs.filter((j) => j.status === "queued");
  const clearable = state.jobs.filter(
    (j) =>
      j.status === "done" || j.status === "failed" || j.status === "cancelled",
  );
  const paused = state.paused;
  const toggle = paused ? "resume" : "pause";
  return (
    <div className="queue">
      <div className="flex items-center justify-between flex-wrap gap-2">
        <h2>
          <ListOrdered />
          {t("queue")}
          <span className="format">{waiting.length + Number(!!active)}</span>
        </h2>
        <div className="queueHeaderActions">
          {clearable.length > 0 && (
            <button
              className="example subtleAction"
              type="button"
              disabled={safeLocalDisabled}
              title={t("clearHistoryHelp")}
              onClick={() => send({ action: "clear_history" })}
            >
              <Trash2 size={15} />
              {t("clearHistory")}
            </button>
          )}
          <button
            className="example"
            type="button"
            disabled={paused ? disabled : safeLocalDisabled}
            onClick={() => send({ action: toggle })}
          >
            {paused ? <Play size={16} /> : <Pause size={16} />}
            {t(toggle)}
          </button>
        </div>
      </div>
      {paused && (
        <small role="status">{t(active ? "pausing" : "paused")}</small>
      )}
      {!state.jobs.length && <small className="pt-2">{t("emptyQueue")}</small>}
      <ul>
        {state.jobs.map((j) => {
          const running = j.status === "running",
            queued = j.status === "queued";
          const terminal =
            j.status === "done" ||
            j.status === "failed" ||
            j.status === "cancelled" ||
            j.status === "review";
          const viewable = isJobViewable(j);
          const doneDur =
            j.status === "done" && j.durationMs != null
              ? formatCompactDurationMs(j.durationMs, i18n.language)
              : "";
          function control(
            action: "up" | "down" | "cancel" | "retry" | "remove",
            icon: React.ReactNode,
            blocked = false,
            localOnly = false,
            labelKey?: string,
          ) {
            const label = t(labelKey ?? action);
            return (
              <button
                type="button"
                aria-label={label}
                title={label}
                disabled={(localOnly ? safeLocalDisabled : disabled) || blocked}
                onClick={() => {
                  if (
                    action === "retry" &&
                    j.status === "review" &&
                    !window.confirm(t("confirmReview"))
                  )
                    return;
                  void send({ action, id: j.id });
                }}
              >
                {icon}
              </button>
            );
          }
          return (
            <li
              key={j.id}
              data-job={j.id}
              data-status={j.status}
              data-trashed={j.trashed ? "true" : undefined}
              aria-current={job?.id === j.id}
            >
              <button
                type="button"
                className="entry"
                disabled={!viewable}
                title={j.trashed ? t("imageDeleted") : j.prompt}
                onClick={() => {
                  if (!viewable) return;
                  select(j.id === active?.id ? "" : j.id);
                  show();
                }}
              >
                <strong className="block truncate">{j.prompt}</strong>
                <small>
                  {j.mode === "mock" ? "DEMO · " : ""}
                  {j.model} · Seed {j.seed}
                </small>
                <span>
                  {j.decode_from && "Full VAE · "}
                  {j.status === "done" && (j.trashed || j.hasImage === false)
                    ? t("imageDeleted")
                    : t(
                        running && j.stage
                          ? "phase_" + j.stage
                          : "state_" + j.status,
                      )}
                  {j.status === "done" &&
                    !j.trashed &&
                    j.hasImage !== false &&
                    doneDur &&
                    ` · ${doneDur}`}
                  {running &&
                    j.step != null &&
                    j.totalSteps != null &&
                    ` · ${j.step}/${j.totalSteps}`}
                  {running &&
                    j.step == null &&
                    j.detailCompleted != null &&
                    j.detailTotal != null &&
                    j.detailUnit === "tiles" &&
                    ` · ${j.detailCompleted}/${j.detailTotal}`}
                  {running && j.progress >= 0 && ` · ${j.progress}%`}
                  {running && <Estimates job={j} />}
                  {j.error && " · " + t(j.error)}
                </span>
                {running && (
                  <div className="queueBar" aria-hidden="true">
                    <div
                      className={
                        j.progress < 0
                          ? "queueBarFill indeterminate"
                          : "queueBarFill"
                      }
                      style={
                        j.progress >= 0
                          ? {
                              width: `${Math.min(100, Math.max(4, j.progress))}%`,
                            }
                          : undefined
                      }
                    />
                  </div>
                )}
              </button>
              <div className="tools">
                {queued && (
                  <>
                    {control("up", <ArrowUp />, j === waiting[0], true)}
                    {control("down", <ArrowDown />, j === waiting.at(-1), true)}
                  </>
                )}
                {queued || running
                  ? (queued || (cancel && !!j.can_cancel)) &&
                    control("cancel", <X />, false, queued)
                  : terminal && (
                      <>
                        {j.mode === mode && control("retry", <RotateCcw />)}
                        {j.status !== "review" &&
                          control(
                            "remove",
                            <Trash2 size={15} />,
                            false,
                            true,
                            "removeFromHistory",
                          )}
                      </>
                    )}
              </div>
            </li>
          );
        })}
      </ul>
    </div>
  );
}
