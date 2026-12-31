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
  X,
} from "lucide-react";

import type { Submission } from "./Generation";
import { formatSeconds } from "./format";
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
  step?: number;
  totalSteps?: number;
  startedAt?: number;
  etaSec?: number;
};
type State = { paused: boolean; jobs: Job[] };
type Command =
  | {
      action: "pause" | "resume" | "cancel" | "retry" | "up" | "down";
      id?: string;
    }
  | Submission;

export function useQueue() {
  const [state, setState] = useState<State>();
  const [disconnected, setDisconnected] = useState(false);
  const [selected, select] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const pending = useRef(false);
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
        setState(JSON.parse(event.data));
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
          response.status === 507
            ? "space"
            : response.status === 409
              ? "conflict"
              : "commandError",
        );
        return;
      }
      if (!("action" in command) || command.action === "retry") select("");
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
  const jobs = state?.jobs ?? [];
  const active = jobs.find(
    (j) => j.status === "running" || j.status === "cancelling",
  );
  const job =
    jobs.find((j) => j.id === selected) ??
    active ??
    jobs.find((j) => j.status === "done");
  return {
    state,
    send,
    job,
    active,
    select,
    busy,
    error,
    disconnected,
    clearError: () => setError(""),
  };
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
        <button
          className="example"
          disabled={paused ? disabled : safeLocalDisabled}
          onClick={() => send({ action: toggle })}
        >
          {paused ? <Play size={16} /> : <Pause size={16} />}
          {t(toggle)}
        </button>
      </div>
      {paused && (
        <small role="status">{t(active ? "pausing" : "paused")}</small>
      )}
      {!state.jobs.length && <small className="pt-2">{t("emptyQueue")}</small>}
      <ul>
        {state.jobs.map((j) => {
          const running = j.status === "running",
            queued = j.status === "queued";
          const viewable =
            running || j.status === "done" || j.status === "cancelling";
          function control(
            action: "up" | "down" | "cancel" | "retry",
            icon: React.ReactNode,
            blocked = false,
            localOnly = false,
          ) {
            return (
              <button
                aria-label={t(action)}
                title={t(action)}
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
              aria-current={job?.id === j.id}
            >
              <button
                className="entry"
                disabled={!viewable}
                title={j.prompt}
                onClick={() => {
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
                  {t(
                    running && j.stage
                      ? "phase_" + j.stage
                      : "state_" + j.status,
                  )}
                  {running &&
                    j.step != null &&
                    j.totalSteps != null &&
                    ` · ${j.step}/${j.totalSteps}`}
                  {running && j.progress >= 0 && ` · ${j.progress}%`}
                  {running &&
                    j.etaSec != null &&
                    j.etaSec > 0 &&
                    ` · ~${formatSeconds(j.etaSec, i18n.language)}`}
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
                          ? { width: `${Math.min(100, Math.max(4, j.progress))}%` }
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
                  : j.mode === mode &&
                    j.status !== "cancelling" &&
                    control("retry", <RotateCcw />)}
              </div>
            </li>
          );
        })}
      </ul>
    </div>
  );
}
