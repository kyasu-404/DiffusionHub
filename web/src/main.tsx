import { useEffect, useState, useRef } from "react";
import { createRoot } from "react-dom/client";
import { useTranslation } from "react-i18next";
import {
  Layers,
  FlaskConical,
  Server,
  SlidersHorizontal,
  Sparkles,
  Image as ImageIcon,
  Download,
  Check,
  Lightbulb,
  LoaderCircle,
  Globe,
  Star,
} from "lucide-react";
import { Button } from "./components/ui/button";
import { Queue, useQueue } from "./Queue";
import { Art } from "./Art";
import "./i18n";
import "@fontsource-variable/manrope";
import "./style.css";

type Config = {
  mode: string;
  available: boolean;
  profiles: {
    id: string;
    name: string;
    format: string;
    steps: number | null;
  }[];
  problem: string | null;
  cancel: boolean;
  queueEnabled: boolean;
};
async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch("/api/" + path, {
    ...init,
    signal: AbortSignal.timeout(35000),
  });
  if (!response.ok) throw Error(String(response.status));
  return response.json();
}
function App() {
  const { t, i18n } = useTranslation();
  const probing = useRef(false);
  const [config, setConfig] = useState<Config>();
  const [offline, setOffline] = useState(false);
  const [prompt, setPrompt] = useState("");
  const [profile, setProfile] = useState("qwen");
  const result = useRef<HTMLElement>(null);
  const queue = useQueue();
  const { job, busy } = queue;
  const [count, setCount] = useState(1);
  const [error, setError] = useState(false);
  useEffect(() => setError(false), [job?.id]);
  async function connect() {
    if (probing.current) return;
    probing.current = true;
    try {
      const current = await api<Config>("config");
      setConfig(current);
      setProfile((prev) =>
        current.profiles.some((p) => p.id === prev)
          ? prev
          : (current.profiles[0]?.id ?? ""),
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
  const ready =
    config?.available && !offline && queue.state && !queue.disconnected;
  function show() {
    if (window.matchMedia("(max-width: 850px)").matches)
      result.current?.scrollIntoView({ block: "start" });
  }
  function generate() {
    if (!ready || busy || !prompt.trim()) return;
    show();
    void queue.send({ prompt, profile, count });
  }
  const src = "/api/jobs/" + job?.id + "/image";
  return (
    <>
      <header>
        <div className="wrap flex items-center justify-between">
          <div className="brand flex items-center gap-2.5">
            <span>
              <Layers size={24} />
            </span>
            DiffusionHub
          </div>
          <div className="flex items-center gap-3 sm:gap-6">
            <span className="connection">
              <i
                style={{
                  background: offline ? "#e46565" : config ? "#23b77c" : "#aaa",
                }}
              />
              <span className="hidden sm:inline">
                {t(offline ? "offline" : config ? "online" : "loading")}
              </span>
            </span>
            <div className="langs">
              <Globe size={16} />
              {["ru", "en"].map((l) => (
                <button
                  key={l}
                  aria-pressed={i18n.language === l}
                  onClick={() => i18n.changeLanguage(l)}
                >
                  {l.toUpperCase()}
                </button>
              ))}
            </div>
          </div>
        </div>
      </header>
      <main className="wrap">
        <div role="status" className="banner">
          {config?.mode === "external" ? (
            <Server size={21} />
          ) : (
            <FlaskConical size={21} />
          )}
          <div>
            {config?.mode === "mock" ? (
              <>
                <strong>{t("mock")}</strong> {t("info")}
              </>
            ) : config?.mode === "external" ? (
              <>
                <strong>sd-server</strong> {t("externalInfo")}
                {config.available && !config.cancel && (
                  <div>{t("noCancel")}</div>
                )}
              </>
            ) : config ? (
              <strong>{t("unavailable", { mode: config.mode })}</strong>
            ) : (
              !offline && t("loading")
            )}
            {config?.problem && (
              <div className="text-red-800">{t(config.problem)}</div>
            )}
            {offline && (
              <span>
                {" "}
                {t("failed")}{" "}
                <button className="underline" onClick={connect}>
                  {t("retry")}
                </button>
              </span>
            )}
          </div>
        </div>
        {(queue.error || queue.disconnected) && (
          <div className="notice" role="alert">
            {t(queue.disconnected ? "reconnecting" : queue.error)}
          </div>
        )}
        <div className="panels">
          <form
            onSubmit={(e) => {
              e.preventDefault();
              void generate();
            }}
          >
            <h2>
              <SlidersHorizontal />
              {t("settings")}
            </h2>
            <div className="flex items-center justify-between mb-2.5 mt-6">
              <label htmlFor="prompt">{t("prompt")}</label>
              <button
                type="button"
                className="example"
                disabled={busy}
                onClick={() => setPrompt(t("example"))}
              >
                <Lightbulb size={15} />
                {t("sample")}
              </button>
            </div>
            <div className="editor">
              <textarea
                id="prompt"
                required
                disabled={busy}
                maxLength={2000}
                value={prompt}
                onChange={(e) => setPrompt(e.target.value)}
                placeholder={t("hint")}
              />
              <small>{prompt.length} / 2000</small>
            </div>
            {config?.available && (
              <>
                <fieldset disabled={busy} className="grid gap-2.5 mt-6">
                  <legend className="mb-3">{t("profile")}</legend>
                  {config?.profiles.map((p) => (
                    <label key={p.id} className="profile">
                      <Art name={p.id} />
                      <span>
                        {p.name}
                        <small>
                          {p.format}
                          {p.steps && " · " + t("stepCount", { n: p.steps })}
                        </small>
                      </span>
                      <input
                        type="radio"
                        name="profile"
                        value={p.id}
                        checked={profile === p.id}
                        onChange={() => setProfile(p.id)}
                      />
                      <b>
                        <Check size={13} strokeWidth={3} />
                      </b>
                    </label>
                  ))}
                </fieldset>
                <label className="series">
                  {t("series")}
                  <select
                    value={count}
                    onChange={(e) => setCount(Number(e.target.value))}
                  >
                    {Array.from({ length: 16 }, (_, i) => (
                      <option key={i + 1}>{i + 1}</option>
                    ))}
                  </select>
                </label>
                <Button
                  className="generate"
                  disabled={!ready || busy || !prompt.trim()}
                >
                  {busy ? (
                    <LoaderCircle className="animate-spin" />
                  ) : (
                    <Sparkles />
                  )}
                  {t(busy ? "working" : "start")}
                </Button>
              </>
            )}
          </form>
          <section ref={result}>
            <div className="flex items-center justify-between mb-5">
              <h2>
                <ImageIcon />
                {t("result")}
              </h2>
              <span className="format">1024 × 1024 · PNG</span>
            </div>
            <div className="canvas" aria-live="polite">
              {error ? (
                <p role="alert">{t("error")}</p>
              ) : job && job.status !== "done" ? (
                <div className="w-2/3">
                  <LoaderCircle
                    className="animate-spin mx-auto mb-4 text-violet-600"
                    size={32}
                  />
                  <strong>
                    {t(
                      job.status === "running" && job.stage
                        ? "phase_" + job.stage
                        : "state_" + job.status,
                    )}{" "}
                    {job.progress >= 0 && job.progress + "%"}
                  </strong>
                  <progress
                    className="block w-full mt-4"
                    max={100}
                    value={job.progress < 0 ? undefined : job.progress}
                  />
                </div>
              ) : job?.status === "done" ? (
                <img
                  src={src}
                  alt={t(job.mode === "mock" ? "alt" : "result")}
                  onError={() => setError(true)}
                />
              ) : (
                <div>
                  <div className="art">
                    <div>
                      <Art name="empty" />
                    </div>
                    <Sparkles />
                    <Star />
                  </div>
                  <h3>{t("empty")}</h3>
                  <p>{t("help")}</p>
                </div>
              )}
            </div>
            {job?.status === "done" && !error && (
              <div className="flex items-center justify-between mt-4 text-sm">
                <strong>
                  {job.mode === "mock" ? "DEMO · " : ""}Seed {job.seed}
                </strong>
                <Button asChild className="bg-violet-600 text-white">
                  <a
                    href={src}
                    download={
                      (job.mode === "mock" ? "demo-" : "image-") +
                      job.seed +
                      ".png"
                    }
                  >
                    <Download />
                    {t("save")}
                  </a>
                </Button>
              </div>
            )}
            <Queue
              queue={queue}
              mode={config?.mode}
              cancel={!!config?.cancel}
              disabled={
                !config?.queueEnabled || offline || queue.disconnected || busy
              }
              show={show}
            />
          </section>
        </div>
      </main>
    </>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
