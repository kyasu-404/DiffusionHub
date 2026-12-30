import { useEffect, useState, useRef } from "react";
import { createRoot } from "react-dom/client";
import { useTranslation } from "react-i18next";
import {
  Layers,
  FlaskConical,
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
import { Art } from "./Art";
import "./i18n";
import "@fontsource-variable/manrope";
import "./style.css";

type Config = {
  mode: string;
  available: boolean;
  profiles: { id: string; name: string; format: string }[];
};
type Job = {
  id: string;
  status: "running" | "done" | "failed";
  progress: number;
  seed: number;
};
async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch("/api/" + path, {
    ...init,
    signal: AbortSignal.timeout(10000),
  });
  if (!response.ok) throw Error(String(response.status));
  return response.json();
}
function App() {
  const { t, i18n } = useTranslation();
  const [config, setConfig] = useState<Config>();
  const [offline, setOffline] = useState(false);
  const [prompt, setPrompt] = useState("");
  const [profile, setProfile] = useState("qwen");
  const result = useRef<HTMLElement>(null);
  const [busy, setBusy] = useState(false);
  const [job, setJob] = useState<Job>();
  const [error, setError] = useState(false);
  async function connect() {
    try {
      setConfig(await api<Config>("config"));
      setOffline(false);
    } catch {
      setOffline(true);
    }
  }
  useEffect(() => {
    void connect();
    const timer = setInterval(connect, 15000);
    return () => clearInterval(timer);
  }, []);
  const ready = config?.available && !offline;
  async function generate() {
    if (!ready || busy || !prompt.trim()) return;
    setBusy(true);
    if (window.matchMedia("(max-width: 850px)").matches) {
      result.current?.scrollIntoView({ block: "start" });
    }
    setError(false);
    setJob(undefined);
    try {
      const { id } = await api<{ id: string }>("jobs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ profile, prompt }),
      });
      while (true) {
        await new Promise((resolve) => setTimeout(resolve, 300));
        const current = await api<Job>("jobs/" + id);
        setJob(current);
        if (current.status === "failed") throw Error();
        if (current.status === "done") break;
      }
    } catch {
      setError(true);
      void connect();
    } finally {
      setBusy(false);
    }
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
          <FlaskConical size={21} />
          <div>
            {config?.mode === "mock" ? (
              <>
                <strong>{t("mock")}</strong> {t("info")}
              </>
            ) : config ? (
              <strong>{t("unavailable", { mode: config.mode })}</strong>
            ) : (
              !offline && t("loading")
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
            <fieldset disabled={busy} className="grid gap-2.5 mt-6">
              <legend className="mb-3">{t("profile")}</legend>
              {config?.profiles.map((p) => (
                <label key={p.id} className="profile">
                  <Art name={p.id} />
                  <span>
                    {p.name}
                    <small>
                      {p.format}
                      {p.id === "qwen" && " · " + t("steps")}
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
            <Button
              className="generate"
              disabled={!ready || busy || !prompt.trim()}
            >
              {busy ? <LoaderCircle className="animate-spin" /> : <Sparkles />}
              {t(busy ? "working" : "start")}
            </Button>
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
              ) : busy ? (
                <div className="w-2/3">
                  <LoaderCircle
                    className="animate-spin mx-auto mb-4 text-violet-600"
                    size={32}
                  />
                  <strong>
                    {t("working")} {job?.progress ?? 0}%
                  </strong>
                  <progress
                    className="block w-full mt-4"
                    max={100}
                    value={job?.progress ?? 0}
                  />
                </div>
              ) : job?.status === "done" ? (
                <img src={src} alt={t("alt")} onError={() => setError(true)} />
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
                <strong>Seed {job.seed}</strong>
                <Button asChild className="bg-violet-600 text-white">
                  <a href={src} download={"demo-" + job.seed + ".png"}>
                    <Download />
                    {t("save")}
                  </a>
                </Button>
              </div>
            )}
          </section>
        </div>
      </main>
    </>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
