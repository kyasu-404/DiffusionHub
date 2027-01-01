import { notify } from "./Toast";
import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import {
  Activity,
  AlertTriangle,
  ArrowLeftRight,
  BarChart3,
  Download,
  FlaskConical,
  Gauge,
  Play,
  RefreshCw,
  Square,
  Table2,
  Thermometer,
} from "lucide-react";
import { api } from "./api";
import { formatDurationMs, formatProfileName, formatSeconds } from "./format";
import { computeStageBreakdown } from "./perfChart";
import "./performance.css";

type StatBlock = {
  median: number;
  min: number;
  max: number;
  spread: number;
  stdev?: number;
  count: number;
} | null;

type VariantSummary = {
  variant: string;
  completed_measured: number;
  total_runs: number;
  failed_runs: number;
  cold: Record<string, number | string | null> | null;
  measured: Record<string, StatBlock>;
  diagnostics?: Record<string, number | null>;
  sample_image_id: string | null;
  speedup_vs_baseline: number | null;
};

type CompareResult = {
  a: {
    id: string;
    title: string;
    profile: string;
    fixture: boolean;
    execution_path?: string | null;
    variant: string;
    summary: VariantSummary;
    image_url: string | null;
  };
  b: {
    id: string;
    title: string;
    profile: string;
    fixture: boolean;
    execution_path?: string | null;
    variant: string;
    summary: VariantSummary;
    image_url: string | null;
  };
  same_model?: boolean;
  mixed_execution_paths?: boolean;
  image_warning?: "different_models" | "different_images" | null;
  stages: Record<
    string,
    {
      a: number | null;
      b: number | null;
      delta_ms: number | null;
      delta_pct: number | null;
      speedup: number | null;
    }
  >;
  image: {
    ssim: number | null;
    psnr: number | null;
    identical: boolean;
    error?: string;
  } | null;
};

type Effective = {
  execution_path: string;
  binary?: string;
  build?: string;
  engine_build?: string;
  recipe?: string;
  params_backend?: string;
  backend?: string;
  decoder: string;
  components: Record<string, string>;
  loras: { id?: string; path?: string; multiplier: number }[];
  settings?: {
    width: number;
    height: number;
    steps: number;
    vae_tiling: boolean;
  };
  width?: number;
  height?: number;
  steps?: number;
  vae_tiling?: boolean;
  attn_type?: string;
  clip_on_cpu?: boolean;
};

function EffectiveVariants({ items }: { items?: Record<string, Effective> }) {
  const { t } = useTranslation();
  return (
    <>
      {Object.entries(items ?? {}).map(([key, v]) => {
        const s = v.settings ?? v;
        return (
          <div key={key} style={{ overflowWrap: "anywhere", marginBlock: 8 }}>
            <strong>
              {key} · {v.execution_path} · {v.engine_build ?? v.build ?? "—"}
            </strong>
            <div>
              {v.binary ?? "—"} {v.recipe}
            </div>
            <div>
              {s.width}×{s.height} · {t("steps")} {s.steps} · {t("decoder")}{" "}
              {v.decoder} · tiling {s.vae_tiling ? "✓" : "–"}
            </div>
            <div>
              params-backend = {v.params_backend ?? "—"} · backend ={" "}
              {v.backend ?? (v.clip_on_cpu ? "te=cpu" : "—")} {v.attn_type}
            </div>
            <small>
              {Object.entries(v.components ?? {})
                .map(([k, id]) => k + " = " + id)
                .join(" · ")}
            </small>
            <div>
              LoRA ·{" "}
              {(v.loras ?? [])
                .map((l) => (l.path ?? l.id) + " × " + l.multiplier)
                .join(", ") || "—"}
            </div>
          </div>
        );
      })}
    </>
  );
}

type BenchRun = {
  raw_metrics?: {
    phase_io?: Record<
      string,
      {
        read_bytes: number | null;
        write_bytes: number | null;
        intervals: number;
      }
    >;
  };
  id: string;
  variant: string;
  phase: "cold" | "warmup" | "measured";
  iteration: number;
  order_index: number;
  status: "done" | "failed" | "cancelled" | "overheat";
  total_ms: number | null;
  load_ms: number | null;
  text_ms: number | null;
  sample_ms: number | null;
  vae_ms: number | null;
  save_ms: number | null;
  ram_peak: number | null;
  gtt_peak: number | null;
  swap_peak: number | null;
  temp_peak: number | null;
  image_id: string | null;
  image_sha256: string | null;
  ssim: number | null;
  psnr: number | null;
  error: string | null;
};

type BenchRecord = {
  id: string;
  created_at: string;
  series: "existing" | "ab" | "sweep";
  status: "running" | "done" | "cancelled" | "aborted" | "failed";
  fixture: boolean;
  fast: boolean;
  profile: string;
  title: string;
  config?: Record<string, unknown>;
  metadata?: {
    effective_variants?: Record<string, Effective>;
    seed?: number;
    resolution?: [number, number];
    steps?: number;
    max_temp_c?: number;
    driver?: { pci?: string; vulkan_driver?: string; gpu_name?: string };
    revisions?: Record<string, { version?: string; build?: string }>;
    model_hashes?: Record<string, string>;
  };
  summary: {
    baseline?: string;
    variants?: Record<string, VariantSummary>;
  };
  error: string | null;
  runs?: BenchRun[];
  progress?: {
    completed: number;
    total: number;
    current_variant: string | null;
    current_phase: string | null;
  };
};

type SweepOption = {
  label_ru: string;
  label_en: string;
  variants: { id: string; label: string; params?: Record<string, unknown> }[];
};

type Plan = {
  effective_variants?: Record<string, Effective>;
  generations: number;
  cold: number;
  warmup: number;
  measured: number;
  per_generation_s: number;
  estimated_seconds: number;
  variants: { id: string; label: string }[];
};

function fmtBytes(v: number | null | undefined) {
  if (typeof v !== "number") return "—";
  return (v / 2 ** 30).toFixed(2) + " GiB";
}

function fmtTemp(v: number | null | undefined) {
  if (typeof v !== "number") return "—";
  return v.toFixed(1) + " °C";
}

function fmtRange(block: StatBlock | undefined, lang: string) {
  if (!block || block.count <= 1) return null;
  const lo = formatDurationMs(block.min, lang);
  const hi = formatDurationMs(block.max, lang);
  return lo === hi ? lo : `${lo} – ${hi}`;
}

function fmtStat(
  block: StatBlock | undefined,
  kind: "ms" | "bytes" | "temp" | "ssim" | "psnr",
  lang: string,
) {
  if (!block) return "—";
  if (kind === "ms") {
    const med = formatDurationMs(block.median, lang);
    if (block.count <= 1) return med;
    const rng = fmtRange(block, lang);
    return `${med} (${rng})`;
  }
  if (kind === "bytes") return fmtBytes(block.median);
  if (kind === "temp") return fmtTemp(block.median);
  if (kind === "ssim") return block.median.toFixed(4);
  return block.median.toFixed(2) + " dB";
}

export function Performance() {
  const { t, i18n } = useTranslation();
  const [series, setSeries] = useState<"existing" | "ab" | "sweep">("ab");
  const [profile, setProfile] = useState("");
  const [profiles, setProfiles] = useState<Record<string, string>>({});
  const [planError, setPlanError] = useState("");
  const [sweepParam, setSweepParam] = useState("flash_attn");
  const [fast, setFast] = useState(true);
  const [repeats, setRepeats] = useState(3);
  const [width, setWidth] = useState(1024);
  const [height, setHeight] = useState(1024);
  const [steps, setSteps] = useState(4);
  const [seed, setSeed] = useState(424242);
  const [maxTemp, setMaxTemp] = useState(90);
  const [fixture, setFixture] = useState(true);
  const [confirmReal, setConfirmReal] = useState(false);

  const [sweeps, setSweeps] = useState<
    Record<string, Record<string, SweepOption>>
  >({});
  const [realAvailable, setRealAvailable] = useState(false);
  const [runs, setRuns] = useState<BenchRecord[]>([]);
  const [selectedId, setSelectedId] = useState("");
  const [detail, setDetail] = useState<BenchRecord | null>(null);
  const [active, setActive] = useState<
    (BenchRecord["progress"] & { id?: string }) | null
  >(null);
  const [plan, setPlan] = useState<Plan | null>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    if (error) notify(i18n.t(error), true);
  }, [error, i18n]);
  const [busy, setBusy] = useState(false);
  const [cut, setCut] = useState(50);
  const [cmpA, setCmpA] = useState("");
  const [cmpVa, setCmpVa] = useState("");
  const [cmpB, setCmpB] = useState("");
  const [cmpVb, setCmpVb] = useState("");
  const [cmpResult, setCmpResult] = useState<CompareResult | null>(null);
  const [cmpCut, setCmpCut] = useState(50);
  const [viewMode, setViewMode] = useState<"charts" | "tables">("charts");
  const detailAbortRef = useRef<AbortController | null>(null);
  const detailReqRef = useRef(0);
  const selectedIdRef = useRef(selectedId);
  selectedIdRef.current = selectedId;

  const profileSweeps = sweeps[profile] ?? {};
  const validSweep =
    sweepParam in profileSweeps
      ? sweepParam
      : (Object.keys(profileSweeps)[0] ?? "");

  const fixedBySweep = (key: string) =>
    series === "sweep" &&
    profileSweeps[validSweep]?.variants.every((v) => key in (v.params ?? {}));
  async function refreshList() {
    try {
      const r = await api("/api/benchmarks");
      if (!r.ok) throw Error();
      const data = await r.json();
      setRuns(data.runs ?? []);
      setSweeps(data.sweeps ?? {});
      const catalog = data.profiles ?? {};
      setProfiles(catalog);
      setProfile((prev) =>
        Object.hasOwn(catalog, prev) ? prev : (Object.keys(catalog)[0] ?? ""),
      );
      setActive(data.active ?? null);
      setRealAvailable(!!data.real_available);
      if (!selectedIdRef.current && data.runs?.length)
        setSelectedId(data.runs[0].id);
      const doneRuns = (data.runs ?? []).filter(
        (x: BenchRecord) => x.status === "done",
      );
      if (!cmpA && doneRuns.length >= 1) setCmpA(doneRuns[0].id);
      if (!cmpB && doneRuns.length >= 2) setCmpB(doneRuns[1].id);
      else if (!cmpB && doneRuns.length === 1) setCmpB(doneRuns[0].id);
    } catch {
      setError("failed");
    }
  }

  async function loadDetail(id: string) {
    detailAbortRef.current?.abort();
    const reqId = ++detailReqRef.current;
    if (!id) {
      detailAbortRef.current = null;
      setDetail(null);
      return;
    }
    const controller = new AbortController();
    detailAbortRef.current = controller;
    try {
      const r = await api("/api/benchmarks/" + id, {
        signal: controller.signal,
      });
      if (!r.ok) throw Error();
      const data: BenchRecord = await r.json();
      if (
        controller.signal.aborted ||
        reqId !== detailReqRef.current ||
        selectedIdRef.current !== id ||
        data.id !== id
      ) {
        return;
      }
      setDetail(data);
    } catch {
      if (
        !controller.signal.aborted &&
        reqId === detailReqRef.current &&
        selectedIdRef.current === id
      ) {
        setError("failed");
      }
    }
  }

  useEffect(() => {
    void refreshList();
    return () => {
      detailAbortRef.current?.abort();
    };
  }, []);

  useEffect(() => {
    selectedIdRef.current = selectedId;
    setDetail((prev) => (prev && prev.id === selectedId ? prev : null));
    void loadDetail(selectedId);
  }, [selectedId]);

  useEffect(() => {
    if (!cmpA || !cmpB) {
      setCmpResult(null);
      return;
    }
    const controller = new AbortController();
    async function loadCompare() {
      try {
        const qs = new URLSearchParams({ a: cmpA, b: cmpB });
        if (cmpVa) qs.set("va", cmpVa);
        if (cmpVb) qs.set("vb", cmpVb);
        const r = await api("/api/benchmarks/compare?" + qs.toString(), {
          signal: controller.signal,
        });
        if (controller.signal.aborted) return;
        if (r.ok) setCmpResult(await r.json());
        else setCmpResult(null);
      } catch {
        /* ignore aborted */
      }
    }
    void loadCompare();
    return () => controller.abort();
  }, [cmpA, cmpVa, cmpB, cmpVb]);

  useEffect(() => {
    if (!active && detail?.status !== "running") return;
    const timer = window.setInterval(() => {
      void refreshList();
      if (selectedIdRef.current) void loadDetail(selectedIdRef.current);
    }, 1000);
    return () => clearInterval(timer);
  }, [active, detail?.status, selectedId]);

  useEffect(() => {
    const controller = new AbortController();
    setPlan(null);
    setPlanError("");
    if (!profile) return;
    async function loadPlan() {
      try {
        const r = await api("/api/benchmarks/plan", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            series,
            profile,
            sweep_param: series === "sweep" ? validSweep || null : null,
            fast,
            repeats: fast ? 1 : Math.max(3, repeats),
            width,
            height,
            steps,
            seed,
            max_temp_c: maxTemp,
            fixture,
          }),
          signal: controller.signal,
        });
        const data = await r.json();
        if (controller.signal.aborted) return;
        if (r.ok) setPlan(data);
        else
          setPlanError(
            typeof data.detail === "string" ? data.detail : "selection",
          );
      } catch {
        if (!controller.signal.aborted) setPlanError("failed");
      }
    }
    void loadPlan();
    return () => controller.abort();
  }, [
    series,
    profile,
    validSweep,
    fast,
    repeats,
    width,
    height,
    steps,
    seed,
    maxTemp,
    fixture,
  ]);

  async function startRun() {
    setBusy(true);
    setError("");
    try {
      const r = await api("/api/benchmarks/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          series,
          profile,
          sweep_param: series === "sweep" ? validSweep || null : null,
          fast,
          repeats: fast ? 1 : Math.max(3, repeats),
          width,
          height,
          steps,
          seed,
          max_temp_c: maxTemp,
          fixture,
          confirm: fixture || confirmReal,
        }),
      });
      if (!r.ok) {
        const body = await r.json().catch(() => ({}));
        setError(
          typeof body.detail === "string" ? body.detail : "commandError",
        );
        return;
      }
      const started = await r.json();
      notify(t("bench_running"));
      selectedIdRef.current = started.id;
      setSelectedId(started.id);
      await refreshList();
      await loadDetail(started.id);
    } catch {
      setError("commandError");
    } finally {
      setBusy(false);
    }
  }

  async function cancelRun(id: string) {
    try {
      const response = await api(`/api/benchmarks/${id}/cancel`, {
        method: "POST",
      });
      if (!response.ok) throw Error();
      notify(t("state_cancelling"));
    } catch {
      notify(t("commandError"), true);
      return;
    }
    await refreshList();
    await loadDetail(id);
  }

  const activeDetail =
    detail && (!selectedId || detail.id === selectedId) ? detail : null;
  const variants = activeDetail?.summary?.variants
    ? Object.values(activeDetail.summary.variants)
    : [];
  const comparePair = variants.filter((v) => v.sample_image_id).slice(0, 2);
  const doneHistory = runs.filter((r) => r.status === "done");
  const runAVariants = Object.keys(
    runs.find((r) => r.id === cmpA)?.summary?.variants ?? {},
  );
  const runBVariants = Object.keys(
    runs.find((r) => r.id === cmpB)?.summary?.variants ?? {},
  );
  const hasDiagnostics = variants.some(
    (v) => v.diagnostics && Object.keys(v.diagnostics).length > 0,
  );
  const maxVariantTotal = Math.max(
    1,
    ...variants.map((v) => v.measured.total_ms?.median ?? 0),
  );
  const lang = i18n.language;

  return (
    <div className="perf">
      <div className="perfGrid">
        <section className="card perfForm">
          <div className="heading">
            <h2>
              <Gauge />
              {t("performance")}
            </h2>
            <button
              className="icon"
              title={t("recheck")}
              aria-label={t("recheck")}
              onClick={() => void refreshList()}
            >
              <RefreshCw />
            </button>
          </div>
          <label>
            {t("benchSeries")}
            <select
              id="bench-series"
              value={series}
              onChange={(e) =>
                setSeries(e.target.value as "existing" | "ab" | "sweep")
              }
            >
              <option value="existing">{t("series_existing")}</option>
              <option value="ab">{t("series_ab")}</option>
              <option value="sweep">{t("series_sweep")}</option>
            </select>
          </label>
          <div className="pair">
            <label>
              {t("profile")}
              <select
                id="bench-profile"
                value={profile}
                onChange={(e) => setProfile(e.target.value)}
              >
                {Object.entries(profiles).map(([id, name]) => (
                  <option key={id} value={id}>
                    {name}
                  </option>
                ))}
              </select>
            </label>
            {series === "sweep" && (
              <label>
                {t("sweepParam")}
                <select
                  id="bench-sweep"
                  value={validSweep}
                  onChange={(e) => setSweepParam(e.target.value)}
                >
                  {Object.entries(profileSweeps).map(([key, opt]) => (
                    <option key={key} value={key}>
                      {i18n.language === "ru" ? opt.label_ru : opt.label_en}
                    </option>
                  ))}
                </select>
              </label>
            )}
          </div>
          <div className="perfDims">
            <label>
              {t("width")}
              <input
                type="number"
                min={256}
                max={2048}
                step={64}
                disabled={fixedBySweep("width")}
                value={width}
                onChange={(e) => setWidth(e.target.valueAsNumber || 1024)}
              />
            </label>
            <label>
              {t("height")}
              <input
                type="number"
                min={256}
                max={2048}
                step={64}
                disabled={fixedBySweep("height")}
                value={height}
                onChange={(e) => setHeight(e.target.valueAsNumber || 1024)}
              />
            </label>
            <label>
              {t("steps")}
              <input
                type="number"
                min={1}
                max={100}
                disabled={fixedBySweep("steps")}
                value={steps}
                onChange={(e) => setSteps(e.target.valueAsNumber || 4)}
              />
            </label>
            <label>
              Seed
              <input
                type="number"
                min={0}
                max={4294967295}
                value={seed}
                onChange={(e) => setSeed(e.target.valueAsNumber || 424242)}
              />
            </label>
          </div>
          <div className="pair">
            <label>
              {t("repeats")}
              <input
                type="number"
                min={3}
                max={20}
                disabled={fast}
                value={repeats}
                onChange={(e) =>
                  setRepeats(Math.max(3, e.target.valueAsNumber || 3))
                }
              />
            </label>
            <label>
              <Thermometer size={14} className="inline mr-1" />
              {t("maxTemp")} (°C)
              <input
                type="number"
                min={40}
                max={115}
                value={maxTemp}
                onChange={(e) => setMaxTemp(e.target.valueAsNumber || 90)}
              />
            </label>
          </div>
          <label className="checkRow">
            <input
              type="checkbox"
              checked={fast}
              onChange={(e) => setFast(e.target.checked)}
            />
            {t("fastPair")}
          </label>
          <label className="checkRow">
            <input
              type="checkbox"
              checked={fixture}
              onChange={(e) => {
                setFixture(e.target.checked);
                if (e.target.checked) setConfirmReal(false);
              }}
            />
            {t("fixtureMode")}
          </label>
          {!fixture && (
            <label className="checkRow warning">
              <input
                type="checkbox"
                checked={confirmReal}
                onChange={(e) => setConfirmReal(e.target.checked)}
              />
              {t("confirmRealBench")}
            </label>
          )}
          {!fixture && !realAvailable && series === "existing" && (
            <small className="warning">{t("realEngineUnavailable")}</small>
          )}
          {planError && (
            <p role="alert">
              {t("benchUnavailable")} ·{" "}
              {planError === "cliRequiresOffline" ||
              planError === "engineRunning"
                ? t("benchOffline")
                : planError}
            </p>
          )}
          {!profile && <p role="status">{t("benchNoProfiles")}</p>}
          <EffectiveVariants items={plan?.effective_variants} />
          {plan && (
            <div className="planBox" role="status">
              <div>
                <b>{t("benchPlan")}</b>
                <small>
                  {t("benchGenerations", {
                    n: plan.generations,
                    cold: plan.cold,
                    warmup: plan.warmup,
                    measured: plan.measured,
                  })}
                </small>
              </div>
              <strong>~{formatSeconds(plan.estimated_seconds, lang)}</strong>
            </div>
          )}
          {error && (
            <p role="alert" className="warning">
              {t(error, { defaultValue: error })}
            </p>
          )}
          <div className="perfActions">
            {active ? (
              <button
                type="button"
                className="generate"
                onClick={() => active.id && void cancelRun(active.id)}
              >
                <Square />
                {t("cancel")} ({active.completed}/{active.total})
              </button>
            ) : (
              <button
                type="button"
                className="generate"
                disabled={busy || !plan || (!fixture && !confirmReal)}
                onClick={() => void startRun()}
              >
                <Play />
                {t("startBench")}
              </button>
            )}
          </div>
          <div className="benchHistory">
            <h3>{t("benchHistory")}</h3>
            {!runs.length && <small>{t("emptyQueue")}</small>}
            <ul>
              {runs.map((r) => (
                <li
                  key={r.id}
                  aria-current={selectedId === r.id}
                  onClick={() => setSelectedId(r.id)}
                >
                  <button type="button" className="entry">
                    <strong className="block truncate">{r.title}</strong>
                    <small>
                      {new Date(r.created_at).toLocaleString(i18n.language)}
                    </small>
                    <span>
                      {t("bench_" + r.status, { defaultValue: r.status })}
                    </span>
                  </button>
                </li>
              ))}
            </ul>
          </div>
        </section>

        <section className="perfResults">
          {!activeDetail ? (
            <div className="card">
              <p>{t("benchEmpty")}</p>
            </div>
          ) : (
            <>
              <div className="card">
                <div className="heading">
                  <h2>
                    {activeDetail.fixture ? <FlaskConical /> : <Activity />}
                    {activeDetail.title}
                  </h2>
                  <div className="actions">
                    <div
                      className="viewSwitch"
                      role="group"
                      aria-label={t("performance")}
                    >
                      <button
                        type="button"
                        aria-pressed={viewMode === "charts"}
                        className={viewMode === "charts" ? "active" : ""}
                        onClick={() => setViewMode("charts")}
                      >
                        <BarChart3 />
                        {t("viewCharts")}
                      </button>
                      <button
                        type="button"
                        aria-pressed={viewMode === "tables"}
                        className={viewMode === "tables" ? "active" : ""}
                        onClick={() => setViewMode("tables")}
                      >
                        <Table2 />
                        {t("viewTables")}
                      </button>
                    </div>
                    {activeDetail.fixture && (
                      <span className="fixtureBadge">{t("fixtureBadge")}</span>
                    )}
                    <a
                      className="link"
                      href={`/api/benchmarks/${activeDetail.id}/export?format=csv`}
                      download={`benchmark-${activeDetail.id.slice(0, 8)}.csv`}
                    >
                      <Download />
                      CSV
                    </a>
                    <a
                      className="link"
                      href={`/api/benchmarks/${activeDetail.id}/export?format=json`}
                      download={`benchmark-${activeDetail.id.slice(0, 8)}.json`}
                    >
                      <Download />
                      JSON
                    </a>
                  </div>
                </div>
                <div className="metaStrip">
                  <span>
                    {t("benchStatus")}:{" "}
                    <b>
                      {t("bench_" + activeDetail.status, {
                        defaultValue: activeDetail.status,
                      })}
                    </b>
                    {activeDetail.error
                      ? ` (${t(activeDetail.error, { defaultValue: activeDetail.error })})`
                      : ""}
                  </span>
                  <EffectiveVariants
                    items={activeDetail.metadata?.effective_variants}
                  />
                  {!Object.keys(activeDetail.metadata?.effective_variants ?? {})
                    .length &&
                    activeDetail.metadata?.resolution && (
                      <span>
                        {activeDetail.metadata.resolution.join("×")} ·{" "}
                        {t("steps")} {activeDetail.metadata.steps} · Seed{" "}
                        {activeDetail.metadata.seed}
                      </span>
                    )}
                  {activeDetail.metadata?.driver?.gpu_name && (
                    <span>
                      {activeDetail.metadata.driver.gpu_name} ·{" "}
                      {activeDetail.metadata.driver.vulkan_driver ?? ""}
                    </span>
                  )}
                </div>

                {variants.length > 0 && viewMode === "charts" && (
                  <div className="perfChart">
                    <div className="chartLegend">
                      <span>
                        <i className="segLoad" />
                        {t("stageLoadText")}
                      </span>
                      <span>
                        <i className="segSample" />
                        {t("stageSample")}
                      </span>
                      <span>
                        <i className="segVae" />
                        {t("stageVae")}
                      </span>
                      <span>
                        <i className="segOther" />
                        {t("stageOther")}
                      </span>
                    </div>
                    {variants.map((v) => {
                      const bd = computeStageBreakdown(
                        v.measured,
                        v.completed_measured,
                      );
                      const total = bd.totalMs ?? 0;
                      const barPct =
                        bd.totalMs != null && bd.totalMs > 0
                          ? Math.max(
                              4,
                              Math.min(
                                100,
                                (bd.totalMs / maxVariantTotal) * 100,
                              ),
                            )
                          : 0;
                      const rng = fmtRange(v.measured.total_ms, lang);
                      const sd = v.measured.total_ms?.stdev;
                      return (
                        <div className="chartRow" key={v.variant}>
                          <div className="chartHead">
                            <div className="chartName">
                              <b>{v.variant}</b>
                              {v.completed_measured > 1 && (
                                <small>n={v.completed_measured}</small>
                              )}
                            </div>
                            <div className="chartMetrics">
                              <strong>
                                {formatDurationMs(bd.totalMs, lang)}
                              </strong>
                              {v.speedup_vs_baseline != null && (
                                <span
                                  className={
                                    v.speedup_vs_baseline > 1.05
                                      ? "speedPill fast"
                                      : "speedPill"
                                  }
                                >
                                  {v.speedup_vs_baseline.toFixed(2)}×
                                </span>
                              )}
                              {v.measured.temp_peak && (
                                <small>
                                  {fmtTemp(v.measured.temp_peak.median)}
                                </small>
                              )}
                            </div>
                          </div>
                          <div className="chartTrack">
                            <div
                              className="stageBar"
                              style={{ width: `${barPct}%` }}
                              title={`${t("totalTime")}: ${formatDurationMs(bd.totalMs, lang)} · ${t("stageLoadText")}: ${formatDurationMs(bd.loadMs, lang)} · ${t("stageSample")}: ${formatDurationMs(bd.sampleMs, lang)} · ${t("stageVae")}: ${formatDurationMs(bd.vaeMs, lang)} · ${t("stageOther")}: ${formatDurationMs(bd.otherMs, lang)}`}
                            >
                              {bd.loadPct > 0 && (
                                <span
                                  className="segLoad"
                                  style={{ width: `${bd.loadPct}%` }}
                                />
                              )}
                              {bd.samplePct > 0 && (
                                <span
                                  className="segSample"
                                  style={{ width: `${bd.samplePct}%` }}
                                />
                              )}
                              {bd.vaePct > 0 && (
                                <span
                                  className="segVae"
                                  style={{ width: `${bd.vaePct}%` }}
                                />
                              )}
                              {bd.otherPct > 0 && (
                                <span
                                  className="segOther"
                                  style={{ width: `${bd.otherPct}%` }}
                                />
                              )}
                            </div>
                          </div>
                          <div className="chartSub">
                            <span>
                              {t("stageSample")}:{" "}
                              {formatDurationMs(bd.sampleMs, lang)} ·{" "}
                              {t("stageVae")}:{" "}
                              {formatDurationMs(bd.vaeMs, lang)}
                              {bd.otherPct >= 1 &&
                              bd.otherMs != null &&
                              total > 0
                                ? ` · ${t("stageOther")}: ${formatDurationMs(bd.otherMs, lang)}`
                                : ""}
                            </span>
                            {rng && (
                              <span>
                                {t("rangeLabel")}: {rng}
                                {typeof sd === "number" && sd > 0
                                  ? ` · ${t("stdevLabel")} ${formatDurationMs(sd, lang)}`
                                  : ""}
                              </span>
                            )}
                          </div>
                          {(bd.inconsistent ||
                            bd.incomplete ||
                            bd.independentMedians) && (
                            <small className="chartNote">
                              {bd.inconsistent
                                ? t("chartInconsistentNote")
                                : bd.incomplete
                                  ? t("chartIncompleteNote")
                                  : t("chartMediansNote")}
                            </small>
                          )}
                        </div>
                      );
                    })}
                  </div>
                )}

                {variants.length > 0 && viewMode === "tables" && (
                  <div
                    className="tableWrap"
                    tabIndex={0}
                    role="region"
                    aria-label={activeDetail.title}
                  >
                    <table className="benchTable">
                      <thead>
                        <tr>
                          <th>{t("variant")}</th>
                          <th>{t("coldRun")}</th>
                          <th>{t("totalTime")}</th>
                          <th>{t("stageLoad")}</th>
                          <th>{t("stageText")}</th>
                          <th>{t("stageSample")}</th>
                          <th>{t("stageVae")}</th>
                          <th>{t("stageSave")}</th>
                          <th>RAM</th>
                          <th>GTT</th>
                          <th>Swap</th>
                          <th>Temp</th>
                          <th>SSIM / PSNR</th>
                          <th>{t("speedup")}</th>
                        </tr>
                      </thead>
                      <tbody>
                        {variants.map((v) => {
                          const totalStdev = v.measured.total_ms?.stdev;
                          return (
                            <tr key={v.variant}>
                              <th>
                                <b>{v.variant}</b>
                                <small className="block">
                                  n={v.completed_measured}
                                </small>
                              </th>
                              <td>
                                {formatDurationMs(
                                  v.cold?.total_ms as number | null,
                                  lang,
                                )}
                              </td>
                              <td
                                title={
                                  typeof totalStdev === "number" &&
                                  v.completed_measured > 1
                                    ? `${t("stdevLabel")}: ${formatDurationMs(totalStdev, lang)}`
                                    : undefined
                                }
                              >
                                {fmtStat(v.measured.total_ms, "ms", lang)}
                              </td>
                              <td>{fmtStat(v.measured.load_ms, "ms", lang)}</td>
                              <td>{fmtStat(v.measured.text_ms, "ms", lang)}</td>
                              <td>
                                {fmtStat(v.measured.sample_ms, "ms", lang)}
                              </td>
                              <td>{fmtStat(v.measured.vae_ms, "ms", lang)}</td>
                              <td>{fmtStat(v.measured.save_ms, "ms", lang)}</td>
                              <td>
                                {fmtStat(v.measured.ram_peak, "bytes", lang)}
                              </td>
                              <td>
                                {fmtStat(v.measured.gtt_peak, "bytes", lang)}
                              </td>
                              <td>
                                {fmtStat(v.measured.swap_peak, "bytes", lang)}
                              </td>
                              <td>
                                {fmtStat(v.measured.temp_peak, "temp", lang)}
                              </td>
                              <td>
                                {fmtStat(v.measured.ssim, "ssim", lang)} /{" "}
                                {v.measured.psnr
                                  ? fmtStat(v.measured.psnr, "psnr", lang)
                                  : "∞"}
                              </td>
                              <td>
                                {v.speedup_vs_baseline != null
                                  ? v.speedup_vs_baseline.toFixed(2) + "×"
                                  : "—"}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                )}
                {activeDetail.runs?.map(
                  (run) =>
                    run.raw_metrics?.phase_io &&
                    Object.keys(run.raw_metrics.phase_io).length > 0 && (
                      <details key={run.id}>
                        <summary>
                          {run.variant} · {run.phase} #{run.iteration} ·{" "}
                          {t("diskIo")}
                        </summary>
                        <p>{t("benchIoNote")}</p>
                        {Object.entries(run.raw_metrics.phase_io).map(
                          ([stage, io]) => (
                            <div key={stage}>
                              {stage} ({io.intervals}) ·{" "}
                              {fmtBytes(io.read_bytes ?? undefined)} /{" "}
                              {fmtBytes(io.write_bytes ?? undefined)}
                            </div>
                          ),
                        )}
                      </details>
                    ),
                )}
                {hasDiagnostics && viewMode === "tables" && (
                  <div className="diagSection">
                    <div className="heading">
                      <h3>{t("memDiag")}</h3>
                      <small>{t("memDiagNote")}</small>
                    </div>
                    <div
                      className="tableWrap"
                      tabIndex={0}
                      role="region"
                      aria-label={t("memDiag")}
                    >
                      <table className="diagTable">
                        <thead>
                          <tr>
                            <th>{t("variant")}</th>
                            <th>{t("memAvailMin")}</th>
                            <th>{t("procPssRss")}</th>
                            <th>{t("psiSomeFull")}</th>
                            <th>{t("pageFaults")}</th>
                            <th>{t("swapPages")}</th>
                            <th>{t("diskIo")}</th>
                          </tr>
                        </thead>
                        <tbody>
                          {variants.map((v) => {
                            const d = v.diagnostics ?? {};
                            return (
                              <tr key={v.variant}>
                                <th>
                                  <b>{v.variant}</b>
                                </th>
                                <td>{fmtBytes(d.available_min)}</td>
                                <td>
                                  {fmtBytes(d.pss_peak)} /{" "}
                                  {fmtBytes(d.rss_peak)}
                                </td>
                                <td>
                                  {typeof d.psi_some_ms === "number"
                                    ? `${d.psi_some_ms.toFixed(0)} / ${(d.psi_full_ms ?? 0).toFixed(0)} ms`
                                    : "—"}
                                </td>
                                <td>
                                  {typeof d.proc_majflt_delta === "number"
                                    ? `${Math.round(d.proc_majflt_delta)} / ${Math.round(d.proc_minflt_delta ?? 0)}`
                                    : "—"}
                                </td>
                                <td>
                                  {typeof d.swap_in_pages === "number"
                                    ? `${Math.round(d.swap_in_pages)} / ${Math.round(d.swap_out_pages ?? 0)}`
                                    : "—"}
                                </td>
                                <td>
                                  {typeof d.io_read_bytes === "number"
                                    ? `${fmtBytes(d.io_read_bytes)} / ${fmtBytes(d.io_write_bytes)}`
                                    : "—"}
                                </td>
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}
              </div>

              {doneHistory.length >= 1 && (
                <div className="card">
                  <div className="heading">
                    <h2>
                      <ArrowLeftRight />
                      {t("compareRuns")}
                    </h2>
                    {cmpResult?.image && (
                      <small
                        className={
                          cmpResult.same_model === false ? "ssimMuted" : ""
                        }
                      >
                        SSIM{" "}
                        {cmpResult.image.ssim != null
                          ? cmpResult.image.ssim.toFixed(4)
                          : "—"}{" "}
                        · PSNR{" "}
                        {cmpResult.image.identical
                          ? "∞"
                          : cmpResult.image.psnr != null
                            ? cmpResult.image.psnr.toFixed(2) + " dB"
                            : "—"}
                        {cmpResult.same_model === false &&
                          ` (${t("ssimNotApplicable")})`}
                      </small>
                    )}
                  </div>
                  <div className="pair">
                    <label>
                      {t("runA")}
                      <select
                        id="cmp-run-a"
                        value={cmpA}
                        onChange={(e) => {
                          setCmpA(e.target.value);
                          setCmpVa("");
                        }}
                      >
                        {doneHistory.map((r) => (
                          <option key={r.id} value={r.id}>
                            {r.title} (
                            {new Date(r.created_at).toLocaleDateString(
                              i18n.language,
                            )}
                            )
                          </option>
                        ))}
                      </select>
                      {runAVariants.length > 1 && (
                        <select
                          aria-label={t("runA") + " " + t("variant")}
                          value={cmpVa || runAVariants[0]}
                          onChange={(e) => setCmpVa(e.target.value)}
                        >
                          {runAVariants.map((v) => (
                            <option key={v} value={v}>
                              {v}
                            </option>
                          ))}
                        </select>
                      )}
                    </label>
                    <label>
                      {t("runB")}
                      <select
                        id="cmp-run-b"
                        value={cmpB}
                        onChange={(e) => {
                          setCmpB(e.target.value);
                          setCmpVb("");
                        }}
                      >
                        {doneHistory.map((r) => (
                          <option key={r.id} value={r.id}>
                            {r.title} (
                            {new Date(r.created_at).toLocaleDateString(
                              i18n.language,
                            )}
                            )
                          </option>
                        ))}
                      </select>
                      {runBVariants.length > 1 && (
                        <select
                          aria-label={t("runB") + " " + t("variant")}
                          value={cmpVb || runBVariants[0]}
                          onChange={(e) => setCmpVb(e.target.value)}
                        >
                          {runBVariants.map((v) => (
                            <option key={v} value={v}>
                              {v}
                            </option>
                          ))}
                        </select>
                      )}
                    </label>
                  </div>
                  {cmpResult && (
                    <>
                      {(cmpResult.same_model === false ||
                        cmpResult.image_warning === "different_models") && (
                        <div className="compareWarn" role="note">
                          <AlertTriangle />
                          <span>
                            {t("warnDiffModels", {
                              a: formatProfileName(cmpResult.a.profile),
                              b: formatProfileName(cmpResult.b.profile),
                            })}
                          </span>
                        </div>
                      )}
                      {cmpResult.mixed_execution_paths && (
                        <div className="compareWarn" role="note">
                          <AlertTriangle />
                          <span>{t("mixedExecPathsWarning")}</span>
                        </div>
                      )}
                      {cmpResult.same_model !== false &&
                        cmpResult.image_warning === "different_images" && (
                          <div className="compareWarn subtle" role="note">
                            <AlertTriangle />
                            <span>{t("warnDiffImages")}</span>
                          </div>
                        )}
                      {viewMode === "charts" ? (
                        <div className="cmpChart">
                          {(
                            [
                              ["total_ms", t("totalTime")],
                              ["sample_ms", t("stageSample")],
                              ["vae_ms", t("stageVae")],
                            ] as const
                          ).map(([k, label]) => {
                            const st = cmpResult.stages[k];
                            if (!st || (st.a == null && st.b == null))
                              return null;
                            const maxV = Math.max(1, st.a ?? 0, st.b ?? 0);
                            return (
                              <div className="cmpStageRow" key={k}>
                                <div className="cmpStageHead">
                                  <b>{label}</b>
                                  <div>
                                    {st.delta_ms != null && (
                                      <small>
                                        {formatDurationMs(st.delta_ms, lang, {
                                          signed: true,
                                        })}
                                        {st.delta_pct != null
                                          ? ` (${st.delta_pct >= 0 ? "+" : ""}${st.delta_pct.toFixed(1)}%)`
                                          : ""}
                                      </small>
                                    )}
                                    {st.speedup != null && (
                                      <span
                                        className={
                                          st.speedup > 1.05
                                            ? "speedPill fast"
                                            : "speedPill"
                                        }
                                      >
                                        {st.speedup.toFixed(2)}×
                                      </span>
                                    )}
                                  </div>
                                </div>
                                <div className="cmpBarLine">
                                  <span className="cmpTag">A</span>
                                  <div className="chartTrack">
                                    <div
                                      className="cmpFillA"
                                      style={{
                                        width: `${Math.max(3, ((st.a ?? 0) / maxV) * 100)}%`,
                                      }}
                                    />
                                  </div>
                                  <span className="cmpVal">
                                    {formatDurationMs(st.a, lang)}
                                  </span>
                                </div>
                                <div className="cmpBarLine">
                                  <span className="cmpTag">B</span>
                                  <div className="chartTrack">
                                    <div
                                      className="cmpFillB"
                                      style={{
                                        width: `${Math.max(3, ((st.b ?? 0) / maxV) * 100)}%`,
                                      }}
                                    />
                                  </div>
                                  <span className="cmpVal">
                                    {formatDurationMs(st.b, lang)}
                                  </span>
                                </div>
                              </div>
                            );
                          })}
                        </div>
                      ) : (
                        <div
                          className="tableWrap"
                          tabIndex={0}
                          role="region"
                          aria-label={t("compareRuns")}
                        >
                          <table className="compareTable">
                            <thead>
                              <tr>
                                <th>Stage</th>
                                <th>A · {cmpResult.a.variant}</th>
                                <th>B · {cmpResult.b.variant}</th>
                                <th>{t("delta")}</th>
                                <th>{t("speedup")}</th>
                              </tr>
                            </thead>
                            <tbody>
                              {(
                                [
                                  ["total_ms", t("totalTime")],
                                  ["load_ms", t("stageLoad")],
                                  ["text_ms", t("stageText")],
                                  ["sample_ms", t("stageSample")],
                                  ["vae_ms", t("stageVae")],
                                  ["save_ms", t("stageSave")],
                                ] as const
                              ).map(([k, label]) => {
                                const st = cmpResult.stages[k];
                                if (!st) return null;
                                return (
                                  <tr key={k}>
                                    <th>
                                      <b>{label}</b>
                                    </th>
                                    <td>{formatDurationMs(st.a, lang)}</td>
                                    <td>{formatDurationMs(st.b, lang)}</td>
                                    <td>
                                      {st.delta_ms != null
                                        ? `${formatDurationMs(st.delta_ms, lang, { signed: true })} (${st.delta_pct != null ? (st.delta_pct >= 0 ? "+" : "") + st.delta_pct.toFixed(1) + "%" : "—"})`
                                        : "—"}
                                    </td>
                                    <td>
                                      {st.speedup != null
                                        ? st.speedup.toFixed(2) + "×"
                                        : "—"}
                                    </td>
                                  </tr>
                                );
                              })}
                            </tbody>
                          </table>
                        </div>
                      )}
                      {cmpResult.a.image_url && cmpResult.b.image_url && (
                        <div className="comparison" style={{ marginTop: 12 }}>
                          <div className="split">
                            <img
                              src={cmpResult.a.image_url}
                              alt={cmpResult.a.variant}
                            />
                            <img
                              src={cmpResult.b.image_url}
                              alt={cmpResult.b.variant}
                              style={{ clipPath: `inset(0 0 0 ${cmpCut}%)` }}
                            />
                            <i style={{ left: `${cmpCut}%` }}>
                              <ArrowLeftRight />
                            </i>
                            <input
                              type="range"
                              aria-label={t("compareRuns")}
                              value={cmpCut}
                              onChange={(e) =>
                                setCmpCut(Number(e.target.value))
                              }
                            />
                          </div>
                          <div className="heading">
                            <small>
                              A: {cmpResult.a.title} ({cmpResult.a.variant})
                            </small>
                            <small>
                              B: {cmpResult.b.title} ({cmpResult.b.variant})
                            </small>
                          </div>
                        </div>
                      )}
                    </>
                  )}
                </div>
              )}

              {comparePair.length === 2 && (
                <div className="card comparison">
                  <div className="heading">
                    <h2>
                      <ArrowLeftRight />
                      {t("compare")} ({comparePair[0].variant} vs{" "}
                      {comparePair[1].variant})
                    </h2>
                    <small>
                      SSIM {fmtStat(comparePair[1].measured.ssim, "ssim", lang)}{" "}
                      · PSNR{" "}
                      {comparePair[1].measured.psnr
                        ? fmtStat(comparePair[1].measured.psnr, "psnr", lang)
                        : "∞"}
                    </small>
                  </div>
                  <div className="split">
                    {comparePair.map((v, idx) => (
                      <img
                        key={v.variant}
                        src={`/api/benchmarks/${activeDetail.id}/image/${v.sample_image_id}`}
                        alt={v.variant}
                        style={
                          idx ? { clipPath: `inset(0 0 0 ${cut}%)` } : undefined
                        }
                      />
                    ))}
                    <i style={{ left: `${cut}%` }}>
                      <ArrowLeftRight />
                    </i>
                    <input
                      type="range"
                      aria-label={t("compare")}
                      value={cut}
                      onChange={(e) => setCut(Number(e.target.value))}
                    />
                  </div>
                  <div className="heading">
                    <small>{comparePair[0].variant}</small>
                    <small>{comparePair[1].variant}</small>
                  </div>
                </div>
              )}
            </>
          )}
        </section>
      </div>
    </div>
  );
}
