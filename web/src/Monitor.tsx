import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { Activity, ChevronDown } from "lucide-react";
import { api } from "./api";
import { formatSwapRate } from "./format";

type Sample = Record<string, number | string | null>;

const detailedMetrics = [
  "cpu",
  "cpuTemp",
  "cpuMHz",
  "ramUsed",
  "swap",
  "swapIn",
  "swapOut",
  "psiSomeAvg10",
  "psiFullAvg10",
  "majFltRate",
  "procPss",
  "procRss",
  "procReadBytes",
  "gpuMHz",
  "memoryMHz",
  "gtt",
  "vram",
  "disk",
];

const totals: Record<string, string> = {
  available: "ramTotal",
  swap: "swapTotal",
  gtt: "gttTotal",
  vram: "vramTotal",
};

function value(key: string, v: Sample[string], missing: string, lang = "ru") {
  if (typeof v !== "number") return missing;
  if (key === "cpu" || key === "gpu") return Math.round(v) + "%";
  if (key === "psiSomeAvg10" || key === "psiFullAvg10")
    return v.toFixed(1) + "%";
  if (key === "majFltRate") return v.toFixed(1) + "/s";
  if (key.endsWith("Temp")) return Math.round(v) + " °C";
  if (key.endsWith("MHz")) return Math.round(v) + " MHz";
  if (key === "swapIn" || key === "swapOut" || key === "swapActivity")
    return formatSwapRate(v, lang) ?? missing;
  return (v / 2 ** 30).toFixed(2) + " GiB";
}

function swapActivityValue(s: Sample): number | null {
  const sin = typeof s.swapIn === "number" ? s.swapIn : null;
  const sout = typeof s.swapOut === "number" ? s.swapOut : null;
  if (sin == null && sout == null) return null;
  return (sin ?? 0) + (sout ?? 0);
}

function Trace({
  rows,
  metric,
  extractor,
}: {
  rows: Sample[];
  metric?: string;
  extractor?: (s: Sample) => number | null;
}) {
  const points = rows.map((s) =>
    extractor ? extractor(s) : metric ? s[metric] : null,
  );
  const numbers = points.filter((n): n is number => typeof n === "number");
  if (!numbers.length) return null;
  const max = Math.max(1, ...numbers);
  const end = Number(rows.at(-1)?.at);
  const span = Math.max(2, end - Number(rows[0]?.at));
  const path = points
    .map((y, i) =>
      typeof y === "number"
        ? (typeof points[i - 1] === "number" ? "L" : "M") +
          (300 - (300 * (end - Number(rows[i].at))) / span).toFixed(2) +
          " " +
          (30 - (28 * y) / max).toFixed(2)
        : "",
    )
    .join(" ");
  return (
    <svg
      className="trace"
      viewBox="0 0 300 32"
      preserveAspectRatio="none"
      aria-hidden
    >
      <path
        d={path}
        fill="none"
        stroke="currentColor"
        vectorEffect="non-scaling-stroke"
      />
    </svg>
  );
}

export function Monitor({
  job,
  online,
  open,
  expand,
}: {
  job?: string;
  online: boolean;
  open: boolean;
  expand: (v: boolean) => void;
}) {
  const { t, i18n } = useTranslation();

  const [rows, set] = useState<Sample[]>([]);
  const [peaks, save] = useState<Sample>({});
  useEffect(() => {
    const controller = new AbortController();
    let timer: number;
    let since = 0;
    save({});
    async function poll() {
      try {
        const r = await api(
          "/api/monitor?history=" +
            open +
            "&since=" +
            since +
            "&job=" +
            encodeURIComponent(open && job ? job : ""),
          {
            signal: AbortSignal.any([
              controller.signal,
              AbortSignal.timeout(6000),
            ]),
          },
        );
        if (!r.ok) throw Error();
        const data = await r.json();
        if (!controller.signal.aborted) {
          const batch: Sample[] = data.samples;
          const previous = since;
          const end = Number(batch.at(-1)?.at ?? since);
          set((old) =>
            previous
              ? [...old.filter((v) => Number(v.at) >= end - 900), ...batch]
              : batch,
          );
          since = open ? end : 0;
          save(data.peaks);
        }
      } catch {
        if (!controller.signal.aborted) {
          since = 0;
          set([]);
          save({});
        }
      }
      if (!controller.signal.aborted) timer = window.setTimeout(poll, 2000);
    }
    void poll();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [open, job]);

  const now = rows.at(-1) ?? {};
  const seconds = Math.round(Number(now.at) - Number(rows[0]?.at));
  const missing = t("missingSensor");
  const show = (key: string) => value(key, now[key], missing, i18n.language);

  const primaryTempKey =
    typeof now.gpuTemp === "number" ? "gpuTemp" : "cpuTemp";
  const swapRate = swapActivityValue(now);
  const swapActive = typeof swapRate === "number" && swapRate > 1024 * 100;
  const swapPeak =
    typeof peaks.swapIn === "number" || typeof peaks.swapOut === "number"
      ? (typeof peaks.swapIn === "number" ? peaks.swapIn : 0) +
        (typeof peaks.swapOut === "number" ? peaks.swapOut : 0)
      : null;

  return (
    <>
      <button
        type="button"
        className="monitorStatus"
        title={t("monitor")}
        aria-label={t("monitor")}
        aria-expanded={open}
        onClick={() => expand(!open)}
      >
        <span className="connection" title={t(online ? "online" : "offline")}>
          <i className={online ? "" : "offline"} />
        </span>
        <Activity />
        <span>GPU {show("gpu")}</span>
        <span>{show(primaryTempKey)}</span>
        <span>RAM {show("available")}</span>
        <span className={swapActive ? "swapHot" : undefined}>
          Swap {value("swapActivity", swapRate, missing, i18n.language)}
        </span>
        <ChevronDown />
      </button>
      {open && (
        <section className="card metricsPanel">
          <div className="heading">
            <h2>
              <Activity />
              {t("monitor")}
            </h2>
            <small>
              {t("window")}
              {seconds > 0 && seconds < 898 ? " · " + seconds + " s" : ""}
            </small>
          </div>
          <p>
            {t("gpuExplain")} PCI {now.pci ?? missing}
          </p>
          <div className="metricGrid metricGridCompact">
            <div>
              <small>{t("metric_gpu")}</small>
              <strong>{show("gpu")}</strong>
              <Trace rows={rows} metric="gpu" />
              {typeof peaks.gpu === "number" && (
                <small>
                  {t("peak")} {value("gpu", peaks.gpu, "", i18n.language)}
                </small>
              )}
            </div>
            <div>
              <small>{t("metric_temp")}</small>
              <strong>{show(primaryTempKey)}</strong>
              <Trace rows={rows} metric={primaryTempKey} />
              {typeof peaks[primaryTempKey] === "number" ? (
                <small>
                  {t("peak")}{" "}
                  {value(primaryTempKey, peaks[primaryTempKey], "", i18n.language)}
                </small>
              ) : typeof now.cpuTemp === "number" &&
                primaryTempKey === "gpuTemp" ? (
                <small>CPU {show("cpuTemp")}</small>
              ) : null}
            </div>
            <div>
              <small>{t("metric_available")}</small>
              <strong>
                {show("available")}
                {typeof now.ramTotal === "number"
                  ? " / " + show("ramTotal")
                  : ""}
              </strong>
              <Trace rows={rows} metric="available" />
              {typeof peaks.available === "number" && (
                <small>
                  {t("minimum")}{" "}
                  {value("available", peaks.available, "", i18n.language)}
                </small>
              )}
            </div>
            <div>
              <small>{t("metric_swapActivity")}</small>
              <strong className={swapActive ? "swapHot" : undefined}>
                {value("swapActivity", swapRate, missing, i18n.language)}
              </strong>
              <Trace rows={rows} extractor={swapActivityValue} />
              {swapPeak != null ? (
                <small>
                  {t("peak")}{" "}
                  {value("swapActivity", swapPeak, "", i18n.language)}
                </small>
              ) : typeof now.swap === "number" ? (
                <small>
                  {t("metric_swap")}: {show("swap")}
                  {typeof now.swapTotal === "number"
                    ? " / " + show("swapTotal")
                    : ""}
                </small>
              ) : null}
            </div>
          </div>

          <details className="monitorDetails">
            <summary>
              <span>{t("monitorDetails")}</span>
              <ChevronDown />
            </summary>
            <div className="metricGrid">
              {detailedMetrics.map((k) => (
                <div key={k}>
                  <small>{t("metric_" + k)}</small>
                  <strong>
                    {show(k)}
                    {totals[k] && typeof now[totals[k]] === "number"
                      ? " / " + show(totals[k])
                      : ""}
                  </strong>
                  <Trace rows={rows} metric={k} />
                  {typeof peaks[k] === "number" && (
                    <small>
                      {t(k === "available" || k === "disk" ? "minimum" : "peak")}{" "}
                      {value(k, peaks[k], "", i18n.language)}
                    </small>
                  )}
                </div>
              ))}
            </div>
          </details>
          <p>
            {t("peaksHelp")} {job && "#" + job.slice(0, 8)}
          </p>
        </section>
      )}
    </>
  );
}
