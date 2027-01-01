import { notify } from "./Toast";
import { useCallback, useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import {
  Server,
  HardDrive,
  Cpu,
  Boxes,
  RefreshCw,
  CheckCircle2,
  AlertTriangle,
  ShieldCheck,
} from "lucide-react";
import { api } from "./api";
import { formatBuildLabel, formatBytes } from "./format";

type EngineBuild = {
  name: string;
  active: boolean;
  hasServer: boolean;
  hasCli: boolean;
  checksumOk: boolean | null;
  version: string | null;
};

type ModelAvailability = {
  id: string;
  name: string;
  architecture: string;
  recipe: string | null;
  available: boolean;
  missingSlots: string[];
  hasTae: boolean;
  accelerators: string[];
  sizeBytes: number | null;
};

type DiskVolume = {
  freeBytes: number;
  totalBytes: number;
  usedBytes: number;
  outputsBytes?: number;
  thumbsBytes?: number;
  galleryCount?: number;
  trashCount?: number;
  sameFilesystem?: boolean;
};

type ServerInfo = {
  mode: string;
  release: string | null;
  activeEngine: string | null;
  engineHealthy: boolean;
  problem: string | null;
  vaeTilingLocked: boolean;
  fp16Enabled: boolean | null;
  activeJobs: number;
  gpuBlock?: {
    reason: string;
    jobId?: string | null;
    engineId?: string | null;
  } | null;
  engines: EngineBuild[];
  models: ModelAvailability[];
  storage: {
    data: DiskVolume;
    models: DiskVolume | null;
  };
};

function archLabel(arch: string): string {
  const map: Record<string, string> = {
    sdxl: "SDXL",
    qwen_image: "Qwen-Image",
    z_image: "Z-Image",
    flux: "FLUX",
    sd3: "SD3",
    sd15: "SD 1.5",
    sd2: "SD 2",
    chroma: "Chroma",
    wan: "Wan",
  };
  return map[arch] ?? arch;
}

export function ServerStatus() {
  const { t, i18n } = useTranslation();
  const [info, setInfo] = useState<ServerInfo | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  useEffect(() => {
    if (error) notify(i18n.t(error), true);
  }, [error, i18n]);

  const load = useCallback(async () => {
    setLoading(true);
    try {
      const res = await api("/api/server", {
        signal: AbortSignal.timeout(15000),
      });
      if (!res.ok) throw Error();
      setInfo(await res.json());
      setError("");
    } catch {
      setError("failed");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const dataDisk = info?.storage.data;
  const usedPct =
    dataDisk && dataDisk.totalBytes > 0
      ? Math.min(
          100,
          Math.round((dataDisk.usedBytes / dataDisk.totalBytes) * 100),
        )
      : 0;
  const modelsDisk =
    info?.storage.models && !info.storage.models.sameFilesystem
      ? info.storage.models
      : null;

  return (
    <div className="serverPage">
      <div className="heading">
        <h2>
          <Server />
          {t("serverSection")}
        </h2>
        <button
          type="button"
          className="link"
          onClick={() => void load()}
          disabled={loading}
        >
          <RefreshCw className={loading ? "animate-spin" : undefined} />
          {t("refreshServer")}
        </button>
      </div>

      {error && (
        <p role="alert" className="warning">
          {t(error)}
        </p>
      )}

      {!info ? (
        <div className="card">{t("loading")}</div>
      ) : (
        <div className="serverGrid">
          <section className="card serverCard">
            <div className="heading">
              <h3>
                <Cpu />
                {t("serverEngines")}
              </h3>
              <span
                className={
                  info.engineHealthy ? "statusPill ok" : "statusPill warn"
                }
              >
                {info.engineHealthy ? t("online") : t("offline")}
              </span>
            </div>
            <div className="serverMetaRow">
              <span className="metaChip">
                {t("serverMode")}: <b>{info.mode}</b>
              </span>
              {info.release && (
                <span className="metaChip">
                  {t("serverRelease")}: <b>{info.release}</b>
                </span>
              )}
              {info.activeEngine && (
                <span className="metaChip">
                  {t("engineBuild")}:{" "}
                  <b>{formatBuildLabel(info.activeEngine)}</b>
                </span>
              )}
              {info.vaeTilingLocked && (
                <span className="metaChip">
                  <ShieldCheck size={14} /> VAE tiling
                </span>
              )}
              {info.fp16Enabled !== null && (
                <span className="metaChip">
                  Vulkan FP16: <b>{info.fp16Enabled ? "ON" : "OFF"}</b>
                </span>
              )}
            </div>
            {info.problem && (
              <p className="warning" role="status">
                {t(info.problem)}
              </p>
            )}
            {info.gpuBlock && (
              <p className="warning" role="alert">
                {t("gpuBlockedBanner")}:{" "}
                {t(info.gpuBlock.reason, {
                  defaultValue: info.gpuBlock.reason,
                })}
                {info.gpuBlock.engineId ? ` (#${info.gpuBlock.engineId})` : ""}
              </p>
            )}
            <div className="serverList">
              {info.engines.map((eng) => (
                <div
                  key={eng.name}
                  className={
                    eng.active ? "serverListItem active" : "serverListItem"
                  }
                >
                  <div>
                    <div className="serverItemTitle">
                      <strong>{formatBuildLabel(eng.name)}</strong>
                      {eng.active && (
                        <span className="buildBadge">{t("engineActive")}</span>
                      )}
                      {eng.checksumOk === true && (
                        <span className="statusPill ok">SHA-256 OK</span>
                      )}
                      {eng.checksumOk === false && (
                        <span className="statusPill warn">SHA-256 !</span>
                      )}
                    </div>
                    <small>
                      {eng.version ?? t("unknownVersion")}
                      {" · "}
                      {[
                        eng.hasServer ? "sd-server" : null,
                        eng.hasCli ? "sd-cli" : null,
                      ]
                        .filter(Boolean)
                        .join(" + ") || "—"}
                    </small>
                  </div>
                </div>
              ))}
            </div>
          </section>

          <section className="card serverCard">
            <div className="heading">
              <h3>
                <HardDrive />
                {t("serverStorage")}
              </h3>
              {dataDisk && (
                <strong className="diskFreeValue">
                  {formatBytes(dataDisk.freeBytes, i18n.language)}{" "}
                  {t("diskFree")}
                </strong>
              )}
            </div>
            {dataDisk && (
              <div className="storageBlock">
                <div className="diskBar" aria-hidden="true">
                  <div
                    className={
                      usedPct > 90 ? "diskBarFill warn" : "diskBarFill"
                    }
                    style={{ width: `${usedPct}%` }}
                  />
                </div>
                <div className="storageStats">
                  <span>
                    {t("diskUsed")}:{" "}
                    <b>{formatBytes(dataDisk.usedBytes, i18n.language)}</b> /{" "}
                    {formatBytes(dataDisk.totalBytes, i18n.language)} ({usedPct}
                    %)
                  </span>
                  <span>
                    {t("diskOutputs")}:{" "}
                    <b>
                      {formatBytes(dataDisk.outputsBytes ?? 0, i18n.language)}
                    </b>
                    {dataDisk.thumbsBytes != null &&
                      ` (+${formatBytes(dataDisk.thumbsBytes, i18n.language)} ${t("diskThumbs")})`}
                  </span>
                  <span>
                    {t("gallery")}: <b>{dataDisk.galleryCount ?? 0}</b>
                    {!!dataDisk.trashCount &&
                      ` · ${t("trash")}: ${dataDisk.trashCount}`}
                  </span>
                </div>
              </div>
            )}
            {modelsDisk && (
              <div className="storageBlock">
                <small>{t("diskModelsVolume")}</small>
                <div className="storageStats">
                  <span>
                    {t("diskFree")}:{" "}
                    <b>{formatBytes(modelsDisk.freeBytes, i18n.language)}</b> /{" "}
                    {formatBytes(modelsDisk.totalBytes, i18n.language)}
                  </span>
                </div>
              </div>
            )}
          </section>

          <section className="card serverCard serverModelsCard">
            <div className="heading">
              <h3>
                <Boxes />
                {t("serverModels")}
              </h3>
              <small>
                {info.models.filter((m) => m.available).length} /{" "}
                {info.models.length} {t("modelsReadyCount")}
              </small>
            </div>
            <div className="serverModelsGrid">
              {info.models.map((m) => (
                <div
                  key={m.id}
                  className={
                    m.available ? "modelAvailCard" : "modelAvailCard missing"
                  }
                >
                  <div className="modelAvailHead">
                    <strong>{m.name}</strong>
                    <span
                      className={
                        m.available ? "statusPill ok" : "statusPill warn"
                      }
                    >
                      {m.available ? (
                        <>
                          <CheckCircle2 size={13} />
                          {t("modelAvailable")}
                        </>
                      ) : (
                        <>
                          <AlertTriangle size={13} />
                          {t("modelUnavailable")}
                        </>
                      )}
                    </span>
                  </div>
                  <div className="modelAvailMeta">
                    {m.architecture !== "unknown" && (
                      <span className="metaChip">
                        {archLabel(m.architecture)}
                      </span>
                    )}
                    {m.sizeBytes != null && (
                      <span className="metaChip">
                        {formatBytes(m.sizeBytes, i18n.language)}
                      </span>
                    )}
                    {m.hasTae && <span className="metaChip">TAE</span>}
                    {m.accelerators.map((acc) => (
                      <span key={acc} className="metaChip">
                        {acc.replace("_", " ")}
                      </span>
                    ))}
                  </div>
                  {!m.available && m.missingSlots.length > 0 && (
                    <small className="warning">
                      {t("missingFiles")}
                      {m.missingSlots
                        .map((s) => t("slot_" + s, { defaultValue: s }))
                        .join(", ")}
                    </small>
                  )}
                </div>
              ))}
            </div>
          </section>
        </div>
      )}
    </div>
  );
}
