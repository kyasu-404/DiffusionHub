/** Pure, honest stage-breakdown computation for benchmark charts.
 *
 * Missing stage timings remain null (never fabricated as 0 and never attributed to sampling).
 * Partial breakdowns are scaled relative to total_ms with a neutral unmeasured remainder.
 */

export type StatLike = {
  median: number;
  min?: number;
  max?: number;
  spread?: number;
  stdev?: number;
  count?: number;
} | null;

export type StageBreakdown = {
  totalMs: number | null;
  loadMs: number | null;
  sampleMs: number | null;
  vaeMs: number | null;
  saveMs: number | null;
  otherMs: number | null;
  loadPct: number;
  samplePct: number;
  vaePct: number;
  otherPct: number;
  incomplete: boolean;
  inconsistent: boolean;
  allUnknown: boolean;
  independentMedians: boolean;
};

function finiteOrNull(v: number | null | undefined): number | null {
  return typeof v === "number" && Number.isFinite(v) && v >= 0 ? v : null;
}

export function computeStageBreakdown(
  measured: Record<string, StatLike | undefined>,
  completedCount = 1,
): StageBreakdown {
  const totalMs = finiteOrNull(measured.total_ms?.median);
  const rawLoad = finiteOrNull(measured.load_ms?.median);
  const rawText = finiteOrNull(measured.text_ms?.median);
  const loadMs =
    rawLoad !== null || rawText !== null
      ? (rawLoad ?? 0) + (rawText ?? 0)
      : null;
  const sampleMs = finiteOrNull(measured.sample_ms?.median);
  const vaeMs = finiteOrNull(measured.vae_ms?.median);
  const saveMs = finiteOrNull(measured.save_ms?.median);

  const knownCore = (loadMs ?? 0) + (sampleMs ?? 0) + (vaeMs ?? 0);
  const knownWithSave = knownCore + (saveMs ?? 0);
  const missingAnyCore =
    loadMs === null || sampleMs === null || vaeMs === null;
  const independentMedians = completedCount > 1 && knownCore > 0;

  if (knownCore <= 0) {
    return {
      totalMs,
      loadMs,
      sampleMs,
      vaeMs,
      saveMs,
      otherMs: totalMs,
      loadPct: 0,
      samplePct: 0,
      vaePct: 0,
      otherPct: 100,
      incomplete: true,
      inconsistent: false,
      allUnknown: true,
      independentMedians: false,
    };
  }

  if (totalMs === null || totalMs <= 0) {
    return {
      totalMs,
      loadMs,
      sampleMs,
      vaeMs,
      saveMs,
      otherMs: null,
      loadPct: loadMs !== null ? (loadMs / knownCore) * 100 : 0,
      samplePct: sampleMs !== null ? (sampleMs / knownCore) * 100 : 0,
      vaePct: vaeMs !== null ? (vaeMs / knownCore) * 100 : 0,
      otherPct: 0,
      incomplete: true,
      inconsistent: true,
      allUnknown: false,
      independentMedians,
    };
  }

  // Independent stage medians or overlapping clocks may exceed median total_ms.
  if (knownCore > totalMs * 1.02) {
    return {
      totalMs,
      loadMs,
      sampleMs,
      vaeMs,
      saveMs,
      otherMs: 0,
      loadPct: loadMs !== null ? (loadMs / knownCore) * 100 : 0,
      samplePct: sampleMs !== null ? (sampleMs / knownCore) * 100 : 0,
      vaePct: vaeMs !== null ? (vaeMs / knownCore) * 100 : 0,
      otherPct: 0,
      incomplete: missingAnyCore,
      inconsistent: true,
      allUnknown: false,
      independentMedians,
    };
  }

  const denom = Math.max(totalMs, knownCore);
  const loadPct = loadMs !== null ? (loadMs / denom) * 100 : 0;
  const samplePct = sampleMs !== null ? (sampleMs / denom) * 100 : 0;
  const vaePct = vaeMs !== null ? (vaeMs / denom) * 100 : 0;
  const otherMs = Math.max(0, totalMs - knownCore);
  const otherPct = Math.max(0, 100 - loadPct - samplePct - vaePct);
  const unmeasuredGap = Math.max(0, totalMs - knownWithSave);
  const incomplete = missingAnyCore || unmeasuredGap > totalMs * 0.05;

  return {
    totalMs,
    loadMs,
    sampleMs,
    vaeMs,
    saveMs,
    otherMs,
    loadPct,
    samplePct,
    vaePct,
    otherPct,
    incomplete,
    inconsistent: false,
    allUnknown: false,
    independentMedians,
  };
}
