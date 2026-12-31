import assert from "node:assert/strict";
import test from "node:test";
import { computeStageBreakdown } from "../web/src/perfChart.ts";

test("complete timing computes exact percentages relative to total_ms", () => {
  const bd = computeStageBreakdown(
    {
      total_ms: { median: 10000 },
      load_ms: { median: 1000 },
      text_ms: { median: 500 },
      sample_ms: { median: 6000 },
      vae_ms: { median: 2000 },
      save_ms: { median: 500 },
    },
    1,
  );
  assert.equal(bd.loadPct, 15);
  assert.equal(bd.samplePct, 60);
  assert.equal(bd.vaePct, 20);
  assert.equal(bd.otherPct, 5);
  assert.equal(bd.otherMs, 500);
  assert.equal(bd.incomplete, false);
  assert.equal(bd.inconsistent, false);
  assert.equal(bd.allUnknown, false);
});

test("partial timing keeps unmeasured remainder neutral instead of scaling sampling to 100%", () => {
  const bd = computeStageBreakdown(
    {
      total_ms: { median: 10000 },
      load_ms: null,
      text_ms: null,
      sample_ms: { median: 2000 },
      vae_ms: null,
      save_ms: null,
    },
    1,
  );
  assert.equal(bd.sampleMs, 2000);
  assert.equal(bd.loadMs, null);
  assert.equal(bd.vaeMs, null);
  assert.equal(bd.samplePct, 20);
  assert.equal(bd.otherPct, 80);
  assert.equal(bd.otherMs, 8000);
  assert.equal(bd.incomplete, true);
  assert.equal(bd.inconsistent, false);
  assert.equal(bd.allUnknown, false);
});

test("completely unknown breakdown renders 100% other/unmeasured and 0% sampling", () => {
  const bd = computeStageBreakdown(
    {
      total_ms: { median: 10000 },
      load_ms: null,
      text_ms: null,
      sample_ms: null,
      vae_ms: null,
      save_ms: null,
    },
    3,
  );
  assert.equal(bd.samplePct, 0);
  assert.equal(bd.loadPct, 0);
  assert.equal(bd.vaePct, 0);
  assert.equal(bd.otherPct, 100);
  assert.equal(bd.allUnknown, true);
  assert.equal(bd.incomplete, true);
});

test("overlapping/independent medians exceeding total_ms are flagged inconsistent without overflow", () => {
  const bd = computeStageBreakdown(
    {
      total_ms: { median: 10000 },
      load_ms: { median: 4000 },
      sample_ms: { median: 6000 },
      vae_ms: { median: 3000 },
    },
    3,
  );
  assert.equal(bd.inconsistent, true);
  assert.equal(bd.independentMedians, true);
  assert.equal(bd.otherPct, 0);
  const sum = bd.loadPct + bd.samplePct + bd.vaePct;
  assert.ok(Math.abs(sum - 100) < 1e-6);
});
