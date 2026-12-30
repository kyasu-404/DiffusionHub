CREATE TABLE benchmarks (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    series TEXT NOT NULL CHECK(series IN ('existing','ab','sweep')),
    status TEXT NOT NULL CHECK(status IN ('running','done','cancelled','aborted','failed')),
    fixture INTEGER NOT NULL DEFAULT 0,
    fast INTEGER NOT NULL DEFAULT 0,
    profile TEXT NOT NULL,
    title TEXT NOT NULL,
    config TEXT NOT NULL,
    metadata TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '{}',
    error TEXT
);
CREATE INDEX benchmarks_created ON benchmarks(created_at DESC, id DESC);
CREATE TABLE benchmark_runs (
    id TEXT PRIMARY KEY,
    benchmark_id TEXT NOT NULL REFERENCES benchmarks(id) ON DELETE CASCADE,
    variant TEXT NOT NULL,
    phase TEXT NOT NULL CHECK(phase IN ('cold','warmup','measured')),
    iteration INTEGER NOT NULL,
    order_index INTEGER NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('done','failed','cancelled','overheat')),
    total_ms REAL,
    load_ms REAL,
    text_ms REAL,
    sample_ms REAL,
    vae_ms REAL,
    save_ms REAL,
    ram_peak REAL,
    gtt_peak REAL,
    swap_peak REAL,
    temp_peak REAL,
    image_id TEXT,
    image_sha256 TEXT,
    ssim REAL,
    psnr REAL,
    error TEXT,
    raw_metrics TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX benchmark_runs_order ON benchmark_runs(benchmark_id, order_index);
