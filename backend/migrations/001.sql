CREATE TABLE jobs (
    id TEXT PRIMARY KEY,
    prompt TEXT NOT NULL,
    profile TEXT NOT NULL,
    seed INTEGER NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('running','done','failed')),
    progress INTEGER NOT NULL,
    png BLOB,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
