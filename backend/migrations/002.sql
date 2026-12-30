ALTER TABLE jobs RENAME TO legacy_jobs;
CREATE TABLE jobs (
    id TEXT PRIMARY KEY,
    snapshot TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN
        ('queued','running','cancelling','cancelled','done','failed','review')),
    progress INTEGER NOT NULL DEFAULT 0,
    position INTEGER NOT NULL,
    engine_id TEXT UNIQUE,
    error TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    finished_at INTEGER
);
INSERT INTO jobs(id,snapshot,status,progress,position,created_at,finished_at)
SELECT id, legacy_snapshot(prompt,profile,seed),
       CASE WHEN status='running' THEN 'review' ELSE status END,
       progress,rowid,created_at,rowid FROM legacy_jobs;
CREATE UNIQUE INDEX single_active ON jobs((1)) WHERE status IN ('running','cancelling');
CREATE INDEX waiting ON jobs(status,position);
CREATE TRIGGER frozen BEFORE UPDATE OF snapshot ON jobs
BEGIN SELECT RAISE(ABORT,'immutable snapshot'); END;

CREATE TABLE commands (key TEXT PRIMARY KEY, payload TEXT NOT NULL, response TEXT NOT NULL);
CREATE TABLE queue (id INTEGER PRIMARY KEY CHECK(id=1), paused INTEGER NOT NULL, revision INTEGER NOT NULL);
INSERT INTO queue VALUES(1,0,(SELECT count(*) FROM jobs));
CREATE TRIGGER added AFTER INSERT ON jobs
BEGIN UPDATE queue SET revision=revision+1; END;
CREATE TRIGGER changed AFTER UPDATE ON jobs
BEGIN UPDATE queue SET revision=revision+1; END;
