CREATE TABLE gallery_purges (
    id TEXT PRIMARY KEY,
    digest TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    completed INTEGER NOT NULL DEFAULT 0,
    last_error TEXT
);
CREATE INDEX gallery_purges_pending ON gallery_purges(completed);
CREATE INDEX gallery_purges_digest ON gallery_purges(digest);
ALTER TABLE queue ADD COLUMN gallery_revision INTEGER NOT NULL DEFAULT 0;
