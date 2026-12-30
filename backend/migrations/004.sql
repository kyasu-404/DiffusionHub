CREATE TABLE gallery (
    id TEXT PRIMARY KEY,
    job_id TEXT UNIQUE REFERENCES jobs(id),
    mode TEXT NOT NULL CHECK(mode IN ('mock','external')),
    created TEXT NOT NULL,
    profile TEXT NOT NULL,
    search TEXT NOT NULL,
    digest TEXT NOT NULL,
    metadata TEXT NOT NULL,
    favorite INTEGER NOT NULL DEFAULT 0,
    trash INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX gallery_page ON gallery(mode,trash,created DESC,id DESC);
CREATE INDEX gallery_digest ON gallery(digest);
CREATE TABLE collections (id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL);
CREATE TABLE memberships (
    image_id TEXT NOT NULL REFERENCES gallery(id),
    collection_id INTEGER NOT NULL REFERENCES collections(id),
    PRIMARY KEY(image_id,collection_id)
);
