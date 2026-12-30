CREATE TABLE memberships_backup (
    image_id TEXT NOT NULL,
    collection_id INTEGER NOT NULL
);
INSERT INTO memberships_backup(image_id, collection_id)
SELECT image_id, collection_id FROM memberships;
DROP TABLE memberships;

CREATE TABLE gallery_new (
    id TEXT PRIMARY KEY,
    job_id TEXT UNIQUE REFERENCES jobs(id),
    mode TEXT NOT NULL CHECK(mode IN ('mock','external','managed')),
    created TEXT NOT NULL,
    profile TEXT NOT NULL,
    search TEXT NOT NULL,
    digest TEXT NOT NULL,
    metadata TEXT NOT NULL,
    favorite INTEGER NOT NULL DEFAULT 0,
    trash INTEGER NOT NULL DEFAULT 0
);
INSERT INTO gallery_new SELECT * FROM gallery;
DROP TABLE gallery;
ALTER TABLE gallery_new RENAME TO gallery;
CREATE INDEX gallery_page ON gallery(mode,trash,created DESC,id DESC);
CREATE INDEX gallery_digest ON gallery(digest);

CREATE TABLE memberships (
    image_id TEXT NOT NULL REFERENCES gallery(id),
    collection_id INTEGER NOT NULL REFERENCES collections(id),
    PRIMARY KEY(image_id,collection_id)
);
INSERT INTO memberships(image_id, collection_id)
SELECT image_id, collection_id FROM memberships_backup;
DROP TABLE memberships_backup;
