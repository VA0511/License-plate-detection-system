-- PostgreSQL schema for VN ALPR Traffic Counter.
-- Safe to run repeatedly: every statement is IF NOT EXISTS.
-- EventStorage applies this file automatically on connect; you can also run it by hand:
--   psql "<connection url>" -f src/database/schema.sql

-- One processing run over one input source (FR-12: keeps the config used).
CREATE TABLE IF NOT EXISTS sessions (
    id                BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source_id         TEXT        NOT NULL,              -- file path, webcam:N or rtsp://***@host (no credentials)
    started_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    ended_at          TIMESTAMPTZ,
    frames_processed  INTEGER,
    processing_fps    DOUBLE PRECISION,
    frame_width       INTEGER,
    frame_height      INTEGER,
    device            TEXT,                              -- cpu / cuda:0 / auto
    config            JSONB       NOT NULL,              -- models, thresholds, counting line used
    status            TEXT        NOT NULL DEFAULT 'running'
                      CHECK (status IN ('running', 'completed', 'stopped', 'failed')),
    error             TEXT
);

-- One vehicle crossing the counting line (FR-05, FR-10).
-- Inserted at the moment of crossing; plate_* columns are filled in when the
-- multi-frame plate vote for that track is final.
CREATE TABLE IF NOT EXISTS events (
    id                  BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    session_id          BIGINT      NOT NULL REFERENCES sessions (id) ON DELETE CASCADE,
    occurred_at         TIMESTAMPTZ NOT NULL,            -- wall-clock time the frame was read
    source_id           TEXT        NOT NULL,
    frame_index         INTEGER     NOT NULL,
    position_seconds    DOUBLE PRECISION NOT NULL,       -- time inside the video/stream
    track_id            INTEGER     NOT NULL,
    vehicle_class       TEXT        NOT NULL,            -- motorcycle / car / bus / truck
    direction           TEXT        NOT NULL,            -- direction_positive / direction_negative label
    vehicle_confidence  REAL        NOT NULL,
    plate_text          TEXT,                            -- normalized plate, e.g. 51F-617.12 (NULL if unread)
    plate_raw           TEXT,                            -- OCR output before normalization (kept for audit, FR-08)
    plate_status        TEXT        NOT NULL DEFAULT 'pending'
                        CHECK (plate_status IN ('pending', 'confirmed', 'uncertain', 'unread')),
    plate_confidence    REAL,
    plate_observations  INTEGER     NOT NULL DEFAULT 0,  -- OCR reads that took part in the vote
    frame_image_path    TEXT,                            -- evidence images (FR-10)
    plate_crop_path     TEXT
);

CREATE INDEX IF NOT EXISTS events_session_idx  ON events (session_id);
CREATE INDEX IF NOT EXISTS events_occurred_idx ON events (occurred_at);
CREATE INDEX IF NOT EXISTS events_plate_idx    ON events (plate_text) WHERE plate_text IS NOT NULL;
