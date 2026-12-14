-- PostgreSQL schema for the photo restoration history (FR-12, FR-13).
-- Safe to run repeatedly. RestorationStorage applies it automatically on connect.

CREATE TABLE IF NOT EXISTS restoration_jobs (
    id              BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    source_name     TEXT        NOT NULL,             -- uploaded file name or sample name
    width           INTEGER     NOT NULL,             -- size that was processed (after any resize)
    height          INTEGER     NOT NULL,
    output_width    INTEGER     NOT NULL,
    output_height   INTEGER     NOT NULL,
    job_dir         TEXT        NOT NULL,             -- folder with original.png, result.png, mask.png
    analysis        JSONB       NOT NULL,             -- measurements and suggestions
    steps           JSONB       NOT NULL,             -- {step: params} in the order they ran
    step_ms         JSONB       NOT NULL,             -- {step: milliseconds}
    total_ms        DOUBLE PRECISION NOT NULL,
    synthetic       JSONB,                            -- degradation parameters (evaluation mode only)
    metrics         JSONB,                            -- PSNR/SSIM/IoU (evaluation mode only)
    device          TEXT
);

CREATE INDEX IF NOT EXISTS restoration_jobs_created_idx ON restoration_jobs (created_at);
