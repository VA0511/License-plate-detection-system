"""Restoration history in PostgreSQL plus image files on disk (FR-12, FR-13).

The connection URL is read from an environment variable (``database.url_env`` in the
config, default ``ALPR_DATABASE_URL``, a name kept from the earlier project so existing
setups keep working) so passwords never live in Git. Images are written to
``<output_dir>/job_<id>/`` and the folder is removed when a job is deleted.
"""

from __future__ import annotations

import csv
import io
import os
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import psycopg
from psycopg import sql
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

SCHEMA_PATH = Path(__file__).with_name("schema.sql")
DEFAULT_URL_ENV = "ALPR_DATABASE_URL"


class StorageError(RuntimeError):
    """Raised when the database is not configured or cannot be reached."""


def mask_database_url(url: str) -> str:
    """Hide the password in a connection URL so it can be logged or shown."""
    if "://" not in url or "@" not in url:
        return url
    scheme, rest = url.split("://", 1)
    credentials, host = rest.rsplit("@", 1)
    return f"{scheme}://{credentials.split(':', 1)[0]}:***@{host}"
CSV_COLUMNS = ["id", "created_at", "source_name", "width", "height", "output_width", "output_height", "total_ms",
               "steps", "psnr_before", "psnr_after", "psnr_gain", "ssim_before", "ssim_after", "ssim_gain",
               "mask_iou"]


@dataclass
class JobFiles:
    original: Path
    result: Path
    mask: Path | None
    clean: Path | None


class RestorationStorage:
    def __init__(self, url: str, output_dir: str | Path, root_dir: str | Path, schema: str = "public",
                 connect_timeout: int = 5) -> None:
        if not url:
            raise StorageError("PostgreSQL connection URL is empty.")
        self.output_dir = Path(output_dir)
        self.root_dir = Path(root_dir)
        try:
            self._connection = psycopg.connect(url, autocommit=True, row_factory=dict_row,
                                               connect_timeout=connect_timeout)
        except psycopg.OperationalError as error:
            raise StorageError(f"Cannot connect to PostgreSQL at {mask_database_url(url)}: {error}") from error
        self._connection.execute(sql.SQL("SET search_path TO {}").format(sql.Identifier(schema)))
        self._connection.execute(SCHEMA_PATH.read_text(encoding="utf-8"))

    @classmethod
    def from_config(cls, config: dict, root_dir: str | Path) -> "RestorationStorage":
        database = config.get("database", {})
        env_name = database.get("url_env", DEFAULT_URL_ENV)
        url = os.environ.get(env_name)
        if not url:
            raise StorageError(f"Environment variable {env_name} is not set (PostgreSQL URL).")
        output_dir = Path(config.get("restoration", {}).get("output_dir", "data/outputs/restoration"))
        if not output_dir.is_absolute():
            output_dir = Path(root_dir) / output_dir
        return cls(url, output_dir, root_dir, schema=database.get("schema", "public"))

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> "RestorationStorage":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    # ------------------------------------------------------------------ write

    def save_job(self, source_name: str, original: np.ndarray, result, analysis: dict,
                 synthetic: dict | None = None, metrics: dict | None = None, clean: np.ndarray | None = None,
                 device: str | None = None) -> int:
        """Insert the job, then write its images; the row is removed again if writing the files fails."""
        steps = result.settings()
        step_ms = {step.key: round(step.milliseconds, 1) for step in result.steps}
        row = self._connection.execute(
            "INSERT INTO restoration_jobs (source_name, width, height, output_width, output_height, job_dir, "
            "analysis, steps, step_ms, total_ms, synthetic, metrics, device) "
            "VALUES (%s, %s, %s, %s, %s, '', %s, %s, %s, %s, %s, %s, %s) RETURNING id",
            (source_name, original.shape[1], original.shape[0], result.final.shape[1], result.final.shape[0],
             Jsonb(analysis), Jsonb(steps), Jsonb(step_ms), result.total_milliseconds,
             Jsonb(synthetic) if synthetic is not None else None, Jsonb(metrics) if metrics is not None else None,
             device),
        ).fetchone()
        job_id = int(row["id"])
        job_dir = self.output_dir / f"job_{job_id:05d}"
        try:
            job_dir.mkdir(parents=True, exist_ok=True)
            self._write(job_dir / "original.png", original)
            self._write(job_dir / "result.png", result.final)
            if result.mask is not None:
                self._write(job_dir / "mask.png", result.mask)
            if clean is not None:
                self._write(job_dir / "clean.png", clean)
        except Exception:
            shutil.rmtree(job_dir, ignore_errors=True)
            self._connection.execute("DELETE FROM restoration_jobs WHERE id = %s", (job_id,))
            raise
        self._connection.execute("UPDATE restoration_jobs SET job_dir = %s WHERE id = %s",
                                 (self._relative(job_dir), job_id))
        return job_id

    def delete_job(self, job_id: int) -> bool:
        row = self._connection.execute("DELETE FROM restoration_jobs WHERE id = %s RETURNING job_dir",
                                       (job_id,)).fetchone()
        if row is None:
            return False
        if row["job_dir"]:
            shutil.rmtree(self._absolute(row["job_dir"]), ignore_errors=True)
        return True

    # ------------------------------------------------------------------ read

    def jobs(self) -> list[dict]:
        return self._connection.execute("SELECT * FROM restoration_jobs ORDER BY id DESC").fetchall()

    def job(self, job_id: int) -> dict | None:
        return self._connection.execute("SELECT * FROM restoration_jobs WHERE id = %s", (job_id,)).fetchone()

    def files(self, job: dict) -> JobFiles:
        folder = self._absolute(job["job_dir"])
        optional = lambda name: (folder / name) if (folder / name).is_file() else None  # noqa: E731
        return JobFiles(folder / "original.png", folder / "result.png", optional("mask.png"), optional("clean.png"))

    def export_csv(self) -> bytes:
        """All jobs as CSV (UTF-8 with BOM for Excel), metrics flattened into columns (FR-15)."""
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for job in self.jobs():
            row = {**job, **(job["metrics"] or {})}
            row["steps"] = " > ".join(job["steps"])
            row["created_at"] = job["created_at"].isoformat() if isinstance(job["created_at"], datetime) else ""
            writer.writerow(row)
        return buffer.getvalue().encode("utf-8-sig")

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _write(path: Path, image: np.ndarray) -> None:
        if not cv2.imwrite(str(path), image):
            raise OSError(f"Could not write {path}")

    def _relative(self, path: Path) -> str:
        try:
            return path.relative_to(self.root_dir).as_posix()
        except ValueError:
            return path.as_posix()

    def _absolute(self, stored: str) -> Path:
        path = Path(stored)
        return path if path.is_absolute() else self.root_dir / path
