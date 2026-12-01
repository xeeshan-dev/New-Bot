"""Video ingestion service for local files and optional permitted downloads."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

from trader_replication.ingestion.catalog import VideoCatalog
from trader_replication.media.ffprobe import MediaProcessingError, probe_video
from trader_replication.schemas.media import (
    AccessBasis,
    IngestResult,
    SourceType,
    VideoProbeMetadata,
)


class IngestionError(RuntimeError):
    """Raised when a video source cannot be validated, accessed, or cataloged."""


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file without loading it entirely into memory."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def ingest_local_video(
    catalog: VideoCatalog,
    video_path: Path,
    *,
    title: str | None = None,
    channel: str = "unknown",
    published_at: str | None = None,
    source_type: SourceType = "unknown",
    source_url: str | None = None,
    access_basis: AccessBasis = "user_provided",
    ffprobe_bin: str = "ffprobe",
    probe_fn: Callable[[Path, str], VideoProbeMetadata] = probe_video,
) -> IngestResult:
    """Register a user-provided local video file into the catalog idempotently.

    Never modifies or overwrites the original media file.
    """
    resolved = video_path.expanduser().resolve()
    if not resolved.exists() or not resolved.is_file():
        raise IngestionError(f"Local video file not found: {resolved}")

    sha256 = compute_sha256(resolved)
    existing = catalog.get_by_sha256(sha256)
    if existing is not None:
        return IngestResult(video=existing, deduplicated=True)

    try:
        probe_meta = probe_fn(resolved, ffprobe_bin)
    except MediaProcessingError as exc:
        raise IngestionError(f"Failed to probe video metadata: {exc}") from exc

    resolved_title = title or probe_meta.tags.get("title") or resolved.stem
    return catalog.register_video(
        sha256=sha256,
        title=resolved_title,
        local_path=str(resolved),
        source_url=source_url,
        channel=channel,
        published_at=published_at,
        duration_seconds=probe_meta.duration_seconds,
        source_type=source_type,
        access_basis=access_basis,
        probe_metadata=probe_meta,
    )


def download_permitted_video(
    source_url: str,
    output_dir: Path,
    *,
    allow_yt_dlp: bool = False,
    access_basis: AccessBasis = "user_provided",
    yt_dlp_bin: str = "yt-dlp",
) -> Path:
    """Optionally download a permitted URL via yt-dlp when explicitly authorized.

    yt-dlp is NOT a required dependency. Access controls are never bypassed.
    """
    if access_basis != "permitted_download":
        raise IngestionError(
            "URL download requires access_basis='permitted_download' confirming authorization."
        )
    if not allow_yt_dlp:
        raise IngestionError(
            "yt-dlp acquisition is disabled in configuration "
            "(media.acquisition.allow_yt_dlp=false)."
        )
    resolved_bin = shutil.which(yt_dlp_bin)
    if resolved_bin is None:
        raise IngestionError(
            "yt-dlp is not installed on PATH. Supply a local video file or install yt-dlp."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    output_template = str(output_dir / "%(id)s.%(ext)s")
    cmd = [
        resolved_bin,
        "--no-playlist",
        "--print",
        "after_move:filepath",
        "-o",
        output_template,
        source_url,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        stderr = proc.stderr.strip() or "yt-dlp failed"
        raise IngestionError(f"Permitted download failed for {source_url}: {stderr}")

    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if not lines:
        raise IngestionError(f"yt-dlp did not report an output filepath for {source_url}")
    downloaded = Path(lines[-1]).resolve()
    if not downloaded.exists():
        raise IngestionError(f"Downloaded file missing on disk: {downloaded}")
    return downloaded
