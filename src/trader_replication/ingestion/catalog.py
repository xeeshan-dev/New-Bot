"""SQLite catalog for source videos and extracted media artifacts."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from trader_replication.schemas.media import (
    AccessBasis,
    AudioArtifact,
    ExtractedFrame,
    IngestResult,
    MediaManifest,
    ProcessingStatus,
    SourceType,
    SourceVideo,
    VideoProbeMetadata,
)


def stable_video_id(sha256: str) -> str:
    """Derive a deterministic video ID from the source content SHA-256."""
    return f"vid_{sha256[:12]}"


class VideoCatalog:
    """Persistent SQLite catalog with SHA-256 deduplication and resumable state."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS videos (
                    video_id TEXT PRIMARY KEY,
                    sha256 TEXT UNIQUE NOT NULL,
                    source_url TEXT,
                    local_path TEXT,
                    title TEXT NOT NULL,
                    channel TEXT NOT NULL,
                    published_at TEXT,
                    duration_seconds REAL NOT NULL,
                    source_type TEXT NOT NULL,
                    access_basis TEXT NOT NULL,
                    processing_status TEXT NOT NULL,
                    probe_metadata_json TEXT,
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS media_artifacts (
                    video_id TEXT PRIMARY KEY REFERENCES videos(video_id) ON DELETE CASCADE,
                    asr_audio_path TEXT NOT NULL,
                    original_audio_path TEXT,
                    sample_rate_hz INTEGER NOT NULL,
                    channels INTEGER NOT NULL,
                    audio_format TEXT NOT NULL,
                    codec TEXT NOT NULL,
                    duration_seconds REAL NOT NULL,
                    manifest_path TEXT NOT NULL,
                    extraction_params_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS media_frames (
                    frame_id TEXT PRIMARY KEY,
                    video_id TEXT NOT NULL REFERENCES videos(video_id) ON DELETE CASCADE,
                    frame_index INTEGER NOT NULL,
                    timestamp_seconds REAL NOT NULL,
                    frame_path TEXT NOT NULL,
                    width INTEGER,
                    height INTEGER,
                    extraction_params_json TEXT NOT NULL,
                    UNIQUE(video_id, frame_index)
                );
                """
            )

    @staticmethod
    def _row_to_video(row: sqlite3.Row) -> SourceVideo:
        probe_raw = row["probe_metadata_json"]
        probe = VideoProbeMetadata.model_validate_json(probe_raw) if probe_raw else None
        return SourceVideo(
            video_id=row["video_id"],
            source_url=row["source_url"],
            local_path=row["local_path"],
            title=row["title"],
            channel=row["channel"],
            published_at=row["published_at"],
            duration_seconds=row["duration_seconds"],
            source_type=row["source_type"],
            access_basis=row["access_basis"],
            sha256=row["sha256"],
            processing_status=row["processing_status"],
            probe_metadata=probe,
            error_message=row["error_message"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )

    def get_video(self, video_id: str) -> SourceVideo | None:
        """Fetch a catalog entry by video_id."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM videos WHERE video_id = ?", (video_id,)
            ).fetchone()
        return self._row_to_video(row) if row else None

    def get_by_sha256(self, sha256: str) -> SourceVideo | None:
        """Fetch a catalog entry by content SHA-256."""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM videos WHERE sha256 = ?", (sha256,)).fetchone()
        return self._row_to_video(row) if row else None

    def list_videos(self) -> list[SourceVideo]:
        """List all cataloged source videos ordered by creation time."""
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM videos ORDER BY created_at ASC").fetchall()
        return [self._row_to_video(r) for r in rows]

    def register_video(
        self,
        *,
        sha256: str,
        title: str,
        local_path: str | None = None,
        source_url: str | None = None,
        channel: str = "unknown",
        published_at: str | None = None,
        duration_seconds: float = 0.0,
        source_type: SourceType = "unknown",
        access_basis: AccessBasis = "user_provided",
        probe_metadata: VideoProbeMetadata | None = None,
    ) -> IngestResult:
        """Insert a new video or return the existing entry if SHA-256 already exists."""
        existing = self.get_by_sha256(sha256)
        if existing is not None:
            return IngestResult(video=existing, deduplicated=True)

        now = datetime.now(tz=UTC)
        video = SourceVideo(
            video_id=stable_video_id(sha256),
            source_url=source_url,
            local_path=local_path,
            title=title,
            channel=channel,
            published_at=published_at,
            duration_seconds=duration_seconds,
            source_type=source_type,
            access_basis=access_basis,
            sha256=sha256,
            processing_status="queued",
            probe_metadata=probe_metadata,
            created_at=now,
            updated_at=now,
        )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO videos (
                    video_id, sha256, source_url, local_path, title, channel, published_at,
                    duration_seconds, source_type, access_basis, processing_status,
                    probe_metadata_json, error_message, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    video.video_id,
                    video.sha256,
                    video.source_url,
                    video.local_path,
                    video.title,
                    video.channel,
                    video.published_at,
                    video.duration_seconds,
                    video.source_type,
                    video.access_basis,
                    video.processing_status,
                    video.probe_metadata.model_dump_json() if video.probe_metadata else None,
                    video.error_message,
                    video.created_at.isoformat(),
                    video.updated_at.isoformat(),
                ),
            )
        return IngestResult(video=video, deduplicated=False)

    def update_status(
        self,
        video_id: str,
        status: ProcessingStatus,
        *,
        error_message: str | None = None,
        probe_metadata: VideoProbeMetadata | None = None,
    ) -> SourceVideo:
        """Update processing status and optional error or probe metadata."""
        now_iso = datetime.now(tz=UTC).isoformat()
        with self._connect() as conn:
            if probe_metadata is not None:
                cur = conn.execute(
                    """
                    UPDATE videos
                    SET processing_status = ?, error_message = ?, probe_metadata_json = ?,
                        duration_seconds = ?, updated_at = ?
                    WHERE video_id = ?
                    """,
                    (
                        status,
                        error_message,
                        probe_metadata.model_dump_json(),
                        probe_metadata.duration_seconds,
                        now_iso,
                        video_id,
                    ),
                )
            else:
                cur = conn.execute(
                    """
                    UPDATE videos
                    SET processing_status = ?, error_message = ?, updated_at = ?
                    WHERE video_id = ?
                    """,
                    (status, error_message, now_iso, video_id),
                )
            if cur.rowcount == 0:
                raise KeyError(f"Unknown video_id: {video_id}")
        updated = self.get_video(video_id)
        assert updated is not None
        return updated

    def save_media_outputs(self, manifest: MediaManifest, manifest_path: Path) -> None:
        """Persist extracted audio and timestamped frame records idempotently."""
        now_iso = datetime.now(tz=UTC).isoformat()
        with self._connect() as conn:
            if manifest.audio is not None:
                audio = manifest.audio
                conn.execute(
                    """
                    INSERT INTO media_artifacts (
                        video_id, asr_audio_path, original_audio_path, sample_rate_hz,
                        channels, audio_format, codec, duration_seconds, manifest_path,
                        extraction_params_json, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(video_id) DO UPDATE SET
                        asr_audio_path = excluded.asr_audio_path,
                        original_audio_path = excluded.original_audio_path,
                        sample_rate_hz = excluded.sample_rate_hz,
                        channels = excluded.channels,
                        audio_format = excluded.audio_format,
                        codec = excluded.codec,
                        duration_seconds = excluded.duration_seconds,
                        manifest_path = excluded.manifest_path,
                        extraction_params_json = excluded.extraction_params_json,
                        updated_at = excluded.updated_at
                    """,
                    (
                        manifest.video_id,
                        str(audio.asr_audio_path),
                        str(audio.original_audio_path) if audio.original_audio_path else None,
                        audio.sample_rate_hz,
                        audio.channels,
                        audio.audio_format,
                        audio.codec,
                        audio.duration_seconds,
                        str(manifest_path),
                        json.dumps(manifest.extraction_params, sort_keys=True),
                        now_iso,
                    ),
                )

            conn.execute("DELETE FROM media_frames WHERE video_id = ?", (manifest.video_id,))
            conn.executemany(
                """
                INSERT INTO media_frames (
                    frame_id, video_id, frame_index, timestamp_seconds, frame_path,
                    width, height, extraction_params_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        frame.frame_id,
                        frame.video_id,
                        frame.frame_index,
                        frame.timestamp_seconds,
                        str(frame.frame_path),
                        frame.width,
                        frame.height,
                        json.dumps(frame.extraction_params, sort_keys=True),
                    )
                    for frame in manifest.frames
                ],
            )

    def get_frames(self, video_id: str) -> list[ExtractedFrame]:
        """Return all persisted frames for a video ordered by frame_index."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM media_frames WHERE video_id = ? ORDER BY frame_index ASC",
                (video_id,),
            ).fetchall()
        return [
            ExtractedFrame(
                frame_id=row["frame_id"],
                video_id=row["video_id"],
                frame_index=row["frame_index"],
                timestamp_seconds=row["timestamp_seconds"],
                frame_path=Path(row["frame_path"]),
                width=row["width"],
                height=row["height"],
                extraction_params=json.loads(row["extraction_params_json"]),
            )
            for row in rows
        ]

    def get_audio_artifact(self, video_id: str) -> AudioArtifact | None:
        """Return persisted audio artifact metadata if present."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM media_artifacts WHERE video_id = ?", (video_id,)
            ).fetchone()
        if row is None:
            return None
        return AudioArtifact(
            video_id=row["video_id"],
            asr_audio_path=Path(row["asr_audio_path"]),
            original_audio_path=(
                Path(row["original_audio_path"]) if row["original_audio_path"] else None
            ),
            sample_rate_hz=row["sample_rate_hz"],
            channels=row["channels"],
            audio_format=row["audio_format"],
            codec=row["codec"],
            duration_seconds=row["duration_seconds"],
            extraction_params=json.loads(row["extraction_params_json"]),
        )
