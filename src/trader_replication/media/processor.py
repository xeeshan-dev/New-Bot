"""Resumable, idempotent media processing orchestrator."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import ValidationError

from trader_replication.config.settings import DenseWindowConfig, Settings
from trader_replication.ingestion.catalog import VideoCatalog
from trader_replication.logging import get_logger
from trader_replication.media.ffmpeg import extract_audio, extract_frames, extract_frames_window
from trader_replication.media.ffprobe import MediaProcessingError, probe_video
from trader_replication.schemas.media import ExtractedFrame, MediaManifest


class MediaProcessor:
    """Coordinate probing, audio extraction, frame sampling, and manifest persistence."""

    def __init__(self, settings: Settings, catalog: VideoCatalog) -> None:
        self.settings = settings
        self.catalog = catalog
        self.logger = get_logger("trader_replication.media")

    def _build_extraction_params(
        self,
        interval_seconds: float,
        dense_windows: list[DenseWindowConfig],
    ) -> dict[str, Any]:
        media = self.settings.media
        return {
            "audio": {
                "sample_rate_hz": media.audio.sample_rate_hz,
                "channels": media.audio.channels,
                "format": media.audio.format,
                "codec": media.audio.codec,
                "preserve_original_audio": media.audio.preserve_original_audio,
            },
            "frames": {
                "interval_seconds": interval_seconds,
                "image_format": media.frames.image_format,
                "quality": media.frames.quality,
                "dense_windows": [w.model_dump() for w in dense_windows],
            },
        }

    @staticmethod
    def _manifest_is_valid(manifest: MediaManifest, expected_params: dict[str, Any]) -> bool:
        if manifest.extraction_params != expected_params:
            return False
        if manifest.audio is not None:
            if not manifest.audio.asr_audio_path.exists():
                return False
            orig = manifest.audio.original_audio_path
            if orig is not None and not orig.exists():
                return False
        return all(frame.frame_path.exists() for frame in manifest.frames)

    def process_video(
        self,
        video_id: str,
        *,
        interval_seconds: float | None = None,
        dense_windows: list[DenseWindowConfig] | None = None,
        force: bool = False,
    ) -> MediaManifest:
        """Process a cataloged video into ASR audio, original audio, and timestamped frames."""
        video = self.catalog.get_video(video_id)
        if video is None:
            raise MediaProcessingError(f"Video ID not found in catalog: {video_id}")
        if not video.local_path:
            raise MediaProcessingError(
                f"Video {video_id} has no local_path available for media processing."
            )

        source_path = Path(video.local_path)
        if not source_path.exists():
            raise MediaProcessingError(f"Source video file missing on disk: {source_path}")

        effective_interval = (
            interval_seconds
            if interval_seconds is not None
            else self.settings.media.frames.interval_seconds
        )
        effective_windows = (
            dense_windows if dense_windows is not None else self.settings.media.dense_windows
        )
        expected_params = self._build_extraction_params(effective_interval, effective_windows)

        interim_dir = self.settings.resolved_paths()["interim_dir"] / video_id
        manifest_path = interim_dir / "manifest.json"

        if not force and video.processing_status == "complete" and manifest_path.exists():
            try:
                existing = MediaManifest.model_validate_json(
                    manifest_path.read_text(encoding="utf-8")
                )
            except (ValidationError, OSError):
                existing = None
            if existing is not None and self._manifest_is_valid(existing, expected_params):
                self.logger.info(
                    "media_processing_skipped_already_complete",
                    extra={"video_id": video_id, "manifest_path": str(manifest_path)},
                )
                return existing

        self.catalog.update_status(video_id, "processing", error_message=None)

        try:
            probe_meta = video.probe_metadata or probe_video(
                source_path, ffprobe_bin=self.settings.media.ffprobe_bin
            )
            interim_dir.mkdir(parents=True, exist_ok=True)

            audio_cfg = self.settings.media.audio
            if force:
                asr_name = f"audio_{audio_cfg.sample_rate_hz // 1000}k_mono.{audio_cfg.format}"
                asr_file = interim_dir / asr_name
                if asr_file.exists():
                    asr_file.unlink()
                for old_orig in interim_dir.glob("audio_original.*"):
                    old_orig.unlink()

            audio_artifact = extract_audio(
                video_id=video_id,
                source_path=source_path,
                output_dir=interim_dir,
                probe_meta=probe_meta,
                ffmpeg_bin=self.settings.media.ffmpeg_bin,
                sample_rate_hz=audio_cfg.sample_rate_hz,
                channels=audio_cfg.channels,
                audio_format=audio_cfg.format,
                codec=audio_cfg.codec,
                preserve_original_audio=audio_cfg.preserve_original_audio,
            )

            frames_cfg = self.settings.media.frames
            frames = extract_frames(
                video_id=video_id,
                source_path=source_path,
                frames_dir=interim_dir / "frames",
                probe_meta=probe_meta,
                ffmpeg_bin=self.settings.media.ffmpeg_bin,
                interval_seconds=effective_interval,
                image_format=frames_cfg.image_format,
                quality=frames_cfg.quality,
            )

            # --- Dense sampling windows (optional, user-specified) ---
            dense_frames: list[ExtractedFrame] = []
            if effective_windows:
                dense_frames_dir = interim_dir / "frames_dense"
                offset = len(frames)
                for window in effective_windows:
                    self.logger.info(
                        "dense_window_extraction_starting",
                        extra={
                            "video_id": video_id,
                            "start_seconds": window.start_seconds,
                            "end_seconds": window.end_seconds,
                            "interval_seconds": window.interval_seconds,
                        },
                    )
                    window_frames = extract_frames_window(
                        video_id=video_id,
                        source_path=source_path,
                        frames_dir=dense_frames_dir,
                        probe_meta=probe_meta,
                        ffmpeg_bin=self.settings.media.ffmpeg_bin,
                        start_seconds=window.start_seconds,
                        end_seconds=window.end_seconds,
                        interval_seconds=window.interval_seconds,
                        image_format=frames_cfg.image_format,
                        quality=frames_cfg.quality,
                        frame_index_offset=offset,
                    )
                    dense_frames.extend(window_frames)
                    offset += len(window_frames)
            all_frames = frames + dense_frames

            manifest = MediaManifest(
                video_id=video_id,
                source_sha256=video.sha256,
                source_path=source_path,
                duration_seconds=probe_meta.duration_seconds,
                audio=audio_artifact,
                frames=all_frames,
                extraction_params=expected_params,
            )
            manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

            self.catalog.save_media_outputs(manifest, manifest_path)
            self.catalog.update_status(
                video_id,
                "complete",
                error_message=None,
                probe_metadata=probe_meta,
            )
            self.logger.info(
                "media_processing_completed",
                extra={
                    "video_id": video_id,
                    "frame_count": len(all_frames),
                    "has_audio": audio_artifact is not None,
                },
            )
            return manifest
        except Exception as exc:
            self.catalog.update_status(video_id, "failed", error_message=str(exc))
            self.logger.error(
                "media_processing_failed",
                extra={"video_id": video_id, "error": str(exc)},
            )
            if isinstance(exc, MediaProcessingError):
                raise
            raise MediaProcessingError(f"Media processing failed for {video_id}: {exc}") from exc
