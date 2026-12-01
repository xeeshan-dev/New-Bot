"""Unit tests for video catalog, SHA-256 deduplication, and ingestion."""

from __future__ import annotations

from pathlib import Path

import pytest

from trader_replication.ingestion import (
    IngestionError,
    VideoCatalog,
    compute_sha256,
    download_permitted_video,
    ingest_local_video,
)
from trader_replication.schemas.media import VideoProbeMetadata


def _fake_probe(_path: Path, _ffprobe: str) -> VideoProbeMetadata:
    return VideoProbeMetadata(
        duration_seconds=12.5,
        format_name="mp4",
        has_video=True,
        has_audio=True,
        video_codec="h264",
        width=1280,
        height=720,
        fps=30.0,
        audio_codec="aac",
        audio_sample_rate=44100,
        audio_channels=2,
        tags={"title": "Probed Title"},
    )


def test_ingest_local_video_and_deduplicate(tmp_path: Path) -> None:
    video_file = tmp_path / "sample.mp4"
    video_file.write_bytes(b"synthetic-video-payload-v1")
    before_bytes = video_file.read_bytes()

    catalog = VideoCatalog(tmp_path / "catalog.sqlite")
    first = ingest_local_video(
        catalog,
        video_file,
        channel="TraderUrdu",
        source_type="tutorial",
        probe_fn=_fake_probe,
    )
    assert first.deduplicated is False
    assert first.video.title == "Probed Title"
    assert first.video.duration_seconds == 12.5
    assert first.video.processing_status == "queued"
    assert first.video.sha256 == compute_sha256(video_file)

    second = ingest_local_video(
        catalog,
        video_file,
        title="Ignored Duplicate Title",
        probe_fn=_fake_probe,
    )
    assert second.deduplicated is True
    assert second.video.video_id == first.video.video_id
    assert len(catalog.list_videos()) == 1
    assert video_file.read_bytes() == before_bytes


def test_ingest_missing_file_raises(tmp_path: Path) -> None:
    catalog = VideoCatalog(tmp_path / "catalog.sqlite")
    with pytest.raises(IngestionError):
        ingest_local_video(catalog, tmp_path / "missing.mp4", probe_fn=_fake_probe)


def test_download_permitted_video_enforces_policy_and_optional_yt_dlp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(IngestionError, match="permitted_download"):
        download_permitted_video(
            "https://example.com/video",
            tmp_path,
            allow_yt_dlp=True,
            access_basis="user_provided",
        )

    with pytest.raises(IngestionError, match="disabled"):
        download_permitted_video(
            "https://example.com/video",
            tmp_path,
            allow_yt_dlp=False,
            access_basis="permitted_download",
        )

    monkeypatch.setattr("trader_replication.ingestion.service.shutil.which", lambda _name: None)
    with pytest.raises(IngestionError, match="yt-dlp is not installed"):
        download_permitted_video(
            "https://example.com/video",
            tmp_path,
            allow_yt_dlp=True,
            access_basis="permitted_download",
        )
