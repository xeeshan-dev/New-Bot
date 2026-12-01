"""FFprobe metadata extraction and FFmpeg media processing."""

from trader_replication.media.ffmpeg import (
    extract_audio,
    extract_frames,
    extract_frames_window,
    parse_showinfo_output,
)
from trader_replication.media.ffprobe import MediaProcessingError, probe_video
from trader_replication.media.processor import MediaProcessor

__all__ = [
    "MediaProcessingError",
    "MediaProcessor",
    "extract_audio",
    "extract_frames",
    "extract_frames_window",
    "parse_showinfo_output",
    "probe_video",
]
