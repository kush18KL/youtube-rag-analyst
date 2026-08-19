"""
Fetches transcripts for YouTube videos and normalizes them into
timestamped segments we can chunk and embed later.
"""

import re
from dataclasses import dataclass

from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import (
    NoTranscriptFound,
    TranscriptsDisabled,
    VideoUnavailable,
)


class TranscriptError(Exception):
    """Raised when a transcript cannot be fetched for a given video."""


@dataclass
class TranscriptSegment:
    text: str
    start: float  # seconds
    duration: float


def extract_video_id(url_or_id: str) -> str:
    """
    Accepts a full YouTube URL (watch, youtu.be, shorts, embed) or a
    bare 11-character video id, and returns the video id.
    """
    url_or_id = url_or_id.strip()

    # Already looks like a bare video id
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", url_or_id):
        return url_or_id

    patterns = [
        r"(?:v=|/videos/|embed/|youtu\.be/|/shorts/|/v/)([A-Za-z0-9_-]{11})",
    ]
    for pattern in patterns:
        match = re.search(pattern, url_or_id)
        if match:
            return match.group(1)

    raise TranscriptError(
        f"Could not extract a video id from '{url_or_id}'. "
        "Paste a standard YouTube URL or the 11-character video id."
    )


def fetch_transcript(
    url_or_id: str, preferred_languages: list[str] | None = None
) -> list[TranscriptSegment]:
    """
    Fetches the transcript for a video, preferring the given language
    codes and falling back to any available (including auto-generated)
    transcript if none of them match.

    Note: youtube-transcript-api v1.0+ uses an instance-based API
    (`YouTubeTranscriptApi().list(...)` / `.fetch(...)`) rather than the
    old classmethods (`list_transcripts` / static `.fetch`).
    """
    video_id = extract_video_id(url_or_id)
    preferred_languages = preferred_languages or ["en", "en-US", "en-GB"]

    api = YouTubeTranscriptApi()

    try:
        transcript_list = api.list(video_id)
        try:
            transcript = transcript_list.find_transcript(preferred_languages)
        except NoTranscriptFound:
            # Fall back to whatever is available and translate if possible
            transcript = next(iter(transcript_list))
            if transcript.is_translatable:
                transcript = transcript.translate("en")

        fetched = transcript.fetch()

    except TranscriptsDisabled as exc:
        raise TranscriptError(
            "Transcripts are disabled for this video."
        ) from exc
    except VideoUnavailable as exc:
        raise TranscriptError("This video is unavailable.") from exc
    except Exception as exc:  # noqa: BLE001 - surface a clean error to the UI
        raise TranscriptError(f"Failed to fetch transcript: {exc}") from exc

    return [
        TranscriptSegment(text=snippet.text, start=snippet.start, duration=snippet.duration)
        for snippet in fetched
    ]


def format_timestamp(seconds: float) -> str:
    """Formats seconds as HH:MM:SS (omitting hours when zero)."""
    total = int(seconds)
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hrs:
        return f"{hrs:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"