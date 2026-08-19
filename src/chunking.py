"""
Groups raw transcript segments (usually a few seconds each) into
larger, overlapping chunks suitable for embedding — each chunk keeps
the timestamp of its first segment so answers can cite "where" in the
video they came from.
"""

from dataclasses import dataclass

from src.transcript_fetcher import TranscriptSegment


@dataclass
class TranscriptChunk:
    text: str
    start: float
    end: float


def chunk_transcript(
    segments: list[TranscriptSegment],
    target_chars: int = 900,
    overlap_segments: int = 2,
) -> list[TranscriptChunk]:
    """
    Greedily merges consecutive segments until a chunk reaches
    ~target_chars, then starts the next chunk a few segments back
    (overlap) so context isn't lost at chunk boundaries.
    """
    if not segments:
        return []

    chunks: list[TranscriptChunk] = []
    i = 0
    n = len(segments)

    while i < n:
        buf_text: list[str] = []
        buf_len = 0
        start_time = segments[i].start
        end_time = segments[i].start + segments[i].duration
        j = i

        while j < n and buf_len < target_chars:
            buf_text.append(segments[j].text)
            buf_len += len(segments[j].text) + 1
            end_time = segments[j].start + segments[j].duration
            j += 1

        chunks.append(
            TranscriptChunk(text=" ".join(buf_text).strip(), start=start_time, end=end_time)
        )

        if j >= n:
            break
        # step forward, backing up `overlap_segments` for continuity
        i = max(j - overlap_segments, i + 1)

    return chunks
