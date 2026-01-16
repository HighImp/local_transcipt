"""Optional WhisperX diarization integration."""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# Optional import - will be None if whisperx is not installed
try:
    import whisperx
except ImportError:
    whisperx = None  # type: ignore


class DiarizationResult:
    """Container for diarization results with speaker labels."""

    def __init__(self, segments: List[Dict[str, Any]]):
        """Initialize diarization result.

        :param segments: List of segment dictionaries with 'start', 'end', 'text', 'speaker'
        """
        self.segments = segments

    def to_text(self) -> str:
        """Convert to human-readable text with speaker labels.

        :returns: Plain text with speaker labels
        """
        lines = []
        for seg in self.segments:
            speaker = seg.get("speaker", "UNKNOWN")
            text = seg.get("text", "").strip()
            start = seg.get("start", 0.0)
            lines.append(f"[{speaker}] ({start:.1f}s): {text}")
        return "\n".join(lines)

    def to_json(self) -> Dict[str, Any]:
        """Convert to JSON format.

        :returns: Dictionary with diarized segments
        """
        return {"segments": self.segments}


def check_diarization_available() -> bool:
    """Check if WhisperX diarization is available.

    :returns: True if whisperx is installed, False otherwise
    """
    return whisperx is not None


def diarize(
    audio_path: Path,
    transcription_segments: List[Dict[str, Any]],
    language: str = "en",
    model_name: str = "pyannote/speaker-diarization-3.1",
    hf_token: Optional[str] = None,
) -> DiarizationResult:
    """Perform speaker diarization on transcribed audio.

    :param audio_path: Path to audio file
    :param transcription_segments: List of transcription segments from faster-whisper
    :param language: Language code (e.g., 'en', 'de')
    :param model_name: Pyannote diarization model name
    :param hf_token: Optional Hugging Face token (may be required for model access)
    :returns: DiarizationResult with speaker labels
    :raises RuntimeError: If whisperx is not installed or diarization fails
    """
    if not check_diarization_available():
        raise RuntimeError(
            "WhisperX is not installed. Install it with: pip install whisperx\n"
            "You may also need to accept model licenses and provide a Hugging Face token."
        )

    logger.info(f"Starting diarization for {audio_path}")

    try:
        # Load diarization model
        diarize_model = whisperx.DiarizationPipeline(
            use_auth_token=hf_token,
            model_name=model_name,
        )

        # Prepare audio
        audio = whisperx.load_audio(str(audio_path))

        # Run diarization
        diarize_segments = diarize_model(audio, min_speakers=1, max_speakers=None)

        # Merge transcription with diarization
        result_segments = []
        for seg in transcription_segments:
            # Find overlapping diarization segment
            speaker = "SPEAKER_00"
            seg_start = seg["start"]
            seg_end = seg["end"]

            # Find the diarization segment that overlaps most with this transcription segment
            best_overlap = 0.0
            for diar_seg in diarize_segments:
                diar_start = diar_seg["start"]
                diar_end = diar_seg["end"]

                # Calculate overlap
                overlap_start = max(seg_start, diar_start)
                overlap_end = min(seg_end, diar_end)
                overlap = max(0.0, overlap_end - overlap_start)

                if overlap > best_overlap:
                    best_overlap = overlap
                    speaker = diar_seg.get("speaker", "SPEAKER_00")

            result_segments.append(
                {
                    "start": seg_start,
                    "end": seg_end,
                    "text": seg["text"],
                    "speaker": speaker,
                }
            )

        num_speakers = len(set(s["speaker"] for s in result_segments))
        logger.info(f"Diarization complete. Found {num_speakers} speakers")

        return DiarizationResult(segments=result_segments)

    except Exception as e:
        logger.error(f"Diarization failed: {e}")
        raise RuntimeError(f"Diarization failed: {e}") from e

