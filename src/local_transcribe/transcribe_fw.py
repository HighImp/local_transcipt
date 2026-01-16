"""Faster-Whisper transcription backend."""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from faster_whisper import WhisperModel
except ImportError:
    WhisperModel = None  # type: ignore

logger = logging.getLogger(__name__)


class TranscriptionResult:
    """Container for transcription results."""

    def __init__(
        self,
        segments: List[Dict[str, Any]],
        language: Optional[str] = None,
        language_probability: Optional[float] = None,
    ):
        """Initialize transcription result.

        :param segments: List of segment dictionaries with 'start', 'end', 'text'
        :param language: Detected language code
        :param language_probability: Confidence of language detection
        """
        self.segments = segments
        self.language = language
        self.language_probability = language_probability

    def to_text(self) -> str:
        """Convert to plain text transcript.

        :returns: Plain text transcript
        """
        return "\n".join(seg["text"].strip() for seg in self.segments)

    def to_srt(self) -> str:
        """Convert to SRT subtitle format.

        :returns: SRT formatted subtitles
        """
        lines = []
        for i, seg in enumerate(self.segments, 1):
            start = self._format_timestamp(seg["start"])
            end = self._format_timestamp(seg["end"])
            text = seg["text"].strip()
            lines.append(f"{i}\n{start} --> {end}\n{text}\n")
        return "\n".join(lines)

    def to_vtt(self) -> str:
        """Convert to WebVTT subtitle format.

        :returns: WebVTT formatted subtitles
        """
        lines = ["WEBVTT\n"]
        for seg in self.segments:
            start = self._format_timestamp(seg["start"], vtt=True)
            end = self._format_timestamp(seg["end"], vtt=True)
            text = seg["text"].strip()
            lines.append(f"{start} --> {end}\n{text}\n")
        return "\n".join(lines)

    def to_json(self) -> Dict[str, Any]:
        """Convert to JSON format.

        :returns: Dictionary with transcription data
        """
        return {
            "language": self.language,
            "language_probability": self.language_probability,
            "segments": self.segments,
        }

    @staticmethod
    def _format_timestamp(seconds: float, vtt: bool = False) -> str:
        """Format timestamp for SRT or VTT.

        :param seconds: Time in seconds
        :param vtt: If True, use VTT format (with .), else SRT format (with ,)
        :returns: Formatted timestamp string
        """
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        millis = int((seconds % 1) * 1000)
        sep = "." if vtt else ","
        return f"{hours:02d}:{minutes:02d}:{secs:02d}{sep}{millis:03d}"


class FasterWhisperTranscriber:
    """Transcription engine using faster-whisper."""

    def __init__(
        self,
        model_size: str = "large-v3",
        device: str = "cuda",
        compute_type: str = "float16",
        beam_size: int = 5,
        vad_filter: bool = True,
    ):
        """Initialize faster-whisper transcriber.

        :param model_size: Whisper model size (tiny, base, small, medium, large-v3)
        :param device: Device to use (cuda or cpu)
        :param compute_type: Compute type (float16, float32, int8)
        :param beam_size: Beam size for decoding
        :param vad_filter: Enable VAD (Voice Activity Detection) filtering
        :raises RuntimeError: If faster-whisper is not installed
        """
        if WhisperModel is None:
            raise RuntimeError(
                "faster-whisper is not installed. Install it with: pip install faster-whisper"
            )

        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.beam_size = beam_size
        self.vad_filter = vad_filter
        self._model: Optional[WhisperModel] = None

    def load_model(self) -> None:
        """Load the Whisper model (lazy loading)."""
        if self._model is None:
            logger.info(f"Loading Whisper model: {self.model_size} on {self.device}")
            try:
                self._model = WhisperModel(
                    self.model_size,
                    device=self.device,
                    compute_type=self.compute_type,
                )
                logger.info("Model loaded successfully")
            except Exception as e:
                logger.error(f"Failed to load model: {e}")
                if "out of memory" in str(e).lower() or "cuda" in str(e).lower():
                    raise RuntimeError(
                        f"GPU out of memory with model {self.model_size}. "
                        "Try a smaller model (e.g., --model medium) or use CPU."
                    ) from e
                raise

    def transcribe(
        self,
        audio_path: Path,
        language: Optional[str] = None,
        task: str = "transcribe",
    ) -> TranscriptionResult:
        """Transcribe audio file.

        :param audio_path: Path to audio file (WAV format recommended)
        :param language: Language code (e.g., 'en', 'de'). If None, auto-detect
        :param task: Task type ('transcribe' or 'translate')
        :returns: TranscriptionResult object
        :raises RuntimeError: If model is not loaded or transcription fails
        """
        if self._model is None:
            self.load_model()

        logger.info(f"Transcribing {audio_path} (language: {language or 'auto'})")

        try:
            segments, info = self._model.transcribe(
                str(audio_path),
                language=language,
                task=task,
                beam_size=self.beam_size,
                vad_filter=self.vad_filter,
            )

            # Convert generator to list and extract text
            segment_list = []
            for segment in segments:
                segment_list.append(
                    {
                        "start": segment.start,
                        "end": segment.end,
                        "text": segment.text,
                    }
                )

            result = TranscriptionResult(
                segments=segment_list,
                language=info.language,
                language_probability=info.language_probability,
            )

            logger.info(
                f"Transcription complete. Language: {info.language} "
                f"(probability: {info.language_probability:.2f}), "
                f"Segments: {len(segment_list)}"
            )

            return result

        except Exception as e:
            logger.error(f"Transcription failed: {e}")
            raise RuntimeError(f"Transcription failed: {e}") from e

