"""Audio processing and FFmpeg integration."""

import logging
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def check_ffmpeg() -> bool:
    """Check if FFmpeg is available in the system.

    :returns: True if FFmpeg is available, False otherwise
    """
    try:
        subprocess.run(
            ["ffmpeg", "-version"],
            capture_output=True,
            check=True,
        )
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


def decode_audio_to_wav(
    input_path: Path,
    output_path: Optional[Path] = None,
    sample_rate: int = 16000,
    channels: int = 1,
) -> Path:
    """Decode audio/video file to WAV format using FFmpeg.

    :param input_path: Path to input audio/video file
    :param output_path: Optional output path. If None, creates temporary file
    :param sample_rate: Target sample rate in Hz (default: 16000)
    :param channels: Number of audio channels (default: 1 for mono)
    :returns: Path to decoded WAV file
    :raises RuntimeError: If FFmpeg is not available or decoding fails
    """
    if not check_ffmpeg():
        raise RuntimeError("FFmpeg is not available. Please install it: sudo apt install ffmpeg")

    if output_path is None:
        output_file = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        output_path = Path(output_file.name)
        output_file.close()

    logger.info(f"Decoding {input_path} to {output_path}")

    cmd = [
        "ffmpeg",
        "-i",
        str(input_path),
        "-vn",  # No video
        "-ac",
        str(channels),  # Audio channels
        "-ar",
        str(sample_rate),  # Sample rate
        "-f",
        "wav",
        "-y",  # Overwrite output file
        str(output_path),
    ]

    try:
        subprocess.run(
            cmd,
            capture_output=True,
            check=True,
            text=True,
        )
        logger.info(f"Successfully decoded to {output_path}")
        return output_path
    except subprocess.CalledProcessError as e:
        error_msg = e.stderr.decode() if e.stderr else str(e)
        raise RuntimeError(f"FFmpeg decoding failed: {error_msg}") from e


def read_stdin_to_wav(output_path: Optional[Path] = None) -> Path:
    """Read audio data from stdin and save as WAV file.

    Expects WAV or raw PCM data from stdin (e.g., from ffmpeg pipe).

    :param output_path: Optional output path. If None, creates temporary file
    :returns: Path to WAV file containing stdin data
    :raises RuntimeError: If reading from stdin fails
    """
    if output_path is None:
        output_file = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        output_path = Path(output_file.name)
        output_file.close()

    logger.info(f"Reading audio from stdin to {output_path}")

    try:
        with open(output_path, "wb") as f:
            f.write(bytearray(sys.stdin.buffer.read()))
        logger.info(f"Successfully read {output_path.stat().st_size} bytes from stdin")
        return output_path
    except Exception as e:
        raise RuntimeError(f"Failed to read from stdin: {e}") from e


def get_audio_duration(audio_path: Path) -> float:
    """Get duration of audio file in seconds using FFprobe.

    :param audio_path: Path to audio file
    :returns: Duration in seconds
    :raises RuntimeError: If FFprobe is not available or fails
    """
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(audio_path),
            ],
            capture_output=True,
            check=True,
            text=True,
        )
        return float(result.stdout.strip())
    except (subprocess.CalledProcessError, FileNotFoundError, ValueError) as e:
        raise RuntimeError(f"Failed to get audio duration: {e}") from e

