"""Command-line interface for local transcription."""

import argparse
import json
import logging
import platform
import sys
from pathlib import Path

from local_transcribe import audio
from local_transcribe.diarize_wx import check_diarization_available, diarize
from local_transcribe.transcribe_fw import FasterWhisperTranscriber

# Platform detection
IS_WINDOWS = platform.system() == "Windows"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def setup_output_directory(input_name: str, base_output_dir: Path = Path("outputs")) -> Path:
    """Create output directory for transcription results.

    :param input_name: Name of input file (without extension)
    :param base_output_dir: Base output directory
    :returns: Path to output directory
    """
    output_dir = base_output_dir / input_name
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def save_transcription_results(
    result,
    output_dir: Path,
    diarized: bool = False,
) -> None:
    """Save transcription results to multiple formats.

    :param result: TranscriptionResult or DiarizationResult
    :param output_dir: Output directory
    :param diarized: Whether this is a diarized result
    """
    prefix = "diarized" if diarized else "transcript"

    # Save text
    text_path = output_dir / f"{prefix}.txt"
    text_path.write_text(result.to_text(), encoding="utf-8")
    logger.info(f"Saved text transcript: {text_path}")

    # Save JSON
    json_path = output_dir / f"{prefix}.json"
    json_data = result.to_json()
    json_path.write_text(json.dumps(json_data, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(f"Saved JSON transcript: {json_path}")

    # Save SRT and VTT (only for non-diarized results)
    if not diarized and hasattr(result, "to_srt"):
        srt_path = output_dir / f"{prefix}.srt"
        srt_path.write_text(result.to_srt(), encoding="utf-8")
        logger.info(f"Saved SRT subtitles: {srt_path}")

        vtt_path = output_dir / f"{prefix}.vtt"
        vtt_path.write_text(result.to_vtt(), encoding="utf-8")
        logger.info(f"Saved VTT subtitles: {vtt_path}")


def main() -> int:
    """Main CLI entry point.

    :returns: Exit code (0 for success, non-zero for error)
    """
    parser = argparse.ArgumentParser(
        description="Local speech-to-text transcription with GPU acceleration",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  transcribe input.mp4
  transcribe input.wav --language de
  transcribe input.mkv --model large-v3
  ffmpeg -i input.mp4 -vn -ac 1 -ar 16000 -f wav - | transcribe --stdin
  transcribe meeting.wav --diarize
        """,
    )

    # Input options
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "input_file",
        nargs="?",
        type=Path,
        help="Input audio or video file",
    )
    input_group.add_argument(
        "--stdin",
        action="store_true",
        help="Read audio from stdin (expects WAV format)",
    )

    # Model options
    parser.add_argument(
        "--model",
        type=str,
        default="large-v3",
        choices=["tiny", "base", "small", "medium", "large-v3"],
        help="Whisper model size (default: large-v3)",
    )
    # Default device: CPU on Windows, CUDA on Linux (if available)
    default_device = "cpu" if IS_WINDOWS else "cuda"
    default_compute_type = "float32" if IS_WINDOWS else "float16"

    parser.add_argument(
        "--device",
        type=str,
        default=default_device,
        choices=["cuda", "cpu"],
        help=f"Device to use (default: {default_device})",
    )
    parser.add_argument(
        "--compute-type",
        type=str,
        default=default_compute_type,
        choices=["float16", "float32", "int8"],
        help=f"Compute type (default: {default_compute_type})",
    )

    # Transcription options
    parser.add_argument(
        "--language",
        type=str,
        default=None,
        help="Language code (e.g., en, de). Auto-detect if not specified",
    )
    parser.add_argument(
        "--beam-size",
        type=int,
        default=5,
        help="Beam size for decoding (default: 5)",
    )

    # Diarization
    parser.add_argument(
        "--diarize",
        action="store_true",
        help="Enable speaker diarization (requires whisperx)",
    )

    # Output options
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Base output directory (default: outputs)",
    )

    # Verbosity
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    try:
        # Handle input
        if args.stdin:
            # Stdin requires FFmpeg for microphone input
            if not audio.check_ffmpeg():
                logger.error(
                    "FFmpeg is required for stdin input (microphone capture).\n"
                    f"{str(audio.require_ffmpeg_error())}"
                )
                return 1
            logger.info("Reading audio from stdin...")
            audio_path = audio.read_stdin_to_wav()
            input_name = "stdin"
            cleanup_audio = True
        else:
            input_path = args.input_file
            if not input_path.exists():
                logger.error(f"Input file not found: {input_path}")
                return 1

            # Check if file needs FFmpeg (video files) or can be read directly (audio files)
            if audio.is_video_file(input_path):
                # Video files require FFmpeg
                if not audio.check_ffmpeg():
                    logger.error(
                        f"Video file '{input_path.name}' requires FFmpeg.\n"
                        f"{str(audio.require_ffmpeg_error())}"
                    )
                    return 1
                logger.info(f"Processing video file: {input_path}")
                audio_path = audio.decode_audio_to_wav(input_path)
                cleanup_audio = True
            elif audio.is_audio_file(input_path):
                # Audio files can be read directly by faster-whisper
                logger.info(f"Processing audio file: {input_path} (no FFmpeg needed)")
                audio_path = input_path
                cleanup_audio = False
            else:
                # Unknown format, try with FFmpeg if available, otherwise error
                logger.warning(
                    f"Unknown file format '{input_path.suffix}'. "
                    "Attempting to process with FFmpeg if available..."
                )
                if not audio.check_ffmpeg():
                    logger.error(
                        f"Unknown file format '{input_path.suffix}' and FFmpeg is not available.\n"
                        f"Supported audio formats without FFmpeg: {', '.join(sorted(audio.AUDIO_EXTENSIONS))}\n"
                        f"{str(audio.require_ffmpeg_error())}"
                    )
                    return 1
                logger.info(f"Processing file with FFmpeg: {input_path}")
                audio_path = audio.decode_audio_to_wav(input_path)
                cleanup_audio = True

            input_name = input_path.stem

        # Setup output directory
        output_dir = setup_output_directory(input_name, args.output_dir)
        logger.info(f"Output directory: {output_dir}")

        # Initialize transcriber
        transcriber = FasterWhisperTranscriber(
            model_size=args.model,
            device=args.device,
            compute_type=args.compute_type,
            beam_size=args.beam_size,
            vad_filter=True,
        )

        # Transcribe
        result = transcriber.transcribe(audio_path, language=args.language)

        # Optional diarization
        if args.diarize:
            if not check_diarization_available():
                logger.error(
                    "Diarization requested but WhisperX is not installed.\n"
                    "Install it with: pip install whisperx\n"
                    "You may also need to accept model licenses and provide a Hugging Face token."
                )
                return 1

            logger.info("Running speaker diarization...")
            detected_language = result.language or args.language or "en"
            diarized_result = diarize(audio_path, result.segments, language=detected_language)
            save_transcription_results(diarized_result, output_dir, diarized=True)
        else:
            save_transcription_results(result, output_dir, diarized=False)

        # Cleanup temporary audio file if created
        if cleanup_audio and audio_path != args.input_file and audio_path.exists():
            try:
                audio_path.unlink()
                logger.debug(f"Cleaned up temporary file: {audio_path}")
            except Exception as e:
                logger.warning(f"Failed to cleanup temporary file: {e}")

        logger.info("Transcription complete!")
        return 0

    except KeyboardInterrupt:
        logger.info("Interrupted by user")
        return 130
    except Exception as e:
        logger.error(f"Error: {e}", exc_info=args.verbose)
        return 1


if __name__ == "__main__":
    sys.exit(main())

