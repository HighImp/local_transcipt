# Local Speech-to-Text

Fully local speech-to-text transcription for Linux using Python and faster-whisper on NVIDIA GPU.

## Features

- **Fully local** - No cloud inference, all processing happens on your machine
- **GPU acceleration** - Uses CUDA for fast transcription on NVIDIA GPUs
- **Multiple input formats** - Supports video files (.mp4, .mkv, ...) and audio files (.wav, .mp3, .m4a, .flac, ...)
- **Pipeline support** - Read audio from stdin/pipes (e.g., `ffmpeg ... | transcribe`)
- **Optional diarization** - Speaker diarization ("who spoke when") using WhisperX
- **Multiple output formats** - Generates .txt, .srt, .vtt, and .json files

## System Requirements

- **OS**: Kubuntu 24.04 (or compatible Linux distribution)
- **GPU**: NVIDIA GPU with CUDA support (tested on RTX 3070 with 8 GB VRAM)
- **FFmpeg**: Required for audio/video decoding

## Installation

### 1. Install FFmpeg

```bash
sudo apt update
sudo apt install ffmpeg
```

Verify installation:
```bash
ffmpeg -version
```

### 2. Verify GPU Access

```bash
nvidia-smi
```

If `nvidia-smi` works, CUDA is available for Python libraries.

### 3. Setup Python Environment

```bash
# Create virtual environment
python3 -m venv .venv

# Activate
source .venv/bin/activate

# Upgrade tooling
python -m pip install -U pip setuptools wheel
```

### 4. Install Project

```bash
# Install in editable mode with dev dependencies
python -m pip install -e ".[dev]"

# For diarization support (optional)
python -m pip install -e ".[diarization]"
```

## Usage

### Basic Transcription

Transcribe an audio or video file:

```bash
transcribe input.mp4
transcribe input.wav
transcribe input.mkv --model large-v3
```

Specify language:

```bash
transcribe input.wav --language de
transcribe input.wav --language en
```

### Transcription from Stdin (Pipes)

Pipe audio from FFmpeg:

```bash
ffmpeg -i input.mp4 -vn -ac 1 -ar 16000 -f wav - | transcribe --stdin
```

From microphone (example):

```bash
ffmpeg -f alsa -i default -ac 1 -ar 16000 -f wav - | transcribe --stdin
```

### Model Selection

Choose different Whisper models:

```bash
transcribe input.wav --model tiny      # Fastest, lowest quality
transcribe input.wav --model base      # Fast, lower quality
transcribe input.wav --model small     # Balanced
transcribe input.wav --model medium    # Good quality
transcribe input.wav --model large-v3  # Best quality (default)
```

If GPU runs out of memory with `large-v3`, try `medium`:

```bash
transcribe input.wav --model medium
```

### Speaker Diarization

Enable speaker diarization to identify "who spoke when":

```bash
transcribe meeting.wav --diarize
```

**Note**: Diarization requires:
- `whisperx` package (install with `pip install whisperx`)
- Pyannote models (downloaded automatically, may require Hugging Face token)
- Model license acceptance

### Output

Transcription results are saved to `outputs/<input-name>/`:

- `transcript.txt` - Plain text transcript
- `transcript.srt` - SRT subtitle format
- `transcript.vtt` - WebVTT subtitle format
- `transcript.json` - JSON with full metadata

If diarization is enabled:

- `diarized.txt` - Human-readable text with speaker labels
- `diarized.json` - JSON with speaker information

### Command-Line Options

```
usage: transcribe [-h] [--stdin] [--model {tiny,base,small,medium,large-v3}]
                  [--device {cuda,cpu}] [--compute-type {float16,float32,int8}]
                  [--language LANGUAGE] [--beam-size BEAM_SIZE] [--diarize]
                  [--output-dir OUTPUT_DIR] [-v] [input_file]

positional arguments:
  input_file            Input audio or video file

options:
  -h, --help           show this help message and exit
  --stdin              Read audio from stdin (expects WAV format)
  --model MODEL        Whisper model size (default: large-v3)
  --device DEVICE      Device to use (default: cuda)
  --compute-type TYPE  Compute type (default: float16)
  --language LANGUAGE  Language code (e.g., en, de). Auto-detect if not specified
  --beam-size SIZE     Beam size for decoding (default: 5)
  --diarize            Enable speaker diarization (requires whisperx)
  --output-dir DIR     Base output directory (default: outputs)
  -v, --verbose        Enable verbose logging
```

## Development

### Project Structure

```
local-transcribe/
├── src/
│   └── local_transcribe/
│       ├── __init__.py
│       ├── cli.py              # CLI entry point
│       ├── audio.py             # FFmpeg + stdin handling
│       ├── transcribe_fw.py     # faster-whisper backend
│       └── diarize_wx.py        # Optional WhisperX integration
├── tests/
│   ├── test_audio.py
│   ├── test_transcribe_fw.py
│   └── test_diarize_wx.py
├── outputs/                     # Output directory (gitignored)
├── pyproject.toml
├── ruff.toml
└── README.md
```

### Linting and Formatting

```bash
# Run ruff
ruff check .

# Format with black
black .
```

### Running Tests

```bash
pytest
```

### Model Management

Models are automatically downloaded and cached by faster-whisper (using Hugging Face cache).

To use a project-local cache:

```bash
export HF_HOME=./.cache/huggingface
```

## Performance & Quality

### Recommended Settings (RTX 3070)

- **Model**: `large-v3` (works with float16)
- **Device**: `cuda`
- **Compute Type**: `float16`
- **Beam Size**: `5`
- **VAD Filter**: Enabled (default)

### Audio Format

FFmpeg automatically converts input to:
- **Channels**: Mono (1 channel)
- **Sample Rate**: 16 kHz

This matches Whisper's expected input format.

## Troubleshooting

### GPU Out of Memory

If you get GPU out of memory errors:

1. Try a smaller model: `--model medium`
2. Use CPU: `--device cpu` (slower but works)
3. Use int8 compute type: `--compute-type int8`

### FFmpeg Not Found

```bash
sudo apt install ffmpeg
```

### Diarization Not Available

Install WhisperX:

```bash
pip install whisperx
```

You may also need to:
- Accept Pyannote model licenses on Hugging Face
- Provide a Hugging Face token (set `HF_TOKEN` environment variable)

## License

This project is provided as-is for local use.

## Acknowledgments

- [faster-whisper](https://github.com/guillaumekln/faster-whisper) - Fast Whisper implementation
- [WhisperX](https://github.com/m-bain/whisperX) - Speaker diarization
- [OpenAI Whisper](https://github.com/openai/whisper) - Base transcription model

