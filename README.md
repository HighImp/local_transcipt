# Local Speech-to-Text

Fully local speech-to-text transcription using Python and faster-whisper with optional GPU acceleration.

## Features

- **Fully local** - No cloud inference, all processing happens on your machine
- **GPU acceleration** - Optional CUDA support for fast transcription on NVIDIA GPUs (Linux)
- **CPU support** - Works on Windows and Linux without GPU
- **Multiple input formats** - Supports video files (.mp4, .mkv, ...) and audio files (.wav, .mp3, .m4a, .flac, ...)
- **Pipeline support** - Read audio from stdin/pipes (e.g., `ffmpeg ... | transcribe`)
- **Optional diarization** - Speaker diarization ("who spoke when") using WhisperX
- **Multiple output formats** - Generates .txt, .srt, .vtt, and .json files
- **Cross-platform** - Works on Linux and Windows

## System Requirements

- **OS**: Linux (Kubuntu 24.04 or compatible) or Windows 10/11
- **GPU** (optional): NVIDIA GPU with CUDA support for Linux (tested on RTX 3070 with 8 GB VRAM)
- **FFmpeg** (optional): Required only for video files (.mp4, .mkv, ...) and microphone input (stdin)
  - Audio files (.wav, .mp3, .m4a, .flac, ...) work without FFmpeg

## Installation

### 1. Install FFmpeg (Optional)

FFmpeg is only required if you want to:
- Transcribe video files (.mp4, .mkv, .avi, ...)
- Use microphone input (stdin)

**If you only transcribe audio files (.wav, .mp3, .m4a, .flac), FFmpeg is NOT needed!**

**Linux:**
```bash
sudo apt update
sudo apt install ffmpeg
```

**Windows:**
- Download from https://ffmpeg.org/download.html
- Or use: `winget install ffmpeg`
- Or use: `choco install ffmpeg` (if Chocolatey is installed)

Verify installation:
```bash
ffmpeg -version
```

### 2. Verify GPU Access (Linux only, optional)

```bash
nvidia-smi
```

If `nvidia-smi` works, CUDA is available for Python libraries. On Windows, GPU support is not available (CPU only).

### 3. Setup Python Environment

**Linux:**
```bash
# Create virtual environment
python3 -m venv .venv

# Activate
source .venv/bin/activate

# Upgrade tooling
python -m pip install -U pip setuptools wheel
```

**Windows (PowerShell):**
```powershell
# Create virtual environment
python -m venv .venv

# Activate
.venv\Scripts\Activate.ps1

# Upgrade tooling
python -m pip install -U pip setuptools wheel
```

### 4. Install Project

```bash
# Minimal installation (works for audio files without FFmpeg)
python -m pip install -e .

# With dev dependencies
python -m pip install -e ".[dev]"

# For diarization support (optional)
python -m pip install -e ".[diarization]"
```

**Note:** FFmpeg is an external system tool, not a Python package. Install it separately if you need video file support or microphone input.

## Usage

### Basic Transcription

**Audio files (no FFmpeg needed):**
```bash
transcribe input.wav
transcribe input.mp3
transcribe input.m4a --model large-v3
transcribe input.flac --language de
```

**Video files (FFmpeg required):**
```bash
transcribe input.mp4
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

**From microphone:**

**Linux (ALSA):**
```bash
ffmpeg -f alsa -i plughw:0,0 -ac 1 -ar 16000 -f wav - | transcribe --stdin
```

**Linux (PulseAudio):**
```bash
ffmpeg -f pulse -i default -ac 1 -ar 16000 -f wav - | transcribe --stdin
```

**Windows (DirectShow):**
```powershell
ffmpeg -f dshow -i audio="Mikrofonname" -ac 1 -ar 16000 -f wav - | transcribe --stdin
```

To list available Windows microphones:
```powershell
ffmpeg -f dshow -list_devices true -i ""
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

### Recommended Settings

**Linux with GPU (RTX 3070):**
- **Model**: `large-v3` (works with float16)
- **Device**: `cuda`
- **Compute Type**: `float16`
- **Beam Size**: `5`
- **VAD Filter**: Enabled (default)

**Windows / Linux without GPU:**
- **Model**: `medium` or `small` (faster on CPU)
- **Device**: `cpu` (default on Windows)
- **Compute Type**: `float32` (default on Windows/CPU)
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

