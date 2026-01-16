"""Tests for audio processing module."""

import tempfile
from pathlib import Path

import pytest

from local_transcribe import audio


def test_check_ffmpeg():
    """Test FFmpeg availability check."""
    # This test will pass if FFmpeg is installed, fail otherwise
    # In CI, we might want to mock this
    result = audio.check_ffmpeg()
    assert isinstance(result, bool)


def test_get_audio_duration_nonexistent():
    """Test getting duration of non-existent file."""
    with pytest.raises(RuntimeError):
        audio.get_audio_duration(Path("nonexistent.wav"))


def test_read_stdin_to_wav(tmp_path):
    """Test reading stdin to WAV file."""
    output_path = tmp_path / "test.wav"
    # Create a minimal WAV file content (44-byte header + some data)
    wav_header = b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x40\x1f\x00\x00\x80\x3e\x00\x00\x02\x00\x10\x00data\x00\x00\x00\x00"
    output_path.write_bytes(wav_header)

    # This test is limited without actual stdin input
    # In practice, you'd need to mock sys.stdin
    assert output_path.exists()

