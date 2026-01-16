"""Tests for faster-whisper transcription module."""

import tempfile
from pathlib import Path

import pytest

from local_transcribe.transcribe_fw import FasterWhisperTranscriber, TranscriptionResult


def test_transcription_result_to_text():
    """Test TranscriptionResult text conversion."""
    segments = [
        {"start": 0.0, "end": 2.0, "text": "Hello world"},
        {"start": 2.0, "end": 4.0, "text": "Test transcription"},
    ]
    result = TranscriptionResult(segments=segments, language="en")
    text = result.to_text()
    assert "Hello world" in text
    assert "Test transcription" in text


def test_transcription_result_to_srt():
    """Test TranscriptionResult SRT conversion."""
    segments = [
        {"start": 0.0, "end": 2.0, "text": "Hello"},
    ]
    result = TranscriptionResult(segments=segments)
    srt = result.to_srt()
    assert "1\n" in srt
    assert "00:00:00,000 --> 00:00:02,000" in srt
    assert "Hello" in srt


def test_transcription_result_to_vtt():
    """Test TranscriptionResult VTT conversion."""
    segments = [
        {"start": 0.0, "end": 2.0, "text": "Hello"},
    ]
    result = TranscriptionResult(segments=segments)
    vtt = result.to_vtt()
    assert "WEBVTT" in vtt
    assert "00:00:00.000 --> 00:00:02.000" in vtt
    assert "Hello" in vtt


def test_transcription_result_to_json():
    """Test TranscriptionResult JSON conversion."""
    segments = [
        {"start": 0.0, "end": 2.0, "text": "Hello"},
    ]
    result = TranscriptionResult(segments=segments, language="en", language_probability=0.95)
    json_data = result.to_json()
    assert json_data["language"] == "en"
    assert json_data["language_probability"] == 0.95
    assert len(json_data["segments"]) == 1


def test_transcriber_initialization():
    """Test FasterWhisperTranscriber initialization."""
    transcriber = FasterWhisperTranscriber(
        model_size="tiny",
        device="cpu",
        compute_type="int8",
    )
    assert transcriber.model_size == "tiny"
    assert transcriber.device == "cpu"
    assert transcriber.compute_type == "int8"
    assert transcriber.beam_size == 5
    assert transcriber.vad_filter is True

