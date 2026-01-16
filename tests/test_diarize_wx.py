"""Tests for WhisperX diarization module."""

import pytest

from local_transcribe.diarize_wx import DiarizationResult, check_diarization_available


def test_diarization_result_to_text():
    """Test DiarizationResult text conversion."""
    segments = [
        {"start": 0.0, "end": 2.0, "text": "Hello", "speaker": "SPEAKER_00"},
        {"start": 2.0, "end": 4.0, "text": "World", "speaker": "SPEAKER_01"},
    ]
    result = DiarizationResult(segments=segments)
    text = result.to_text()
    assert "SPEAKER_00" in text
    assert "SPEAKER_01" in text
    assert "Hello" in text
    assert "World" in text


def test_diarization_result_to_json():
    """Test DiarizationResult JSON conversion."""
    segments = [
        {"start": 0.0, "end": 2.0, "text": "Hello", "speaker": "SPEAKER_00"},
    ]
    result = DiarizationResult(segments=segments)
    json_data = result.to_json()
    assert "segments" in json_data
    assert len(json_data["segments"]) == 1
    assert json_data["segments"][0]["speaker"] == "SPEAKER_00"


def test_check_diarization_available():
    """Test diarization availability check."""
    # This will return True if whisperx is installed, False otherwise
    result = check_diarization_available()
    assert isinstance(result, bool)

