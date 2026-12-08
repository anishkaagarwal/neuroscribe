"""
Tests for the signal quality evaluator, using synthetic audio.

Run from the repo root:  python -m pytest tests/test_signal_quality_eval.py
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

# Make the project root importable when run from anywhere
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from signal_quality_eval import SignalQualityEvaluator  # noqa: E402

SR = 16000
DURATION_SEC = 3.0


def _sine(duration_sec=DURATION_SEC, freq=440.0, amplitude=0.5):
    t = np.arange(int(SR * duration_sec)) / SR
    return amplitude * np.sin(2 * np.pi * freq * t)


def _write_wav(path, audio):
    sf.write(str(path), np.asarray(audio, dtype=np.float32), SR)
    return path


@pytest.fixture
def clean_and_noisy(tmp_path):
    clean = _sine()
    # Noise std 0.5 against a 0.5-amplitude sine is about -3 dB SNR: heavy
    # enough that the scores separate clearly, with a fixed seed so the
    # test is deterministic.
    noise = np.random.default_rng(0).normal(0.0, 0.5, size=clean.shape)
    noisy = np.clip(clean + noise, -1.0, 1.0)
    return (
        SignalQualityEvaluator(_write_wav(tmp_path / "clean.wav", clean)),
        SignalQualityEvaluator(_write_wav(tmp_path / "noisy.wav", noisy)),
    )


def test_clean_sine_scores_higher_pesq_than_noisy(clean_and_noisy):
    clean, noisy = clean_and_noisy
    clean_score = clean.calculate_pesq_approximation()
    noisy_score = noisy.calculate_pesq_approximation()

    for score in (clean_score, noisy_score):
        assert np.isfinite(score) and 1.0 <= score <= 5.0
    assert clean_score > noisy_score, (clean_score, noisy_score)


def test_clean_sine_scores_higher_stoi_than_noisy(clean_and_noisy):
    clean, noisy = clean_and_noisy
    clean_score = clean.calculate_stoi_approximation()
    noisy_score = noisy.calculate_stoi_approximation()

    for score in (clean_score, noisy_score):
        assert np.isfinite(score) and 0.0 <= score <= 1.0
    assert clean_score > noisy_score, (clean_score, noisy_score)


def test_scores_are_recorded_in_results(clean_and_noisy):
    clean, _ = clean_and_noisy
    pesq = clean.calculate_pesq_approximation()
    stoi = clean.calculate_stoi_approximation()

    assert clean.results["pesq_approximation"]["overall_score"] == pytest.approx(pesq)
    assert clean.results["stoi"]["overall_score"] == pytest.approx(stoi)


def test_empty_audio_fails_cleanly(tmp_path):
    path = _write_wav(tmp_path / "empty.wav", np.zeros(0))
    with pytest.raises(ValueError, match="empty"):
        SignalQualityEvaluator(path)


@pytest.mark.parametrize("n_samples", [1, 100, SR // 2, SR])
def test_very_short_audio_fails_cleanly(tmp_path, n_samples):
    path = _write_wav(tmp_path / "short.wav", _sine()[:n_samples])
    with pytest.raises(ValueError, match="too short"):
        SignalQualityEvaluator(path)


def test_audio_just_over_minimum_is_accepted(tmp_path):
    path = _write_wav(tmp_path / "min.wav", _sine()[: SR + 1])
    evaluator = SignalQualityEvaluator(path)
    assert np.isfinite(evaluator.calculate_snr_gain())
