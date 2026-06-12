import numpy as np
import soundfile as sf
import pytest
from scipy import signal as scipy_signal


@pytest.fixture(scope="module")
def real_audio():
    audio, sr = sf.read("Records_16k/1_male_angry_home.wav", dtype="float32")
    return sr, audio


def test_infer_returns_three_emotion_keys(real_audio):
    from app import infer
    result = infer(real_audio)
    assert set(result.keys()) == {"angry", "happy", "sad"}


def test_infer_probabilities_sum_to_one(real_audio):
    from app import infer
    result = infer(real_audio)
    assert abs(sum(result.values()) - 1.0) < 1e-5


def test_infer_all_probs_in_range(real_audio):
    from app import infer
    result = infer(real_audio)
    assert all(0.0 <= v <= 1.0 for v in result.values())


def test_infer_handles_stereo(real_audio):
    from app import infer
    sr, audio = real_audio
    stereo = np.stack([audio, audio], axis=1)  # shape (T, 2)
    result = infer((sr, stereo))
    assert set(result.keys()) == {"angry", "happy", "sad"}
    assert abs(sum(result.values()) - 1.0) < 1e-5


def test_infer_resamples_non_16k_input(real_audio):
    from app import infer
    sr, audio = real_audio
    audio_44k = scipy_signal.resample(audio, int(len(audio) * 44100 / sr))
    result = infer((44100, audio_44k))
    assert set(result.keys()) == {"angry", "happy", "sad"}
    assert abs(sum(result.values()) - 1.0) < 1e-5


def test_infer_returns_none_for_no_input():
    from app import infer
    assert infer(None) is None
