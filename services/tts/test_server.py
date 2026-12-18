import numpy as np

from audio import collapse_silence


def test_600ms_silence_gap_is_capped_to_configured_duration():
    sr = 1000
    speech = np.ones(100, dtype=np.float32)
    silence = np.zeros(600, dtype=np.float32)
    pcm = np.concatenate([speech, silence, speech])

    result = collapse_silence(pcm, sr, max_pause_ms=200)

    assert np.count_nonzero(result == 0) == 200
    assert np.array_equal(result[:100], speech)
    assert np.array_equal(result[-100:], speech)


def test_silence_collapse_off_leaves_pcm_untouched():
    pcm = np.array([0.2, 0.0, 0.0, 0.3], dtype=np.float32)
    assert collapse_silence(pcm, 1000, max_pause_ms=0) is pcm
