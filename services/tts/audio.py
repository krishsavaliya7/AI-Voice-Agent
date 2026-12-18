import numpy as np


def collapse_silence(pcm: np.ndarray, sr: int, max_pause_ms: int = 0,
                     threshold: float = 1e-4) -> np.ndarray:
    if max_pause_ms < 0:
        raise ValueError("max_pause_ms must not be negative")
    if max_pause_ms == 0 or pcm.size == 0:
        return pcm
    mono = np.abs(pcm) if pcm.ndim == 1 else np.max(np.abs(pcm), axis=tuple(range(1, pcm.ndim)))
    silent = mono <= threshold
    max_samples = int(sr * max_pause_ms / 1000)
    if max_samples <= 0:
        return pcm
    keep = np.ones(len(silent), dtype=bool)
    index = 0
    while index < len(silent):
        if not silent[index]:
            index += 1
            continue
        end = index + 1
        while end < len(silent) and silent[end]:
            end += 1
        if end - index > max_samples:
            keep[index + max_samples:end] = False
        index = end
    return pcm[keep]
