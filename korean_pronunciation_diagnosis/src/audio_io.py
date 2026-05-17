import os
import numpy as np
import librosa
import soundfile as sf


def load_audio(path: str, target_sr: int = 16000):
    """
    Load an audio file and resample it to target_sr.

    Parameters
    ----------
    path : str
        Audio file path.
    target_sr : int
        Target sample rate.

    Returns
    -------
    audio : np.ndarray
        Mono audio signal.
    sr : int
        Sample rate.
    """
    audio, sr = librosa.load(path, sr=target_sr, mono=True)
    audio = audio.astype(np.float32)
    return audio, sr


def save_audio(path: str, audio: np.ndarray, sr: int = 16000):
    """
    Save audio as WAV.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sf.write(path, audio, sr)
    return path


def get_audio_info(audio: np.ndarray, sr: int):
    """
    Return basic audio metadata.
    """
    duration = len(audio) / sr if sr > 0 else 0
    peak = float(np.max(np.abs(audio))) if len(audio) > 0 else 0.0
    rms = float(np.sqrt(np.mean(audio ** 2))) if len(audio) > 0 else 0.0
    return {
        "sample_rate": sr,
        "num_samples": len(audio),
        "duration_sec": duration,
        "peak": peak,
        "rms": rms,
    }
