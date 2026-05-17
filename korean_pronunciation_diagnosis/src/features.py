import numpy as np
import librosa

def extract_all_features(
    audio: np.ndarray,
    sr: int,
    n_fft: int = 1024,
    hop_length: int = 256,
    n_mels: int = 80,
    n_mfcc: int = 20,
):
    """
    Extract common audio/speech features safely.
    """
    # 处理极端情况：音频短于n_fft
    if len(audio) < n_fft:
        n_fft = max(16, 2 ** int(np.floor(np.log2(len(audio))))) if len(audio) > 16 else len(audio)
        hop_length = n_fft // 4

    stft = librosa.stft(audio, n_fft=n_fft, hop_length=hop_length)
    magnitude = np.abs(stft)
    db_spectrogram = librosa.amplitude_to_db(magnitude, ref=np.max)

    mel = librosa.feature.melspectrogram(
        y=audio, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels, power=2.0
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)

    mfcc = librosa.feature.mfcc(
        y=audio, sr=sr, n_mfcc=n_mfcc, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels
    )

    delta_mfcc = librosa.feature.delta(mfcc, width=min(9, mfcc.shape[1] if mfcc.shape[1] % 2 != 0 else mfcc.shape[1]-1)) if mfcc.shape[1] >= 3 else np.zeros_like(mfcc)

    rms = librosa.feature.rms(y=audio, frame_length=n_fft, hop_length=hop_length)[0]
    zcr = librosa.feature.zero_crossing_rate(y=audio, frame_length=n_fft, hop_length=hop_length)[0]

    # pyin 用于计算基频 (F0)
    f0, voiced_flag, voiced_probs = librosa.pyin(
        audio,
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C7"),
        sr=sr,
        frame_length=n_fft,
        hop_length=hop_length
    )

    return {
        "stft": stft,
        "db_spectrogram": db_spectrogram,
        "mel_db": mel_db,
        "mfcc": mfcc,
        "delta_mfcc": delta_mfcc,
        "rms": rms,
        "zcr": zcr,
        "f0": f0,
        "voiced_flag": voiced_flag,
        "voiced_probs": voiced_probs,
        "sr": sr,
        "hop_length": hop_length,
    }


def summarize_features(features: dict, audio: np.ndarray, sr: int, segments: list):
    """
    Summarize acoustic features into a report-friendly dictionary.
    """
    duration = len(audio) / sr if sr > 0 else 0.0

    speech_duration = 0.0
    for s, e in segments:
        speech_duration += max(0.0, e - s)

    silence_ratio = 1.0 - speech_duration / duration if duration > 1e-8 else 0.0
    silence_ratio = float(np.clip(silence_ratio, 0.0, 1.0))

    f0 = features.get("f0")
    valid_f0 = f0[~np.isnan(f0)] if f0 is not None else np.array([])

    mean_f0 = float(np.mean(valid_f0)) if len(valid_f0) > 0 else 0.0
    std_f0 = float(np.std(valid_f0)) if len(valid_f0) > 0 else 0.0

    rms = features.get("rms", np.array([]))
    mean_rms = float(np.mean(rms)) if len(rms) > 0 else 0.0
    std_rms = float(np.std(rms)) if len(rms) > 0 else 0.0

    return {
        "duration_sec": float(duration),
        "speech_duration_sec": float(speech_duration),
        "silence_ratio": silence_ratio,
        "mean_f0": mean_f0,
        "std_f0": std_f0,
        "mean_rms": mean_rms,
        "std_rms": std_rms,
        "speech_rate": 0.0,
    }