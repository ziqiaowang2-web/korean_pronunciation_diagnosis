import numpy as np
import librosa
from scipy import signal


def normalize_audio(audio: np.ndarray, method: str = "peak"):
    audio = np.asarray(audio, dtype=np.float32)
    if len(audio) == 0:
        return audio
    if method == "peak":
        peak = np.max(np.abs(audio))
        if peak > 1e-8:
            return audio / peak * 0.95
        return audio
    if method == "rms":
        rms = np.sqrt(np.mean(audio ** 2))
        if rms > 1e-8:
            return audio / rms * 0.1
        return audio
    return audio


def trim_silence(audio: np.ndarray, top_db: int = 20):
    if len(audio) == 0:
        return audio
    trimmed, _ = librosa.effects.trim(audio, top_db=top_db)
    return trimmed.astype(np.float32)


def highpass_filter(audio: np.ndarray, sr: int, cutoff: float = 80.0, order: int = 4):
    if len(audio) < order * 3:
        return audio
    nyq = 0.5 * sr
    normal_cutoff = cutoff / nyq
    b, a = signal.butter(order, normal_cutoff, btype="highpass")
    return signal.filtfilt(b, a, audio).astype(np.float32)


def spectral_gate_denoise(audio: np.ndarray, sr: int, n_fft: int = 1024, hop_length: int = 256):
    if len(audio) < n_fft:
        return audio
    S = librosa.stft(audio, n_fft=n_fft, hop_length=hop_length)
    mag, phase = np.abs(S), np.angle(S)
    noise_profile = np.percentile(mag, 20, axis=1, keepdims=True)
    threshold = noise_profile * 1.8
    mask = mag > threshold
    soft_mask = mask.astype(np.float32)

    if soft_mask.shape[0] > 3 and soft_mask.shape[1] > 3:
        soft_mask = signal.medfilt2d(soft_mask, kernel_size=(3, 3))

    enhanced_mag = mag * soft_mask + mag * 0.15 * (1.0 - soft_mask)
    enhanced_S = enhanced_mag * np.exp(1j * phase)
    enhanced_audio = librosa.istft(enhanced_S, hop_length=hop_length, length=len(audio))
    enhanced_audio = normalize_audio(enhanced_audio)
    return enhanced_audio.astype(np.float32)


def simple_vad_segments(
        audio: np.ndarray,
        sr: int,
        frame_length: int = 1024,
        hop_length: int = 256,
        threshold_ratio: float = 0.12,
        min_segment_duration: float = 0.08,
):
    if len(audio) < frame_length:
        return []

    rms = librosa.feature.rms(y=audio, frame_length=frame_length, hop_length=hop_length)[0]
    if np.max(rms) < 1e-8:
        return []

    threshold = np.max(rms) * threshold_ratio
    speech_frames = rms > threshold
    segments = []
    start = None

    for i, is_speech in enumerate(speech_frames):
        t = i * hop_length / sr
        if is_speech and start is None:
            start = t
        elif not is_speech and start is not None:
            end = t
            if end - start >= min_segment_duration:
                segments.append((round(start, 3), round(end, 3)))
            start = None

    if start is not None:
        end = len(audio) / sr
        if end - start >= min_segment_duration:
            segments.append((round(start, 3), round(end, 3)))

    return segments