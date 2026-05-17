import numpy as np
import matplotlib.pyplot as plt
import librosa
import librosa.display


def plot_waveform(audio, sr, title="Waveform"):
    fig, ax = plt.subplots(figsize=(12, 4))
    librosa.display.waveshow(audio, sr=sr, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_spectrogram(audio, sr, n_fft=1024, hop_length=256):
    # 处理短音频避免崩溃
    if len(audio) < n_fft:
        n_fft = max(16, len(audio))
        hop_length = n_fft // 4

    S = librosa.stft(audio, n_fft=n_fft, hop_length=hop_length)
    S_db = librosa.amplitude_to_db(np.abs(S), ref=np.max)

    fig, ax = plt.subplots(figsize=(12, 4))
    img = librosa.display.specshow(S_db, sr=sr, hop_length=hop_length, x_axis="time", y_axis="hz", ax=ax)
    ax.set_title("STFT Spectrogram")
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    fig.tight_layout()
    return fig


def plot_mel_spectrogram(audio, sr, n_fft=1024, hop_length=256, n_mels=80):
    if len(audio) < n_fft:
        n_fft = max(16, len(audio))
        hop_length = n_fft // 4

    mel = librosa.feature.melspectrogram(y=audio, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels)
    mel_db = librosa.power_to_db(mel, ref=np.max)

    fig, ax = plt.subplots(figsize=(12, 4))
    img = librosa.display.specshow(mel_db, sr=sr, hop_length=hop_length, x_axis="time", y_axis="mel", ax=ax)
    ax.set_title("Mel Spectrogram")
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    fig.tight_layout()
    return fig


def plot_mfcc(mfcc, sr, hop_length=256):
    fig, ax = plt.subplots(figsize=(12, 4))
    img = librosa.display.specshow(mfcc, sr=sr, hop_length=hop_length, x_axis="time", ax=ax)
    ax.set_title("MFCC")
    ax.set_ylabel("MFCC Coefficients")
    fig.colorbar(img, ax=ax)
    fig.tight_layout()
    return fig


def plot_f0_curve(f0, sr, hop_length=256):
    times = librosa.frames_to_time(np.arange(len(f0)), sr=sr, hop_length=hop_length)
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(times, f0, linewidth=1.8, color='crimson')
    ax.set_title("F0 Pitch Curve")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_energy_curve(rms, sr, hop_length=256, segments=None):
    times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop_length)
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(times, rms, linewidth=1.8, label="RMS Energy", color='teal')

    if segments:
        for start, end in segments:
            ax.axvspan(start, end, alpha=0.2, color='orange')

    ax.set_title("RMS Energy and VAD Segments")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("RMS Energy")
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right')
    fig.tight_layout()
    return fig