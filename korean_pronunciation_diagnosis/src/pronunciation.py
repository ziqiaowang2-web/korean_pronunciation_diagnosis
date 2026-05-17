import re
import numpy as np


HANGUL_START = 0xAC00
HANGUL_END = 0xD7A3

CHOSEONG = [
    "ㄱ", "ㄲ", "ㄴ", "ㄷ", "ㄸ", "ㄹ", "ㅁ", "ㅂ", "ㅃ", "ㅅ",
    "ㅆ", "ㅇ", "ㅈ", "ㅉ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ"
]

JUNGSEONG = [
    "ㅏ", "ㅐ", "ㅑ", "ㅒ", "ㅓ", "ㅔ", "ㅕ", "ㅖ", "ㅗ", "ㅘ",
    "ㅙ", "ㅚ", "ㅛ", "ㅜ", "ㅝ", "ㅞ", "ㅟ", "ㅠ", "ㅡ", "ㅢ", "ㅣ"
]

JONGSEONG = [
    "", "ㄱ", "ㄲ", "ㄳ", "ㄴ", "ㄵ", "ㄶ", "ㄷ", "ㄹ", "ㄺ",
    "ㄻ", "ㄼ", "ㄽ", "ㄾ", "ㄿ", "ㅀ", "ㅁ", "ㅂ", "ㅄ", "ㅅ",
    "ㅆ", "ㅇ", "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ"
]


def is_hangul_syllable(ch: str) -> bool:
    return HANGUL_START <= ord(ch) <= HANGUL_END


def decompose_hangul_char(ch: str):
    """
    Decompose a Korean syllable into onset, nucleus, coda.
    """
    if not is_hangul_syllable(ch):
        return None

    code = ord(ch) - HANGUL_START
    cho = code // (21 * 28)
    jung = (code % (21 * 28)) // 28
    jong = code % 28

    return CHOSEONG[cho], JUNGSEONG[jung], JONGSEONG[jong]


def analyze_korean_text(text: str):
    """
    Analyze Korean text at a simple syllable and jamo level.

    This is not a complete G2P engine. It is designed for a course project
    to show Korean pronunciation-related analysis.
    """
    clean_text = re.sub(r"\s+", " ", text.strip())
    syllables = [ch for ch in clean_text if is_hangul_syllable(ch)]
    decomposed = []

    for ch in syllables:
        parts = decompose_hangul_char(ch)
        if parts:
            decomposed.append({
                "syllable": ch,
                "onset": parts[0],
                "vowel": parts[1],
                "coda": parts[2],
            })

    rule_hints = detect_rule_hints(clean_text)

    return {
        "text": text,
        "clean_text": clean_text,
        "estimated_syllables": len(syllables),
        "decomposed": decomposed,
        "rule_hints": rule_hints,
    }


def detect_rule_hints(text: str):
    """
    Give simple Korean pronunciation rule hints.
    """
    hints = []

    if "같이" in text:
        hints.append("같이 通常会发生腭化，实际发音接近 [가치]。")
    if "국물" in text:
        hints.append("국물 中 ㄱ + ㅁ 可能发生鼻音化，实际发音接近 [궁물]。")
    if "신라" in text:
        hints.append("신라 中 ㄴ + ㄹ 可能发生流音化，实际发音接近 [실라]。")
    if "좋다" in text:
        hints.append("좋다 中 ㅎ 与后续辅音结合，可能出现激音化。")
    if "먹는" in text:
        hints.append("먹는 中 ㄱ + ㄴ 可能发生鼻音化，实际发音接近 [멍는]。")
    if "학교" in text:
        hints.append("학교 中 ㅎ + ㄱ 的发音需要注意送气特征。")
    if not hints:
        hints.append("未检测到明显音变提示，可重点观察元音、语速、音高和静音比例。")

    return hints


def score_pronunciation(summary: dict, text_info: dict):
    """
    Educational heuristic scoring.

    The score is not a professional pronunciation score.
    It combines speech rate, pitch stability, energy stability and silence ratio.
    """
    estimated_syllables = max(1, text_info.get("estimated_syllables", 1))
    speech_duration = max(1e-6, summary.get("speech_duration_sec", 0.0))
    speech_rate = estimated_syllables / speech_duration
    summary["speech_rate"] = float(speech_rate)

    # For Korean sentence reading, 2.0 - 5.5 syllables/sec is a rough comfortable range.
    if 2.0 <= speech_rate <= 5.5:
        speed_score = 100.0
    elif speech_rate < 2.0:
        speed_score = max(50.0, 100.0 - (2.0 - speech_rate) * 25)
    else:
        speed_score = max(50.0, 100.0 - (speech_rate - 5.5) * 20)

    std_f0 = summary.get("std_f0", 0.0)
    mean_f0 = summary.get("mean_f0", 0.0)

    if mean_f0 <= 1e-6:
        pitch_score = 60.0
    else:
        cv_f0 = std_f0 / mean_f0
        pitch_score = float(np.clip(100.0 - cv_f0 * 120.0, 50.0, 100.0))

    mean_rms = summary.get("mean_rms", 0.0)
    std_rms = summary.get("std_rms", 0.0)
    if mean_rms <= 1e-6:
        energy_score = 50.0
    else:
        cv_rms = std_rms / mean_rms
        energy_score = float(np.clip(100.0 - cv_rms * 80.0, 50.0, 100.0))

    silence_ratio = summary.get("silence_ratio", 0.0)
    silence_score = float(np.clip(100.0 - silence_ratio * 120.0, 40.0, 100.0))

    total_score = (
        0.30 * speed_score +
        0.25 * pitch_score +
        0.25 * energy_score +
        0.20 * silence_score
    )

    return {
        "total_score": float(np.clip(total_score, 0, 100)),
        "speed_score": float(speed_score),
        "pitch_score": float(pitch_score),
        "energy_score": float(energy_score),
        "silence_score": float(silence_score),
    }


def generate_feedback(score_result: dict, summary: dict, text_info: dict):
    """
    Generate Chinese feedback for the user.
    """
    feedback = []

    total = score_result["total_score"]
    if total >= 85:
        feedback.append("整体发音表现较好，语速、音高和能量较稳定。")
    elif total >= 70:
        feedback.append("整体发音可以接受，但仍有部分发音稳定性可以提高。")
    else:
        feedback.append("系统检测到发音稳定性或语速可能存在问题，建议重新录制并放慢语速。")

    rate = summary.get("speech_rate", 0.0)
    if rate < 2.0:
        feedback.append("语速偏慢，可能存在过多停顿。可以尝试更自然地连贯朗读。")
    elif rate > 5.5:
        feedback.append("语速偏快，可能导致韩语音节和辅音发音不清晰。建议适当放慢。")
    else:
        feedback.append("语速处于较合理范围。")

    silence_ratio = summary.get("silence_ratio", 0.0)
    if silence_ratio > 0.35:
        feedback.append("静音比例较高，录音中可能存在明显停顿或首尾空白。")

    mean_f0 = summary.get("mean_f0", 0.0)
    if mean_f0 == 0:
        feedback.append("未能稳定检测到 F0 音高，可能是录音过低、噪声较强或发音过短。")
    else:
        feedback.append(f"平均基频约为 {mean_f0:.1f} Hz，可结合 F0 曲线观察语调变化。")

    for hint in text_info.get("rule_hints", []):
        feedback.append(f"韩语发音规则提示：{hint}")

    feedback.append("建议在报告中结合 Waveform、Mel Spectrogram、MFCC 和 F0 曲线解释发音特点。")

    return feedback
