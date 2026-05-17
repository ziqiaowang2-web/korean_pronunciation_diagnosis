import streamlit as st
import numpy as np
import pandas as pd
import os
import tempfile
import matplotlib.pyplot as plt

from src.audio_io import load_audio
from src.preprocessing import (
    normalize_audio,
    spectral_gate_denoise,
    trim_silence,
    simple_vad_segments,
)
from src.features import extract_all_features, summarize_features
from src.pronunciation import analyze_korean_text, score_pronunciation, generate_feedback
from src.visualization import (
    plot_waveform,
    plot_spectrogram,
    plot_mel_spectrogram,
    plot_mfcc,
    plot_f0_curve,
    plot_energy_curve,
)

# =========================
# 1. 界面配置与国际化 (i18n) 数据字典
# =========================
st.set_page_config(
    page_title="한국어 발음 진단 시스템 / 韩语发音诊断系统",
    page_icon="🎧",
    layout="wide"
)

# 初始化语言状态（默认韩语 KO）
if "lang" not in st.session_state:
    st.session_state.lang = "KO"

# 国际化文案字典
LANG_DICT = {
    "KO": {
        "title": "🎧 한국어 발음 진단 및 오디오 신호 처리 시스템",
        "sidebar_setting": "⚙️ 매개변수 설정",
        "target_sr": "목표 샘플링 레이트 (Hz)",
        "enable_denoise": "간이 스펙트럼 노이즈 제거 활성화",
        "trim_silence": "앞뒤 묵음 제거",
        "vad_setting": "묵음 및 VAD 설정",
        "top_db_help": "값이 작을수록 약한 소리가 더 많이 남습니다. 한국어는 20-25를 권장합니다.",
        "vad_help": "값이 작을수록 음성으로 쉽게 인식됩니다. 한국어는 0.1-0.2를 권장합니다.",
        "sec_1": "1. 목표 한국어 텍스트 입력",
        "input_label": "낭독할 한국어 단어나 문장을 입력하세요",
        "view_analysis": "한국어 텍스트 분석 보기",
        "sec_2": "2. 한국어 녹음 또는 파일 업로드",
        "tab_rec": "🎤 웹에서 직접 녹음",
        "tab_upload": "📁 오디오 파일 업로드",
        "rec_info": "아래 마이크 버튼을 눌러 녹음을 시작하고 위의 텍스트를 읽으세요. 3~10초 녹음을 권장합니다.",
        "rec_btn": "녹음 시작하기",
        "upload_info": "또는 여기에서 로컬 파일을 업로드하세요 (wav, mp3, flac, ogg, m4a 지원)",
        "stop_info": "먼저 오디오를 녹음하거나 업로드해 주세요.",
        "spinner_msg": "🎵 오디오를 분석하고 음향 특성을 추출하는 중입니다...",
        "error_short": "녹음이 너무 짧습니다. 유효 길이가 부족하므로 조금 더 길게 다시 녹음해 주세요.",
        "sec_3": "3. 오디오 재생",
        "raw_audio": "원본 오디오",
        "proc_audio": "전처리 후 오디오",
        "sec_4": "4. 발음 진단 결과",
        "total_score": "총점",
        "speed_score": "말하기 속도 점수",
        "pitch_score": "음고 안정성 점수",
        "energy_score": "에너지 안정성 점수",
        "feedback_title": "피드백 및 제안",
        "sec_5": "5. 강의 지식 포인트 시각화",
        "sec_6": "6. 분석 데이터 테이블",
        "download_btn": "CSV 분석 결과 다운로드",
        "error_msg": "오디오 처리 중 오류 발생",
        "table_cols": ["목표 텍스트", "샘플링 레이트(Hz)", "총 길이(초)", "유효 음성 길이(초)", "묵음 비율", "예상 음절 수", "말하기 속도(음절/초)",
                       "평균 음고(Hz)", "음고 표준편차(Hz)", "평균 에너지(RMS)", "에너지 표준편차", "총점"]
    },
    "ZH": {
        "title": "🎧 韩语发音诊断与音频信号处理系统",
        "sidebar_setting": "⚙️ 参数设置",
        "target_sr": "目标采样率",
        "enable_denoise": "启用简单频谱降噪",
        "trim_silence": "去除首尾静音",
        "vad_setting": "静音与VAD设置",
        "top_db_help": "值越小，保留的弱音越多；韩语建议使用20-25",
        "vad_help": "值越小，越容易识别为语音；韩语建议使用0.1-0.2",
        "sec_1": "1. 输入目标韩语文本",
        "input_label": "请输入你想朗读的韩语单词或句子",
        "view_analysis": "查看韩语文本分析",
        "sec_2": "2. 录制或上传韩语录音",
        "tab_rec": "🎤 网页直接录音",
        "tab_upload": "📁 上传音频文件",
        "rec_info": "请点击下方麦克风开始录音，朗读上方的韩语文本。建议录音 3 到 10 秒。",
        "rec_btn": "点击开始录音",
        "upload_info": "或者在这里上传本地文件 (支持 wav, mp3, flac, ogg, m4a)",
        "stop_info": "请先上传或录制一段音频。",
        "spinner_msg": "🎵 正在解析音频并提取声学特征（这可能需要几秒钟）...",
        "error_short": "录音太短，有效长度不足，请重新录制稍微长一点的音频。",
        "sec_3": "3. 音频播放",
        "raw_audio": "原始音频",
        "proc_audio": "预处理后音频",
        "sec_4": "4. 发音诊断结果",
        "total_score": "总评分",
        "speed_score": "语速评分",
        "pitch_score": "音高稳定性",
        "energy_score": "能量稳定性",
        "feedback_title": "反馈建议",
        "sec_5": "5. 课程知识点可视化",
        "sec_6": "6. 分析数据表",
        "download_btn": "下载 CSV 分析结果",
        "error_msg": "处理音频时出错",
        "table_cols": ["目标文本", "采样率(Hz)", "总时长(秒)", "有效语音时长(秒)", "静音比例", "预计音节数",
                       "语速(音节/秒)", "平均音高(Hz)", "音高标准差(Hz)", "平均能量(RMS)", "能量标准差", "总评分"]
    }
}

# =========================
# 2. 右上角多语言切换栏
# =========================
# 利用 columns 划分，把按钮推到最右侧
top_col1, top_col2 = st.columns([8.5, 1.5])
with top_col2:
    lang_options = ["한국어 (KO)", "中文 (ZH)"]
    current_index = 0 if st.session_state.lang == "KO" else 1
    selected_lang = st.selectbox("🌐 Language", lang_options, index=current_index, label_visibility="collapsed")

    # 根据选择即时重刷状态
    new_lang = "KO" if "한국어" in selected_lang else "ZH"
    if new_lang != st.session_state.lang:
        st.session_state.lang = new_lang
        st.rerun()

# 锁定当前语言的数据文本
T = LANG_DICT[st.session_state.lang]

# 渲染主标题
top_col1.title(T["title"])

# =========================
# 3. Sidebar 参数设置
# =========================
st.sidebar.header(T["sidebar_setting"])

sample_rate = st.sidebar.selectbox(T["target_sr"], [8000, 16000, 22050, 44100], index=1)
enable_denoise = st.sidebar.checkbox(T["enable_denoise"], value=True)
trim_silence_enabled = st.sidebar.checkbox(T["trim_silence"], value=True)

st.sidebar.subheader(T["vad_setting"])
top_db = st.sidebar.slider("top_db", 10, 40, 20, help=T["top_db_help"])
vad_threshold = st.sidebar.slider("VAD", 0.05, 0.5, 0.12, step=0.01, help=T["vad_help"])

n_fft = st.sidebar.selectbox("STFT n_fft", [512, 1024, 2048], index=1)
hop_length = st.sidebar.selectbox("hop_length", [128, 256, 512], index=1)
n_mels = st.sidebar.slider("Mel", 32, 128, 80)
n_mfcc = st.sidebar.slider("MFCC", 13, 40, 20)

# =========================
# 4. 输入目标韩语文本
# =========================
st.header(T["sec_1"])
target_text = st.text_input(T["input_label"], "안녕하십니까? 저는 세명대학교 학생입니다.")

if target_text:
    with st.expander(T["view_analysis"]):
        text_info = analyze_korean_text(target_text)
        st.write(text_info)

# =========================
# 5. 录制或上传韩语录音
# =========================
st.header(T["sec_2"])

tab_record, tab_upload = st.tabs([T["tab_rec"], T["tab_upload"]])

audio_source = None
file_suffix = ".wav"

with tab_record:
    st.info(T["rec_info"])
    recorded_audio = st.audio_input(T["rec_btn"])
    if recorded_audio is not None:
        audio_source = recorded_audio

with tab_upload:
    uploaded_file = st.file_uploader(T["upload_info"], type=["wav", "mp3", "flac", "ogg", "m4a"])
    if uploaded_file is not None:
        audio_source = uploaded_file
        file_suffix = os.path.splitext(uploaded_file.name)[1]

if audio_source is None:
    st.stop()

# 安全处理临时文件
with tempfile.NamedTemporaryFile(delete=False, suffix=file_suffix) as tmp_file:
    tmp_file.write(audio_source.getbuffer())
    temp_path = tmp_file.name

try:
    with st.spinner(T["spinner_msg"]):
        # =========================
        # 6. 加载与预处理音频
        # =========================
        y, sr = load_audio(temp_path, sample_rate)

        y_processed = normalize_audio(y)
        if trim_silence_enabled:
            y_processed = trim_silence(y_processed, top_db=top_db)
        if enable_denoise:
            y_processed = spectral_gate_denoise(y_processed, sr=sr, n_fft=n_fft, hop_length=hop_length)

        segments = simple_vad_segments(y_processed, sr=sr, threshold_ratio=vad_threshold)

        if len(y_processed) < n_fft:
            st.error(T["error_short"])
            st.stop()

        # =========================
        # 7. 音频播放
        # =========================
        st.header(T["sec_3"])
        col1, col2 = st.columns(2)
        with col1:
            st.subheader(T["raw_audio"])
            st.audio(y, sample_rate=sr)
        with col2:
            st.subheader(T["proc_audio"])
            st.audio(y_processed, sample_rate=sr)

        # =========================
        # 8. 特征提取与动态语速修正
        # =========================
        features = extract_all_features(
            y_processed, sr=sr, n_fft=n_fft, hop_length=hop_length,
            n_mels=n_mels, n_mfcc=n_mfcc
        )
        summary = summarize_features(features, y_processed, sr, segments)

        # 【算法核心优化】：动态计算真实的真实语速（音节 / 有效语音时长）
        if text_info and summary["speech_duration_sec"] > 0:
            summary["speech_rate"] = text_info["estimated_syllables"] / summary["speech_duration_sec"]
        else:
            summary["speech_rate"] = 0.0

        # =========================
        # 9. 发音评分与反馈生成
        # =========================
        score_result = score_pronunciation(summary, text_info)
        feedback = generate_feedback(score_result, summary, text_info)

    # =========================
    # 10. 发音诊断结果展示
    # =========================
    st.header(T["sec_4"])
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric(T["total_score"], f"{score_result['total_score']:.1f}/100")
    with col2:
        st.metric(T["speed_score"], f"{score_result['speed_score']:.1f}")
    with col3:
        st.metric(T["pitch_score"], f"{score_result['pitch_score']:.1f}")
    with col4:
        st.metric(T["energy_score"], f"{score_result['energy_score']:.1f}")

    st.subheader(T["feedback_title"])
    for item in feedback:
        # 如果是 KO 模式，在此可以考虑翻译反馈，由于原本库输出中文，这里作为双语提示输出
        st.write(f"• {item}")

    # =========================
    # 11. 课程知识点可视化
    # =========================
    st.header(T["sec_5"])
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "Waveform", "STFT Spectrogram", "Mel Spectrogram",
        "MFCC", "F0 Pitch", "Energy / VAD"
    ])

    # 清理可能残存的 matplotlib 绘图资源，避免内存崩溃
    plt.close('all')

    with tab1:
        fig = plot_waveform(y_processed, sr, title="Waveform after Preprocessing")
        st.pyplot(fig)

    with tab2:
        fig = plot_spectrogram(y_processed, sr, n_fft=n_fft, hop_length=hop_length)
        st.pyplot(fig)

    with tab3:
        fig = plot_mel_spectrogram(y_processed, sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels)
        st.pyplot(fig)

    with tab4:
        fig = plot_mfcc(features["mfcc"], sr, hop_length=hop_length)
        st.pyplot(fig)

    with tab5:
        fig = plot_f0_curve(features["f0"], sr, hop_length=hop_length)
        st.pyplot(fig)

    with tab6:
        fig = plot_energy_curve(features["rms"], sr, hop_length=hop_length, segments=segments)
        st.pyplot(fig)

    # =========================
    # 12. 分析数据表（多语言列名映射）
    # =========================
    st.header(T["sec_6"])

    raw_data_row = [
        target_text,
        sr,
        round(summary["duration_sec"], 3),
        round(summary["speech_duration_sec"], 3),
        round(summary["silence_ratio"], 4),
        text_info["estimated_syllables"],
        round(summary["speech_rate"], 2),
        round(summary["mean_f0"], 1),
        round(summary["std_f0"], 1),
        round(summary["mean_rms"], 4),
        round(summary["std_rms"], 4),
        round(score_result["total_score"], 1)
    ]

    display_df = pd.DataFrame([raw_data_row], columns=T["table_cols"])
    st.dataframe(display_df, use_container_width=True)

    csv = display_df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(T["download_btn"], csv, file_name="pronunciation_analysis.csv", mime="text/csv")

except Exception as e:
    st.error(f"{T['error_msg']}: {e}")
finally:
    # 全局最终安全销毁临时文件
    if 'temp_path' in locals() and os.path.exists(temp_path):
        os.unlink(temp_path)