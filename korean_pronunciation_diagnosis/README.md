# (streamlit run app.py)


# Korean Pronunciation Diagnosis & Visualization System
# 韩语发音诊断与可视化系统

本项目是一个面向“音频信号处理”课程的 PyCharm + Streamlit 项目。  
系统可以上传韩语发音音频，完成音频预处理、降噪、VAD、频谱分析、MFCC、F0 音高分析、简单发音评分和可视化报告生成。

## 1. 项目功能

- 上传 WAV/MP3/FLAC/OGG/M4A 音频
- 自动重采样到 16 kHz
- 音频归一化
- 简单降噪
- VAD 语音段检测
- 波形图、频谱图、Mel Spectrogram、MFCC 可视化
- F0 音高曲线分析
- 语速、静音比例、能量稳定性分析
- 输入目标韩语文本后进行简单发音规则提示
- 生成 CSV 分析结果
- 适合期末项目展示和报告撰写

## 2. 推荐环境

建议使用 Python 3.11 或 3.12。  
如果你当前 PyCharm 默认是 Python 3.13，也可以先试；如果安装 `librosa`、`streamlit` 或音频库报错，建议换 Python 3.11。

## 3. 安装依赖

在 PyCharm 的 Terminal 中运行：

```bash
pip install -r requirements.txt
```

如果 `pyaudio` 安装失败，不影响本项目，因为当前版本主要采用“上传音频文件”的方式分析。

## 4. 运行项目

在项目根目录运行：

```bash
streamlit run app.py
```

运行后浏览器会自动打开界面。

## 5. 推荐项目目录

```text
korean_pronunciation_diagnosis/
│
├── app.py                      # Streamlit 主程序
├── requirements.txt            # 依赖包
├── README.md                   # 项目说明
│
├── src/
│   ├── audio_io.py             # 音频读取、保存、格式处理
│   ├── preprocessing.py        # 重采样、归一化、降噪、VAD
│   ├── features.py             # STFT、Mel、MFCC、F0、能量特征
│   ├── pronunciation.py        # 韩语发音规则与评分
│   ├── visualization.py        # 图像可视化
│   └── report.py               # 结果导出
│
├── assets/                     # 界面资源，可空
├── samples/                    # 示例音频，可放自己的录音
├── outputs/                    # 输出结果
└── docs/
    └── project_report_outline.md
```

## 6. 期末报告建议

报告可以按照以下结构写：

1. Introduction
2. Related Course Knowledge
3. System Design
4. Audio Preprocessing
5. Feature Extraction
6. Korean Pronunciation Diagnosis
7. Experiments and Results
8. Conclusion

详细提纲见 `docs/project_report_outline.md`。

## 7. 注意事项

- 音频尽量使用 WAV 格式，采样率不限，系统会自动重采样。
- 录音建议 3 到 10 秒。
- 本项目当前是“课程项目型系统”，诊断结果用于学习展示，不等同于专业语音治疗或正式语言考试评分。
