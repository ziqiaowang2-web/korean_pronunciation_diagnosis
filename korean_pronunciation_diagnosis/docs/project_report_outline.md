# 项目报告提纲

## 题目
面向韩语学习者的发音诊断与可视化系统  
Korean Pronunciation Diagnosis and Visualization System for Korean Language Learners

## 1. Introduction
说明项目背景：
- 韩语学习者在发音学习中需要直观反馈。
- 单纯语音识别只能给出文本结果，不能解释发音问题。
- 因此本项目结合音频信号处理和语音特征分析，构建一个可解释的发音诊断系统。

## 2. Related Course Knowledge
可以对应课件内容写：
- Digital audio: sample rate, amplitude, waveform
- Time-frequency analysis: FFT, STFT, Spectrogram
- Speech features: Mel Spectrogram, MFCC, Delta MFCC
- Audio preprocessing: normalization, denoising, VAD
- Phonetics: F0, energy, Korean syllable and pronunciation rules
- Evaluation: speech rate, silence ratio, pitch stability, energy stability

## 3. System Design
画一个系统流程图：

Input Korean Text + User Audio  
→ Audio Loading  
→ Resampling  
→ Normalization  
→ Silence Trimming  
→ Spectral Denoising  
→ VAD  
→ Feature Extraction  
→ Pronunciation Scoring  
→ Visualization and Feedback

## 4. Audio Preprocessing
介绍：
- Resampling to 16 kHz
- Peak normalization
- Silence trimming
- Simple spectral gating denoising
- Energy-based VAD

## 5. Feature Extraction
介绍：
- Waveform
- STFT Spectrogram
- Mel Spectrogram
- MFCC
- F0 Pitch Curve
- RMS Energy

## 6. Korean Pronunciation Diagnosis
介绍：
- 韩语文本音节拆分
- 初声、中声、终声分析
- 简单韩语音变提示
- 语速、静音比例、音高稳定性、能量稳定性评分

## 7. Experiments and Results
建议准备 3 组实验：
1. 安静环境录音
2. 带噪声环境录音
3. 故意快读或慢读录音

可以放表格：

| Audio | Duration | Speech Rate | Mean F0 | Silence Ratio | Score |
|---|---:|---:|---:|---:|---:|

并展示：
- Waveform
- Mel Spectrogram
- MFCC
- F0 Curve

## 8. Innovation Points
可以写：
1. 不仅输出识别结果，而是提供可解释发音反馈。
2. 将韩语音韵规则与声学特征结合。
3. 同时展示时域、频域、Mel 域和音高曲线。
4. 引入噪声环境下的鲁棒性分析。
5. 适合韩语学习者自我练习和课堂演示。

## 9. Conclusion
总结系统实现的功能、课程知识点应用和未来改进方向。

## 10. Future Work
- 加入标准发音数据库对比
- 加入 Whisper 或 CTC 模型做自动转写
- 加入 DTW 做用户语音和标准语音对齐
- 加入更完整的 Korean G2P
- 增加实时录音功能
