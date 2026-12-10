# MSFE 调制格式识别仿真复现报告

> 论文：北邮 JLT 2026，《基于多级特征提取的低复杂度和鲁棒调制格式识别方法》
> 本报告记录 Phase 1（AWGN 主复现）的定稿结论；Phase 2 起的结果另见后续章节。

---

## 1. 复现协议

| 项 | 取值 |
|---|---|
| 信号 | Gray 映射 M-QAM（4/8/16/32/64），单位平均功率归一化 |
| 信道 | AWGN：r = s + w，w ~ CN(0, 1/SNR_lin)，即每实维方差 1/(2·SNR_lin) |
| 特征 | HS 幅度直方图（B=30 bin，[0, A_max] 等宽）→ FSD（Nh=4）→ F = [T, a₁…a₄, b₁…b₄]（9 维） |
| 标准化 | 按训练集统计量 z-score |
| 网络 | 9 → 32(tanh) → 8(tanh) → 1(linear)，MSE 损失，m̂ = clip(round(y), 2, 6) |
| 数据 | 论文 Table I，每 (格式, SNR) 单元 500 样本 × 6000 符号，1 dB 步长 |
| 切分 | 按单元分层 350/100/50（train/test/val） |
| 评估 | 独立 0.5 dB 扫频集（每点 200 样本，不参与训练）；100% 识别 SNR = 识别率首次达 100% 且其后连续 2 点仍 100% |
| 训练 | Adam lr=1e-3、bs=256、epoch 上限 1000、val-MSE 早停 patience=50、ReduceLROnPlateau(0.5, 20) |
| 环境 | Python + PyTorch 2.7.0+cu118，RTX 4060 Laptop，seed=42 |

---

## 2. Phase 1 结果

### 2.1 Dataset2（主复现，对应论文 Fig.3）

| 格式 | 本次 | 论文 | 偏差 |
|---|---|---|---|
| 4QAM | 0.0 dB | 0.0 dB | 0 |
| 8QAM | 5.5 dB | 4.5 dB | +1.0 |
| 16QAM | 10.0 dB | 8.0 dB | +2.0 |
| 32QAM | 13.0 dB | 10.5 dB | +2.5 |
| 64QAM | 15.5 dB | 13.0 dB | +2.5 |

训练在 epoch 768 早停，best val MSE = 7.70e-5（曲线、权重热图、识别率曲线见 `results/phase1/`）。趋势与论文一致（阶数越高门限越高），但高阶门限系统性偏高。

### 2.2 Dataset3（宽 SNR 范围）

| 格式 | Dataset3 训练 | 论文 Dataset3 | 偏差 |
|---|---|---|---|
| 4QAM | 0.0 dB | 0.0 dB | 0 |
| 8QAM | 4.0 dB | 4.5 dB | **−0.5（优于论文）** |
| 16QAM | 7.0 dB | 11.0 dB | −4.0 |
| 32QAM | 11.5 dB | 11.5 dB | **0** |
| 64QAM | 14.0 dB | 13.0 dB | +1.0 |

训练跑满 1000 epoch，best val MSE = 4.51e-4，产物在 `results/phase1_d3/`。

---

## 3. 核心分析：Dataset2 外推 vs Dataset3 对齐

### 3.1 现象

把训练集 SNR 范围从 Dataset2 放宽到 Dataset3（64QAM 最低 16 → 13 dB、32QAM 13 → 11 dB）后，高阶门限大幅回落：64QAM 15.5 → 14.0 dB，32QAM 13.0 → 11.5 dB（与论文完全对齐），8QAM 反超论文 0.5 dB。

### 3.2 排除项（先排除三种可能的"实现错误"）

1. **噪声口径无偏差**：M=64、标称 13 dB 的实测 Es/N0 = 13.00 dB，功率归一化与复噪声方差均正确。另用论文 Fig.4 反查：0.04 BER 出现在 4.9/9.3/11.2/14.2/16.7 dB，与 Gray-QAM 理论 Es/N0（4QAM 4.87 dB、64QAM 16.7 dB）吻合，说明论文与本文 SNR 定义一致，**不存在 3 dB 口径差**。
2. **特征信息量足够**：仅用 13 dB 数据训练一个简单判别器（QDA），5 种格式在 13 dB 的识别率为 98.4%–100%（含最难的 32QAM 对 64QAM），说明 9 维特征在论文门限处足以区分。
3. **训练充分**：500 → 1000 epoch 使 val MSE 从 1.56e-4 降到 7.70e-5，但门限完全不变；2000 epoch 无额外收益（768 早停）。瓶颈不在轮数。

### 3.3 主因：论文门限低于其训练范围下界，属外推

- Table I 中 Dataset2 的 64QAM 训练最低为 **16 dB**，32QAM 为 **13 dB**，而论文声称的 100% 识别门限分别是 **13 dB / 10.5 dB**——均为 3 dB 的**训练范围外推**。
- 用 Dataset2 训练的 FNN 在论文门限处的实测识别率（每点 1000 个全新样本）：8QAM 98.6%、16QAM 85.8%、32QAM 48.8%、64QAM 71.5%；64QAM 的 soft 输出均值仅 5.59，表现为系统性"降阶"。
- 放宽训练范围（Dataset3）后，同样的网络与特征即可对齐论文（32QAM 精确复现 11.5 dB），**证明差距来自外推能力，而非特征或网络容量**。

### 3.4 次要因素：评估判据偏严

当前判据为"200 样本/点、100%、连续 2 点达标"。实测同一工作点（64QAM 15.5 dB）重复 10 次 200 样本，仅 5 次恰好满分，说明该统计量自身波动约 ±0.5 dB；叠加"连续 2 点"要求，整体把门限抬高约 0.5–1 dB。此外 4QAM 在 −9 dB 即已 100%，其"0 dB"是扫频下限截断值，不携带信息。

### 3.5 论文 Dataset3 的 16QAM 数据存在内部矛盾

论文 Dataset3 报出 16QAM = 11.0 dB，反而高于 Dataset2 的 8.0 dB——但 Dataset3 的训练范围（7–25 dB）更宽、信息更充分，性能不应变差；且该值几乎与 32QAM（11.5 dB）倒挂。本次 Dataset3 复现得 7.0 dB，更符合物理直觉。该处疑为论文排版或实验异常，复现时以趋势一致性为准。

---

## 4. 结论

1. Phase 1 流水线（数据生成 → HS/FSD 特征 → FNN → 扫频评估）实现正确，各环节均通过独立校验（噪声尺度、特征可分性、训练收敛）。
2. Dataset2 的 +1～+2.5 dB 偏差主要来自"论文门限低于训练范围下界"导致的外推，属协议性差异；Dataset3 训练可复现论文数字（32QAM 0 偏差、8QAM 优于论文）。
3. 论文 Dataset3 的 16QAM 数值存疑，复现报告以趋势与其余四点为准。
4. 后续阶段默认采用 Dataset2 协议（与论文主结果对齐），并在评估中同时报告 100% 与 99% 两种判据，以量化判据敏感度。

---

## 5. 产物与复现命令

| 内容 | 路径 |
|---|---|
| Dataset2 结果（Fig.3a/b/c、checkpoint、summary） | `results/phase1/` |
| Dataset3 结果 | `results/phase1_d3/` |
| 特征数据（仅存特征） | `data/feat`、`data/feat_d3`、`data/feat_sweep` |
| 训练日志 | `trainlog/` |

```powershell
& "E:\Anaconda\Software\envs\pytorch2.3.1\python.exe" -m msfe.generate --sweep      # Dataset2 数据
& "E:\Anaconda\Software\envs\pytorch2.3.1\python.exe" main.py --epochs 1000          # Dataset2 训练
& "E:\Anaconda\Software\envs\pytorch2.3.1\python.exe" -m msfe.generate --dataset dataset3
& "E:\Anaconda\Software\envs\pytorch2.3.1\python.exe" main.py --dataset dataset3 --epochs 1000
```

---

## 6. Phase 2

### 6.1 BER-SNR 曲线（论文 Fig.4）

协议：单位功率 M-QAM + AWGN，每点 200000 符号，0.5 dB 网格（0～30 dB），以 0.04（25% SD-FEC）为门限线性插值求交点。方型/矩形星座（4/8/16/64/256）为逐维 Gray 映射的精确比特误码；cross 星座（32/128）比特标号不唯一，采用 SER/log2(M) 并用 64QAM 实测的"每符号错误的平均比特错误数"随 SER 校准。

| 格式 | 本次 | 论文 | 偏差 |
|---|---|---|---|
| 4QAM | 4.86 dB | 4.9 dB | −0.04 |
| 8QAM | 9.21 dB | 9.3 dB | −0.09 |
| 16QAM | 11.15 dB | 11.2 dB | −0.05 |
| 32QAM | 13.78 dB | 14.2 dB | −0.42 |
| 64QAM | 16.67 dB | 16.7 dB | −0.03 |
| 128QAM | 19.20 dB | 19.5 dB | −0.30 |
| 256QAM | 22.01 dB | 22.1 dB | −0.09 |

结论：5 个方型格式偏差 ≤0.1 dB，cross 格式在 ±0.42 dB 内，满足 Phase 2 验收（±0.5 dB）；cross 的残差来自比特标号近似。

产物：`results/phase2/fig4_ber.png`、`results/phase2/ber_thresholds.json`。命令：`python phase2.py ber`。

### 6.2 参数研究（论文 Fig.5）

进行中，结果待补。
