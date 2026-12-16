# -*- coding: utf-8 -*-
"""单偏振相干光纤链路（OptiCommPy）：RRC 成形 -> SSFM 传播 -> 理想相干接收 -> EDC -> 匹配滤波。

- 发射：unit-power 复符号，SpS=2，RRC rolloff=0.2（论文设定）
- 信道：optic.models.channels.ssfm，每跨 80 km + EDFA（amp='edfa'，NF 可配）
- 接收：EDC（频域 CD 补偿，可注入残余 CD）+ 匹配滤波 + 已知符号辅助的定时对齐
- 不含 CMA：EDC 精确补偿后 RRC 满足 Nyquist，残余 ISI 很小；对齐用已知符号，
  仅用于整数时延/相位选择，不参与特征计算。

链路参数（G.652 单模光纤，论文设定）：alpha=0.2 dB/km, D=17 ps/nm/km, gamma=1.3 1/W/km,
Fc=193.1 THz, Rs=32 GBaud, NF=5 dB。均为可覆盖的默认值。
"""
import numpy as np
from scipy.signal import correlate

from optic.dsp.core import pulseShape, firFilter, upsample
from optic.dsp.equalization import edc
from optic.models.channels import ssfm
from optic.utils import parameters, dBm2W

RS = 32e9                     # 符号率
SPS = 2                       # 每符号采样数
ALPHA_DB = 0.2                # 衰减 dB/km
D_PSNM = 17.0                 # 色散 ps/nm/km（论文 G.652）
GAMMA = 1.3                   # 非线性 1/W/km
FC = 193.1e12                 # 光载波
LSPAN = 80.0                  # 跨段长度 km
B2B_SNR_DB = 24.0             # 0 km 背靠背：注入的接收机噪声底（匹配滤波后约 27 dB，落在训练域内）
EDC_TAPS = 16384              # EDC 抽头数（过长会无谓增加计算量，16384 已达 -41 dB 精度）
EDC_NFFT = 32768              # EDC 分块 FFT 长度


def _rrc_taps(n_taps=256, roll_off=0.2):
    p = parameters()
    p.pulseType = "rrc"
    p.SpS = SPS
    p.nFilterTaps = n_taps
    p.rollOff = roll_off
    return pulseShape(p)


def transmit(sym):
    """复符号 -> SpS 过采样波形（单位平均功率）。"""
    h = _rrc_taps()
    x = firFilter(h, upsample(sym, SPS))
    x = x / np.sqrt(np.mean(np.abs(x) ** 2))
    return x, h


def propagate(x, L_km, P_dbm, hz=5.0, nf_db=5.0, seed=1):
    """SSFM 传播。L_km=0 表示背靠背：按 B2B_SNR_DB 注入接收机噪声（无光纤）。"""
    if L_km <= 0:
        rng = np.random.default_rng(int(seed))
        snr = 10.0 ** (B2B_SNR_DB / 10.0)
        w = (rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape)) / np.sqrt(2.0 * snr)
        return x + w
    p = parameters()
    p.Ltotal = float(L_km)
    p.Lspan = min(LSPAN, float(L_km))
    p.hz = float(hz)
    p.alpha = ALPHA_DB
    p.D = D_PSNM
    p.gamma = GAMMA
    p.Fc = FC
    p.Fs = SPS * RS
    p.amp = "edfa"
    p.NF = float(nf_db)
    p.seed = int(seed)
    p.prgsBar = False
    Ei = np.sqrt(dBm2W(P_dbm)) * x
    return ssfm(Ei, p)


def _find_lag(z, sym, win=200000):
    """用已知符号估计整数时延（FFT 互相关，取峰值）。"""
    n = min(len(z), len(sym), win)
    c = correlate(z[:n], sym[:n], mode="full", method="fft")
    return int(np.argmax(np.abs(c))) - (n - 1)


def _frac_shift(z, d):
    """FFT 相位法分数采样时延（d 单位：采样点）。信号带限于 0.6·Rs < 1/(2Tsps)，无混叠。"""
    if d == 0.0:
        return z
    N = len(z)
    f = np.fft.fftfreq(N)
    return np.fft.ifft(np.fft.fft(z) * np.exp(-2j * np.pi * f * d))


def receive(eo, h, sym, L_km, res_cd=0.0):
    """理想相干接收 + EDC（残留 CD 以补偿量失配注入）+ 匹配滤波 + 定时对齐。"""
    d_comp = D_PSNM - (res_cd / L_km if L_km > 0 else 0.0)
    p = parameters()
    p.L = float(L_km) if L_km > 0 else 1.0
    p.D = d_comp
    p.Fc = FC
    p.Fs = SPS * RS
    p.Rs = RS
    # OptiCommPy 默认按色散量估算抽头数（80 km 时仅 ~48 抽头），频域采样过粗会残留 ~22 dB 的
    # 补偿误差；固定为长 FIR 后无噪声链路 EVM 可达 -41 dB，残余 CD 才成为唯一失真来源。
    p.NfilterCoeffs = EDC_TAPS
    p.Nfft = EDC_NFFT
    y = edc(eo, p) if L_km > 0 else eo
    y = firFilter(h, y)

    # 定时：整数相位（SpS 个）+ 1/16 采样分数相位（在抽取前做移位），取与已知符号 MSE 最小者
    best = None
    for d in np.arange(0.0, 1.0, 0.0625):
        yd = _frac_shift(y, float(d))
        for ph in range(SPS):
            z = yd[ph::SPS]
            lag = _find_lag(z, sym)
            start = max(lag, 0)
            n = min(len(z) - start, len(sym))
            if n < 1000:
                continue
            mse = float(np.mean(np.abs(z[start:start + n] - sym[:n]) ** 2))
            if best is None or mse < best[0]:
                best = (mse, start, z)
    if best is None:
        raise RuntimeError("定时对齐失败")
    _, start, z = best
    n = min(len(z) - start, len(sym))
    return z[start:start + n]


def evm_db(rx, ref):
    """归一化后按参考符号计算 EVM（dB），用于链路自检。"""
    n = min(len(rx), len(ref))
    rx, ref = rx[:n], ref[:n]
    g = np.vdot(rx, ref) / np.vdot(rx, rx)      # 最小二乘增益
    e = rx * g - ref
    return 10 * np.log10(np.mean(np.abs(e) ** 2) / np.mean(np.abs(ref) ** 2))
