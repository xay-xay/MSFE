# -*- coding: utf-8 -*-
"""MSFE 特征提取：直方图统计 HS（论文式 1-5）+ 傅里叶级数分解 FSD（论文式 6-8）。

输入为符号级（1 sample/symbol）复接收符号 r (S, N)：
  S = 样本数，N = 每样本符号数（主复现 6000）。
输出特征 F = [T, a_1..a_Nh, b_1..b_Nh]，T = A_max（主配置 Nh=4，共 9 维）。
"""
import numpy as np


def histogram_stats(amp, B=30):
    """式(1)-(5)。amp: (S, N) 幅度矩阵（|r|）。

    返回:
      h:    (S, B) 各 bin 计数
      amax: (S,)   每样本最大幅度 A_max = max{|s(n)|}
    边界 a_i=(i-1)*dA，dA=A_max/B；末 bin 右闭以吸收恰等于 A_max 的样本。
    """
    amp = np.asarray(amp, dtype=np.float64)
    amax = amp.max(axis=1)
    amax = np.where(amax > 0, amax, 1.0)
    idx = np.floor(amp / amax[:, None] * B).astype(np.int64)
    np.clip(idx, 0, B - 1, out=idx)
    S = amp.shape[0]
    flat = idx + np.arange(S)[:, None] * B
    h = np.bincount(flat.ravel(), minlength=S * B).reshape(S, B).astype(np.float64)
    return h, amax


def fsd_coefficients(h, Nh=4, B=30):
    """式(7)-(8) 的离散实现。

    取 bin 中心 t_i=(i-0.5)*dA 做 Riemann 积分，并利用 dA/T = 1/B 化简：
      a_n = (2/B) * sum_i h_i * cos(2*pi*n*(i-0.5)/B)
      b_n = (2/B) * sum_i h_i * sin(2*pi*n*(i-0.5)/B)
    返回 a, b: (S, Nh)。
    """
    i = np.arange(1, B + 1) - 0.5
    n = np.arange(1, Nh + 1)[:, None]
    arg = 2.0 * np.pi * n * i[None, :] / B
    a = (2.0 / B) * (h @ np.cos(arg).T)
    b = (2.0 / B) * (h @ np.sin(arg).T)
    return a, b


def extract_features(r, B=30, Nh=4):
    """r: (S, N) 复接收符号 -> F: (S, 1+2*Nh) = [T, a_1..a_Nh, b_1..b_Nh]。"""
    amp = np.abs(np.asarray(r))
    if amp.ndim == 1:
        amp = amp[None, :]
    h, amax = histogram_stats(amp, B)
    a, b = fsd_coefficients(h, Nh, B)
    return np.concatenate([amax[:, None], a, b], axis=1)


def feature_names(Nh=4):
    """特征维名，供热图/表格标注。"""
    return ["T"] + ["a%d" % n for n in range(1, Nh + 1)] + ["b%d" % n for n in range(1, Nh + 1)]
