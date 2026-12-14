# -*- coding: utf-8 -*-
"""数据集加载：读取 msfe.generate 生成的特征文件 -> 分层切分 -> z-score 标准化。

数据规格（与《MSFE仿真复现计划.md》§4 一致）：
  data/feat/M{M}_SNR{SNR}.npz        主数据集单元：500 样本 x (1+2*Nh) 维特征
  data/feat_sweep/M{M}_SNR{SNR}.npz  0.5 dB 步长扫频评估集：每点 200 样本
特征文件由 `python -m msfe.generate [--sweep]` 产出（AWGN 符号级仿真 + HS/FSD 特征）。
文件缺失且 --synthetic 时即时合成同规格数据（仅用于流水线自检）。
"""
import os
import re

import numpy as np

from .generate import (SNR_RANGES, LABEL_OF_M, N_PER_CELL, SPLIT, N_PER_SWEEP,
                       cell_name, cell_seed, gen_cell_features)

_CELL_RE = re.compile(r"M(\d+)_SNR([0-9]+(?:\.[0-9]+)?)\.npz$")


def _select(F, H, mode):
    """Phase 4 消融的特征选择：full=F(9维) / noT=F[:,1:] / T=F[:,:1] / hist=原始直方图 H。"""
    if mode == "full":
        return F
    if mode == "noT":
        return F[:, 1:]
    if mode == "T":
        return F[:, :1]
    if mode == "hist":
        if H is None:
            raise ValueError("特征文件缺少 'H' 键，请重新生成："
                             "python -m msfe.generate --sweep --overwrite")
        return H
    raise ValueError("未知 feat_mode: %s" % mode)


def _cell_features(M, snr, feat_dir, n_samples, n_sym, B, Nh, seed, synthetic,
                   feat_mode="full"):
    """拿到一个 (格式, SNR) 单元的特征矩阵 ——优先从磁盘读，读不到就报错或现场合成"""
    if feat_dir:#特征文件目录
        p = os.path.join(feat_dir, cell_name(M, snr))#拼接后`p` 是完整路径字符串，如`"data/feat_p3/M16_SNR12.npz"`
        if os.path.exists(p):
            with np.load(p) as z:
                F = z["F"]
                H = z["H"] if "H" in z.files else None
            if F.shape[0] == n_samples:#检查样本数量
                return _select(F.astype(np.float64), H, feat_mode)
    if not synthetic:
        raise FileNotFoundError(
            "缺少特征文件 %s，请先运行: python -m msfe.generate --sweep"
            % os.path.join(feat_dir or "", cell_name(M, snr)))
    rng = np.random.default_rng(cell_seed(seed, M, snr))
    F, H = gen_cell_features(M, snr, n_samples, n_sym, rng, B, Nh, with_hist=True)
    return _select(F, H, feat_mode)


def _scan_feat_dir(feat_dir):
    """扫描特征目录（npz 含 'F' 键）-> {(M, snr): path}。"""
    out = {}
    if feat_dir and os.path.isdir(feat_dir):
        for fn in os.listdir(feat_dir):
            m = _CELL_RE.match(fn)  #例：`M16_SNR12.5.npz` → group(1)=`16` 、group(2)=`12.5` ；`readme.txt` →`None`
            if not m:
                continue
            p = os.path.join(feat_dir, fn) #把目录和文件名拼成完整路径，如`data/feat_sweep_p3\M16_SNR12.5.npz` ，供后续打开
            try: #开启异常保护。下面两步要真正读文件，可能失败（文件被占用、截断、根本不是 npz 等）
                with np.load(p) as z:
                    if "F" in z.files:#`z.files` 是文件内所有数组名的列表（如`['F']` ）。这行确认里面确实有特征矩阵`F`
                        out[(int(m.group(1)), float(m.group(2)))] = p
                        """建立索引：键 =`(M, SNR)` 的数值元组，值 = 文件路径。
                        例：`"M16_SNR12.5.npz"` →`out[(16, 12.5)] = "data/feat_sweep_p3/M16_SNR12.5.npz"` 。
                        必须转成`int` /`float` ，因为后面 L101 查询用的键是数值`(16, 12.5)` ；字符串键`("16", "12.5")` 会查不到"""
            except Exception:
                continue
    return out


def build_dataset(feat_dir="data/feat", feat_sweep_dir="data/feat_sweep",
                  B=30, Nh=4, n_sym=6000, seed=42, synthetic=False, standardize=True,
                  ranges=None, feat_mode="full"):
    """构建特征数据集（ranges 为论文 Table I 的 {M: (lo, hi)}，默认 Dataset2）。

    返回 dict:
      train/val/test: (F, y) 标准化后的特征与回归标签 m=log2(M)
      test_cells:  [(M, snr, F_cell, y_cell)] 测试集按单元保留（识别率-SNR 曲线）
      sweep_cells: [(M, snr, F_cell, y_cell)] 0.5 dB 扫频集（若存在/合成）
      mean/std:    标准化统计量（训练集）
    """
    ranges = ranges or SNR_RANGES
    rng = np.random.default_rng(seed) #整个函数共用一个随机数发生器 。种子固定 → 每次运行切分结果完全一致
    F_tr, y_tr, F_va, y_va, F_te, y_te = [], [], [], [], [], [] #训练集、验证集、测试集
    """训练集：`F_tr` 是 (n_tr, 1+2*Nh) 的特征矩阵，`y_tr` 是 (n_tr,) 的回归标签向量。
    验证集：`F_va` 是 (n_va, 1+2*Nh) 的特征矩阵，`y_va` 是 (n_va,) 的回归标签向量。
    测试集：`F_te` 是 (n_te, 1+2*Nh) 的特征矩阵，`y_te` 是 (n_te,) 的回归标签向量。"""
    test_cells = []
    for M, (lo, hi) in ranges.items():
        y = float(LABEL_OF_M[M])
        for snr in range(lo, hi + 1):
            F = _cell_features(M, snr, feat_dir, N_PER_CELL, n_sym, B, Nh, seed,
                               synthetic, feat_mode)
            perm = rng.permutation(N_PER_CELL)#把 500 个样本索引打乱，返回的是 `0~499`
            n_tr, n_te = SPLIT[0], SPLIT[0] + SPLIT[1] #`n_tr=350, n_te=450` ：三个切分边界
            tr, te, va = perm[:n_tr], perm[n_tr:n_te], perm[n_te:]
            F_tr.append(F[tr]); y_tr.append(np.full(len(tr), y))
            F_te.append(F[te]); y_te.append(np.full(len(te), y))
            F_va.append(F[va]); y_va.append(np.full(len(va), y))
            test_cells.append((M, float(snr), F[te], np.full(len(te), y)))
    F_tr = np.concatenate(F_tr); y_tr = np.concatenate(y_tr)
    F_va = np.concatenate(F_va); y_va = np.concatenate(y_va)
    F_te = np.concatenate(F_te); y_te = np.concatenate(y_te)

    mean = F_tr.mean(axis=0) if standardize else np.zeros(F_tr.shape[1])
    std = F_tr.std(axis=0) if standardize else np.ones(F_tr.shape[1])
    std = np.where(std > 1e-12, std, 1.0)

    def _z(F):#标准化特征
        return (F - mean) / std

    test_cells = [(M, snr, _z(F), y) for M, snr, F, y in test_cells]

    sweep_cells = []
    feat_sweep = _scan_feat_dir(feat_sweep_dir)
    if feat_sweep or synthetic:
        for M in sorted(ranges):
            snr = 0.0
            while snr <= 25.0 + 1e-9:
                key = (M, snr)
                if key in feat_sweep:
                    with np.load(feat_sweep[key]) as z:
                        F = z["F"].astype(np.float64)
                        H = z["H"].astype(np.float64) if "H" in z.files else None
                    F = _select(F, H, feat_mode)
                else:
                    rng_s = np.random.default_rng(cell_seed(seed, M, snr))
                    F, H = gen_cell_features(M, snr, N_PER_SWEEP, n_sym, rng_s, B, Nh,
                                             with_hist=True)
                    F = _select(F, H, feat_mode)
                sweep_cells.append((M, snr, _z(F), np.full(len(F), float(LABEL_OF_M[M]))))
                snr += 0.5

    return {
        "train": (_z(F_tr), y_tr),
        "val": (_z(F_va), y_va),
        "test": (_z(F_te), y_te),
        "test_cells": test_cells,
        "sweep_cells": sweep_cells,
        "mean": mean,
        "std": std,
    }
