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


def _cell_features(M, snr, feat_dir, n_samples, n_sym, B, Nh, seed, synthetic):
    """单元特征：优先读特征文件，缺失时（仅 synthetic 模式）即时合成。"""
    if feat_dir:
        p = os.path.join(feat_dir, cell_name(M, snr))
        if os.path.exists(p):
            with np.load(p) as z:
                F = z["F"]
            if F.shape[0] == n_samples:
                return F.astype(np.float64)
    if not synthetic:
        raise FileNotFoundError(
            "缺少特征文件 %s，请先运行: python -m msfe.generate --sweep"
            % os.path.join(feat_dir or "", cell_name(M, snr)))
    rng = np.random.default_rng(cell_seed(seed, M, snr))
    return gen_cell_features(M, snr, n_samples, n_sym, rng, B, Nh)


def _scan_feat_dir(feat_dir):
    """扫描特征目录（npz 含 'F' 键）-> {(M, snr): path}。"""
    out = {}
    if feat_dir and os.path.isdir(feat_dir):
        for fn in os.listdir(feat_dir):
            m = _CELL_RE.match(fn)
            if not m:
                continue
            p = os.path.join(feat_dir, fn)
            try:
                with np.load(p) as z:
                    if "F" in z.files:
                        out[(int(m.group(1)), float(m.group(2)))] = p
            except Exception:
                continue
    return out


def build_dataset(feat_dir="data/feat", feat_sweep_dir="data/feat_sweep",
                  B=30, Nh=4, n_sym=6000, seed=42, synthetic=False, standardize=True,
                  ranges=None):
    """构建特征数据集（ranges 为论文 Table I 的 {M: (lo, hi)}，默认 Dataset2）。

    返回 dict:
      train/val/test: (F, y) 标准化后的特征与回归标签 m=log2(M)
      test_cells:  [(M, snr, F_cell, y_cell)] 测试集按单元保留（识别率-SNR 曲线）
      sweep_cells: [(M, snr, F_cell, y_cell)] 0.5 dB 扫频集（若存在/合成）
      mean/std:    标准化统计量（训练集）
    """
    ranges = ranges or SNR_RANGES
    rng = np.random.default_rng(seed)
    F_tr, y_tr, F_va, y_va, F_te, y_te = [], [], [], [], [], []
    test_cells = []
    for M, (lo, hi) in ranges.items():
        y = float(LABEL_OF_M[M])
        for snr in range(lo, hi + 1):
            F = _cell_features(M, snr, feat_dir, N_PER_CELL, n_sym, B, Nh, seed, synthetic)
            perm = rng.permutation(N_PER_CELL)
            n_tr, n_te = SPLIT[0], SPLIT[0] + SPLIT[1]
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

    def _z(F):
        return (F - mean) / std

    test_cells = [(M, snr, _z(F), y) for M, snr, F, y in test_cells]

    sweep_cells = []
    feat_sweep = _scan_feat_dir(feat_sweep_dir)
    if feat_sweep or synthetic:
        for M in sorted(SNR_RANGES):
            snr = 0.0
            while snr <= 25.0 + 1e-9:
                key = (M, snr)
                if key in feat_sweep:
                    with np.load(feat_sweep[key]) as z:
                        F = z["F"].astype(np.float64)
                else:
                    rng_s = np.random.default_rng(cell_seed(seed, M, snr))
                    F = gen_cell_features(M, snr, N_PER_SWEEP, n_sym, rng_s, B, Nh)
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
