# -*- coding: utf-8 -*-
"""Python 端数据集生成（替代 OptiSystem）：AWGN 符号级复接收符号 -> MSFE 特征，按单元落盘 .npz。

规格（与《MSFE仿真复现计划.md》§4 一致）：
  - 每个 (M, SNR) 单元：N_PER_CELL 个独立样本 x n_sym 符号；符号 i.i.d. 均匀抽取；
    星座归一化为单位平均功率 P_s=1；噪声 w ~ CN(0, 1/SNR_lin)，
    即每实维方差 sigma^2 = 1/(2*SNR_lin)，SNR_lin = 10^(SNR_dB/10)。
  - 只保存特征 F（float32, (n_samples, 1+2*Nh)），不存原始符号（同种子可复现）。
  - 单元种子 = seed*1000003 + M*1000 + round(snr*2)，与全局顺序无关、可单点重生成。

用法：
  python -m msfe.generate                # 79 个训练/测试单元 -> data/feat
  python -m msfe.generate --sweep        # 追加 0~25 dB 步长 0.5 扫频评估集 -> data/feat_sweep
"""
import argparse
import os

import numpy as np

from .features import extract_features, histogram_stats

# 论文 Table I：Dataset2（主复现）与 Dataset3（宽 SNR 范围），步长 1 dB
SNR_RANGES = {4: (4, 25), 8: (8, 25), 16: (10, 25), 32: (13, 25), 64: (16, 25)}
DATASET_RANGES = {
    "dataset1": {4: (5, 25), 8: (9, 25), 16: (11, 25), 32: (14, 25), 64: (17, 25)},
    "dataset2": SNR_RANGES,
    "dataset3": {4: (2, 25), 8: (5, 25), 16: (7, 25), 32: (11, 25), 64: (13, 25)},
    # Phase 3（4~256QAM 单网络）：论文未给 128/256 范围，按 BER 门限 -1 dB 取整假设
    "phase3": {4: (4, 25), 8: (8, 25), 16: (10, 25), 32: (13, 25),
               64: (16, 25), 128: (18, 25), 256: (21, 25)},
}
LABEL_OF_M = {4: 2, 8: 3, 16: 4, 32: 5, 64: 6, 128: 7, 256: 8}
N_PER_CELL = 500                 # 每 (格式, SNR) 单元样本数
SPLIT = (350, 100, 50)           # train/test/val（70/20/10 分层）
N_PER_SWEEP = 200                # 扫频集每点样本数
SWEEP_STEP = 0.5
SWEEP_MAX = 25.0


def cell_name(M, snr):
    """单元文件名（特征与原始导出共用同一命名）。"""
    return "M%d_SNR%g.npz" % (M, snr)


def cell_seed(seed, M, snr):
    return seed * 1000003 + M * 1000 + int(round(snr * 2))


def constellation(M):
    """单位平均功率星座。4/16/64/256 方型；8 为 2x4 矩形；32 为 cross。
    比特映射对幅度类特征无影响，取自然序。"""
    if M in (4, 16, 64, 256):
        k = int(np.sqrt(M))
        lev = np.arange(-(k - 1), k, 2, dtype=float)
        ii, qq = np.meshgrid(lev, lev)
        pts = (ii + 1j * qq).ravel()
    elif M == 8:
        pts = np.array([i + 1j * q for i in (-1, 1) for q in (-3, -1, 1, 3)])
    elif M == 32:
        inner = [(i, q) for i in (-3, -1, 1, 3) for q in (-3, -1, 1, 3)]
        arms = ([(i, q) for i in (-5, 5) for q in (-3, -1, 1, 3)]
                + [(i, q) for i in (-3, -1, 1, 3) for q in (-5, 5)])
        pts = np.array([i + 1j * q for i, q in inner + arms])
    elif M == 128:
        # cross 128：12x12 网格去掉四角 2x2 块（共 16 点）
        lev = np.arange(-11, 12, 2, dtype=float)
        ii, qq = np.meshgrid(lev, lev)
        keep = ~((np.abs(ii) >= 9) & (np.abs(qq) >= 9))
        pts = (ii + 1j * qq)[keep]
    else:
        raise ValueError("不支持的调制阶数 M=%d" % M)
    return pts / np.sqrt(np.mean(np.abs(pts) ** 2))


def gen_raw_cell(M, snr_db, n_samples, n_sym, rng):
    """一个 (n_samples, n_sym) 复接收符号块：单位功率信号 + CN(0, 1/SNR_lin)。"""
    pts = constellation(M)
    s = pts[rng.integers(0, len(pts), size=(n_samples, n_sym))]
    snr = 10.0 ** (snr_db / 10.0)
    w = (rng.standard_normal(s.shape) + 1j * rng.standard_normal(s.shape)) / np.sqrt(2.0 * snr)
    return s + w


def gen_cell_features(M, snr_db, n_samples, n_sym, rng, B=30, Nh=4, chunk=100,
                      with_hist=False):
    """分块流式生成并提特征，返回 (n_samples, 1+2*Nh) float64。

    with_hist=True 时额外返回原始直方图 H (n_samples, B)，供 Phase 4 消融 A2 使用。
    """
    outs, hist = [], []
    done = 0
    while done < n_samples:
        c = min(chunk, n_samples - done)
        r = gen_raw_cell(M, snr_db, c, n_sym, rng)
        outs.append(extract_features(r, B=B, Nh=Nh))
        if with_hist:
            hist.append(histogram_stats(np.abs(r), B)[0])
        done += c
    F = np.concatenate(outs, axis=0)
    if with_hist:
        return F, np.concatenate(hist, axis=0)
    return F


def sweep_snrs():#产出一个固定的 SNR 网格列表
    snr, out = 0.0, []
    while snr <= SWEEP_MAX + 1e-9:
        out.append(snr)
        snr += SWEEP_STEP
    return out


def _gen_jobs(cfg):#把"数据集 + 参数"翻译成一个 任务清单 ，返回`list[tuple]` ，结构是`(out_dir输出目录, cell[(M, snr, 样本数), ...])`
    """返回 (目标目录, [(M, snr, n_samples)]) 列表。"""
    ranges = DATASET_RANGES[cfg.dataset]
    jobs = [(cfg.feat_dir, [(M, float(s), cfg.n_per_cell)
                            for M, (lo, hi) in ranges.items()
                            for s in range(lo, hi + 1)])]
    if cfg.sweep:
        jobs.append((cfg.feat_sweep_dir, [(M, s, cfg.n_per_sweep)
                                          for M in ranges
                                          for s in sweep_snrs()]))
    return jobs


def main():
    p = argparse.ArgumentParser(description="MSFE 数据集生成（Python 端，替代 OptiSystem）")
    p.add_argument("--dataset", choices=["dataset1", "dataset2", "dataset3", "phase3"], default="dataset2",
                   help="训练数据集 SNR 范围（论文 Table I / Phase 3 高阶）")
    p.add_argument("--feat-dir", default=None, help="特征单元输出目录（默认 data/feat 或 data/feat_d3）")
    p.add_argument("--feat-sweep-dir", default="data/feat_sweep", help="扫频特征输出目录")
    p.add_argument("--sweep", action="store_true", help="同时生成 0.5 dB 扫频评估集")
    p.add_argument("--B", type=int, default=30, help="直方图 bin 数")
    p.add_argument("--Nh", type=int, default=4, help="FSD 最高谐波阶数")
    p.add_argument("--n-sym", type=int, default=6000, help="每样本符号数")
    p.add_argument("--n-per-cell", type=int, default=N_PER_CELL)
    p.add_argument("--n-per-sweep", type=int, default=N_PER_SWEEP)
    p.add_argument("--seed", type=int, default=42)
    """python -m msfe.generate	42（int，默认值）
    python -m msfe.generate --seed 7	7（int，命令行覆盖）"""
    p.add_argument("--overwrite", action="store_true", help="已存在的单元也重新生成")
    cfg = p.parse_args()
    if cfg.feat_dir is None:
        cfg.feat_dir = {"dataset1": "data/feat_d1", "dataset2": "data/feat",
                        "dataset3": "data/feat_d3", "phase3": "data/feat_p3"}[cfg.dataset]

    total = 0
    for out_dir, cells in _gen_jobs(cfg):
        os.makedirs(out_dir, exist_ok=True)#创建目录
        for M, snr, n in cells:
            path = os.path.join(out_dir, cell_name(M, snr))#拼出该单元的文件路径，如`(16, 12.0)` →`"data/feat_p3/M16_SNR12.npz"`
            if os.path.exists(path) and not cfg.overwrite:
                continue
            rng = np.random.default_rng(cell_seed(cfg.seed, M, snr))#NumPy 的随机数生成器 构造函数，为 这个单元 单独建随机流，种子由`(42, M, snr)` 决定，同种子 → 同序列。它只创建对象，不产生任何数字
            F, H = gen_cell_features(M, snr, n, cfg.n_sym, rng, B=cfg.B, Nh=cfg.Nh,
                                     with_hist=True)
            np.savez(path, F=F.astype(np.float32), H=H.astype(np.float32),
                     M=M, snr=snr, n=n)
            total += 1
            print("[gen] %s  (%d x %d)" % (path, F.shape[0], F.shape[1]))
    print("[done] 新生成 %d 个单元" % total)


if __name__ == "__main__":
    main()
