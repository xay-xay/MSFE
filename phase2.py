# -*- coding: utf-8 -*-
"""Phase 2：(a) BER-SNR 曲线（论文 Fig.4）；(b) 参数研究（论文 Fig.5）。

用法：
    python phase2.py ber       # 7 种格式 BER，输出 results/phase2/fig4_ber.png
    python phase2.py params    # 生成并训练参数变体，输出 results/phase2/params.json
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 论文 Fig.4：BER=0.04（25% SD-FEC）处的 SNR（text 明确给出）
PAPER_BER004 = {4: 4.9, 8: 9.3, 16: 11.2, 32: 14.2, 64: 16.7, 128: 19.5, 256: 22.1}
FORMATS = (4, 8, 16, 32, 64, 128, 256)
# 方型/矩形直接逐维 Gray 映射；cross 星座用 SER/log2(M) 近似（cross 无简洁 Gray 标号）
RECT = {4: (2, 2), 8: (2, 4), 16: (4, 4), 64: (8, 8), 256: (16, 16)}


def _gray_bits(idx, nbits):
    g = idx ^ (idx >> 1)
    return ((g[:, None] >> np.arange(nbits - 1, -1, -1)) & 1).astype(np.uint8)


def rect_qam(li, lq):
    lev_i = np.arange(-(li - 1), li, 2, dtype=float)
    lev_q = np.arange(-(lq - 1), lq, 2, dtype=float)
    ii, qq = np.meshgrid(lev_i, lev_q)
    raw = (ii + 1j * qq).ravel()
    scale = np.sqrt(np.mean(np.abs(raw) ** 2))
    pts = raw / scale
    lev_i, lev_q = lev_i / scale, lev_q / scale   # 判决电平和星座一起归一化
    bi, bq = int(np.log2(li)), int(np.log2(lq))
    gi = _gray_bits(np.arange(li), bi)
    gq = _gray_bits(np.arange(lq), bq)
    GI, GQ = np.meshgrid(np.arange(li), np.arange(lq))
    bits = np.concatenate([gi[GI.ravel()], gq[GQ.ravel()]], axis=1)
    return pts, bits, lev_i, lev_q


def cross_qam(M):
    if M == 32:
        lev = np.arange(-5, 6, 2, dtype=float)
        ii, qq = np.meshgrid(lev, lev)
        keep = (np.abs(ii) <= 3) | (np.abs(qq) <= 3)
    elif M == 128:
        lev = np.arange(-11, 12, 2, dtype=float)
        ii, qq = np.meshgrid(lev, lev)
        keep = ~((np.abs(ii) >= 9) & (np.abs(qq) >= 9))
    else:
        raise ValueError(M)
    pts = (ii + 1j * qq)[keep]
    assert pts.size == M, pts.size
    return pts / np.sqrt(np.mean(np.abs(pts) ** 2))


def _nearest_idx(pts, r, chunk=20000):
    out = np.empty(r.size, dtype=np.int64)
    for i in range(0, r.size, chunk):
        blk = r[i:i + chunk]
        d = np.abs(blk[:, None] - pts[None, :]) ** 2
        out[i:i + chunk] = d.argmin(1)
    return out


def simulate(M, snr_db, n_sym, rng):
    """返回 (BER, SER)。方型/矩形为精确 Gray 比特误码；cross 为 SER/log2(M)。"""
    snr = 10.0 ** (snr_db / 10.0)
    if M in RECT:
        pts, bits, lev_i, lev_q = rect_qam(*RECT[M])
        tx = rng.integers(0, M, size=n_sym)
        w = (rng.standard_normal(n_sym) + 1j * rng.standard_normal(n_sym)) / np.sqrt(2.0 * snr)
        r = pts[tx] + w
        li, lq = RECT[M]
        step_i = lev_i[1] - lev_i[0]
        step_q = lev_q[1] - lev_q[0]
        idx_i = np.clip(np.rint((r.real - lev_i[0]) / step_i), 0, li - 1).astype(np.int64)
        idx_q = np.clip(np.rint((r.imag - lev_q[0]) / step_q), 0, lq - 1).astype(np.int64)
        rx = idx_q * li + idx_i
        ser = float(np.mean(rx != tx))
        nbit = int(np.log2(M))
        ber = float(np.mean(bits[rx] != bits[tx]))
        return ber, ser
    pts = cross_qam(M)
    tx = rng.integers(0, M, size=n_sym)
    w = (rng.standard_normal(n_sym) + 1j * rng.standard_normal(n_sym)) / np.sqrt(2.0 * snr)
    rx = _nearest_idx(pts, pts[tx] + w)
    ser = float(np.mean(rx != tx))
    return ser / np.log2(M), ser


def crossing(snrs, bers, target=0.04):
    """BER 首次跌破 target 处线性插值。"""
    for i in range(1, len(snrs)):
        b0, b1 = bers[i - 1], bers[i]
        if b0 > target >= b1:
            return float(snrs[i - 1] + (target - b0) / (b1 - b0) * (snrs[i] - snrs[i - 1]))
    return float("nan")


def run_ber(out_dir="results/phase2", n_sym=200000, seed=2026):
    os.makedirs(out_dir, exist_ok=True)
    snrs = np.arange(0.0, 30.0 + 0.25, 0.5)
    raw = {}
    for M in FORMATS:
        rng = np.random.default_rng(seed + M)
        raw[M] = [simulate(M, s, n_sym, rng) for s in snrs]

    # cross 星座（32/128）的比特标号不唯一，SER/log2(M) 会低估多重比特翻转；
    # 用同为方型的 64QAM 实测"每符号错误对应的比特错误数"随 SER 变化做校准。
    ref = [(ser, ber / max(ser / 6.0, 1e-12)) for ber, ser in raw[64] if ser > 0]
    ref_ser = np.array([r[0] for r in ref])[::-1]
    ref_c = np.array([r[1] for r in ref])[::-1]

    def corr(M, ber, ser):
        if M in RECT:
            return ber
        c = np.interp(ser, ref_ser, ref_c)
        return float(ser / np.log2(M) * c)

    res = {M: [corr(M, ber, ser) for ber, ser in raw[M]] for M in FORMATS}
    for M in FORMATS:
        print("[ber] %3dQAM done, 0.04 crossing = %.2f dB (paper %.1f)"
              % (M, crossing(snrs, res[M]), PAPER_BER004[M]))

    plt.figure(figsize=(7, 5))
    for M in FORMATS:
        plt.plot(snrs, res[M], label="%dQAM" % M)
    plt.axhline(0.04, ls="--", c="r", lw=1.0, label="25% SD-FEC = 0.04")
    plt.yscale("log")
    plt.ylim(1e-5, 0.6)
    plt.xlim(0, 30)
    plt.xlabel("SNR (dB)")
    plt.ylabel("BER")
    plt.grid(alpha=0.3, which="both")
    plt.legend(ncol=2)
    plt.title("Fig.4 BER performance under various SNRs")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig4_ber.png"), dpi=150)
    plt.close()

    table = {}
    for M in FORMATS:
        table[M] = {"ours": round(crossing(snrs, res[M]), 2),
                    "paper": PAPER_BER004[M],
                    "diff": round(crossing(snrs, res[M]) - PAPER_BER004[M], 2)}
    with open(os.path.join(out_dir, "ber_thresholds.json"), "w", encoding="utf-8") as f:
        json.dump({"snrs": snrs.tolist(), "ber": {str(k): v for k, v in res.items()},
                   "crossing": table}, f, ensure_ascii=False, indent=1)

    print("\n=== BER=0.04 门限对照 ===")
    for M in FORMATS:
        print("  %3dQAM: ours=%5.2f dB  paper=%5.1f dB  diff=%+5.2f" %
              (M, table[M]["ours"], table[M]["paper"], table[M]["diff"]))
    return table


# ---- Phase 2B：参数研究（论文 Fig.5）----
PAPER_PARAMS = {
    "dataset1": {},                                        # 论文正文未给出数值
    "dataset2": {4: 0.0, 8: 4.5, 16: 8.0, 32: 10.5, 64: 13.0},
    "dataset3": {4: 0.0, 8: 4.5, 16: 11.0, 32: 11.5, 64: 13.0},
    "B20": {4: 0.0, 8: 5.0, 16: 8.0, 32: 11.0, 64: 13.0},
    "B40": {4: 0.0, 8: 4.0, 16: 7.5, 32: 10.5, 64: 13.0},
    "n4000": {4: 0.0, 8: 5.0, 16: 12.0, 32: 12.0, 64: 13.0},
    "n8000": {4: 0.0, 8: 3.0, 16: 7.5, 32: 10.5, 64: 12.5},
}
PARAM_CONFIGS = [
    ("dataset1", ["--dataset", "dataset1", "--feat-dir", "data/feat_d1",
                  "--feat-sweep-dir", "data/feat_sweep"], "results/phase2/d1"),
    ("B20", ["--B", "20", "--feat-dir", "data/feat_b20",
             "--feat-sweep-dir", "data/feat_sweep_b20"], "results/phase2/b20"),
    ("B40", ["--B", "40", "--feat-dir", "data/feat_b40",
             "--feat-sweep-dir", "data/feat_sweep_b40"], "results/phase2/b40"),
    ("n4000", ["--n-sym", "4000", "--feat-dir", "data/feat_n4000",
               "--feat-sweep-dir", "data/feat_sweep_n4000"], "results/phase2/n4000"),
    ("n8000", ["--n-sym", "8000", "--feat-dir", "data/feat_n8000",
               "--feat-sweep-dir", "data/feat_sweep_n8000"], "results/phase2/n8000"),
]


def run_params(out_dir="results/phase2", epochs="1000"):
    os.makedirs(out_dir, exist_ok=True)
    py = sys.executable
    table = {}
    # 已有结果：Dataset2 / Dataset3
    for name, path in (("dataset2", "results/phase1"), ("dataset3", "results/phase1_d3")):
        with open(os.path.join(path, "summary.json"), encoding="utf-8") as f:
            table[name] = {int(k): v["ours"] for k, v in json.load(f)["snr100"].items()}

    for name, extra, out in PARAM_CONFIGS:
        summary = os.path.join(out, "summary.json")
        print("\n===== [params] %s =====" % name, flush=True)
        gen = [py, "-m", "msfe.generate", "--sweep"] + extra
        trn = [py, "main.py", "--epochs", epochs] + extra + ["--out", out]
        for cmd in (gen, trn):
            print("[cmd] %s" % " ".join(cmd), flush=True)
            subprocess.run(cmd, cwd=os.path.dirname(os.path.abspath(__file__)), check=True)
        with open(summary, encoding="utf-8") as f:
            table[name] = {int(k): v["ours"] for k, v in json.load(f)["snr100"].items()}

    with open(os.path.join(out_dir, "params.json"), "w", encoding="utf-8") as f:
        json.dump(table, f, ensure_ascii=False, indent=1)

    print("\n=== 参数研究：100% 识别 SNR（ours / paper）===")
    for name in ("dataset1", "dataset2", "dataset3", "B20", "B40", "n4000", "n8000"):
        p = PAPER_PARAMS.get(name, {})
        cells = []
        for M in (4, 8, 16, 32, 64):
            o = table.get(name, {}).get(M)
            pv = p.get(M)
            cells.append("%dQ:%s/%s" % (M, "-" if o is None else "%.1f" % o,
                                        "-" if pv is None else "%.1f" % pv))
        print("  %-9s %s" % (name, "  ".join(cells)))
    return table


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["ber", "params"])
    ap.add_argument("--out", default="results/phase2")
    ap.add_argument("--epochs", default="1000")
    cfg = ap.parse_args()
    if cfg.mode == "ber":
        run_ber(cfg.out)
    else:
        run_params(cfg.out, cfg.epochs)
