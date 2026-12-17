# -*- coding: utf-8 -*-
"""Phase 5：光纤信道下的识别性能（论文 Fig.7 / Fig.8 的对应复现）。

三组实验，均用 AWGN 训练好的 Phase 1 模型直接推理（不重训），200 样本/点、6000 符号/样本：
  A) 距离扫描：L = 0..800 km（步长 80），残余 CD = 0                     -> Fig.8
  B) 入纤功率扫描：P = 0..6 dBm（步长 1），L = 400 km（5×80），残余 CD = 0  -> Fig.7(a)
  C) 残余 CD 容限：0..500 ps/nm（步长 50），L = 400 km，P = 0 dBm         -> Fig.7(b)

论文 Fig.8 的协议是"发射 SNR 按各格式的传输需求配置，使所有格式在约 480 km 达到 BER=0.04"，
故距离扫描前先在 480 km、0 dBm 处测各格式的 SNR_eff，再用噪声受限区 SNR ∝ P 反解出各自所需的
入纤功率（= BER0.04 门限 − 实测 SNR），使各格式在 480 km 恰好处于 0.04 门限上。

每种格式只发射一次（120.8 万符号，两端各留 4000 符号瞬态保护），不同信道配置复用同一组符号，
EDFA 噪声与 SSFM 种子随配置变化，保证各点独立且 EVM 可比。

用法：python phase5.py [--hz 10] [--n-samples 200] [--quick]
产出：results/phase5/{fig7a_power.png, fig7b_rescd.png, fig8_distance.png, phase5.json}、
      trainlog/phase5_<date>.log
"""
import argparse
import datetime
import json
import os

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

from msfe.features import extract_features
from msfe.fiber import transmit, propagate, receive, evm_db, RS, SPS, B2B_SNR_DB
from msfe.generate import constellation
from msfe.model import FNN, predict_labels

N_SYM = 6000
GUARD = 4000
N_SAMPLES = 200
FMTS = [4, 8, 16, 32, 64]
COLORS = {4: "#1F3864", 8: "#2E75B6", 16: "#548235", 32: "#BF8F00", 64: "#C00000"}
DISTANCES = [0, 80, 160, 240, 320, 400, 480, 560, 640, 720, 800]
POWERS = [0, 1, 2, 3, 4, 5, 6]
RES_CD = [0, 50, 100, 150, 200, 250, 300, 350, 400, 450, 500]
L_IMP = 400          # Fig.7 的固定距离：5×80 km（论文设定）
L_CAL = 480          # Fig.8 的标定距离：论文称所有格式在 ~480 km 达到 BER=0.04
EQ_TAPS = 15         # Fig.7(b) 的数据辅助 FFE 抽头数（等效论文 DSP 链的 CMA 均衡）
BER004 = {4: 4.86, 8: 9.21, 16: 11.15, 32: 13.78, 64: 16.67}   # Phase 2 实测 0.04 门限（dB）


def _ber004():
    """优先用 Phase 2 实测的 0.04 BER 门限，缺失时用内置回退值。"""
    try:
        with open("results/phase2/ber_thresholds.json", encoding="utf-8") as f:
            cr = json.load(f)["crossing"]
        return {M: float(cr[str(M)]["ours"]) for M in FMTS}
    except Exception:
        return dict(BER004)


def _fonts():
    names = [f.name for f in font_manager.fontManager.ttflist]
    for cand in ["Microsoft YaHei", "SimHei"]:
        if cand in names:
            plt.rcParams["font.sans-serif"] = [cand]
            break
    plt.rcParams["axes.unicode_minus"] = False


def load_model(path="results/phase1/checkpoint.pt"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    model = FNN(in_dim=1 + 2 * cfg["Nh"], hidden=tuple(cfg["hidden"]))
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, np.asarray(ck["mean"]), np.asarray(ck["std"])


def accuracy(rx, ref, mean, std, model, M):
    z = rx[GUARD:len(rx) - GUARD]
    r = ref[GUARD:GUARD + len(z)]
    n = (len(z) // N_SYM) * N_SYM
    z = z[:n].reshape(-1, N_SYM)[:N_SAMPLES]
    r = r[:n].reshape(-1, N_SYM)[:N_SAMPLES]
    # 数据辅助 AGC：T=A_max 是绝对幅度量，训练基准是"单位平均功率的发射符号 + 噪声"。
    # 用已知符号估计链路复增益的幅度 |a| = |Σ conj(z)·s| / Σ|s|²，整段共用一个值，
    # 把接收信号折算回"信号为单位功率"的训练基准；
    # 既不能按接收总功率逐样本归一化（会把噪声也除进去、等效压低 SNR），
    # 也不能用 MMSE 增益 |Σ conj(z)·s| / Σ|z|²（会被噪声收缩，T 系统性偏小）。
    a = abs(np.vdot(z.ravel(), r.ravel())) / np.vdot(r.ravel(), r.ravel())
    z = z / a
    F = extract_features(z)
    X = (F - mean) / std
    with torch.no_grad():
        pred = predict_labels(model(torch.tensor(X, dtype=torch.float32)), lo=2, hi=6).numpy()
    return float((pred == int(np.log2(M))).mean()), int(z.shape[0])


def stream(M, seed=42):
    rng = np.random.default_rng(int(seed) + 1000 * M)
    pts = constellation(M)
    sym = pts[rng.integers(0, len(pts), N_SAMPLES * N_SYM + 2 * GUARD)]
    x, h = transmit(sym)
    return sym, x, h


def case(sym, x, h, L, P, res_cd, model, mean, std, hz, M, eo=None):
    if eo is None:
        seed = int(1000 * M + abs(7 * L + 11 * P)) % (2 ** 31)
        eo = propagate(x, L, P, hz=hz, seed=seed)
    rx = receive(eo, h, sym, L, res_cd=res_cd)
    acc, n = accuracy(rx, sym, mean, std, model, M)
    snr = -evm_db(rx, sym[:len(rx)])
    return acc, n, snr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hz", type=float, default=10.0, help="SSFM 步长 km")
    ap.add_argument("--n-samples", type=int, default=200)
    ap.add_argument("--quick", action="store_true", help="Fig.8 只跑 160..640 步长 160")
    ap.add_argument("--max-dist", type=int, default=800, help="距离扫描上限 km")
    args = ap.parse_args()
    global N_SAMPLES
    N_SAMPLES = args.n_samples
    _fonts()
    os.makedirs("results/phase5", exist_ok=True)

    model, mean, std = load_model()
    res = {"dist": {}, "power": {}, "rescd": {}, "calib": {},
           "meta": {"hz": args.hz, "n_samples": N_SAMPLES, "n_sym": N_SYM,
                    "guard": GUARD, "formats": FMTS, "rs_gbaud": RS / 1e9, "sps": SPS,
                    "L_imp": L_IMP, "L_cal": L_CAL}}

    streams = {M: stream(M) for M in FMTS}
    print("[init] 完成 %d 个格式的发射端波形" % len(FMTS), flush=True)

    # ---- 标定：反复调整入纤功率，使各格式在 480 km 处的 SNR_eff 等于其 0.04 BER 门限 ----
    # 0 dBm 处链路由非线性主导（SNR 与 P 不成比例），逐步迭代到 ASE 受限工作点后线性收敛。
    thr = _ber004()
    p_cal = {}
    for M in FMTS:
        sym, x, h = streams[M]
        _, _, snr = case(sym, x, h, L_CAL, 0.0, 0.0, model, mean, std, args.hz, M)
        p_cal[M] = float(thr[M] - snr)
        for _ in range(4):
            _, _, snr = case(sym, x, h, L_CAL, p_cal[M], 0.0, model, mean, std,
                             args.hz, M)
            err = thr[M] - snr
            if abs(err) < 0.3:
                break
            p_cal[M] += err
        res["calib"][str(M)] = {"ber004_db": thr[M], "snr_eff_db": snr,
                                "p_cal_dbm": p_cal[M]}
        print("[calib] M=%2d ber0.04=%.2f dB -> P=%+6.1f dBm, snr_eff=%.2f dB"
              % (M, thr[M], p_cal[M], snr), flush=True)

    dists = [160, 320, 480, 640] if args.quick else \
        [d for d in DISTANCES if d <= args.max_dist]
    for L in dists:
        res["dist"][str(L)] = {}
        for M in FMTS:
            sym, x, h = streams[M]
            acc, n, snr = case(sym, x, h, L, p_cal[M], 0.0, model, mean, std,
                               args.hz, M)
            res["dist"][str(L)][str(M)] = {"acc": acc, "snr_eff_db": snr, "n": n,
                                           "p_dbm": p_cal[M]}
            print("[dist] L=%3d M=%2d P=%+5.1f acc=%.3f snr_eff=%.1f"
                  % (L, M, p_cal[M], acc, snr), flush=True)

    for P in POWERS:
        res["power"][str(P)] = {}
        for M in FMTS:
            sym, x, h = streams[M]
            acc, n, snr = case(sym, x, h, L_IMP, float(P), 0.0, model, mean, std,
                               args.hz, M)
            res["power"][str(P)][str(M)] = {"acc": acc, "snr_eff_db": snr, "n": n}
            print("[power] P=%+d M=%2d acc=%.3f snr_eff=%.1f" % (P, M, acc, snr), flush=True)

    # 残余 CD 靠 EDC 无法完全吸收，需论文 DSP 链里的自适应均衡（CMA）才能吃掉二次相位；
    # 0 ps/nm 处开/关均衡等价（EVM 22.7 vs 22.8 dB），故只在 Fig.7(b) 开启。
    for M in FMTS:
        sym, x, h = streams[M]
        eo = propagate(x, L_IMP, 0.0, hz=args.hz, seed=int(500 + M))
        for rc in RES_CD:
            rx = receive(eo, h, sym, L_IMP, res_cd=float(rc), eq_taps=EQ_TAPS)
            acc, n = accuracy(rx, sym, mean, std, model, M)
            snr = -evm_db(rx, sym[:len(rx)])
            res["rescd"].setdefault(str(rc), {})[str(M)] = {"acc": acc,
                                                            "snr_eff_db": snr, "n": n}
            print("[rescd] rc=%3d M=%2d acc=%.3f snr_eff=%.1f" % (rc, M, acc, snr),
                  flush=True)

    with open("results/phase5/phase5.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    _plot(res)
    _log(res)


def _plot(res):
    _fonts()
    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=150)
    for M in FMTS:
        xs = [int(k) for k in res["dist"]]
        ys = [res["dist"][str(x)][str(M)]["acc"] for x in xs]
        ax.plot(xs, ys, "o-", color=COLORS[M], label="%dQAM" % M, lw=1.6, ms=4)
    ax.set_xlabel("传输距离 (km)"); ax.set_ylabel("识别率")
    ax.set_title("Fig.8 距离-识别率（各格式按 480 km BER=0.04 标定入纤功率）", color="#1F3864")
    ax.grid(alpha=0.3); ax.legend(fontsize=9); ax.set_ylim(-0.02, 1.02)
    fig.tight_layout(); fig.savefig("results/phase5/fig8_distance.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=150)
    for M in FMTS:
        xs = [int(k) for k in res["power"]]
        ys = [res["power"][str(x)][str(M)]["acc"] for x in xs]
        ax.plot(xs, ys, "o-", color=COLORS[M], label="%dQAM" % M, lw=1.6, ms=4)
    ax.set_xlabel("入纤功率 (dBm)"); ax.set_ylabel("识别率")
    ax.set_title("Fig.7(a) 入纤功率-识别率（400 km，5×80 km）", color="#1F3864")
    ax.grid(alpha=0.3); ax.legend(fontsize=9); ax.set_ylim(-0.02, 1.02)
    fig.tight_layout(); fig.savefig("results/phase5/fig7a_power.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=150)
    for M in FMTS:
        xs = [int(k) for k in res["rescd"]]
        ys = [res["rescd"][str(x)][str(M)]["acc"] for x in xs]
        ax.plot(xs, ys, "o-", color=COLORS[M], label="%dQAM" % M, lw=1.6, ms=4)
        if "rescd_noeq" in res:
            ys0 = [res["rescd_noeq"][str(x)][str(M)]["acc"] for x in xs]
            ax.plot(xs, ys0, "o--", color=COLORS[M], lw=1.0, ms=3, alpha=0.65)
    ax.set_xlabel("残余色散 (ps/nm)"); ax.set_ylabel("识别率")
    ax.set_title("Fig.7(b) 残余 CD 容限（400 km，5×80 km，0 dBm）\n"
                 "实线：含 FFE 均衡；虚线：仅 EDC（无均衡）", color="#1F3864", fontsize=9)
    ax.grid(alpha=0.3); ax.legend(fontsize=9); ax.set_ylim(-0.02, 1.02)
    fig.tight_layout(); fig.savefig("results/phase5/fig7b_rescd.png"); plt.close(fig)


def _log(res):
    lines = ["==== MSFE Phase 5 光纤信道 ====",
             "时间: %s" % datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
             "模型: results/phase1/checkpoint.pt（AWGN Dataset2 训练，不重训）",
             "协议: %d 样本/点, %d 符号/样本, SSFM 步长 %.0f km, Rs=%.0f GBaud, SpS=%d"
             % (res["meta"]["n_samples"], res["meta"]["n_sym"], res["meta"]["hz"],
                res["meta"]["rs_gbaud"], res["meta"]["sps"]),
             "光纤: alpha=0.2 dB/km, D=17 ps/nm/km, gamma=1.3 1/W/km, 80 km/span, NF=5 dB, EDFA 放大",
             "Fig.7 固定距离: 400 km（5×80 km，论文设定）",
             "Fig.8 距离: 0~800 km，0 km 为背靠背（按接收机噪声底 %.0f dB 注入复高斯噪声模拟）"
             % B2B_SNR_DB,
             "Fig.8 协议: 各格式发射 SNR 按传输需求配置，使全部格式在约 %d km 达 BER=0.04"
             % L_CAL,
             "Fig.7(a): 400 km 下扫描绝对入纤功率 0~6 dBm（各格式同功率）",
             "Fig.7(b): 400 km、0 dBm 下扫描残余 CD 0~500 ps/nm（实线含 %d 抽头数据辅助 FFE，"
             "虚线仅 EDC）" % EQ_TAPS,
             "",
             "[入纤功率标定（%d km 处 SNR_eff 收敛到各格式 BER0.04 门限）]" % L_CAL,
             "%6s %12s %12s %12s" % ("格式", "BER0.04(dB)", "P标定(dBm)", "SNR_eff(dB)")]
    for M in FMTS:
        c = res["calib"][str(M)]
        lines.append("%6d %12.2f %12.1f %12.2f"
                     % (M, c["ber004_db"], c["p_cal_dbm"], c["snr_eff_db"]))
    lines.append("")
    for name, key, unit in (("Fig.8 距离", "dist", "km"), ("Fig.7a 功率", "power", "dBm"),
                            ("Fig.7b 残余CD（含 FFE 均衡）", "rescd", "ps/nm"),
                            ("Fig.7b 残余CD（仅 EDC，无均衡）", "rescd_noeq", "ps/nm")):
        if key not in res:
            continue
        lines.append("[%s]" % name)
        lines.append("%8s %s" % (unit, " ".join("%7dQ" % m for m in FMTS)))
        for k in sorted(res[key], key=lambda v: float(v)):
            row = res[key][k]
            lines.append("%8s %s" % (k, " ".join("%8.3f" % row[str(m)]["acc"] for m in FMTS)))
            lines.append("%8s %s" % ("  snr", " ".join("%8.1f" % row[str(m)]["snr_eff_db"]
                                                       for m in FMTS)))
        lines.append("")
    text = "\n".join(lines)
    print("\n" + text)
    os.makedirs("trainlog", exist_ok=True)
    path = "trainlog/phase5_%s.log" % datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print("[saved]", path)


if __name__ == "__main__":
    main()
