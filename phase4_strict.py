# -*- coding: utf-8 -*-
"""Phase 4 门限的可信度复核。

问题：只用查全率时，"把所有样本判成同一类"也能拿满分（A3 的 8QAM@0 dB）。
但把查准率直接折进门限又会产生不可比：查准率在低 SNR 反映的是"其它格式泄漏进本类"，
与"本类能否被认出"（查全率）是两个不同的失效模式，混在一起会让不同配置的门限失去可比性。

因此本脚本采用：
  1) 门限仍按论文口径（查全率 100% + 连续 2 点）；
  2) 附加门限处的查准率，< 0.5 标记为"塌缩（不可信）"；
  3) 另给出对称指标：宏平均查全率（5 个格式召回的平均）达到 95% / 99% 的 SNR，用于跨配置比较。

用法：python phase4_strict.py
产出：results/phase4/ablation_strict.json、trainlog/phase4_strict_<date>.log
"""
import datetime
import json
import os

import numpy as np
import torch

from msfe.model import FNN, predict_labels
from msfe.dataset import _select

SWEEP = os.path.join("data", "feat_sweep")
FMTS = [4, 8, 16, 32, 64]
SNRS = [round(0.5 * i, 1) for i in range(51)]
NAMES = {"A1": "仅 T（1 维）", "A2": "原始直方图 H（30 维）", "A3": "F 去 T（8 维）",
         "A4": "完整 F（基线）", "A5": "不标准化", "A6a": "隐藏层 64/16",
         "A6b": "隐藏层 16/8"}


def in_dim(cfg):
    mode, Nh, B = cfg["feat_mode"], cfg["Nh"], cfg.get("B", 30)
    return {"full": 1 + 2 * Nh, "noT": 2 * Nh, "T": 1, "hist": B}[mode]


def load_ckpt(tag):
    ck = torch.load(os.path.join("results", "phase4", tag, "checkpoint.pt"),
                    map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    model = FNN(in_dim=in_dim(cfg), hidden=tuple(cfg["hidden"]))
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, np.asarray(ck["mean"]), np.asarray(ck["std"]), cfg["feat_mode"]


def confusion_by_snr(model, mean, std, mode):
    out = {}
    for s in SNRS:
        cm = np.zeros((5, 5))
        for i, M in enumerate(FMTS):
            with np.load(os.path.join(SWEEP, "M%d_SNR%g.npz" % (M, s))) as z:
                F = z["F"].astype(np.float64)
                H = z["H"].astype(np.float64) if "H" in z.files else None
            X = (_select(F, H, mode) - mean) / std
            with torch.no_grad():
                pred = predict_labels(model(torch.tensor(X, dtype=torch.float32)),
                                      lo=2, hi=6).numpy().astype(int)
            for v in pred:
                cm[i, v - 2] += 1
        out[s] = cm
    return out


def recall(cms, s, j):
    return cms[s][j, j] / cms[s][j].sum()


def precision(cms, s, j):
    tot = cms[s][:, j].sum()
    return cms[s][j, j] / tot if tot else 0.0


def threshold(curve, consecutive=2):
    for i, ok in enumerate(curve):
        if ok and all(curve[i:i + consecutive]):
            return SNRS[i]
    return float("nan")


def main():
    rows = {}
    for tag in sorted(NAMES):
        model, mean, std, mode = load_ckpt(tag)
        cms = confusion_by_snr(model, mean, std, mode)
        thr, prec_at, macro = {}, {}, []
        for j, M in enumerate(FMTS):
            ok = [recall(cms, s, j) >= 1.0 - 1e-9 for s in SNRS]
            t = threshold(ok)
            thr[M] = t
            prec_at[M] = precision(cms, t, j) if not np.isnan(t) else float("nan")
        for s in SNRS:
            macro.append(float(np.mean([recall(cms, s, j) for j in range(5)])))
        def first(lvl):
            for i, v in enumerate(macro):
                if v >= lvl - 1e-9:
                    return SNRS[i]
            return float("nan")
        rows[tag] = {"desc": NAMES[tag], "mode": mode, "thr": thr,
                     "prec": prec_at, "m95": first(0.95), "m99": first(0.99)}
        print("[%s] %s" % (tag, {m: (thr[m], round(prec_at[m], 2)) for m in FMTS}))

    os.makedirs("results/phase4", exist_ok=True)
    with open(os.path.join("results", "phase4", "ablation_strict.json"), "w",
              encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1, default=float)

    lines = ["==== MSFE Phase 4 门限可信度复核 ====",
             "时间: %s" % datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
             "门限 = 查全率 100% + 连续 2 点；括号内为该门限处的查准率（<0.50 标 † = 塌缩不可信）",
             "宏平均 = 5 个格式查全率的平均；m95/m99 = 宏平均达到 95%/99% 的 SNR",
             "",
             "%-4s %-14s %-46s %6s %6s" % ("#", "配置", "门限 4/8/16/32/64Q（查准率）", "m95", "m99"),
             "-" * 92]

    def cell(M, r):
        t, p = r["thr"][M], r["prec"][M]
        if np.isnan(t):
            return "  —   "
        mark = "†" if p < 0.5 else " "
        return "%5.1f%s" % (t, mark)

    for tag, r in rows.items():
        body = " ".join("%s(%.2f)" % (cell(m, r), r["prec"][m]) if not np.isnan(r["thr"][m])
                        else "  —   (--)" for m in FMTS)
        lines.append("%-4s %-14s %-46s %6.1f %6.1f"
                     % (tag, r["desc"], body, r["m95"], r["m99"]))
    text = "\n".join(lines)
    print("\n" + text)
    os.makedirs("trainlog", exist_ok=True)
    path = "trainlog/phase4_strict_%s.log" % datetime.datetime.now().strftime("%Y%m%d")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print("\n[saved] results/phase4/ablation_strict.json, %s" % path)


if __name__ == "__main__":
    main()
