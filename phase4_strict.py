# -*- coding: utf-8 -*-
"""Phase 4 门限重算：比较“单格式 100%”与“查全率 + 查准率同时 100%”两种判据。

单格式判据（main.py 现用）：该格式样本全部判对即可（只看查全率）。
联合判据（严格）：该格式样本全部判对，且没有任何其它格式被判成它（查全率 + 查准率 = 1），
                并保持其后连续 2 个 0.5 dB 点也满足。

用法：python phase4_strict.py
产出：results/phase4/ablation_strict.json、trainlog/phase4_strict_<date>.log
"""
import datetime
import glob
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
    out = {s: np.zeros((5, 5)) for s in SNRS}
    for i, M in enumerate(FMTS):
        for s in SNRS:
            p = os.path.join(SWEEP, "M%d_SNR%g.npz" % (M, s))
            with np.load(p) as z:
                F, H = z["F"].astype(np.float64), (z["H"].astype(np.float64) if "H" in z.files else None)
            X = _select(F, H, mode)
            X = (X - mean) / std
            with torch.no_grad():
                pred = predict_labels(model(torch.tensor(X, dtype=torch.float32)),
                                      lo=2, hi=6).numpy().astype(int)
            for v in pred:
                out[s][i, v - 2] += 1
    return out


def threshold(curve, consecutive=2):
    """curve: 每点是否达标 -> 首个“连续 consecutive 点”达标的位置。"""
    for i, ok in enumerate(curve):
        if ok and all(curve[i:i + consecutive]):
            return SNRS[i]
    return float("nan")


def thresholds(cms, prec_tol):
    """prec_tol=None 为旧判据（只看查全率）；否则要求查准率 >= prec_tol。"""
    res = {}
    for j, M in enumerate(FMTS):
        rec = [cms[s][j, j] / cms[s][j].sum() for s in SNRS]
        prec = [cms[s][j, j] / cms[s][:, j].sum() if cms[s][:, j].sum() else 0.0 for s in SNRS]
        ok = [(r >= 1.0 - 1e-9 and (prec_tol is None or p >= prec_tol - 1e-9))
              for r, p in zip(rec, prec)]
        res[M] = threshold(ok)
    return res


def main():
    rows = {}
    for tag in sorted(NAMES):
        model, mean, std, mode = load_ckpt(tag)
        cms = confusion_by_snr(model, mean, std, mode)
        rows[tag] = {"desc": NAMES[tag], "mode": mode,
                     "old": thresholds(cms, None),
                     "p99": thresholds(cms, 0.99),
                     "p95": thresholds(cms, 0.95)}
        print("[%s] old %s" % (tag, {m: rows[tag]["old"][m] for m in FMTS}))
        print("      p99 %s" % {m: rows[tag]["p99"][m] for m in FMTS})
        print("      p95 %s" % {m: rows[tag]["p95"][m] for m in FMTS})

    os.makedirs("results/phase4", exist_ok=True)
    with open(os.path.join("results", "phase4", "ablation_strict.json"), "w",
              encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1, default=float)

    lines = ["==== MSFE Phase 4 门限判据对比 ====",
             "时间: %s" % datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
             "旧判据: 该格式查全率 100% + 连续 2 点；p99/p95: 追加查准率 >= 99% / 95%",
             "",
             "%-4s %-16s %-30s %-30s %s" % ("#", "配置",
                                            "旧 4/8/16/32/64Q", "p99 4/8/16/32/64Q",
                                            "p95 4/8/16/32/64Q"),
             "-" * 118]
    def fmt(d):
        return " / ".join(("%5.1f" % d[m]) if not np.isnan(d[m]) else "  —  " for m in FMTS)
    for tag, r in rows.items():
        lines.append("%-4s %-16s %-30s %-30s %s"
                     % (tag, r["desc"], fmt(r["old"]), fmt(r["p99"]), fmt(r["p95"])))
    text = "\n".join(lines)
    print("\n" + text)
    os.makedirs("trainlog", exist_ok=True)
    path = "trainlog/phase4_strict_%s.log" % datetime.datetime.now().strftime("%Y%m%d")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print("\n[saved] results/phase4/ablation_strict.json, %s" % path)


if __name__ == "__main__":
    main()
