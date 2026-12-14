# -*- coding: utf-8 -*-
"""Phase 4 消融矩阵（A1-A6）：Dataset2、6000 符号、B=30、Nh=4、1000 epoch 上限。

A1 仅 T / A2 原始直方图 H / A3 F 去 T / A4 完整 F（基线） / A5 raw 不标准化 /
A6 隐藏层 64-16 与 16-8。指标：各格式 100% 识别 SNR + 扫频集平均识别率。

用法：python phase4.py
产出：results/phase4/{A1,A2,A3,A4,A5,A6a,A6b}/、results/phase4/ablation.json、
      trainlog/phase4_summary_<date>.log
"""
import datetime
import json
import os
import subprocess
import sys

BASE = ["--dataset", "dataset2", "--epochs", "1000", "--feat-sweep-dir", "data/feat_sweep"]
CASES = [
    ("A1", "仅 T（1 维输入）", ["--feat-mode", "T"]),
    ("A2", "原始直方图 H（30 维）", ["--feat-mode", "hist"]),
    ("A3", "F 去掉 T（8 维）", ["--feat-mode", "noT"]),
    ("A4", "完整 F（9 维，基线）", ["--feat-mode", "full"]),
    ("A5", "完整 F，raw 不标准化", ["--feat-mode", "full", "--no-std"]),
    ("A6a", "隐藏层 64/16", ["--hidden", "64", "16"]),
    ("A6b", "隐藏层 16/8", ["--hidden", "16", "8"]),
]


def run_case(tag, extra):
    out = "results/phase4/%s" % tag
    cmd = [sys.executable, "main.py"] + BASE + ["--out", out] + extra
    subprocess.run(cmd, check=True)
    with open(os.path.join(out, "summary.json"), encoding="utf-8") as f:
        s = json.load(f)
    snr = {int(m): v["ours"] for m, v in s["snr100"].items()}
    accs = [a for pts in s["acc_by_m"].values() for _, a in pts]
    return {"snr100": snr, "mean_acc": sum(accs) / len(accs) if accs else float("nan"),
            "best_val_mse": s["best_val_mse"], "epochs": s["epochs"]}


def main():
    os.makedirs("results/phase4", exist_ok=True)
    rows = {}
    for tag, desc, extra in CASES:
        print("\n===== [ablation] %s: %s =====" % (tag, desc))
        rows[tag] = dict(desc=desc, **run_case(tag, extra))
        print("[%s] %s  mean_acc=%.3f" % (tag, rows[tag]["snr100"], rows[tag]["mean_acc"]))

    with open("results/phase4/ablation.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)

    fmts = [4, 8, 16, 32, 64]
    base = rows["A4"]["snr100"]
    lines = ["==== MSFE Phase 4 消融汇总 ====",
             "时间: %s" % datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
             "协议: Dataset2 / 6000 符号 / B=30 / Nh=4 / Adam lr=1e-3 / bs=256 / epoch 上限 1000",
             "指标: 100% 识别 SNR (dB, 0.5dB 扫频集) + 全扫频点平均识别率",
             "",
             "%-4s %-24s %s  %8s  %s" % ("#", "配置", "  ".join("%3dQ" % m for m in fmts),
                                         "mean_acc", "vs A4(均值)"),
             "-" * 96]
    for tag, r in rows.items():
        cells = ["  %4.1f" % r["snr100"].get(m, float("nan")) for m in fmts]
        delta = sum(r["snr100"].get(m, 0) - base.get(m, 0) for m in fmts) / len(fmts)
        lines.append("%-4s %-24s %s  %7.3f  %+5.2f dB" %
                     (tag, r["desc"], "  ".join(cells), r["mean_acc"], delta))
    text = "\n".join(lines)
    print("\n" + text)
    os.makedirs("trainlog", exist_ok=True)
    path = "trainlog/phase4_summary_%s.log" % datetime.datetime.now().strftime("%Y%m%d")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print("\n[saved] results/phase4/ablation.json, %s" % path)


if __name__ == "__main__":
    main()
