# -*- coding: utf-8 -*-
"""运行入口：Phase 1 AWGN 主复现（Dataset2，4-64QAM，隐藏层 32/8）。

流程：加载 OptiSystem 导出数据（或 --synthetic 自检）-> MSFE 特征 -> FNN 训练（MSE + 早停）
      -> Fig.3(a) 误差曲线 / Fig.3(b) W1 权重热图 / Fig.3(c) 识别率-SNR
      -> 各格式 100% 识别 SNR 与论文 headline（0/4.5/8/10.5/13 dB）对照。

用法示例：
  python -m msfe.generate --sweep                 # 第一步：生成特征数据集（data/feat、data/feat_sweep）
  python main.py                                  # 第二步：默认读取 data/feat 训练与评估
  python main.py --synthetic                      # 无数据文件时的流水线自检
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from msfe.dataset import build_dataset, N_PER_CELL
from msfe.generate import DATASET_RANGES
from msfe.features import feature_names
from msfe.model import FNN, predict_labels

PAPER_100SNR = {  # 论文 headline（Phase1/2 为 100% 识别，Phase3 为 99%）
    "dataset1": {},
    "dataset2": {4: 0.0, 8: 4.5, 16: 8.0, 32: 10.5, 64: 13.0},
    "dataset3": {4: 0.0, 8: 4.5, 16: 11.0, 32: 11.5, 64: 13.0},
    "phase3": {4: 1.5, 8: 5.5, 16: 10.0, 32: 7.5, 64: 12.0, 128: 16.0, 256: 20.0},
}
NEED = {"phase3": 0.99}  # 其余数据集 100%


def parse_args():
    p = argparse.ArgumentParser(description="MSFE-MFR Phase1 主复现")
    p.add_argument("--dataset", choices=["dataset1", "dataset2", "dataset3", "phase3"],
                   default="dataset2",
                   help="训练数据集 SNR 范围（论文 Table I；phase3 为 4~256QAM 高阶任务）")
    p.add_argument("--feat-dir", default=None,
                   help="特征单元目录（默认 data/feat 或 data/feat_d3）")
    p.add_argument("--feat-sweep-dir", default="data/feat_sweep", help="扫频特征目录（可选）")
    p.add_argument("--feat-mode", choices=["full", "noT", "T", "hist"], default="full",
                   help="特征选择（Phase 4 消融；hist 需数据含 H 键）")
    p.add_argument("--synthetic", action="store_true", help="合成 AWGN 自检（不用 OptiSystem 文件）")
    p.add_argument("--B", type=int, default=30, help="直方图 bin 数")
    p.add_argument("--Nh", type=int, default=4, help="FSD 最高谐波阶数")
    p.add_argument("--n-sym", type=int, default=6000, help="每样本符号数")
    p.add_argument("--hidden", type=int, nargs=2, default=[32, 8], help="隐藏层神经元数")
    p.add_argument("--bs", type=int, default=256, help="batch size")
    p.add_argument("--epochs", type=int, default=500, help="epoch 上限")
    p.add_argument("--patience", type=int, default=50, help="val-MSE 早停耐心")
    p.add_argument("--lr", type=float, default=1e-3, help="Adam 学习率")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-std", action="store_true", help="关闭特征 z-score 标准化")
    p.add_argument("--out", default=None, help="结果输出目录（默认 results/phase1 或 results/phase1_d3）")
    return p.parse_args()


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def mse_of(model, X, y, device):
    model.eval()
    with torch.no_grad():
        pred = model(X.to(device)).squeeze(-1)
        return float(nn.functional.mse_loss(pred, y.to(device)))


def train_model(cfg, ds, device):
    X_tr, y_tr = ds["train"]
    X_va, y_va = ds["val"]
    X_te, y_te = ds["test"]
    in_dim = X_tr.shape[1]
    model = FNN(in_dim=in_dim, hidden=tuple(cfg.hidden)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=20, min_lr=1e-5)
    lossf = nn.MSELoss()

    Xt = torch.tensor(X_tr, dtype=torch.float32)
    yt = torch.tensor(y_tr, dtype=torch.float32)
    Xv = torch.tensor(X_va, dtype=torch.float32)
    yv = torch.tensor(y_va, dtype=torch.float32)
    Xs = torch.tensor(X_te, dtype=torch.float32)
    ys = torch.tensor(y_te, dtype=torch.float32)
    g = torch.Generator().manual_seed(cfg.seed)
    loader = DataLoader(TensorDataset(Xt, yt), batch_size=cfg.bs, shuffle=True, generator=g)

    hist = {"train": [], "val": [], "test": []}
    best_val, best_state, bad = float("inf"), None, 0
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss = lossf(model(xb.to(device)).squeeze(-1), yb.to(device))
            loss.backward()
            opt.step()
        tr = mse_of(model, Xt, yt, device)
        va = mse_of(model, Xv, yv, device)
        te = mse_of(model, Xs, ys, device)
        hist["train"].append(tr); hist["val"].append(va); hist["test"].append(te)
        sched.step(va)
        if va < best_val - 1e-12:
            best_val, bad = va, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                print("[early stop] epoch %d, best val MSE %.4e" % (epoch, best_val))
                break
    model.load_state_dict(best_state)
    return model, hist, best_val, epoch


def cell_accuracy(model, cells, device, hi=6):
    """每单元识别率 -> {(M, snr): acc}。"""
    model.eval()
    acc = {}
    with torch.no_grad():
        for M, snr, F, y in cells:
            pred = predict_labels(model(torch.tensor(F, dtype=torch.float32).to(device)).squeeze(-1),
                                  hi=hi)
            acc[(M, snr)] = float((pred.cpu().numpy() == y).mean())
    return acc


def snr_for_full_recognition(acc_by_m, need=1.0, consecutive=0):
    """每格式达到 need 识别率的最小 SNR。
    consecutive>0（0.5dB 扫频）：要求其后连续 consecutive 个点也达标；
    consecutive=0（1dB 测试网格）：要求其后所有点均达标。"""
    out = {}
    for M, pts in acc_by_m.items():
        snrs = sorted(s for s, _ in pts)
        vals = dict(pts)
        for i, s in enumerate(snrs):
            if vals[s] < need - 1e-9:
                continue
            tail = snrs[i + 1:]
            ok = all(vals[t] >= need - 1e-9 for t in
                     (tail[:consecutive] if consecutive else tail))
            if ok and (consecutive == 0 or len(tail) >= consecutive):
                out[M] = s
                break
    return out


def group_by_format(cells_acc):
    """{(M, snr): acc} -> {M: [(snr, acc)]}。"""
    out = {}
    for (M, snr), a in cells_acc.items():
        out.setdefault(M, []).append((snr, a))
    return out


def write_train_log(cfg, ds, device, best_val, last_epoch, eval_tag, table, need=1.0,
                    log_dir="trainlog"):
    """每次训练写一份日志：数据集 / 环境 / 超参 / 结果。"""
    os.makedirs(log_dir, exist_ok=True)
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        commit = "unknown"
    cuda_avail = torch.cuda.is_available()
    gpu = torch.cuda.get_device_name(0) if cuda_avail else "N/A"
    n_tr, n_va, n_te = len(ds["train"][1]), len(ds["val"][1]), len(ds["test"][1])
    lines = [
        "==== MSFE 训练日志（%s）====" % cfg.dataset,
        "时间: %s" % time.strftime("%Y-%m-%d %H:%M:%S"),
        "",
        "[环境]",
        "python: %s" % sys.version.split()[0],
        "torch: %s" % torch.__version__,
        "cuda available: %s (built: %s)" % (cuda_avail, torch.version.cuda),
        "gpu: %s" % gpu,
        "device: %s" % device,
        "platform: %s" % platform.platform(),
        "git commit: %s" % commit,
        "",
        "[数据集]",
        "训练集: %s（论文 Table I，SNR 范围 %s）" % (cfg.dataset, DATASET_RANGES[cfg.dataset]),
        "特征目录: %s（%d 单元 x %d 样本）" % (cfg.feat_dir, len(ds["test_cells"]), N_PER_CELL),
        "扫频目录: %s（%d 点 x 200 样本）" % (cfg.feat_sweep_dir, len(ds["sweep_cells"])),
        "n_sym=%d  B=%d  Nh=%d  标准化=%s" % (cfg.n_sym, cfg.B, cfg.Nh, not cfg.no_std),
        "train/val/test: %d / %d / %d" % (n_tr, n_va, n_te),
        "synthetic: %s" % cfg.synthetic,
        "",
        "[超参]",
        "隐藏层: %s" % cfg.hidden,
        "batch size: %d" % cfg.bs,
        "epochs 上限: %d, 实际: %d, 早停: %s (patience=%d)"
        % (cfg.epochs, last_epoch, "触发" if last_epoch < cfg.epochs else "未触发", cfg.patience),
        "优化器: Adam, lr=%g, scheduler=ReduceLROnPlateau(factor=0.5, patience=20, min_lr=1e-5)" % cfg.lr,
        "seed: %d" % cfg.seed,
        "",
        "[结果]",
        "best val MSE: %.4e" % best_val,
        "识别 SNR（判据 %d%%）评估集: %s" % (round(need * 100), eval_tag),
    ]
    for M in sorted(table):
        ref = table[M]["paper"]
        lines.append("  %3dQAM: ours=%5.1f dB   paper=%s"
                     % (M, table[M]["ours"], "-" if ref is None else "%.1f dB" % ref))
    path = os.path.join(log_dir, "train_%s.log" % time.strftime("%Y%m%d_%H%M%S"))
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("[log] %s" % path)
    return path


def plot_fig3(cfg, model, hist, acc_by_m, out_dir, tag="Fig.3"):
    os.makedirs(out_dir, exist_ok=True)
    # (a) 误差曲线
    plt.figure()
    ep = np.arange(1, len(hist["train"]) + 1)
    for k, c in zip(("train", "val", "test"), ("tab:blue", "tab:orange", "tab:green")):
        plt.plot(ep, hist[k], c, label=k)
    plt.yscale("log")
    plt.xlabel("epoch"); plt.ylabel("MSE")
    plt.legend(); plt.title("%s(a) Training / Validation / Test error" % tag)
    plt.tight_layout(); plt.savefig(os.path.join(out_dir, "fig3a_error.png"), dpi=150); plt.close()

    # (b) W1 热图
    W1 = model.fc1.weight.detach().cpu().numpy()
    plt.figure(figsize=(6, 5))
    im = plt.imshow(W1, aspect="auto", cmap="viridis")
    plt.colorbar(im, label="weight")
    names = feature_names(cfg.Nh)
    if len(names) != W1.shape[1]:
        names = (["T"] if W1.shape[1] == 1 else
                 ["h%d" % i for i in range(W1.shape[1])])
    plt.xticks(range(W1.shape[1]), names, rotation=90, fontsize=7)
    plt.ylabel("hidden neuron"); plt.xlabel("input feature F")
    plt.title("%s(b) First hidden layer weights" % tag)
    plt.tight_layout(); plt.savefig(os.path.join(out_dir, "fig3b_weights.png"), dpi=150); plt.close()

    # (c) 识别率-SNR
    plt.figure()
    for M in sorted(acc_by_m):
        pts = sorted(acc_by_m[M])
        plt.plot([s for s, _ in pts], [a for _, a in pts], "-o", ms=3,
                 label="%dQAM" % M)
    plt.axhline(1.0, ls="--", c="k", lw=0.8)
    plt.xlabel("SNR (dB)"); plt.ylabel("recognition rate")
    plt.ylim(-0.05, 1.05); plt.legend(); plt.grid(alpha=0.3)
    plt.title("%s(c) Recognition rate vs SNR" % tag)
    plt.tight_layout(); plt.savefig(os.path.join(out_dir, "fig3c_recognition.png"), dpi=150); plt.close()


def main():
    cfg = parse_args()
    if cfg.feat_dir is None:
        cfg.feat_dir = {"dataset1": "data/feat_d1", "dataset2": "data/feat",
                        "dataset3": "data/feat_d3", "phase3": "data/feat_p3"}[cfg.dataset]
    if cfg.out is None:
        cfg.out = {"dataset1": "results/phase1_d1", "dataset2": "results/phase1",
                   "dataset3": "results/phase1_d3", "phase3": "results/phase3"}[cfg.dataset]
    paper = PAPER_100SNR[cfg.dataset]
    need = NEED.get(cfg.dataset, 1.0)
    label_hi = 8 if cfg.dataset == "phase3" else 6
    set_seed(cfg.seed)
    os.makedirs(cfg.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("[config] %s" % vars(cfg))
    print("[device] %s" % device)

    ds = build_dataset(feat_dir=cfg.feat_dir, feat_sweep_dir=cfg.feat_sweep_dir,
                       B=cfg.B, Nh=cfg.Nh, n_sym=cfg.n_sym, seed=cfg.seed,
                       synthetic=cfg.synthetic, standardize=not cfg.no_std,
                       ranges=DATASET_RANGES[cfg.dataset], feat_mode=cfg.feat_mode)
    print("[data] train=%d val=%d test=%d cells_test=%d cells_sweep=%d"
          % (len(ds["train"][1]), len(ds["val"][1]), len(ds["test"][1]),
             len(ds["test_cells"]), len(ds["sweep_cells"])))

    model, hist, best_val, last_epoch = train_model(cfg, ds, device)
    print("[train] done at epoch %d, best val MSE %.4e" % (last_epoch, best_val))

    eval_cells = ds["sweep_cells"] if ds["sweep_cells"] else ds["test_cells"]
    eval_tag = "sweep(0.5dB)" if ds["sweep_cells"] else "test(1dB)"
    acc = cell_accuracy(model, eval_cells, device, hi=label_hi)
    acc_by_m = group_by_format(acc)
    snr100 = snr_for_full_recognition(acc_by_m, need=need,
                                      consecutive=2 if ds["sweep_cells"] else 0)

    print("\n[results] %d%% recognition SNR (%s) vs paper:" % (round(need * 100), eval_tag))
    table = {}
    for M in sorted(set(paper) | set(snr100)):
        got = snr100.get(M, float("nan"))
        ref = paper.get(M)
        table[M] = {"ours": got, "paper": ref}
        print("  %3dQAM: ours=%5.1f dB   paper=%s"
              % (M, got, "-" if ref is None else "%.1f dB" % ref))

    plot_fig3(cfg, model, hist, acc_by_m, cfg.out,
              tag="Fig.6" if cfg.dataset == "phase3" else "Fig.3")
    write_train_log(cfg, ds, device, best_val, last_epoch, eval_tag, table, need=need)
    torch.save({"state_dict": model.state_dict(),
                "cfg": vars(cfg),
                "mean": ds["mean"], "std": ds["std"]},
               os.path.join(cfg.out, "checkpoint.pt"))
    with open(os.path.join(cfg.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"config": vars(cfg), "best_val_mse": best_val, "epochs": last_epoch,
                   "eval_tag": eval_tag, "snr100": table,
                   "acc_by_m": {str(m): sorted(pts) for m, pts in acc_by_m.items()}},
                  f, ensure_ascii=False, indent=2)
    print("[saved] %s" % cfg.out)


if __name__ == "__main__":
    main()
