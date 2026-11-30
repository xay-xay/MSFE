# -*- coding: utf-8 -*-
"""超轻量 FNN（论文式 9）：两层 tansig(=tanh) 隐藏层 + 单神经元 purelin(=线性) 输出。

y = W3 * tansig(W2 * tansig(W1*F + B1) + B2) + B3
训练为回归（MSE），推理时 purelin 输出经 Round(·) 并 clip 到合法标签集。
标签 m = log2(M)：4QAM->2 ... 256QAM->8。
"""
import torch
import torch.nn as nn


class FNN(nn.Module):
    def __init__(self, in_dim=9, hidden=(32, 8)):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden[0])
        self.fc2 = nn.Linear(hidden[0], hidden[1])
        self.fc3 = nn.Linear(hidden[1], 1)
        self.tansig = nn.Tanh()

    def forward(self, x):
        x = self.tansig(self.fc1(x))
        x = self.tansig(self.fc2(x))
        return self.fc3(x)  # purelin：线性输出，Round 在推理侧施加


def predict_labels(y, lo=2, hi=6):
    """purelin + Round(·)：回归输出四舍五入并 clip 到 [lo, hi] 的标签集。"""
    return torch.clamp(torch.round(y), lo, hi)
