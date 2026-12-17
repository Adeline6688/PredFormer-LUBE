import torch
import torch.nn as nn


class LUBELoss(nn.Module):
    def __init__(self, delta=0.1, gamma=0.3, beta=100.0, eps=1e-6):
        super().__init__()
        self.delta = delta
        self.gamma = gamma
        self.beta = beta
        self.eps = eps

    def forward(self, preds, target):
        if target.dim() == 5:
            target = target.squeeze(2)
        lower = preds[:, :, 0]
        upper = preds[:, :, 1]
        k_soft = torch.sigmoid(self.beta * (upper - target)) * torch.sigmoid(self.beta * (target - lower))
        picp_soft = k_soft.mean()
        l_coverage = torch.relu((1.0 - self.delta) - picp_soft).square()
        l_width = (upper - lower).mul(k_soft).sum() / (k_soft.sum() + self.eps)
        return l_coverage + self.gamma * l_width
