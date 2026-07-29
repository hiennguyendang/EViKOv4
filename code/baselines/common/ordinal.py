"""Canonical threshold-based ordinal heads/losses for the baseline harness."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def survival_to_class_probs(survival: torch.Tensor) -> torch.Tensor:
    """P(Y>r), r=0..K-2 -> a proper K-class probability vector."""
    probs = torch.cat(
        [
            1.0 - survival[:, :1],
            survival[:, :-1] - survival[:, 1:],
            survival[:, -1:],
        ],
        dim=1,
    )
    probs = probs.clamp_min(0.0)
    return probs / probs.sum(dim=1, keepdim=True).clamp_min(1e-12)


class CoralHead(nn.Module):
    """Cumulative-link/CORAL head with one score and ordered thresholds."""

    def __init__(self, dim: int, num_classes: int):
        super().__init__()
        self.score = nn.Linear(dim, 1, bias=False)
        self.threshold_start = nn.Parameter(torch.tensor(-1.0))
        self.threshold_steps_raw = nn.Parameter(torch.zeros(num_classes - 2))
        nn.init.xavier_uniform_(self.score.weight)

    def thresholds(self):
        if self.threshold_steps_raw.numel() == 0:
            return self.threshold_start.reshape(1)
        steps = F.softplus(self.threshold_steps_raw) + 1e-4
        return torch.cat(
            [self.threshold_start.reshape(1), self.threshold_start + torch.cumsum(steps, 0)]
        )

    def forward(self, features):
        # logits_r models P(Y>r); increasing thresholds guarantee decreasing
        # survival probability and therefore rank-consistent predictions.
        return self.score(features) - self.thresholds().unsqueeze(0)


class CornHead(nn.Module):
    """K-1 independent conditional logits used by CORN."""

    def __init__(self, dim: int, num_classes: int):
        super().__init__()
        self.fc = nn.Linear(dim, num_classes - 1)
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(self, features):
        return self.fc(features)


class CoralLoss(nn.Module):
    expects_logits = True

    def __init__(self, num_classes: int):
        super().__init__()
        self.num_classes = int(num_classes)

    def forward(self, logits, targets):
        levels = torch.arange(
            self.num_classes - 1, device=targets.device
        ).unsqueeze(0)
        binary = (targets.unsqueeze(1) > levels).to(logits.dtype)
        return F.binary_cross_entropy_with_logits(logits, binary)

    @staticmethod
    def probs_from_logits(logits):
        return survival_to_class_probs(torch.sigmoid(logits))

    @staticmethod
    def preds_from_logits(logits):
        return (torch.sigmoid(logits) > 0.5).sum(dim=1)


class CornLoss(nn.Module):
    expects_logits = True

    def __init__(self, num_classes: int):
        super().__init__()
        self.num_classes = int(num_classes)

    def forward(self, logits, targets):
        total = logits.new_zeros(())
        count = 0
        for threshold in range(self.num_classes - 1):
            eligible = targets > (threshold - 1)
            n = int(eligible.sum())
            if n == 0:
                continue
            binary = (targets[eligible] > threshold).to(logits.dtype)
            total = total + F.binary_cross_entropy_with_logits(
                logits[eligible, threshold], binary, reduction="sum"
            )
            count += n
        return total / max(count, 1)

    @staticmethod
    def probs_from_logits(logits):
        survival = torch.cumprod(torch.sigmoid(logits), dim=1)
        return survival_to_class_probs(survival)

    @staticmethod
    def preds_from_logits(logits):
        survival = torch.cumprod(torch.sigmoid(logits), dim=1)
        return (survival > 0.5).sum(dim=1)
