"""Head phân loại cho EViKO-Conv (v4): softmax (default) và CORN (ordinal).

- SoftmaxHead: Linear(dim, num_classes) -> logits softmax, argmax để dự đoán.
- CornHead:    Linear(dim, num_classes-1) -> logits CORN (conditional ordinal), giải mã bằng cumprod.

CORN: Deng et al. — rank-consistent ordinal regression. Task i dự đoán P(y>i | y>i-1).
"""

import torch
import torch.nn as nn


class SoftmaxHead(nn.Module):
    def __init__(self, dim, num_classes, dropout=0.0):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(dim, num_classes)
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        return self.fc(self.drop(x))


class CornHead(nn.Module):
    def __init__(self, dim, num_classes, dropout=0.0):
        super().__init__()
        self.num_classes = num_classes
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(dim, num_classes - 1)
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        return self.fc(self.drop(x))   # (B, num_classes-1)


def corn_label_from_logits(logits):
    """Giải mã CORN logits (B, K-1) -> nhãn (B,) ∈ [0, K-1]."""
    probas = torch.sigmoid(logits)
    probas = torch.cumprod(probas, dim=1)
    return (probas > 0.5).sum(dim=1)


def build_head(head_type, dim, num_classes, dropout=0.0):
    if head_type == "softmax":
        return SoftmaxHead(dim, num_classes, dropout=dropout)
    if head_type == "corn":
        return CornHead(dim, num_classes, dropout=dropout)
    raise ValueError(f"head_type không hỗ trợ: {head_type}")
