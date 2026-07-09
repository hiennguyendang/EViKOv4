"""Loss cho EViKO-Conv (v4).

- FocalLoss: nhận LOGITS trực tiếp (tự log_softmax) -> KHÔNG double-softmax như v3
  (v3 gọi criterion(Softmax(logits), labels); ở đây sạch hơn, khỏi phụ thuộc package ngoài).
- corn_loss: conditional BCE cho CORN head (num_classes-1 task).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Multi-class focal loss trên logits. gamma=1.2 mặc định (khớp v1/v3)."""

    def __init__(self, gamma=1.2, weight=None, reduction="mean"):
        super().__init__()
        self.gamma = gamma
        self.weight = weight
        self.reduction = reduction

    def forward(self, logits, target):
        logp = F.log_softmax(logits, dim=-1)
        ce = F.nll_loss(logp, target, weight=self.weight, reduction="none")  # (B,)
        pt = logp.gather(1, target.unsqueeze(1)).squeeze(1).exp()            # p của lớp đúng
        loss = ((1 - pt) ** self.gamma) * ce
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


def corn_loss(logits, targets, num_classes):
    """CORN loss. logits (B, num_classes-1); targets (B,) ∈ [0, num_classes-1]."""
    num_examples = 0
    losses = 0.0
    for i in range(num_classes - 1):
        label_mask = targets > (i - 1)          # mẫu mà task i được định nghĩa (conditional)
        if int(label_mask.sum()) < 1:
            continue
        label_tensor = (targets[label_mask] > i).float()
        pred = logits[label_mask, i]
        num_examples += int(label_mask.sum())
        losses = losses + -torch.sum(
            F.logsigmoid(pred) * label_tensor
            + (F.logsigmoid(pred) - pred) * (1.0 - label_tensor)
        )
    return losses / max(num_examples, 1)


def ordinal_ce_loss(logits, targets, squared=True):
    """E3 — distance-weighted ordinal loss (softmax head).

    CE + hình phạt kỳ vọng theo khoảng cách bậc: sum_k P_k · (k - y)^p. Ma trận phạt W[y,k]=(k-y)^p
    phạt nhầm lệch xa nặng hơn (p=2 khớp QWK). Không đổi head/param — chỉ đổi loss.
    Nguồn: distance-weighted ordinal loss cho KL-grade (thắng CE cả acc lẫn MAE).
    """
    p = F.softmax(logits, dim=1)
    K = logits.shape[1]
    idx = torch.arange(K, device=logits.device, dtype=p.dtype)
    d = idx.unsqueeze(0) - targets.unsqueeze(1).to(p.dtype)   # (B, K)
    pen = d * d if squared else d.abs()
    penalty = (p * pen).sum(dim=1).mean()
    ce = F.cross_entropy(logits, targets)
    return ce + penalty


def build_criterion(run_cfg):
    """Trả callable(logits, targets) -> scalar loss, theo run_cfg.loss_type."""
    lt = run_cfg.loss_type
    if lt == "focal":
        fl = FocalLoss(gamma=run_cfg.focal_gamma)
        return lambda logits, y: fl(logits, y)
    if lt == "ce":
        ce = nn.CrossEntropyLoss()
        return lambda logits, y: ce(logits, y)
    if lt == "ordinal_ce":
        sq = getattr(run_cfg, "ordinal_squared", True)
        return lambda logits, y: ordinal_ce_loss(logits, y, squared=sq)
    if lt == "corn":
        nc = run_cfg.num_classes
        return lambda logits, y: corn_loss(logits, y, nc)
    raise ValueError(f"loss_type không hỗ trợ: {lt}")
