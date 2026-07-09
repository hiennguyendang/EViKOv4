"""Dense inter-layer bus + branch runner cho EViKO-Conv.

DenseBus: trộn bottleneck các layer trước cho layer ℓ.
  - dense_mix='weighted_sum': dense_in = Σ_j softmax(W)[ℓ,j]·a_j   (dim-constant, kèm W diễn giải)
  - dense_mix='concat'      : (nhánh ablation) ghép a_j vào input adapter trước down-proj
  - dense_mode ∈ {none, adjacent, full}: cờ tường minh phạm vi liên tầng

DenseBranch: quản 1 trục (pre hoặc post) — L adapter + 1 bus + lịch sử bottleneck.
"""

import torch
import torch.nn as nn

from .adapters import DenseConvAdapter


class DenseBus(nn.Module):
    """Trọng số liên tầng học được cho dense_mix='weighted_sum'.

    W: ma trận (L, L), hàng ℓ = trọng số trên các j < ℓ (tam giác dưới, softmax theo hàng).
    Chỉ dùng/learn ở dense_mode='full'. adjacent dùng thẳng history[-1] (không cần W).
    """

    def __init__(self, cfg):
        super().__init__()
        L = cfg.depth
        self.mode = cfg.dense_mode
        self.W = nn.Parameter(torch.zeros(L, L))
        self.register_buffer("tri_mask", torch.tril(torch.ones(L, L), diagonal=-1))
        self.register_buffer("prune_mask", torch.ones(L, L))

        if cfg.dense_W_init == "favor_adjacent":
            # thiên vị link gần (j = ℓ-1) bằng cách cộng dương lên đường chéo dưới sát
            with torch.no_grad():
                for l in range(1, L):
                    self.W[l, l - 1] = 1.0

        # W chỉ có nghĩa ở mode 'full'; mode khác đóng băng để param-count trung thực
        if self.mode != "full":
            self.W.requires_grad_(False)

    def mix_in(self, history, layer_idx):
        """history: list bottleneck [a_0..a_{ℓ-1}], mỗi a_j (B, n_patch, dp). Trả (B,n_patch,dp)|None."""
        if self.mode == "none" or layer_idx == 0 or len(history) == 0:
            return None
        if self.mode == "adjacent":
            return history[-1]
        # full: softmax có mask + prune
        n = len(history)
        w = self.W[layer_idx, :n].clone()
        w = w.masked_fill(self.tri_mask[layer_idx, :n] == 0, float("-inf"))
        w = w + torch.log(self.prune_mask[layer_idx, :n] + 1e-9)  # link bị prune -> -inf
        w = torch.softmax(w, dim=0)                                # (n,)
        out = w[0] * history[0]
        for j in range(1, n):
            out = out + w[j] * history[j]
        return out

    @torch.no_grad()
    def get_weight_matrix(self):
        """Ma trận softmax (L, L) để vẽ heatmap. Hàng 0 và tam giác trên = NaN (không có j hợp lệ)."""
        L = self.W.shape[0]
        W = self.W.masked_fill(self.tri_mask == 0, float("-inf"))
        W = W + torch.log(self.prune_mask + 1e-9)
        return torch.softmax(W, dim=1).cpu()  # hàng không có entry hợp lệ -> NaN

    @torch.no_grad()
    def apply_sparsify(self, thresh):
        """Prune các link có trọng số softmax < thresh (gọi SAU khi train), rồi softmax sẽ tự chuẩn hoá lại."""
        W = self.get_weight_matrix().nan_to_num(0.0)
        self.prune_mask = (W >= thresh).float().to(self.prune_mask.device)
        return self.prune_mask


class DenseBranch(nn.Module):
    """Một trục adapter (pre hoặc post): L adapter dùng chung 1 DenseBus + lịch sử bottleneck.

    Dùng trong vòng forward của model:
        hist = []                      # reset mỗi forward (state ngoài -> reentrant-safe)
        up = branch.layer(l, x_norm, hist)
        x = x + sublayer(x) + up
    """

    def __init__(self, cfg, branch: str):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.branch = branch
        self.mode = cfg.dense_mode
        self.mix = cfg.dense_mix
        self.depth = cfg.depth
        self.dp = cfg.dp
        self.n_patch = cfg.n_patch()

        # concat cần ghép K bottleneck trước -> down phình thêm K*dp
        if self.mix == "concat" and self.mode != "none":
            self.K = 1 if self.mode == "adjacent" else (self.depth - 1)
            extra_in = self.K * self.dp
        else:
            self.K = 0
            extra_in = 0

        self.adapters = nn.ModuleList(
            [DenseConvAdapter(cfg, branch, extra_in=extra_in) for _ in range(self.depth)]
        )
        # bus (W) chỉ cần cho weighted_sum; concat không dùng W
        self.bus = DenseBus(cfg) if self.mix == "weighted_sum" else None

    # --- chuẩn bị đầu vào dense cho layer ℓ ---
    def _build_concat(self, history, ref):
        """Ghép K bottleneck gần nhất (pad zeros nếu thiếu) -> (B, n_patch, K*dp)."""
        B = ref.shape[0]
        use = history[-self.K:] if history else []
        if len(use) < self.K:
            pad = [ref.new_zeros(B, self.n_patch, self.dp)] * (self.K - len(use))
            use = pad + use
        return torch.cat(use, dim=-1)

    def _compute_inputs(self, history, layer_idx, x_norm):
        if self.mode == "none":
            return None, None
        if self.mix == "weighted_sum":
            return self.bus.mix_in(history, layer_idx), None
        # concat
        if layer_idx == 0 and not history:
            return None, self._build_concat([], x_norm)  # toàn zeros, giữ down-dim cố định
        return None, self._build_concat(history, x_norm)

    def _trim(self, history):
        # FIX#1: adjacent chỉ cần giữ history[-1] -> tiết kiệm bộ nhớ
        if self.mode == "adjacent" and len(history) > 1:
            del history[:-1]

    def layer(self, layer_idx, x_norm, history):
        """Chạy adapter tại layer ℓ; cập nhật history; trả `up` (B, N, D)."""
        dense_in, concat_prev = self._compute_inputs(history, layer_idx, x_norm)
        up, bottleneck = self.adapters[layer_idx](x_norm, dense_in, concat_prev)
        if self.mode != "none":
            history.append(bottleneck)
            self._trim(history)
        return up

    # --- tiện ích diễn giải / suy luận ---
    def get_weight_matrix(self):
        return None if self.bus is None else self.bus.get_weight_matrix()

    def apply_sparsify(self, thresh):
        return None if self.bus is None else self.bus.apply_sparsify(thresh)

    def reparameterize(self):
        for ad in self.adapters:
            ad.conv.reparameterize()
        return self
