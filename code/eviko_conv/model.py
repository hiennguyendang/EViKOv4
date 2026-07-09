"""EvikoConvModel (v4) — ráp spine chạy được: frozen ViT + 2 DenseBranch (pre/post) + head.

Forward mỗi block:
    xn  = norm1(x); up_pre  = pre.layer(l, xn,  hist_pre);  x = x + attn(xn)  + up_pre
    xn2 = norm2(x); up_post = post.layer(l, xn2, hist_post); x = x + mlp(xn2)  + up_post
Vì `up` zero-init -> model ≡ backbone frozen tại init (identity), giống test_dense #2.
"""

import torch
import torch.nn as nn

from .config import DenseAdapterCfg
from .dense import DenseBranch
from .backbone import build_backbone, build_3dino_backbone, load_inflated_state, VIT_CFG
from .heads import build_head


class EvikoConvModel(nn.Module):
    def __init__(
        self,
        adapter_cfg: DenseAdapterCfg,
        num_classes=5,
        pool="cls",
        head_type="softmax",
        backbone="vit_base",
        pretrained_path=None,
        freeze_backbone=True,
        in_ch=1,
        patch=(12, 16, 16),
        frame_patch=12,
        use_adapter=True,
        head_dropout=0.0,
        adapter_layers="all",
    ):
        super().__init__()
        adapter_cfg.validate()
        num_patches = adapter_cfg.n_patch()
        assert pool in {"cls", "mean"}
        self.use_adapter = use_adapter
        # E6: chọn tập layer bật adapter. deep_half/shallow_half theo depth backbone.
        depth = adapter_cfg.depth
        if adapter_layers == "deep_half":
            self._adapter_active = set(range(depth // 2, depth))
        elif adapter_layers == "shallow_half":
            self._adapter_active = set(range(depth // 2))
        else:
            self._adapter_active = set(range(depth))

        # backbone-agnostic. vit_3dino build+load ngay (weights quyết định kiến trúc).
        self._backbone_preloaded = False
        if backbone == "vit_3dino":
            self.backbone, bb_cfg = build_3dino_backbone(
                pretrained_path, in_ch=in_ch, patch=patch, num_patches=num_patches, frame_patch=frame_patch)
            self._backbone_preloaded = True
        else:
            self.backbone, bb_cfg = build_backbone(backbone, in_ch=in_ch, patch=patch, num_patches=num_patches)
        assert adapter_cfg.dim == bb_cfg["dim"], \
            f"adapter dim {adapter_cfg.dim} != backbone dim {bb_cfg['dim']} " \
            f"(với vit_3dino, dùng build_eviko_model()/factory để tự khớp dim/depth)"
        assert adapter_cfg.depth == bb_cfg["depth"], \
            f"adapter depth {adapter_cfg.depth} != backbone depth {bb_cfg['depth']}"

        # 2 trục adapter dùng chung cfg (read-only), khác nhau branch string.
        # use_adapter=False -> LINEAR PROBE: bỏ hẳn adapter, chỉ backbone frozen + head.
        if use_adapter:
            self.pre = DenseBranch(adapter_cfg, "pre")
            self.post = DenseBranch(adapter_cfg, "post")
        else:
            self.pre = None
            self.post = None

        self.head = build_head(head_type, adapter_cfg.dim, num_classes, dropout=head_dropout)
        self.pool = pool
        self.head_type = head_type
        self.freeze_backbone = freeze_backbone

        if pretrained_path is not None and not self._backbone_preloaded:
            import os
            if os.path.exists(pretrained_path):
                load_inflated_state(self.backbone, pretrained_path, frame_patch=frame_patch)
            else:
                print(f"[EvikoConvModel] ⚠️  pretrained không tồn tại: {pretrained_path} -> random init backbone")

        if self.freeze_backbone:
            self._freeze_backbone()

    def _freeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = False

    def train(self, mode=True):
        super().train(mode)
        if mode and self.freeze_backbone:
            self.backbone.eval()   # giữ backbone eval (tắt dropout/BN nếu có), adapter+head vẫn train
        return self

    def forward(self, img):
        bb = self.backbone
        x = bb.patch_embed(img)                       # (B, 1000, dim)
        b = x.shape[0]
        cls = bb.cls_token.expand(b, -1, -1)
        x = torch.cat([cls, x], dim=1) + bb.pos_embed  # (B, 1001, dim)

        hist_pre, hist_post = [], []
        for l, blk in enumerate(bb.blocks):
            xn = blk.norm1(x)
            a = blk.attn(xn)
            if blk.ls1 is not None:
                a = blk.ls1(a)
            active = self.use_adapter and (l in self._adapter_active)
            up_pre = self.pre.layer(l, xn, hist_pre) if active else 0
            x = x + a + up_pre
            xn2 = blk.norm2(x)
            m = blk.mlp(xn2)
            if blk.ls2 is not None:
                m = blk.ls2(m)
            up_post = self.post.layer(l, xn2, hist_post) if active else 0
            x = x + m + up_post

        x = bb.norm(x)
        feat = x[:, 0] if self.pool == "cls" else x.mean(dim=1)
        return self.head(feat)

    # ---- tiện ích ----
    def count_trainable(self):
        tr = sum(p.numel() for p in self.parameters() if p.requires_grad)
        tot = sum(p.numel() for p in self.parameters())
        return tr, tot


@torch.no_grad()
def assert_identity_at_init(model, sample):
    """Kiểm model ≡ backbone-only-head tại init (mọi up=0). `sample`: tensor (B,1,120,160,160)."""
    model.eval()
    bb = model.backbone
    x = bb.patch_embed(sample)
    b = x.shape[0]
    x = torch.cat([bb.cls_token.expand(b, -1, -1), x], dim=1) + bb.pos_embed
    for blk in bb.blocks:                       # forward KHÔNG adapter
        a = blk.attn(blk.norm1(x))
        if blk.ls1 is not None:
            a = blk.ls1(a)
        x = x + a
        m = blk.mlp(blk.norm2(x))
        if blk.ls2 is not None:
            m = blk.ls2(m)
        x = x + m
    x = bb.norm(x)
    feat = x[:, 0] if model.pool == "cls" else x.mean(dim=1)
    ref = model.head(feat)
    out = model(sample)
    ok = torch.allclose(out, ref, atol=1e-5)
    print(f"[identity@init] max|Δ|={ (out-ref).abs().max().item():.2e} -> {'OK' if ok else 'FAIL'}")
    return ok
