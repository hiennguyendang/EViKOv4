"""Backbone ViT cho EViKO-Conv (v4): ViT-B/16 inflate 2D->3D + nạp pretrained.

Đặt tên module TRÙNG timm (`patch_embed.proj`, `blocks.{i}.norm1/attn/norm2/mlp`, `norm`) để remap
gần như identity — chỉ cần:
  (1) inflate `patch_embed.proj.weight` 2D->3D (mean channel + repeat depth, chia depth giữ scale),
  (2) nội suy `pos_embed` 197 -> 1001 (trilinear 14x14 -> 10x10x10).

Registry backbone-agnostic: `vit_base` (chạy được ngay), `vit_small`, `vit_large`, và stub `vit_3dino`
(weights gated trên HuggingFace, CHƯA có trên server -> raise hướng dẫn khi gọi).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# depth/heads/dim/mlp_dim theo timm vit_*_patch16_224
VIT_CFG = {
    "vit_small": dict(dim=384, depth=12, heads=6, mlp_dim=1536),
    "vit_base": dict(dim=768, depth=12, heads=12, mlp_dim=3072),
    "vit_large": dict(dim=1024, depth=24, heads=16, mlp_dim=4096),
}


class Attention(nn.Module):
    """MHSA chuẩn, đặt tên `qkv`/`proj` trùng timm để nạp thẳng."""

    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, attn_mask=None):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        # SDPA thay cho (q@k.T).softmax()@v: TƯƠNG ĐƯƠNG TOÁN HỌC (không dropout, không mask,
        # scale mặc định = head_dim**-0.5 = self.scale) nhưng KHÔNG vật chất hoá ma trận
        # (B, heads, N, N). Với N≈1001, heads=16, depth=24 thì ma trận đó là ~12GB ở bs=4 —
        # tức gần như TOÀN BỘ VRAM của model. Bỏ nó đi mới nhét được bs=8 thật.
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        x = x.transpose(1, 2).reshape(B, N, C)
        return self.proj(x)


class Mlp(nn.Module):
    """FFN `fc1/act/fc2` trùng timm."""

    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class LayerScale(nn.Module):
    """LayerScale của DINOv2 (`gamma`). Nhân output attn/mlp. vit_* timm không có; 3DINO có."""

    def __init__(self, dim, init_values=1e-5):
        super().__init__()
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x):
        return x * self.gamma


class Block(nn.Module):
    """1 block ViT: norm1/attn/(ls1)/norm2/mlp/(ls2). Residual do MODEL ghép (để chèn adapter song song)."""

    def __init__(self, dim, heads, mlp_dim, layerscale=False):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, mlp_dim)
        self.ls1 = LayerScale(dim) if layerscale else None
        self.ls2 = LayerScale(dim) if layerscale else None


class PatchEmbed3D(nn.Module):
    """Patchify 3D bằng Conv3d(k=stride=patch). `proj` trùng timm để remap."""

    def __init__(self, in_ch, dim, patch=(12, 16, 16)):
        super().__init__()
        self.proj = nn.Conv3d(in_ch, dim, kernel_size=patch, stride=patch)

    def forward(self, x):
        x = self.proj(x)                 # (B, dim, D, H, W)
        return x.flatten(2).transpose(1, 2)  # (B, N=D*H*W, dim)  — thứ tự d-major


class InflatedViT(nn.Module):
    """Backbone thuần (không adapter). Model bên ngoài truy cập .patch_embed/.cls_token/.pos_embed/.blocks/.norm."""

    def __init__(self, dim, depth, heads, mlp_dim, in_ch=1, patch=(12, 16, 16), num_patches=1000,
                 layerscale=False):
        super().__init__()
        self.dim = dim
        self.depth = depth
        self.num_patches = num_patches
        self.layerscale = layerscale
        self.patch_embed = PatchEmbed3D(in_ch, dim, patch)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, dim))
        self.blocks = nn.ModuleList([Block(dim, heads, mlp_dim, layerscale) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)


def _interp_pos(pos_embed, new_num_patches):
    """pos_embed (1, 1+old, dim) -> (1, 1+new, dim). Trilinear 2D-grid -> 3D-grid (giống v1/v3)."""
    cls = pos_embed[:, :1]
    grid = pos_embed[:, 1:]
    old = int(round(grid.shape[1] ** 0.5))          # 14
    dim = grid.shape[-1]
    grid = grid.reshape(1, old, old, dim).permute(0, 3, 1, 2)   # (1,dim,14,14)
    grid = grid.unsqueeze(2)                                     # (1,dim,1,14,14)
    new_size = round(new_num_patches ** (1 / 3))                # 10
    grid = F.interpolate(grid, size=(new_size, new_size, new_size),
                         mode="trilinear", align_corners=False)  # (1,dim,10,10,10)
    grid = grid.permute(0, 2, 3, 4, 1).reshape(1, new_size ** 3, dim)
    return torch.cat([cls, grid], dim=1)


def load_inflated_state(model, ckpt_path, frame_patch=12, verbose=True):
    """Nạp state_dict timm vit_*_patch16 vào InflatedViT: inflate patch-embed + nội suy pos-embed.

    Trả (missing, unexpected). Bỏ qua head/pre_logits của pretrained (ta dùng head riêng).
    """
    sd = torch.load(ckpt_path, map_location="cpu")
    if isinstance(sd, dict) and "model" in sd and isinstance(sd["model"], dict):
        sd = sd["model"]
    if isinstance(sd, dict) and "state_dict" in sd and isinstance(sd["state_dict"], dict):
        sd = sd["state_dict"]

    new = {}
    for k, v in sd.items():
        if k.startswith("head") or k.startswith("pre_logits") or k.startswith("fc_norm"):
            continue
        if k == "patch_embed.proj.weight":
            w = v.mean(dim=1, keepdim=True)                       # (dim,1,16,16) — gộp 3 kênh RGB
            w = w.unsqueeze(2).repeat(1, 1, frame_patch, 1, 1) / frame_patch  # (dim,1,12,16,16), giữ scale
            new["patch_embed.proj.weight"] = w
        elif k == "pos_embed":
            new["pos_embed"] = _interp_pos(v, model.num_patches)
        else:
            new[k] = v

    missing, unexpected = model.load_state_dict(new, strict=False)
    if verbose:
        print(f"[load_inflated_state] loaded {len(new)} keys | missing={len(missing)} unexpected={len(unexpected)}")
        if unexpected:
            print("  unexpected (5 đầu):", unexpected[:5])
    return missing, unexpected


def build_backbone(name, in_ch=1, patch=(12, 16, 16), num_patches=1000):
    """Registry cho vit_* (inflate từ timm). vit_3dino dùng build_3dino_backbone(path) riêng."""
    if name in VIT_CFG:
        cfg = VIT_CFG[name]
        model = InflatedViT(in_ch=in_ch, patch=patch, num_patches=num_patches, **cfg)
        return model, cfg
    if name == "vit_3dino":
        raise RuntimeError("vit_3dino cần checkpoint path -> dùng build_3dino_backbone(path). "
                           "Model/factory đã tự gọi hàm này khi backbone='vit_3dino'.")
    raise ValueError(f"Backbone không hỗ trợ: {name}. Chọn trong {list(VIT_CFG) + ['vit_3dino']}")


# ============================================================
# 3DINO-ViT loader (DINOv2-3D, gated HF). Tự dò kiến trúc từ checkpoint.
# ============================================================

def _unwrap_ckpt(obj):
    """Bóc các lớp bọc thường gặp của checkpoint DINO/Lightning."""
    if not isinstance(obj, dict):
        return obj
    for key in ("model", "state_dict", "teacher", "student", "module"):
        if key in obj and isinstance(obj[key], dict):
            return _unwrap_ckpt(obj[key])
    return obj


def _strip_common_prefix(sd):
    """Cắt prefix chung (vd 'teacher.backbone.') để key bắt đầu bằng blocks./patch_embed./..."""
    anchor = None
    for k in sd:
        i = k.find("blocks.0.")
        if i >= 0:
            anchor = k[:i]
            break
    if anchor:
        sd = {(k[len(anchor):] if k.startswith(anchor) else k): v for k, v in sd.items()}
    return sd


def _normalize_blocks(sd):
    """Làm phẳng DINOv2 `block_chunks`: blocks.{chunk}.{idx}.* -> blocks.{lin}.*.

    DINOv2 mặc định block_chunks=4 -> ModuleList lồng ModuleList. Ta gộp về chỉ số tuyến tính
    theo thứ tự (chunk, idx). Nếu checkpoint đã phẳng (blocks.{i}.norm1...) thì không đổi gì.
    """
    import re
    pat = re.compile(r"^blocks\.(\d+)\.(\d+)\.(.*)$")
    pairs = sorted({(int(m.group(1)), int(m.group(2)))
                    for k in sd if (m := pat.match(k))})
    if not pairs:
        return sd  # đã phẳng
    lin = {pair: i for i, pair in enumerate(pairs)}
    out = {}
    for k, v in sd.items():
        m = pat.match(k)
        if m:
            out[f"blocks.{lin[(int(m.group(1)), int(m.group(2)))]}.{m.group(3)}"] = v
        else:
            out[k] = v
    print(f"[3dino] phát hiện block_chunks -> làm phẳng {len(pairs)} block")
    return out


def _meta_from_sd(sd):
    import re
    idxs = [int(m.group(1)) for k in sd if (m := re.match(r"blocks\.(\d+)\.", k))]
    if not idxs:
        raise RuntimeError("Không tìm thấy key 'blocks.*' trong checkpoint 3DINO (kiến trúc lạ). "
                           "Chạy inspect_3dino_ckpt() để xem các key.")
    depth = max(idxs) + 1
    dim = sd["blocks.0.norm1.weight"].shape[0]
    # mlp_dim: SwiGLU (fc1 = 2*hidden) hiếm ở ViT-S/B/L; giả định MLP thường
    mlp_dim = sd["blocks.0.mlp.fc1.weight"].shape[0]
    has_ls = any("ls1.gamma" in k or "ls1.weight" in k for k in sd)
    n_reg = sd["register_tokens"].shape[1] if "register_tokens" in sd else 0
    pe = sd.get("pos_embed")
    pe_len = int(pe.shape[1]) if pe is not None else None
    pw = sd.get("patch_embed.proj.weight")
    pshape = tuple(pw.shape) if pw is not None else None
    return dict(depth=depth, dim=dim, mlp_dim=mlp_dim, heads=max(dim // 64, 1),
                has_layerscale=has_ls, num_register_tokens=n_reg,
                pos_embed_len=pe_len, patch_weight_shape=pshape)


def inspect_3dino_ckpt(path):
    """Đọc checkpoint 3DINO, in + trả meta (dim/depth/heads/layerscale/register/patch shape)."""
    sd = _normalize_blocks(_strip_common_prefix(_unwrap_ckpt(torch.load(path, map_location="cpu"))))
    meta = _meta_from_sd(sd)
    print("[inspect_3dino]", meta)
    return meta


def _resize_patch_kernel(w, patch, frame_patch):
    """Đưa patch-embed kernel của 3DINO về đúng kernel (frame_patch,16,16) của ta."""
    if w.ndim == 5:                                   # (dim, in, pd, ph, pw) — 3DINO native 3D
        dim, inc = w.shape[0], w.shape[1]
        if inc != 1:                                  # MRI thường 1 kênh; nếu khác -> gộp
            w = w.mean(dim=1, keepdim=True)
            inc = 1
        w = F.interpolate(w.reshape(dim * inc, 1, *w.shape[2:]).float(),
                          size=patch, mode="trilinear", align_corners=False)
        return w.reshape(dim, inc, *patch)
    if w.ndim == 4:                                   # (dim, 3, 16, 16) — 2D -> inflate như timm
        w = w.mean(dim=1, keepdim=True)
        return w.unsqueeze(2).repeat(1, 1, frame_patch, 1, 1) / frame_patch
    return w


def _interp_pos_any(pos_embed, new_num_patches, n_reg=0):
    """Nội suy pos-embed 3DINO (nguồn 3D cube hoặc 2D square, có/không register) về 10^3 + CLS."""
    cls = pos_embed[:, :1]
    total = pos_embed.shape[1] - 1
    dim = pos_embed.shape[-1]

    def is_cube(n):
        c = round(n ** (1 / 3)); return c ** 3 == n, c
    def is_square(n):
        s = round(n ** 0.5); return s * s == n, s

    # thử: toàn bộ patch là cube; nếu không, bỏ n_reg rồi thử lại
    grid = pos_embed[:, 1:]
    ok, c = is_cube(total)
    if not ok and n_reg:
        ok2, c2 = is_cube(total - n_reg)
        if ok2:
            grid = pos_embed[:, 1 + n_reg:]; ok, c = True, c2
    if ok:
        src = grid.reshape(1, c, c, c, dim).permute(0, 4, 1, 2, 3)
    else:
        oks, s = is_square(grid.shape[1])
        if not oks:
            raise RuntimeError(f"pos_embed 3DINO grid={grid.shape[1]} không phải cube/square — cần xử lý tay.")
        src = grid.reshape(1, s, s, dim).permute(0, 3, 1, 2).unsqueeze(2)
    ns = round(new_num_patches ** (1 / 3))
    out = F.interpolate(src.float(), size=(ns, ns, ns), mode="trilinear", align_corners=False)
    out = out.permute(0, 2, 3, 4, 1).reshape(1, ns ** 3, dim)
    return torch.cat([cls, out], dim=1)


def build_3dino_backbone(path, in_ch=1, patch=(12, 16, 16), num_patches=1000, frame_patch=12, verbose=True):
    """Dựng InflatedViT khớp kiến trúc 3DINO + nạp weights (resize patch/pos, drop register/mask).

    Trả (InflatedViT, cfg_dict{dim,depth}). Nạp strict=False -> in missing/unexpected để soi.
    """
    import os
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Không thấy checkpoint 3DINO: {path}\n"
            "Tải: accept license tại https://huggingface.co/AICONSlab/3DINO-ViT (trình duyệt),\n"
            "tạo token, rồi trên server:\n"
            "  huggingface-cli download AICONSlab/3DINO-ViT --local-dir weights/3dino\n"
            "và trỏ pretrained_path tới file .pth trong weights/3dino/."
        )
    sd = _normalize_blocks(_strip_common_prefix(_unwrap_ckpt(torch.load(path, map_location="cpu"))))
    meta = _meta_from_sd(sd)
    if verbose:
        print(f"[3dino] detected: dim={meta['dim']} depth={meta['depth']} heads={meta['heads']} "
              f"layerscale={meta['has_layerscale']} registers={meta['num_register_tokens']} "
              f"patch_w={meta['patch_weight_shape']} pos_len={meta['pos_embed_len']}")

    model = InflatedViT(dim=meta["dim"], depth=meta["depth"], heads=meta["heads"],
                        mlp_dim=meta["mlp_dim"], in_ch=in_ch, patch=patch,
                        num_patches=num_patches, layerscale=meta["has_layerscale"])

    new = {}
    omitted_source = {}
    for k, v in sd.items():
        if k.startswith((
            "register_tokens", "mask_token", "head", "dino_head", "ibot_head",
            "pre_logits", "fc_norm"
        )):
            omitted_source[k] = "source-only register/mask/classifier tensor"
            continue                                   # bỏ token/head không dùng
        if k == "patch_embed.proj.weight":
            new[k] = _resize_patch_kernel(v, patch, frame_patch)
        elif k == "pos_embed":
            new[k] = _interp_pos_any(v, num_patches, meta["num_register_tokens"])
        else:
            new[k] = v

    missing, unexpected = model.load_state_dict(new, strict=False)
    model.pretrain_load_audit = {
        "source_key_count": len(sd),
        "mapped_source_key_count": len(new),
        "loaded_target_key_count": len(new) - len(unexpected),
        "source_meta": meta,
        "omitted_source_keys": omitted_source,
        "missing_keys": list(missing),
        "unexpected_keys": list(unexpected),
        "backbone_random_fallback": False,
    }
    if verbose:
        print(f"[3dino] loaded {len(new)} keys | missing={len(missing)} unexpected={len(unexpected)}")
        if unexpected:
            print("  unexpected (8 đầu):", unexpected[:8])
        if missing:
            print("  missing   (8 đầu):", missing[:8])
    return model, dict(dim=meta["dim"], depth=meta["depth"])
