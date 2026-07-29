"""EViKO v4.x — nâng cấp adapter (Tier-2/3 + VPT). Tất cả OPT-IN, mặc định TẮT.

Không đụng lõi dense (`config`/`adapters`/`dense` + 7 test). Mỗi module = 1 "version":
  v4.1 arc.py       — ARC: chia sẻ down/up + hệ số per-layer (M1)
  v4.2 lora.py      — LoRA trên Q/V của MHSA frozen, hybrid với conv-bypass (M4)
  v4.3 triplane.py  — nhánh global tri-plane trực giao song song conv 3D (A1)
  v4.4 freqconv.py  — Multi-Frequency Gated Conv (3D DCT gating) (A2)
  v4.5 vpt.py       — Context-Aware Visual Prompting (theo EVIKO_V4_VPT_DESIGN.md)
  + adapters_ext.py — adapter bọc thêm nhánh conv_extra (triplane/freqgate)
  + branches.py     — chọn branch class (dense | ext | arc)
"""
