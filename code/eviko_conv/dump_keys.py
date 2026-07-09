"""Dump cấu trúc key của checkpoint (chẩn đoán khi remap fail).

    python -m eviko_conv.dump_keys /network-volume/hieupt-data/pretrained/3dino_vit_weights.pth
"""

import sys
import collections
import torch


def unwrap(o):
    if isinstance(o, dict):
        for k in ("model", "state_dict", "teacher", "student", "module"):
            if k in o and isinstance(o[k], dict):
                return unwrap(o[k])
    return o


def main():
    path = sys.argv[1]
    raw = torch.load(path, map_location="cpu")
    print("top-level type:", type(raw))
    if isinstance(raw, dict):
        print("top-level keys:", list(raw.keys())[:12])
    sd = unwrap(raw)
    if not isinstance(sd, dict):
        print("!! sau unwrap không phải dict:", type(sd)); return
    keys = list(sd.keys())
    print(f"\nnum keys: {len(keys)}")

    print("\n--- 40 key đầu (kèm shape) ---")
    for k in keys[:40]:
        try:
            print(f"  {k}  {tuple(sd[k].shape)}")
        except Exception:
            print(f"  {k}")

    print("\n--- prefix 2 cấp đầu (đếm) ---")
    c = collections.Counter(".".join(k.split(".")[:2]) for k in keys)
    for p, n in c.most_common(25):
        print(f"  {n:4d}  {p}")

    print("\n--- key chứa 'block' (15 đầu) ---")
    nb = [k for k in keys if "block" in k.lower()]
    for k in nb[:15]:
        print(" ", k)

    print("\n--- các key gốc (cls/pos/patch/register/norm) ---")
    for k in keys:
        low = k.lower()
        if any(t in low for t in ("cls_token", "pos_embed", "patch_embed", "register", "mask_token")) \
           or k in ("norm.weight", "norm.bias"):
            try:
                print(f"  {k}  {tuple(sd[k].shape)}")
            except Exception:
                print(f"  {k}")


if __name__ == "__main__":
    main()
