"""Smoke-test 3DINO — KHÔNG cần data, chỉ cần file weights. Nghiệm thu loader trước khi train.

    cd code && python -m eviko_conv.smoke_3dino --pretrained_path weights/3dino/3dino_vit_weights.pth

Làm: (1) soi kiến trúc checkpoint -> (2) dựng model khớp dim/depth -> (3) identity-at-init ->
(4) forward 1 batch ngẫu nhiên (120,160,160) -> in shape logits. Không đụng CSV/.npz.
"""

import argparse
import torch

from .run_config import RunConfig
from .factory import build_eviko_model
from .model import assert_identity_at_init


def main():
    ap = argparse.ArgumentParser("smoke-test 3DINO integration")
    ap.add_argument("--pretrained_path", required=True, help="đường dẫn 3dino_vit_weights.pth")
    ap.add_argument("--head", default="softmax", choices=["softmax", "corn"])
    ap.add_argument("--dp", type=int, default=16)
    ap.add_argument("--cpu", action="store_true", help="ép chạy CPU")
    args = ap.parse_args()

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    run_cfg = RunConfig(backbone="vit_3dino", head_type=args.head,
                        loss_type=("corn" if args.head == "corn" else "focal"),
                        pretrained_path=args.pretrained_path).validate()

    print("=== [1] build (soi checkpoint + nạp weights) ===")
    model, adapter_cfg = build_eviko_model(run_cfg, dp=args.dp)
    model = model.to(device).eval()
    tr, tot = model.count_trainable()
    print(f"adapter dim={adapter_cfg.dim} depth={adapter_cfg.depth} dp={adapter_cfg.dp}")
    print(f"trainable {tr:,} / total {tot:,} ({100*tr/tot:.2f}%)")

    print("=== [2] identity-at-init ===")
    sample = torch.randn(1, 1, 120, 160, 160, device=device)
    assert_identity_at_init(model, sample)

    print("=== [3] forward 1 batch ngẫu nhiên ===")
    with torch.no_grad():
        out = model(torch.randn(2, 1, 120, 160, 160, device=device))
    print(f"logits shape = {tuple(out.shape)}  (kỳ vọng (2, {run_cfg.num_classes if args.head=='softmax' else run_cfg.num_classes-1}))")
    print("=== SMOKE 3DINO PASS ===")


if __name__ == "__main__":
    main()
