"""v4.x / A3 — quantize adapter (pre/post) xuống b-bit (mặc định 1-bit), re-eval (story efficiency).

  python -m eviko_conv.ext.quantize --out_dir OUT/s2_dense_3dino --bits 1 --csv_path CSV --data_root DR

Chỉ quantize trọng số nhánh adapter (KHÔNG đụng backbone frozen / head). 1-bit = sign(w)·mean(|w|).
Claim: adapter hội tụ flat-minima, kháng nhiễu -> 1-bit gần như không mất accuracy (2307.16867).
"""

import argparse
import json
import os
import numpy as np
import torch
import torch.nn as nn
import pandas as pd

from ..run_config import RunConfig
from ..data import build_loaders
from ..engine import compute_metrics, build_predict
from ..viz import _rebuild


def quantize_(module, bits=1):
    """Quantize in-place trọng số Linear/Conv trong module."""
    for m in module.modules():
        if isinstance(m, (nn.Linear, nn.Conv3d, nn.Conv2d)):
            w = m.weight.data
            if bits <= 1:
                m.weight.data = torch.sign(w) * w.abs().mean()
            else:
                qmax = 2 ** (bits - 1) - 1
                scale = w.abs().max().clamp_min(1e-8) / max(qmax, 1)
                m.weight.data = torch.clamp(torch.round(w / scale), -qmax - 1, qmax) * scale
    return module


@torch.no_grad()
def _eval(model, loader, device, predict_fn):
    model.eval()
    preds, labels = [], []
    for x, y in loader:
        logits = model(x.to(device))
        preds.extend(predict_fn(logits).cpu().numpy())
        labels.extend(y.numpy())
    return compute_metrics(np.array(preds), np.array(labels))


def main():
    ap = argparse.ArgumentParser("EViKO adapter quantize")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--bits", type=int, default=1)
    ap.add_argument("--csv_path", default=None)
    ap.add_argument("--data_root", default=None)
    a = ap.parse_args()

    meta = json.load(open(os.path.join(a.out_dir, "meta.json")))
    rc = RunConfig(backbone=meta["backbone"], head_type=meta["head_type"], loss_type=meta["loss_type"],
                   pool=meta["pool"], num_classes=meta["num_classes"], out_dir=a.out_dir)
    rc.pretrained_path = meta.get("pretrained_path")
    rc.use_adapter = meta.get("use_adapter", True)
    if a.csv_path: rc.csv_path = a.csv_path
    if a.data_root: rc.data_root = a.data_root
    rc.validate()
    assert rc.use_adapter, "quantize chỉ có nghĩa khi có adapter (không phải linear-probe)"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = _rebuild(meta, rc)
    ck = torch.load(os.path.join(a.out_dir, "best.pt"), map_location=device)
    model.load_state_dict(ck["model_state_dict"], strict=False)
    model.to(device)
    df = pd.read_csv(rc.csv_path)
    _, _, test_loader, _ = build_loaders(df, rc)
    predict_fn = build_predict(rc)

    m0 = _eval(model, test_loader, device, predict_fn)
    for br in [model.pre, model.post]:
        if br is not None:
            quantize_(br, bits=a.bits)
    m1 = _eval(model, test_loader, device, predict_fn)
    print(f"[quantize {a.bits}-bit] acc {m0['accuracy']*100:.2f} -> {m1['accuracy']*100:.2f}% | "
          f"QWK {m0['kappa']:.4f} -> {m1['kappa']:.4f} | MAE {m0['mae']:.3f} -> {m1['mae']:.3f}")
    json.dump({"bits": a.bits,
               "full": {k: float(v) for k, v in m0.items()},
               "quant": {k: float(v) for k, v in m1.items()}},
              open(os.path.join(a.out_dir, f"quantize_{a.bits}bit.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
