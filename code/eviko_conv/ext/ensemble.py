"""v4.x / M5 — Ensemble nhiều run ở inference (trung bình xác suất), KHÔNG train thêm.

  python -m eviko_conv.ext.ensemble --runs OUT/s3b_scale_learn OUT/s3c_vpt_densebus ... \
         --csv_path CSV --data_root DR --out OUT/ensemble.json

Ý tưởng (PEFT benchmark 2402.02242): adapter khác inductive bias mắc lỗi khác nhau -> ensemble > đơn lẻ.
Chuyển CORN logits -> phân phối lớp qua cumprod để cộng xác suất được với head softmax.
"""

import argparse
import json
import os
import numpy as np
import torch
import pandas as pd

from ..run_config import RunConfig
from ..data import build_loaders
from ..engine import compute_metrics
from ..viz import _rebuild


def _load(out_dir, csv, data_root, device):
    meta = json.load(open(os.path.join(out_dir, "meta.json")))
    rc = RunConfig(backbone=meta["backbone"], head_type=meta["head_type"], loss_type=meta["loss_type"],
                   pool=meta["pool"], num_classes=meta["num_classes"], out_dir=out_dir)
    rc.pretrained_path = meta.get("pretrained_path")
    rc.use_adapter = meta.get("use_adapter", True)
    if csv: rc.csv_path = csv
    if data_root: rc.data_root = data_root
    rc.validate()
    model, _ = _rebuild(meta, rc)
    ck = torch.load(os.path.join(out_dir, "best.pt"), map_location=device)
    model.load_state_dict(ck["model_state_dict"], strict=False)
    model.to(device).eval()
    return model, rc, meta


@torch.no_grad()
def _probs(model, loader, device, head_type):
    ps, ys = [], []
    for x, y in loader:
        logits = model(x.to(device))
        if head_type == "softmax":
            ps.append(torch.softmax(logits, dim=1).cpu().numpy())
        else:  # corn -> phân phối lớp
            s = torch.sigmoid(logits)
            cp = torch.cumprod(s, dim=1)                      # (B, K-1) = P(y>k)
            B, Km1 = logits.shape
            K = Km1 + 1
            pk = torch.zeros(B, K, device=logits.device)
            prev = torch.ones(B, device=logits.device)
            for k in range(K - 1):
                pk[:, k] = (prev - cp[:, k]).clamp_min(0)
                prev = cp[:, k]
            pk[:, K - 1] = prev.clamp_min(0)
            ps.append((pk / pk.sum(1, keepdim=True).clamp_min(1e-8)).cpu().numpy())
        ys.extend(y.numpy())
    return np.concatenate(ps, 0), np.array(ys)


def main():
    ap = argparse.ArgumentParser("EViKO ensemble")
    ap.add_argument("--runs", nargs="+", required=True, help="danh sách out_dir đã train xong")
    ap.add_argument("--csv_path", default=None)
    ap.add_argument("--data_root", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    acc, labels, singles = None, None, {}
    for rd in a.runs:
        if not os.path.isfile(os.path.join(rd, "best.pt")):
            print(f"  [skip] {rd} (chưa có best.pt)"); continue
        model, rc, meta = _load(rd, a.csv_path, a.data_root, device)
        df = pd.read_csv(rc.csv_path)
        _, _, test_loader, _ = build_loaders(df, rc)
        p, y = _probs(model, test_loader, device, meta["head_type"])
        acc = p if acc is None else acc + p
        labels = y
        m = compute_metrics(p.argmax(1), y)
        singles[os.path.basename(rd)] = {k: float(v) for k, v in m.items()}
        print(f"  [{os.path.basename(rd)}] acc {m['accuracy']*100:.2f} qwk {m['kappa']:.4f}")
    assert acc is not None, "không run nào hợp lệ"
    n = len([r for r in a.runs if os.path.isfile(os.path.join(r, 'best.pt'))])
    preds = (acc / n).argmax(1)
    m = compute_metrics(preds, labels)
    print(f"[ENSEMBLE {n} runs] acc {m['accuracy']*100:.2f}% | QWK {m['kappa']:.4f} | "
          f"MAE {m['mae']:.3f} | off1 {m['off_by_one']*100:.1f}%")
    if a.out:
        json.dump({"n": n, "runs": a.runs, "singles": singles,
                   "ensemble": {k: float(v) for k, v in m.items()}}, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
