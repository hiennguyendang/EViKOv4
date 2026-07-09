"""Engine train/val/eval cho EViKO-Conv (v4). Seed + metric ordinal (acc/QWK/MAE/off-by-one).

Giải mã dự đoán theo head: softmax->argmax; corn->cumprod. Loss theo run_cfg.loss_type.
"""

import os
import random
import numpy as np
import torch
from tqdm import tqdm
from sklearn.metrics import accuracy_score, cohen_kappa_score

from torch.optim.lr_scheduler import OneCycleLR
from .losses import build_criterion
from .heads import corn_label_from_logits


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_predict(run_cfg):
    if run_cfg.head_type == "corn":
        return lambda logits: corn_label_from_logits(logits)
    return lambda logits: torch.argmax(logits, dim=1)


def compute_metrics(preds, labels):
    preds = np.asarray(preds)
    labels = np.asarray(labels)
    acc = accuracy_score(labels, preds)
    qwk = cohen_kappa_score(labels, preds, weights="quadratic") if len(np.unique(labels)) > 1 else 0.0
    mae = float(np.mean(np.abs(preds - labels)))
    off1 = float(np.mean(np.abs(preds - labels) <= 1))
    return {"accuracy": acc, "kappa": qwk, "mae": mae, "off_by_one": off1}


def _run_epoch(model, loader, criterion, predict_fn, device, optimizer=None, scheduler=None, grad_clip=1.0, desc=""):
    train = optimizer is not None
    model.train() if train else model.eval()
    running, all_p, all_y = 0.0, [], []
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for x, y in tqdm(loader, desc=desc, leave=False):
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], grad_clip)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
            running += loss.item() * x.size(0)
            all_p.extend(predict_fn(logits).detach().cpu().numpy())
            all_y.extend(y.detach().cpu().numpy())
    epoch_loss = running / len(loader.dataset)
    return epoch_loss, compute_metrics(all_p, all_y)


def train(model, train_loader, val_loader, run_cfg, device):
    os.makedirs(run_cfg.out_dir, exist_ok=True)
    criterion = build_criterion(run_cfg)
    predict_fn = build_predict(run_cfg)
    trainable = [p for p in model.parameters() if p.requires_grad]
    wd = getattr(run_cfg, "weight_decay", 0.0)
    if wd > 0:
        optimizer = torch.optim.AdamW(trainable, lr=run_cfg.lr, weight_decay=wd)
    else:
        optimizer = torch.optim.Adam(trainable, lr=run_cfg.lr)
    total_steps = len(train_loader) * run_cfg.epochs
    scheduler = OneCycleLR(optimizer, max_lr=run_cfg.max_lr, total_steps=total_steps,
                           pct_start=run_cfg.pct_start, div_factor=10.0, final_div_factor=1000.0,
                           anneal_strategy="cos", three_phase=False)

    best = -1.0
    best_path = os.path.join(run_cfg.out_dir, "best.pt")
    since = 0
    key = run_cfg.early_stop_metric
    for epoch in range(run_cfg.epochs):
        tr_loss, tr_m = _run_epoch(model, train_loader, criterion, predict_fn, device,
                                   optimizer, scheduler, run_cfg.grad_clip, desc=f"E{epoch+1}[train]")
        va_loss, va_m = _run_epoch(model, val_loader, criterion, predict_fn, device,
                                   desc=f"E{epoch+1}[val]")
        print(f"[E{epoch+1}] train loss {tr_loss:.4f} acc {tr_m['accuracy']*100:.2f}% | "
              f"val loss {va_loss:.4f} acc {va_m['accuracy']*100:.2f}% qwk {va_m['kappa']:.4f} "
              f"mae {va_m['mae']:.3f} off1 {va_m['off_by_one']*100:.1f}%")
        cur = va_m[key]
        if cur > best:
            best = cur
            since = 0
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
                        "val_metrics": va_m, "run_cfg": vars(run_cfg)}, best_path)
            print(f"  ✅ new best {key}={best:.4f} -> {best_path}")
        else:
            since += 1
            if since >= run_cfg.patience:
                print(f"  🛑 early stop tại epoch {epoch+1} (best {key}={best:.4f})")
                break
    return best_path


@torch.no_grad()
def evaluate(model, loader, run_cfg, device):
    criterion = build_criterion(run_cfg)
    predict_fn = build_predict(run_cfg)
    loss, m = _run_epoch(model, loader, criterion, predict_fn, device, desc="[test]")
    print(f"[TEST] loss {loss:.4f} | acc {m['accuracy']*100:.2f}% | QWK {m['kappa']:.4f} | "
          f"MAE {m['mae']:.3f} | off-by-one {m['off_by_one']*100:.1f}%")
    return m
