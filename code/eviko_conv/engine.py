"""Engine train/val/eval cho EViKO-Conv (v4). Seed + metric ordinal (acc/QWK/MAE/off-by-one).

Giải mã dự đoán theo head: softmax->argmax; corn->cumprod. Loss theo run_cfg.loss_type.
"""

import json
import math
import os
import random
import shutil
from contextlib import nullcontext
import numpy as np
import torch
from baselines.common.early_stopping import should_early_stop
from tqdm import tqdm


def _amp_ctx(amp, device):
    """autocast bfloat16 khi amp=True và ở CUDA. Dùng bf16 (không phải fp16) -> dải mũ
    bằng FP32, KHÔNG cần GradScaler. autocast tự ép log_softmax/exp về FP32 nên FocalLoss
    và proxy-anchor loss vẫn tính ở FP32."""
    use = amp and (str(device) == "cuda" or getattr(device, "type", None) == "cuda")
    return torch.autocast("cuda", dtype=torch.bfloat16) if use else nullcontext()
from sklearn.metrics import accuracy_score, cohen_kappa_score, roc_auc_score

from torch.optim.lr_scheduler import OneCycleLR
from .losses import build_criterion
from .heads import corn_class_probs_from_logits, corn_label_from_logits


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


def compute_metrics(preds, labels, probs=None):
    preds = np.asarray(preds)
    labels = np.asarray(labels)
    acc = accuracy_score(labels, preds)
    qwk = cohen_kappa_score(labels, preds, weights="quadratic") if len(np.unique(labels)) > 1 else 0.0
    mae = float(np.mean(np.abs(preds - labels)))
    off1 = float(np.mean(np.abs(preds - labels) <= 1))
    out = {"accuracy": acc, "kappa": qwk, "mae": mae, "off_by_one": off1}
    if probs is not None:
        probs = np.asarray(probs)
        try:
            out["auc_macro"] = float(roc_auc_score(
                labels, probs, labels=np.arange(probs.shape[1]),
                multi_class="ovr", average="macro",
            ))
        except ValueError:
            # A split missing a class has no well-defined all-class macro AUC.
            out["auc_macro"] = None
    return out


def _run_epoch(model, loader, criterion, predict_fn, device, optimizer=None, scheduler=None,
               grad_clip=1.0, desc="", accum=1, amp=False):
    """Một epoch. accum>1 = gradient accumulation (effective_bs = train_bs * accum).

    QUAN TRỌNG: scheduler chỉ step MỖI LẦN optimizer.step() (không phải mỗi micro-batch),
    nên total_steps của OneCycleLR phải tính theo số optimizer-step = ceil(len(loader)/accum).
    Loss chia cho accum để gradient tích luỹ bằng đúng trung bình của batch lớn.
    """
    train = optimizer is not None
    model.train() if train else model.eval()
    running, all_p, all_y, all_probs = 0.0, [], [], []
    ctx = torch.enable_grad() if train else torch.no_grad()
    n_batches = len(loader)
    with ctx:
        if train:
            optimizer.zero_grad(set_to_none=True)
        for i, (x, y) in enumerate(tqdm(loader, desc=desc, leave=False)):
            x = x.to(device)
            y = y.to(device)
            with _amp_ctx(amp, device):
                logits = model(x)
                loss = criterion(logits, y)
                if train and getattr(model, "use_ml", False):
                    loss = loss + model.ml_loss(y)   # DA-VPT metric loss (đã nhân ml_weight)
                if train and getattr(model, "viapt_kl_beta", 0.0) > 0:
                    loss = loss + model.viapt_kl_beta * model.viapt_kl_loss()
            if train and hasattr(model, "accumulate_semantic_stats"):
                model.accumulate_semantic_stats(y)
            if train:
                if not torch.isfinite(loss):
                    raise RuntimeError(f"loss không hữu hạn ({loss.item()}) tại batch {i} "
                                       f"— nghi AMP/loss underflow, dừng sớm.")
                (loss / accum).backward()
                if hasattr(model, "capture_generator_gradients"):
                    model.capture_generator_gradients()
                if (i + 1) % accum == 0 or (i + 1) == n_batches:
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad], grad_clip)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    if scheduler is not None:
                        scheduler.step()
            running += loss.item() * x.size(0)
            all_p.extend(predict_fn(logits.float()).detach().cpu().numpy())
            all_y.extend(y.detach().cpu().numpy())
            logits_fp32 = logits.float()
            probs = (corn_class_probs_from_logits(logits_fp32)
                     if logits_fp32.shape[1] + 1 == getattr(model, "num_classes", -1)
                     else torch.softmax(logits_fp32, dim=1))
            all_probs.extend(probs.detach().cpu().numpy())
    epoch_loss = running / len(loader.dataset)
    return epoch_loss, compute_metrics(all_p, all_y, all_probs)


def optimizer_steps_per_epoch(loader, accum=1):
    """Số lần optimizer.step() trong 1 epoch — dùng để tính total_steps cho OneCycleLR."""
    return math.ceil(len(loader) / max(1, accum))


@torch.no_grad()
def initialize_semantic_mapping(model, loader, device, amp=False):
    """DA-VPT pre-pass: class-mean final CLS → initial semantic mapping."""
    if not getattr(model, "use_ml", False) or not hasattr(model, "reset_semantic_stats"):
        return
    rng = {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "numpy": np.random.get_state(),
        "random": random.getstate(),
    }
    try:
        model.eval()
        model.reset_semantic_stats()
        # Separate sequential, single-process loader keeps the actual shuffled
        # persistent-worker train loader's generator/RNG untouched.
        mapping_loader = torch.utils.data.DataLoader(
            loader.dataset,
            batch_size=loader.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=False,
            collate_fn=loader.collate_fn,
            drop_last=False,
        )
        for x, y in mapping_loader:
            with _amp_ctx(amp, device):
                model(x.to(device))
            model.accumulate_semantic_stats(y.to(device))
        model.refresh_prompt_mapping()
        model.reset_semantic_stats()
    finally:
        torch.set_rng_state(rng["torch"])
        if rng["cuda"] is not None:
            torch.cuda.set_rng_state_all(rng["cuda"])
        np.random.set_state(rng["numpy"])
        random.setstate(rng["random"])


@torch.no_grad()
def fit_viapt_pca(model, loader, run_cfg, device, amp=False):
    """Fit ViaPT PCA from a deterministic, train-only, no-worker view."""
    controller = getattr(model, "viapt_controller", None)
    if controller is None or not controller.needs_pca or controller.pca_ready:
        return
    rng = {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "numpy": np.random.get_state(),
        "random": random.getstate(),
    }
    old_phase = (controller.phase, controller.dynamic_active, controller.memory_active)
    try:
        # PCA must see the generator branch even when E1/E2 starts with a
        # static warm-up.  Layer-0 collection never needs prompt memory.
        controller.dynamic_active = True
        controller.memory_active = False
        states = []
        seen = 0
        max_samples = int(getattr(run_cfg, "viapt_max_pca_samples", 2048))
        fit_loader = torch.utils.data.DataLoader(
            loader.dataset,
            batch_size=loader.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=False,
            collate_fn=loader.collate_fn,
            drop_last=False,
        )
        model.eval()
        for x, _ in fit_loader:
            with _amp_ctx(amp, device):
                state = model.collect_viapt_pca_state(x.to(device))
            if state is not None:
                states.append(state.cpu())
                seen += state.shape[0] * state.shape[1]
            if seen >= max_samples:
                break
        if not states:
            raise RuntimeError("ViaPT PCA requested but no prompt states were collected")
        flat = torch.cat(states, dim=0).reshape(-1, controller.dim)[:max_samples]
        controller.pca.fit(flat)
        torch.save(controller.pca.state_dict(), os.path.join(run_cfg.out_dir, "viapt_pca_state.pt"))
        with open(os.path.join(run_cfg.out_dir, "viapt_pca.json"), "w") as f:
            json.dump({
                "source": "train_only_layer0_post_mhsa_prompt_output",
                "samples": int(flat.shape[0]),
                "dim": controller.dim,
                "prompt_len": controller.prompt_len,
                "instance_prompt_len": controller.instance_prompt_len,
                "components": controller.pca_dim,
                "pca_tail_init": "trunc_normal_std_0.02",
                "explained_variance": [float(x) for x in controller.pca.explained_variance.cpu()],
            }, f, indent=2)
        print(f"[ViaPT PCA] fit train-only samples={flat.shape[0]} m={controller.pca_dim}")
    finally:
        controller.phase, controller.dynamic_active, controller.memory_active = old_phase
        torch.set_rng_state(rng["torch"])
        if rng["cuda"] is not None:
            torch.cuda.set_rng_state_all(rng["cuda"])
        np.random.set_state(rng["numpy"])
        random.setstate(rng["random"])


def train(model, train_loader, val_loader, run_cfg, device):
    os.makedirs(run_cfg.out_dir, exist_ok=True)
    criterion = build_criterion(run_cfg)
    predict_fn = build_predict(run_cfg)
    if hasattr(model, "set_viapt_epoch"):
        model.set_viapt_epoch(1)
    fit_viapt_pca(model, train_loader, run_cfg, device, amp=getattr(run_cfg, "amp", False))
    trainable = [p for p in model.parameters() if p.requires_grad]
    wd = getattr(run_cfg, "weight_decay", 0.0)
    if wd > 0:
        optimizer = torch.optim.AdamW(trainable, lr=run_cfg.lr, weight_decay=wd)
    else:
        optimizer = torch.optim.Adam(trainable, lr=run_cfg.lr)
    accum = max(1, getattr(run_cfg, "grad_accum", 1))
    amp = getattr(run_cfg, "amp", False)
    # total_steps đếm theo OPTIMIZER-step (không phải micro-batch) vì scheduler chỉ step khi optimizer step
    total_steps = optimizer_steps_per_epoch(train_loader, accum) * run_cfg.epochs
    scheduler = OneCycleLR(optimizer, max_lr=run_cfg.max_lr, total_steps=total_steps,
                           pct_start=run_cfg.pct_start, div_factor=10.0, final_div_factor=1000.0,
                           anneal_strategy="cos", three_phase=False)

    best_acc, best_kappa = -1.0, -1.0
    best_path = os.path.join(run_cfg.out_dir, "best.pt")            # = theo early_stop_metric (compat downstream)
    best_acc_path = os.path.join(run_cfg.out_dir, "best_acc.pt")
    best_kappa_path = os.path.join(run_cfg.out_dir, "best_kappa.pt")
    last_path = os.path.join(run_cfg.out_dir, "last.pt")
    since = 0
    key = run_cfg.early_stop_metric
    start_epoch = 0

    # CHỈ lưu tham số TRAIN ĐƯỢC (backbone frozen -> dựng lại từ pretrained) => checkpoint ~10-40MB thay vì ~1.2GB.
    trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}
    def _tr_sd():
        return {k: v for k, v in model.state_dict().items() if k in trainable_names}
    def _ckpt(epoch, va_m):
        return {"epoch": epoch, "model_state_dict": _tr_sd(),
                "viapt_state_dict": model.viapt_state_dict(),
                "val_metrics": va_m, "run_cfg": vars(run_cfg)}

    # ---- RESUME (opt-in): tiếp tục từ last.pt nếu có (chống mất tiến độ khi bị kill) ----
    if getattr(run_cfg, "resume", False) and os.path.isfile(last_path):
        ck = torch.load(last_path, map_location=device)
        model.load_state_dict(ck["model_state_dict"], strict=False)   # trainable-only (hoặc full cũ)
        model.load_viapt_state_dict(ck.get("viapt_state_dict"))
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        scheduler.load_state_dict(ck["scheduler_state_dict"])
        # tương thích ngược: last.pt cũ chỉ có scalar 'best' (theo early_stop_metric)
        best_acc = ck.get("best_acc", ck.get("best", -1.0) if key == "accuracy" else -1.0)
        best_kappa = ck.get("best_kappa", ck.get("best", -1.0) if key == "kappa" else -1.0)
        since = int(ck.get("since", 0))
        start_epoch = int(ck.get("epoch", -1)) + 1
        rng = ck.get("rng")
        if rng is not None:
            try:
                torch.set_rng_state(rng["torch"])
                if rng.get("cuda") is not None and torch.cuda.is_available():
                    torch.cuda.set_rng_state_all(rng["cuda"])
                np.random.set_state(rng["numpy"])
                random.setstate(rng["random"])
            except Exception as e:
                print(f"  ⚠️ RNG không khôi phục được ({e}); train tiếp (không bit-exact).")
        print(f"  ↩️  RESUME từ {last_path}: tiếp epoch {start_epoch+1}/{run_cfg.epochs} "
              f"(best_acc={best_acc:.4f} best_kappa={best_kappa:.4f}, since={since})")

    # Run after optional checkpoint restore so resumed prompts/adapters produce
    # the semantic class representations used by the next ML epoch.
    initialize_semantic_mapping(model, train_loader, device, amp=amp)

    for epoch in range(start_epoch, run_cfg.epochs):
        if hasattr(model, "set_viapt_epoch"):
            model.set_viapt_epoch(epoch + 1)
        if hasattr(model, "reset_semantic_stats"):
            model.reset_semantic_stats()
        if hasattr(model, "reset_generator_stats"):
            model.reset_generator_stats()
        tr_loss, tr_m = _run_epoch(model, train_loader, criterion, predict_fn, device,
                                   optimizer, scheduler, run_cfg.grad_clip,
                                   desc=f"E{epoch+1}[train]", accum=accum, amp=amp)
        if hasattr(model, "generator_diagnostics"):
            generator_diag = model.generator_diagnostics()
            if generator_diag is not None:
                generator_diag["epoch"] = epoch + 1
                generator_diag["split"] = "train"
                with open(os.path.join(run_cfg.out_dir, "generator_diagnostics.jsonl"), "a") as f:
                    f.write(json.dumps(generator_diag, sort_keys=True) + "\n")
                print("[generator diagnostics] " + json.dumps(generator_diag, sort_keys=True))
        if hasattr(model, "refresh_prompt_mapping"):
            model.refresh_prompt_mapping()
        va_loss, va_m = _run_epoch(model, val_loader, criterion, predict_fn, device,
                                   desc=f"E{epoch+1}[val]", amp=amp)
        print(f"[E{epoch+1}] train loss {tr_loss:.4f} acc {tr_m['accuracy']*100:.2f}% | "
              f"val loss {va_loss:.4f} acc {va_m['accuracy']*100:.2f}% qwk {va_m['kappa']:.4f} "
              f"mae {va_m['mae']:.3f} off1 {va_m['off_by_one']*100:.1f}%")
        acc, kap = va_m["accuracy"], va_m["kappa"]
        acc_improved, kap_improved = acc > best_acc, kap > best_kappa
        if acc_improved:
            best_acc = acc
            torch.save(_ckpt(epoch, va_m), best_acc_path)
            print(f"  ✅ new best_acc={best_acc*100:.2f}% -> best_acc.pt")
        if kap_improved:
            best_kappa = kap
            torch.save(_ckpt(epoch, va_m), best_kappa_path)
            print(f"  ✅ new best_kappa={best_kappa:.4f} -> best_kappa.pt")
        # best.pt = checkpoint theo early_stop_metric (giữ compat train/viz); copy để khỏi serialize lại
        key_improved = acc_improved if key == "accuracy" else kap_improved
        if key_improved:
            since = 0
            shutil.copyfile(best_acc_path if key == "accuracy" else best_kappa_path, best_path)
        else:
            since += 1
        # ---- luôn lưu last.pt (đủ để resume) — atomic qua file tạm rồi rename ----
        torch.save({"epoch": epoch, "model_state_dict": _tr_sd(),
                    "viapt_state_dict": model.viapt_state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "best_acc": best_acc, "best_kappa": best_kappa, "since": since,
                    "val_metrics": va_m, "run_cfg": vars(run_cfg),
                    "rng": {"torch": torch.get_rng_state(),
                            "cuda": (torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None),
                            "numpy": np.random.get_state(), "random": random.getstate()}},
                   last_path + ".tmp")
        os.replace(last_path + ".tmp", last_path)
        stop_after = int(getattr(run_cfg, "stop_after_epoch", 0) or 0)
        if stop_after > 0 and epoch + 1 >= stop_after:
            print(f"  ⏹ protocol checkpoint stop tại E{epoch+1}; "
                  f"OneCycle horizon vẫn là {run_cfg.epochs} epoch")
            break
        if should_early_stop(
            current_epoch=epoch + 1,
            stale_epochs=since,
            patience=run_cfg.patience,
            min_epochs_before_early_stop=run_cfg.min_epochs_before_early_stop,
        ):
            bk = best_acc if key == "accuracy" else best_kappa
            print(
                f"  🛑 early stop tại epoch {epoch+1} (best {key}={bk:.4f}; "
                f"stale={since}, patience={run_cfg.patience})"
            )
            break
    return best_path


@torch.no_grad()
def evaluate(model, loader, run_cfg, device):
    criterion = build_criterion(run_cfg)
    predict_fn = build_predict(run_cfg)
    loss, m = _run_epoch(model, loader, criterion, predict_fn, device, desc="[test]",
                         amp=getattr(run_cfg, "amp", False))
    print(f"[TEST] loss {loss:.4f} | acc {m['accuracy']*100:.2f}% | QWK {m['kappa']:.4f} | "
          f"MAE {m['mae']:.3f} | off-by-one {m['off_by_one']*100:.1f}%")
    return m
