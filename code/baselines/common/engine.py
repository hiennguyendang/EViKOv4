"""Vòng lặp train/val/eval DÙNG CHUNG — trích từ notebook, thêm resume qua last.pt.

GOTCHA giữ nguyên từ codebase: FocalLoss nhận XÁC SUẤT -> luôn Softmax(logits) trước criterion.
"""

import os
import sys
import shutil
import time
import logging
from contextlib import nullcontext
import numpy as np
import torch
from tqdm import tqdm as _tqdm

# Ghi log ra file (không phải terminal) thì TẮT progress bar: mỗi epoch tqdm đẻ ra
# hàng nghìn dòng \r làm log phồng lên hàng MB và nuốt mất dòng kết quả cuối.
# Tiến độ theo epoch đã có đủ trong training_log.txt.
_TQ_OFF = not sys.stderr.isatty()

def tqdm(*a, **kw):
    kw.setdefault('disable', _TQ_OFF)
    return _tqdm(*a, **kw)


def _amp_ctx(amp, device):
    """autocast bfloat16 khi amp=True và đang ở CUDA; ngược lại no-op.

    Dùng bfloat16 (KHÔNG phải float16): dải mũ bằng FP32 nên không cần GradScaler và
    gần như không có rủi ro overflow/underflow. autocast tự ép softmax/loss về FP32,
    nên FocalLoss vẫn nhận xác suất FP32 (tránh log(0) -> NaN).
    """
    use = amp and (str(device) == "cuda" or getattr(device, "type", None) == "cuda")
    return torch.autocast("cuda", dtype=torch.bfloat16) if use else nullcontext()

from .metrics import compute_metrics, compute_comprehensive_metrics
from .checkpoint import (TrainingState, capture_rng_state, save_checkpoint,
                         load_checkpoint, resume_training)
from .early_stopping import should_early_stop


def _task_loss(criterion, logits, labels):
    """Keep legacy focal-on-probabilities, while ordinal CE consumes raw logits."""
    if getattr(criterion, "expects_logits", False):
        return criterion(logits.float(), labels)
    return criterion(torch.softmax(logits.float(), dim=-1), labels)


def _class_probs(criterion, logits):
    """Decode either K-way logits or K-1 ordinal threshold logits."""
    decoder = getattr(criterion, "probs_from_logits", None)
    if decoder is not None:
        return decoder(logits.float())
    return torch.softmax(logits.float(), dim=-1)


def _predictions(criterion, logits, probs=None):
    decoder = getattr(criterion, "preds_from_logits", None)
    if decoder is not None:
        return decoder(logits.float())
    if probs is None:
        probs = _class_probs(criterion, logits)
    return torch.argmax(probs, dim=1)


def _grad_norm(grads):
    """Stable L2 norm for a list of optional gradient tensors."""
    total = 0.0
    for grad in grads:
        if grad is not None:
            total += float(grad.detach().float().square().sum().cpu())
    return total ** 0.5


def _parameter_grad_norm(parameters):
    return _grad_norm([parameter.grad for parameter in parameters])


def _source_grad_norm(loss, parameters):
    parameters = list(parameters)
    if not parameters or not loss.requires_grad:
        return 0.0
    grads = torch.autograd.grad(
        loss, parameters, retain_graph=True, allow_unused=True
    )
    return _grad_norm(grads)


def train_one_epoch(model, loader, criterion, optimizer, scheduler, device,
                    epoch, num_classes, grad_clip=1.0, amp=False,
                    grad_accum_steps=1):
    model.train()
    grad_accum_steps = int(grad_accum_steps)
    if grad_accum_steps < 1:
        raise ValueError("grad_accum_steps must be >= 1")
    if grad_accum_steps > 1 and getattr(model, "use_prompt_ml", False):
        raise ValueError(
            "gradient accumulation is disabled for batch-dependent DA-VPT metric loss"
        )
    if hasattr(model, "reset_semantic_stats"):
        model.reset_semantic_stats()
    running, preds, labels = 0.0, [], []
    dense_scalar_params = list(model.dense_scalar_parameters()) if hasattr(model, "dense_scalar_parameters") else []
    component_sums = {
        "task": 0.0, "ml_patch_raw": 0.0, "ml_cls_raw": 0.0,
        "ml_patch_weighted": 0.0, "ml_cls_weighted": 0.0,
        "viapt_kl_weighted": 0.0,
    }
    num_batches = len(loader)
    if num_batches == 0:
        raise ValueError("training loader is empty")
    nominal_batch_size = int(loader.batch_size or 1)
    dataset_size = len(loader.dataset)
    optimizer.zero_grad(set_to_none=True)
    seen_samples = 0
    pbar = tqdm(loader, desc=f"Epoch {epoch + 1} [TRAIN]", leave=False)
    for i, (batch, y) in enumerate(pbar):
        batch, y = batch.to(device), y.to(device)
        group_start = (i // grad_accum_steps) * grad_accum_steps
        group_end = min(group_start + grad_accum_steps, num_batches)
        group_sample_count = min(group_end * nominal_batch_size, dataset_size) - (
            group_start * nominal_batch_size
        )
        if group_sample_count < 1:
            raise RuntimeError("gradient accumulation window has no samples")
        with _amp_ctx(amp, device):
            logits = model(batch)
            task_loss = _task_loss(criterion, logits, y)
            if getattr(model, "use_prompt_ml", False):
                if not hasattr(model, "ml_loss_components"):
                    raise RuntimeError(
                        "DA-VPT model must implement ml_loss_components(); "
                        "zero-placeholder ML logging is forbidden"
                    )
                ml_components = model.ml_loss_components(y)
                ml_loss = ml_components["total"]
            else:
                ml_loss = task_loss.new_zeros(())
                ml_components = {
                    "patch_raw": ml_loss, "cls_raw": ml_loss,
                    "patch_weighted": ml_loss, "cls_weighted": ml_loss,
                }
            viapt_kl = (
                model.viapt_auxiliary_loss()
                if hasattr(model, "viapt_auxiliary_loss")
                else task_loss.new_zeros(())
            )
        loss = task_loss + ml_loss + viapt_kl
        if hasattr(model, "accumulate_semantic_stats"):
            model.accumulate_semantic_stats(y)
        if not torch.isfinite(loss):
            raise RuntimeError(f"loss không hữu hạn ({loss.item()}) tại epoch {epoch+1} "
                               f"batch {i} — nghi AMP/FocalLoss underflow, dừng sớm.")
        prompt_params = (
            list(model.prompt_parameters())
            if hasattr(model, "prompt_parameters") else []
        )
        adapter_params = (
            list(model.adapter_parameters())
            if hasattr(model, "adapter_parameters") else []
        )
        task_to_prompt = ml_to_prompt = ml_to_adapter = 0.0
        route_task_to_prompt = bool(getattr(model, "task_grad_to_prompt", True))
        scaled_loss = loss * (batch.size(0) / group_sample_count)
        if getattr(model, "use_prompt_ml", False) and not route_task_to_prompt:
            # Gradient surgery: focal updates the ordinary model graph, then
            # only raw-prompt focal gradients are erased before ML backward.
            (task_loss * (batch.size(0) / group_sample_count)).backward(retain_graph=True)
            if i == 0:
                task_to_prompt = _parameter_grad_norm(prompt_params)
                ml_to_adapter = _source_grad_norm(ml_loss, adapter_params)
            for parameter in prompt_params:
                parameter.grad = None
            ((ml_loss + viapt_kl) * (batch.size(0) / group_sample_count)).backward()
            if i == 0:
                ml_to_prompt = _parameter_grad_norm(prompt_params)
        else:
            if i == 0:
                task_to_prompt = _source_grad_norm(task_loss, prompt_params)
                if getattr(model, "use_prompt_ml", False):
                    ml_to_prompt = _source_grad_norm(ml_loss, prompt_params)
                    ml_to_adapter = _source_grad_norm(ml_loss, adapter_params)
            scaled_loss.backward()
        if i == 0 and dense_scalar_params:
            dense_scalar_grad = _parameter_grad_norm(dense_scalar_params)
        optimizer_step = ((i + 1) % grad_accum_steps == 0) or (i + 1 == num_batches)
        if optimizer_step:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()
            if scheduler is not None and not isinstance(
                    scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step()
            optimizer.zero_grad(set_to_none=True)
        running += loss.item() * batch.size(0)
        seen_samples += batch.size(0)
        component_sums["task"] += task_loss.item() * batch.size(0)
        component_sums["ml_patch_raw"] += float(ml_components["patch_raw"].detach()) * batch.size(0)
        component_sums["ml_cls_raw"] += float(ml_components["cls_raw"].detach()) * batch.size(0)
        component_sums["ml_patch_weighted"] += float(ml_components["patch_weighted"].detach()) * batch.size(0)
        component_sums["ml_cls_weighted"] += float(ml_components["cls_weighted"].detach()) * batch.size(0)
        component_sums["viapt_kl_weighted"] += float(viapt_kl.detach()) * batch.size(0)
        if i == 0:
            batch_prefix = (
                "DA-VPT batch0" if getattr(model, "use_prompt_ml", False)
                else "train batch0"
            )
            logging.info(
                "%s E%d | task=%.6f patch_raw=%.6f cls_raw=%.6f viapt_kl=%.6f "
                "patch_weighted=%.6f cls_weighted=%.6f total=%.6f | "
                "grad task->prompt=%.6e ML->prompt=%.6e ML->adapter=%.6e route_task=%s",
                batch_prefix, epoch + 1, float(task_loss.detach()),
                float(ml_components["patch_raw"].detach()),
                float(ml_components["cls_raw"].detach()), float(viapt_kl.detach()),
                float(ml_components["patch_weighted"].detach()),
                float(ml_components["cls_weighted"].detach()), float(loss.detach()),
                task_to_prompt, ml_to_prompt, ml_to_adapter, route_task_to_prompt,
            )
            if dense_scalar_params:
                logging.info("DenseBus scalar batch0 E%d | grad_l2=%.6e", epoch + 1, dense_scalar_grad)
        probs = _class_probs(criterion, logits)
        preds.extend(_predictions(criterion, logits, probs).detach().cpu().numpy())
        labels.extend(y.detach().cpu().numpy())
        pbar.set_postfix({"loss": f"{running / seen_samples:.4f}"})
    if hasattr(model, "refresh_prompt_mapping"):
        model.refresh_prompt_mapping()
    epoch_loss = running / len(loader.dataset)
    components_prefix = (
        "DA-VPT epoch components"
        if getattr(model, "use_prompt_ml", False)
        else "train epoch components"
    )
    logging.info(
        "%s E%d | %s",
        components_prefix, epoch + 1,
        " ".join(
            f"{key}={value / len(loader.dataset):.6f}"
            for key, value in component_sums.items()
        ),
    )
    return epoch_loss, compute_metrics(preds, labels, num_classes)


@torch.no_grad()
def validate(model, loader, criterion, device, epoch, num_classes, amp=False):
    model.eval()
    running, preds, labels = 0.0, [], []
    for batch, y in tqdm(loader, desc=f"Epoch {epoch + 1} [VAL]", leave=False):
        batch, y = batch.to(device), y.to(device)
        with _amp_ctx(amp, device):
            logits = model(batch)
        logits = logits.float()          # về FP32 trước softmax/argmax cho ổn định
        running += _task_loss(criterion, logits, y).item() * batch.size(0)
        probs = _class_probs(criterion, logits)
        preds.extend(_predictions(criterion, logits, probs).cpu().numpy())
        labels.extend(y.cpu().numpy())
    epoch_loss = running / len(loader.dataset)
    return epoch_loss, compute_metrics(preds, labels, num_classes)


def train(model, train_loader, val_loader, criterion, optimizer, scheduler,
          device, cfg, state=None, start_epoch_override=None):
    os.makedirs(cfg.out_dir, exist_ok=True)
    if state is None:
        state = TrainingState()
    key = cfg.early_stop_metric
    full_finetune = bool((cfg.model_kwargs or {}).get("full_finetune", False))
    if full_finetune and key != "accuracy":
        raise RuntimeError("full fine-tuning queue requires validation-Accuracy checkpoint selection")
    nc = cfg.num_classes
    last_path = os.path.join(cfg.out_dir, "last.pt")
    best_path = os.path.join(cfg.out_dir, "best.pt")            # theo early_stop_metric
    best_acc_path = os.path.join(cfg.out_dir, "best_acc.pt")
    best_kappa_path = os.path.join(cfg.out_dir, "best_kappa.pt")
    start_epoch = 0

    if getattr(cfg, "resume", False) and os.path.isfile(last_path):
        model, optimizer, scheduler, start_epoch, st = resume_training(
            model, optimizer, scheduler, last_path, device, loader=train_loader)
        if isinstance(st, dict):
            for k, v in st.items():
                setattr(state, k, v)
    if start_epoch_override is not None:
        if not 0 <= int(start_epoch_override) <= int(cfg.epochs):
            raise ValueError(f"invalid start_epoch_override={start_epoch_override}")
        start_epoch = int(start_epoch_override)

    min_epochs = getattr(cfg, "min_epochs_before_early_stop", 25)
    grad_accum_steps = int(getattr(cfg, "grad_accum_steps", 1))
    optimizer_steps_per_epoch = (len(train_loader) + grad_accum_steps - 1) // grad_accum_steps
    logging.info(f"START TRAIN | epochs={cfg.epochs} patience={cfg.patience} "
                 f"min_epochs_before_early_stop={min_epochs} "
                 f"metric={key} train_bs={cfg.train_bs} "
                 f"grad_accum_steps={grad_accum_steps} "
                 f"optimizer_steps_per_epoch={optimizer_steps_per_epoch} out={cfg.out_dir}")

    for epoch in range(start_epoch, cfg.epochs):
        t0 = time.time()
        amp = getattr(cfg, "amp", False)
        if hasattr(model, "set_viapt_epoch"):
            model.set_viapt_epoch(epoch + 1)
        if hasattr(model, "set_dense_scalar_schedule"):
            schedule = model.set_dense_scalar_schedule(epoch, cfg.epochs)
            if schedule is not None:
                logging.info("DenseBus scalar schedule E%d | %s", epoch + 1, schedule)
        tr_loss, tr_m = train_one_epoch(model, train_loader, criterion, optimizer,
                                        scheduler, device, epoch, nc, cfg.grad_clip, amp,
                                        grad_accum_steps=grad_accum_steps)
        va_loss, va_m = validate(model, val_loader, criterion, device, epoch, nc, amp)

        lr = optimizer.param_groups[0]["lr"]
        state.train_loss_history.append(tr_loss)
        state.train_acc_history.append(tr_m["accuracy"])
        state.val_loss_history.append(va_loss)
        state.val_acc_history.append(va_m["accuracy"])
        state.val_kappa_history.append(va_m["kappa"])
        state.lr_history.append(lr)
        state.current_epoch = epoch
        print(f"[E{epoch + 1}] train loss {tr_loss:.4f} acc {tr_m['accuracy']*100:.2f}% | "
              f"val loss {va_loss:.4f} acc {va_m['accuracy']*100:.2f}% qwk {va_m['kappa']:.4f}")
        logging.info(f"[E{epoch + 1}] train {tr_loss:.4f}/{tr_m['accuracy']:.4f} "
                     f"val {va_loss:.4f}/{va_m['accuracy']:.4f} qwk {va_m['kappa']:.4f} lr {lr:.2e}")

        # ---- LƯU CẢ HAI: best_acc.pt và best_kappa.pt (khớp hành vi eviko_conv) ----
        acc, kap = va_m["accuracy"], va_m["kappa"]
        acc_improved = acc > state.val_acc_max
        kap_improved = kap > state.val_kappa_max
        if acc_improved:
            state.val_acc_max = acc
            save_checkpoint(model, optimizer, scheduler, epoch, tr_loss, va_loss,
                            tr_m, va_m, best_acc_path, state=state,
                            include_optimizer_state=not full_finetune)
            logging.info(f"  new best_acc={acc:.4f} -> best_acc.pt")
        if kap_improved:
            state.val_kappa_max = kap
            if not full_finetune:
                save_checkpoint(model, optimizer, scheduler, epoch, tr_loss, va_loss,
                                tr_m, va_m, best_kappa_path, state=state)
                logging.info(f"  new best_kappa={kap:.4f} -> best_kappa.pt")
            else:
                logging.info(f"  new best validation kappa={kap:.4f} (metric retained; no second checkpoint)")

        # best.pt = bản theo early_stop_metric (giữ tương thích downstream) + điều khiển early stop
        if key == "accuracy":
            key_improved, src = acc_improved, best_acc_path
        elif key == "kappa":
            key_improved, src = kap_improved, best_kappa_path
        else:  # val_loss (state.val_loss=0 lúc đầu -> coi như vô cực)
            best_vl = state.val_loss if state.val_loss > 0 else float("inf")
            key_improved, src = va_loss < best_vl, None
            if key_improved:
                state.val_loss = va_loss
        if key_improved:
            state.best_epoch = epoch
            state.epoch_since_improvement = 0
            if full_finetune:
                # best_acc.pt is the declared validation-selected checkpoint;
                # do not duplicate its multi-GB state in best.pt.
                state.best_model_path = best_acc_path
            elif src and os.path.isfile(src):
                shutil.copyfile(src, best_path)      # copy thay vì serialize lại
                state.best_model_path = best_path
            else:
                save_checkpoint(model, optimizer, scheduler, epoch, tr_loss, va_loss,
                                tr_m, va_m, best_path, state=state)
                state.best_model_path = best_path
        else:
            state.epoch_since_improvement += 1

        # last.pt luôn cập nhật (đủ để resume)
        save_checkpoint(model, optimizer, scheduler, epoch, tr_loss, va_loss,
                        tr_m, va_m, last_path, state=state,
                        rng_state=capture_rng_state(train_loader))

        stop_after = int(getattr(cfg, "stop_after_epoch", 0) or 0)
        if stop_after > 0 and epoch + 1 >= stop_after:
            logging.info(
                f"  protocol checkpoint stop @E{epoch + 1}; scheduler horizon remains {cfg.epochs}"
            )
            break

        if should_early_stop(
            current_epoch=epoch + 1,
            stale_epochs=state.epoch_since_improvement,
            patience=cfg.patience,
            min_epochs_before_early_stop=min_epochs,
        ):
            logging.info(
                f"  early stop @E{epoch + 1} (best {key}; "
                f"stale={state.epoch_since_improvement}, patience={cfg.patience})"
            )
            break
        logging.info(f"  epoch time {time.time() - t0:.1f}s")

    logging.info(f"DONE. best_epoch={state.best_epoch + 1} "
                 f"acc={state.val_acc_max:.4f} kappa={state.val_kappa_max:.4f}")
    return state


@torch.no_grad()
def evaluate_model(model, loader, criterion, device, num_classes,
                   return_predictions=False, amp=False):
    model.eval()
    running, preds, labels, all_probs = 0.0, [], [], []
    for batch, y in tqdm(loader, desc="Evaluating", leave=False):
        batch, y = batch.to(device), y.to(device)
        with _amp_ctx(amp, device):
            logits = model(batch)
        logits = logits.float()
        running += _task_loss(criterion, logits, y).item() * batch.size(0)
        probs = _class_probs(criterion, logits)
        preds.extend(_predictions(criterion, logits, probs).cpu().numpy())
        labels.extend(y.cpu().numpy())
        all_probs.append(probs.cpu().numpy())
    preds = np.array(preds)
    labels = np.array(labels)
    all_probs = np.vstack(all_probs)
    test_loss = running / len(loader.dataset)
    results = compute_comprehensive_metrics(preds, labels, all_probs, test_loss)
    if return_predictions:
        return results, {"predictions": preds, "labels": labels, "probs": all_probs}
    return results


def measure_peak_gpu_memory_one_epoch(model, dataloader, optimizer, loss_fn,
                                      device="cuda", use_amp=True):
    if not torch.cuda.is_available():
        return {"peak_memory_mb": 0.0, "peak_memory_gb": 0.0}
    model.train().to(device)
    scaler = torch.cuda.amp.GradScaler() if use_amp else None
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    for inputs, targets in tqdm(dataloader, desc="[gpu-mem]", leave=False):
        optimizer.zero_grad(set_to_none=True)
        inputs, targets = inputs.to(device), targets.to(device)
        if use_amp:
            with torch.cuda.amp.autocast():
                logits = model(inputs)
                loss = _task_loss(loss_fn, logits, targets)
                if getattr(model, "use_prompt_ml", False):
                    loss = loss + model.ml_loss(targets)
                if hasattr(model, "viapt_auxiliary_loss"):
                    loss = loss + model.viapt_auxiliary_loss()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(inputs)
            loss = _task_loss(loss_fn, logits, targets)
            if getattr(model, "use_prompt_ml", False):
                loss = loss + model.ml_loss(targets)
            if hasattr(model, "viapt_auxiliary_loss"):
                loss = loss + model.viapt_auxiliary_loss()
            loss.backward()
            optimizer.step()
    mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    return {"peak_memory_mb": mb, "peak_memory_gb": mb / 1024}
