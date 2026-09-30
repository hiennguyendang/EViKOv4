"""Glue chạy 1 baseline: build model -> train -> eval đầy đủ -> ghi test_metrics.json.

Mỗi folder model chỉ cần:  run(build_model, cfg, model_name)
Trong đó build_model(cfg) -> nn.Module (đã set requires_grad đúng).
"""

import os
import json
import hashlib
import logging
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from contextlib import nullcontext
from torch.optim.lr_scheduler import OneCycleLR
from focal_loss.focal_loss import FocalLoss

from .data import seed_everything, build_dataloaders
from .checkpoint import (TrainingState, count_trainable_params,
                         load_checkpoint, save_trainable_parameters)
from .engine import train, evaluate_model, measure_peak_gpu_memory_one_epoch
from .viz import run_full_evaluation, plot_training_curves
from .ordinal import CoralLoss, CornLoss
from dense_weight_artifact import capture_dense_weight_scalars, write_dense_weight_scalars


class OrdinalCELoss(nn.Module):
    """CE + expected squared KL-grade distance, identical to EViKO-v4 E3."""

    expects_logits = True

    def forward(self, logits, targets):
        probs = F.softmax(logits, dim=1)
        grades = torch.arange(logits.shape[1], device=logits.device, dtype=probs.dtype)
        distance = grades.unsqueeze(0) - targets.unsqueeze(1).to(probs.dtype)
        return F.cross_entropy(logits, targets) + (probs * distance.square()).sum(dim=1).mean()


class FocalOrdinalLoss(nn.Module):
    """Keep focal task emphasis and add a controllable ordinal penalty."""

    expects_logits = True

    def __init__(self, gamma=1.2, ordinal_weight=0.1):
        super().__init__()
        self.focal = FocalLoss(gamma=gamma)
        self.ordinal_weight = float(ordinal_weight)

    def forward(self, logits, targets):
        probs = F.softmax(logits.float(), dim=1)
        focal = self.focal(probs, targets)
        grades = torch.arange(logits.shape[1], device=logits.device, dtype=probs.dtype)
        distance = grades.unsqueeze(0) - targets.unsqueeze(1).to(probs.dtype)
        penalty = (probs * distance.square()).sum(dim=1).mean()
        return focal + self.ordinal_weight * penalty


def _semantic_cache_path(model, cfg):
    cache_dir = os.environ.get("DAVPT_SEMANTIC_CACHE_DIR", "")
    if not cache_dir:
        return None, None
    payload = {
        "schema": 1,
        "model": type(model).__name__,
        "source_sha256": os.environ.get("SOURCE_SHA256", ""),
        "csv_sha256": os.environ.get("CSV_SHA256", ""),
        "pretrained_sha256": os.environ.get("DINO_SHA256", ""),
        "seed": int(cfg.seed),
        "num_classes": int(cfg.num_classes),
        "dim": int(getattr(model, "dim", 0)),
        "depth": int(getattr(model, "depth", 0)),
        "window": int(getattr(model, "window", 0)),
        "dense_mix": str(getattr(model, "dense_mix", "")),
        # Prompt/head construction consumes RNG before the frozen pre-pass.
        # A cache may therefore only cross runs with identical forward setup.
        "prompt_mode": str(getattr(model, "prompt_mode", "")),
        "num_prompts": int(getattr(model, "num_prompts", 0)),
        "guided_prompts": int(getattr(model, "guided_prompts", 0)),
        "prompt_head_mode": str(getattr(model, "prompt_head_mode", "")),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    key = hashlib.sha256(encoded).hexdigest()
    os.makedirs(cache_dir, exist_ok=True)
    return os.path.join(cache_dir, f"semantic_init_{key}.pt"), payload


@torch.no_grad()
def _apply_semantic_representations(model, representations):
    """Feed cached CxD class representations through the model's mapper."""
    if not all(hasattr(model, name) for name in (
        "_semantic_sum", "_semantic_count", "refresh_prompt_mapping"
    )):
        raise RuntimeError("model lacks semantic mapping buffers required for cache")
    model.reset_semantic_stats()
    model._semantic_sum.copy_(representations.to(model._semantic_sum))
    model._semantic_count.fill_(1)
    model.refresh_prompt_mapping()
    model.reset_semantic_stats()


@torch.no_grad()
def _initialize_semantic_mapping(model, loader, device, amp, cfg):
    """DA-VPT pre-pass: form class representations from ground-truth-grouped CLS tokens."""
    if not getattr(model, "use_prompt_ml", False):
        return
    prepass_mode = os.environ.get("DAVPT_SEMANTIC_PREPASS_MODE", "auto")
    if prepass_mode not in {"auto", "force"}:
        raise ValueError(
            "DAVPT_SEMANTIC_PREPASS_MODE must be auto|force, got "
            f"{prepass_mode!r}"
        )
    guided = int(getattr(model, "guided_prompts", 0))
    classes = int(getattr(model, "num_classes", cfg.num_classes))
    if guided == classes and prepass_mode != "force":
        # M=C has the exact fixed solution one prompt per class. The model
        # constructs that identity mask before training, so a 5,698-volume
        # forward pass cannot change the loss or mapping.
        logging.info(
            "DA-VPT semantic pre-pass SKIP: guided_prompts=num_classes=%d "
            "uses the fixed one-grade-per-prompt mapping", classes
        )
        return

    cache_path, cache_payload = _semantic_cache_path(model, cfg)
    if cache_path and os.path.isfile(cache_path):
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        if cached.get("key") != cache_payload:
            raise RuntimeError(f"semantic cache metadata mismatch: {cache_path}")
        representations = cached.get("class_representations")
        expected_shape = (classes, int(getattr(model, "dim", 0)))
        if not isinstance(representations, torch.Tensor) or tuple(representations.shape) != expected_shape:
            raise RuntimeError(f"invalid semantic cache tensor: {cache_path}")
        _apply_semantic_representations(model, representations)
        logging.info("DA-VPT semantic mapping loaded from cache %s", cache_path)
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
        # Do not iterate the real shuffled/persistent-worker train loader: that
        # would advance its private generator and worker augmentation RNG,
        # confounding raw-VPT vs DA-VPT despite the same global seed.
        mapping_generator = torch.Generator()
        mapping_generator.manual_seed(int(cfg.seed))
        mapping_workers = int(os.environ.get("DAVPT_MAPPING_WORKERS", loader.num_workers))
        mapping_loader = torch.utils.data.DataLoader(
            loader.dataset,
            batch_size=loader.batch_size,
            shuffle=False,
            num_workers=mapping_workers,
            pin_memory=True,
            collate_fn=loader.collate_fn,
            drop_last=False,
            worker_init_fn=loader.worker_init_fn,
            generator=mapping_generator,
        )
        for batch, labels in mapping_loader:
            batch, labels = batch.to(device), labels.to(device)
            ctx = (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if amp and device == "cuda"
                else nullcontext()
            )
            with ctx:
                model(batch)
            model.accumulate_semantic_stats(labels)
        representations = (
            model._semantic_sum / model._semantic_count.unsqueeze(1)
        ).detach().cpu()
        model.refresh_prompt_mapping()
        model.reset_semantic_stats()
        if cache_path:
            tmp = f"{cache_path}.tmp.{os.getpid()}"
            torch.save(
                {"key": cache_payload, "class_representations": representations}, tmp
            )
            os.replace(tmp, cache_path)
            logging.info("DA-VPT semantic mapping cache saved to %s", cache_path)
    finally:
        torch.set_rng_state(rng["torch"])
        if rng["cuda"] is not None:
            torch.cuda.set_rng_state_all(rng["cuda"])
        np.random.set_state(rng["numpy"])
        random.setstate(rng["random"])
    logging.info(
        "DA-VPT semantic class→prompt mapping initialized from a frozen pre-pass "
        "(workers=%d)", mapping_workers
    )


@torch.no_grad()
def _fit_generator_train_only_pca(model, loader, device, amp, cfg):
    """Fit the image-prompt PCA using only the model's training dataset."""
    pca = getattr(model, "generator_pca", None)
    collect = getattr(model, "collect_first_layer_prompt_output", None)
    if pca is None or collect is None or bool(pca.fitted):
        return

    max_samples = int(cfg.model_kwargs.get("generator_pca_max_samples", 2048))
    if max_samples <= int(pca.components):
        raise ValueError("generator PCA sample cap must exceed its component count")
    rng = {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "numpy": np.random.get_state(),
        "random": random.getstate(),
    }
    was_training = model.training
    try:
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
        states = []
        seen = 0
        for batch, _ in fit_loader:
            ctx = (torch.autocast("cuda", dtype=torch.bfloat16)
                   if bool(amp) and str(device) == "cuda" else nullcontext())
            with ctx:
                state = collect(batch.to(device))
            expected = (int(model.num_prompts), int(model.dim))
            if state.ndim != 3 or tuple(state.shape[1:]) != expected:
                raise RuntimeError(
                    f"generator PCA collector returned {tuple(state.shape)}, "
                    f"expected [B,{expected[0]},{expected[1]}]"
                )
            states.append(state.detach().float().cpu())
            seen += state.shape[0] * state.shape[1]
            if seen >= max_samples:
                break

        if not states:
            raise RuntimeError("generator PCA found no samples in the training split")
        flat = torch.cat(states, dim=0).reshape(-1, int(model.dim))[:max_samples]
        if flat.shape[0] <= int(pca.components):
            raise RuntimeError(
                f"generator PCA needs >{pca.components} train prompt vectors; "
                f"found {flat.shape[0]}"
            )
        pca.fit(flat)
        if not bool(pca.fitted) or not torch.isfinite(pca.basis).all():
            raise RuntimeError("generator PCA fit produced invalid state")

        artifact = os.path.join(cfg.out_dir, "generator_pca_state.pt")
        tmp = f"{artifact}.tmp.{os.getpid()}"
        torch.save({k: v.detach().cpu() for k, v in pca.state_dict().items()}, tmp)
        os.replace(tmp, artifact)
        with open(artifact, "rb") as handle:
            digest = hashlib.sha256(handle.read()).hexdigest()
        info = {
            "source": "train_only_layer0_post_mhsa_prompt_output",
            "split": "train",
            "samples": int(flat.shape[0]),
            "dim": int(model.dim),
            "prompt_count": int(model.num_prompts),
            "components": int(pca.components),
            "rank": int(getattr(model, "generator_rank", 0)),
            "paired_conditioning": "B_m_to_I_m_lite_gru_no_replace",
            "seed_initialization": "five_trunc_normal_learnable_queries",
            "max_samples": max_samples,
            "artifact": os.path.basename(artifact),
            "artifact_sha256": digest,
            "explained_variance": [
                float(value) for value in pca.explained_variance.detach().cpu()
            ],
        }
        model.generator_pca_info = info
        with open(os.path.join(cfg.out_dir, "generator_pca.json"), "w") as handle:
            json.dump(info, handle, indent=2)
            handle.write("\n")
        logging.info(
            "Generator train-only PCA fitted: samples=%d m=%d artifact=%s",
            flat.shape[0], pca.components, artifact,
        )
        print(f"[Generator PCA] train-only samples={flat.shape[0]} m={pca.components}")
    finally:
        model.train(was_training)
        torch.set_rng_state(rng["torch"])
        if rng["cuda"] is not None:
            torch.cuda.set_rng_state_all(rng["cuda"])
        np.random.set_state(rng["numpy"])
        random.setstate(rng["random"])


@torch.no_grad()
def _fit_viapt_train_only_pca(model, loader, device, amp, cfg):
    """Fit ViaPT C3 PCA on a deterministic, train-only view of layer-0 prompts."""
    controller = getattr(model, "viapt_controller", None)
    collect = getattr(model, "collect_first_layer_prompt_output", None)
    if controller is None or not controller.needs_pca or controller.pca_ready:
        return
    if collect is None:
        raise RuntimeError("ViaPT model must provide collect_first_layer_prompt_output")

    pca = controller.pca
    max_samples = int(cfg.model_kwargs.get("viapt_pca_max_samples", 2048))
    if max_samples <= int(pca.components):
        raise ValueError("ViaPT PCA sample cap must exceed its component count")
    rng = {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "numpy": np.random.get_state(),
        "random": random.getstate(),
    }
    was_training = model.training
    try:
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
        states = []
        seen = 0
        for batch, _ in fit_loader:
            ctx = (torch.autocast("cuda", dtype=torch.bfloat16)
                   if bool(amp) and str(device) == "cuda" else nullcontext())
            with ctx:
                state = collect(batch.to(device))
            expected = (int(model.num_prompts), int(model.dim))
            if state.ndim != 3 or tuple(state.shape[1:]) != expected:
                raise RuntimeError(
                    f"ViaPT PCA collector returned {tuple(state.shape)}, "
                    f"expected [B,{expected[0]},{expected[1]}]"
                )
            states.append(state.detach().float().cpu())
            seen += state.shape[0] * state.shape[1]
            if seen >= max_samples:
                break
        if not states:
            raise RuntimeError("ViaPT PCA found no train prompt states")
        flat = torch.cat(states, dim=0).reshape(-1, int(model.dim))[:max_samples]
        if flat.shape[0] <= int(pca.components):
            raise RuntimeError(
                f"ViaPT PCA needs >{pca.components} train prompt vectors; found {flat.shape[0]}"
            )
        pca.fit(flat)
        if not bool(pca.fitted) or not torch.isfinite(pca.basis).all():
            raise RuntimeError("ViaPT PCA fit produced invalid state")

        artifact = os.path.join(cfg.out_dir, "viapt_pca_state.pt")
        tmp = f"{artifact}.tmp.{os.getpid()}"
        torch.save({k: v.detach().cpu() for k, v in pca.state_dict().items()}, tmp)
        os.replace(tmp, artifact)
        with open(artifact, "rb") as handle:
            digest = hashlib.sha256(handle.read()).hexdigest()
        info = {
            "mode": "c3",
            "source": "train_only_layer0_post_mhsa_prompt_output",
            "split": "train",
            "samples": int(flat.shape[0]),
            "dim": int(model.dim),
            "prompt_count": int(model.num_prompts),
            "instance_prompt_count": int(controller.instance_prompt_len),
            "static_domain_prompt_count": int(controller.domain_prompt_len),
            "components": int(pca.components),
            "max_samples": max_samples,
            "sample_mode": controller.sample_mode,
            "artifact": os.path.basename(artifact),
            "artifact_sha256": digest,
            "explained_variance": [
                float(value) for value in pca.explained_variance.detach().cpu()
            ],
        }
        model.viapt_pca_info = info
        with open(os.path.join(cfg.out_dir, "viapt_pca.json"), "w") as handle:
            json.dump(info, handle, indent=2)
            handle.write("\n")
        logging.info(
            "ViaPT train-only PCA fitted: samples=%d m=%d artifact=%s",
            flat.shape[0], pca.components, artifact,
        )
        print(f"[ViaPT PCA] train-only samples={flat.shape[0]} m={pca.components}")
    finally:
        model.train(was_training)
        torch.set_rng_state(rng["torch"])
        if rng["cuda"] is not None:
            torch.cuda.set_rng_state_all(rng["cuda"])
        np.random.set_state(rng["numpy"])
        random.setstate(rng["random"])


def _setup_logging(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    logging.basicConfig(
        filename=os.path.join(out_dir, "training_log.txt"),
        level=logging.INFO, format="%(asctime)s - %(message)s", force=True)
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    logging.getLogger("").addHandler(console)


def build_optimizer_scheduler(model, cfg, steps_per_epoch):
    scalar_params = list(model.dense_scalar_parameters()) if hasattr(model, "dense_scalar_parameters") else []
    scalar_ids = {id(p) for p in scalar_params}
    regular_params = [p for p in model.parameters() if p.requires_grad and id(p) not in scalar_ids]
    params = regular_params
    scalar_mult = float(getattr(model, "dense_scalar_lr_mult", 1.0))
    if scalar_params:
        params = [{"params": regular_params, "lr": cfg.lr},
                  {"params": scalar_params, "lr": cfg.lr * scalar_mult}]
    if cfg.weight_decay > 0:
        optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    else:
        optimizer = torch.optim.Adam(params, lr=cfg.lr)
    max_lr = [cfg.max_lr, cfg.max_lr * scalar_mult] if scalar_params else cfg.max_lr
    scheduler = OneCycleLR(
        optimizer, max_lr=max_lr, total_steps=steps_per_epoch * cfg.epochs,
        pct_start=cfg.pct_start, div_factor=10.0, final_div_factor=1000.0,
        anneal_strategy="cos", three_phase=False)
    return optimizer, scheduler


def run(build_model, cfg, model_name, measure_mem=False):
    """Chạy full pipeline cho 1 baseline. Idempotent: nếu đã có test_metrics.json -> skip."""
    done_flag = os.path.join(cfg.out_dir, "test_evaluation", "test_metrics.json")
    if os.path.isfile(done_flag) and not cfg.resume:
        print(f"[SKIP] {model_name}: đã có {done_flag}")
        return

    _setup_logging(cfg.out_dir)
    seed_everything(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logging.info(f"===== {model_name} | device={device} | mode={cfg.mode} "
                 f"num_classes={cfg.num_classes} | kwargs={cfg.model_kwargs} =====")

    train_loader, val_loader, test_loader = build_dataloaders(cfg)
    model = build_model(cfg).to(device)
    if getattr(cfg, "init_checkpoint", ""):
        init_ckpt = torch.load(cfg.init_checkpoint, map_location="cpu", weights_only=False)
        init_state = init_ckpt.get("model_state_dict", init_ckpt)
        missing, unexpected = model.load_state_dict(init_state, strict=False)
        logging.info(
            f"stage-2 init={cfg.init_checkpoint} missing={len(missing)} unexpected={len(unexpected)}"
        )
    if getattr(cfg, "freeze_adapters_for_prompt", False):
        if not getattr(cfg, "init_checkpoint", ""):
            raise ValueError("--freeze_adapters_for_prompt requires --init_checkpoint")
        if not hasattr(model, "freeze_adapters_for_prompt_training"):
            raise ValueError(f"{model_name} does not implement prompt-only stage-2 freezing")
        model.freeze_adapters_for_prompt_training()
    n_tr = count_trainable_params(model)
    logging.info(f"trainable params: {n_tr:,}")
    print(f"[{model_name}] trainable params: {n_tr:,}")

    loss_type = getattr(cfg, "loss_type", "focal")
    if loss_type == "ordinal_ce":
        criterion = OrdinalCELoss()
    elif loss_type == "ce":
        criterion = nn.CrossEntropyLoss()
        criterion.expects_logits = True
    elif loss_type == "focal_ordinal":
        criterion = FocalOrdinalLoss(
            gamma=cfg.focal_gamma,
            ordinal_weight=getattr(cfg, "ordinal_weight", 0.1),
        )
    elif loss_type == "coral":
        criterion = CoralLoss(cfg.num_classes)
    elif loss_type == "corn":
        criterion = CornLoss(cfg.num_classes)
    else:
        criterion = FocalLoss(gamma=cfg.focal_gamma)
    _fit_viapt_train_only_pca(model, train_loader, device, cfg.amp, cfg)
    _fit_generator_train_only_pca(model, train_loader, device, cfg.amp, cfg)
    _initialize_semantic_mapping(model, train_loader, device, cfg.amp, cfg)
    optimizer, scheduler = build_optimizer_scheduler(model, cfg, len(train_loader))

    if measure_mem and device == "cuda":
        try:
            stats = measure_peak_gpu_memory_one_epoch(model, train_loader, optimizer,
                                                       criterion, device, use_amp=True)
            logging.info(f"peak GPU mem/epoch: {stats['peak_memory_gb']:.2f} GB")
            # đo xong reset lại optimizer/model để không nhiễm gradient của lần đo
            optimizer, scheduler = build_optimizer_scheduler(model, cfg, len(train_loader))
        except Exception as e:
            logging.warning(f"đo GPU mem lỗi (bỏ qua): {e}")

    state = train(model, train_loader, val_loader, criterion, optimizer, scheduler,
                  device, cfg, TrainingState())
    dense_weight_snapshots = {"last_train_state": capture_dense_weight_scalars(model)}

    # peak VRAM thực tế của vòng train (nvidia-smi bị chặn quyền dưới MIG nên đo bằng torch)
    peak = {}
    if device == "cuda":
        peak = {"alloc_gb": torch.cuda.max_memory_allocated() / 1024 ** 3,
                "reserved_gb": torch.cuda.max_memory_reserved() / 1024 ** 3}
        msg = (f"peak VRAM: allocated {peak['alloc_gb']:.2f} GB | "
               f"reserved {peak['reserved_gb']:.2f} GB (train_bs={cfg.train_bs})")
        logging.info(msg)
        print(f"[{model_name}] {msg}")

    # lưu bảng tham số train-only (nhẹ) + đường cong
    try:
        size_mb = save_trainable_parameters(model, os.path.join(cfg.out_dir, "trainable_only.pth"))
        plot_training_curves(state, os.path.join(cfg.out_dir, "training_curves.png"))
    except Exception as e:
        logging.warning(f"lưu phụ lỗi: {e}")
        size_mb = None

    # ---- EVAL trên test: đánh giá CẢ best_acc.pt VÀ best_kappa.pt ----
    eval_dir = os.path.join(cfg.out_dir, "test_evaluation")

    def _eval_ckpt(path, full, snapshot_name):
        if not os.path.isfile(path):
            return None
        load_checkpoint(model, path, device, strict=True, verbose=False)
        model.to(device)
        dense_weight_snapshots[snapshot_name] = capture_dense_weight_scalars(model)
        if full:
            r, _ = run_full_evaluation(model, test_loader, criterion, device, cfg.num_classes,
                                       save_dir=eval_dir, model_name=model_name, amp=cfg.amp)
            return r
        return evaluate_model(model, test_loader, criterion, device, cfg.num_classes, amp=cfg.amp)

    # bản chính = best_acc (early_stop_metric mặc định là accuracy) -> sinh đủ plot/csv
    results = _eval_ckpt(os.path.join(cfg.out_dir, "best_acc.pt"), full=True, snapshot_name="best_acc")
    res_kappa = _eval_ckpt(os.path.join(cfg.out_dir, "best_kappa.pt"), full=False, snapshot_name="best_kappa")
    if results is None:   # fallback nếu vì lý do gì đó chưa có best_acc.pt
        results = _eval_ckpt(os.path.join(cfg.out_dir, "best.pt"), full=True, snapshot_name="best")

    write_dense_weight_scalars(
        os.path.join(cfg.out_dir, "dense_weight_scalars.json"), dense_weight_snapshots
    )

    # gộp cả hai vào test_metrics.json (cùng định dạng eviko_conv để dễ so bảng)
    _K = ("accuracy", "kappa", "mae", "rmse", "off_by_one_accuracy", "f1_macro", "auc_macro")
    tm_path = os.path.join(eval_dir, "test_metrics.json")
    if os.path.isfile(tm_path):
        d = json.load(open(tm_path))
        d["test_best_acc"] = {k: results.get(k) for k in _K} if results else None
        d["test_best_kappa"] = {k: res_kappa.get(k) for k in _K} if res_kappa else None
        json.dump(d, open(tm_path, "w"), indent=2, default=str)

    meta = {"model_name": model_name, "trainable_params": int(n_tr),
            "storage_mb": size_mb, "num_classes": cfg.num_classes, "mode": cfg.mode,
            "best_val_acc": state.val_acc_max, "best_val_kappa": state.val_kappa_max,
            "test_accuracy": results["accuracy"], "test_kappa": results["kappa"],
            "config": {k: v for k, v in vars(cfg).items() if k != "model_kwargs"},
            "model_kwargs": cfg.model_kwargs, "peak_vram": peak}
    if hasattr(model, "generator_pca_info"):
        meta["generator_pca"] = dict(model.generator_pca_info)
    if hasattr(model, "viapt_pca_info"):
        meta["viapt_pca"] = dict(model.viapt_pca_info)
    if hasattr(model, "ssl_checkpoint"):
        meta["initialization_checkpoint"] = {
            "path": model.ssl_checkpoint,
            "sha256": getattr(model, "ssl_checkpoint_sha256", None),
            "source_checkpoint_sha256": getattr(
                model, "ssl_source_checkpoint_sha256", None
            ),
        }
    json.dump(meta, open(os.path.join(cfg.out_dir, "meta.json"), "w"), indent=2, default=str)
    print(f"[{model_name}] DONE  test acc {results['accuracy']*100:.2f}%  "
          f"QWK {results['kappa']:.4f}  params {n_tr:,}")
    return results
