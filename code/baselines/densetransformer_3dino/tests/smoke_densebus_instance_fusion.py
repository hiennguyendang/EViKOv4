"""GPU smoke for DenseBus weighted-sum plus image-dominant DA-VPT prompts."""

import argparse
import tempfile

import torch
import torch.nn.functional as F
from focal_loss.focal_loss import FocalLoss

from common.checkpoint import load_checkpoint, save_checkpoint
from densetransformer_3dino.src.model import DenseTransformer3DINO


def grad_norm(parameters):
    total = 0.0
    for parameter in parameters:
        if parameter.grad is not None:
            total += float(parameter.grad.detach().float().square().sum().cpu())
    return total ** 0.5


def train_step(model, optimizer, focal, images, labels):
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(images)
        task_loss = focal(F.softmax(logits.float(), dim=-1), labels)
        ml_parts = model.ml_loss_components(labels)
        total = task_loss + ml_parts["total"]
    if not torch.isfinite(total):
        raise RuntimeError(f"non-finite smoke loss: {float(total)}")
    total.backward()
    optimizer.step()
    return logits, task_loss, ml_parts, total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrained_path", required=True)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with BF16 support is required for the fusion smoke")

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    device = torch.device("cuda")
    model = DenseTransformer3DINO(
        pretrained_path=args.pretrained_path,
        num_classes=5,
        conv_dim=16,
        window=0,
        dropout_adapter=0.3,
        dense_mix="weighted_sum",
        prompt_mode="davpt",
        num_prompts=5,
        guided_prompts=5,
        use_prompt_ml=True,
        ml_beta=0.05,
        ml_lambda=0.05,
        ml_pool="mean",
        ml_last_n=1,
        task_grad_to_prompt=True,
        last_prompt_to_head=False,
        prompt_head_mode="cls",
        adapter_mode="v3_legacy_exact",
        instance_prompt_mode="image_dominant",
        instance_prompt_count=45,
        instance_prompt_mask=True,
        instance_prompt_head="shared",
    ).to(device)
    model.train()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=1e-4)
    focal = FocalLoss(gamma=1.2)
    images = torch.rand(args.batch, 1, 120, 160, 160, device=device)
    labels = torch.arange(args.batch, device=device) % 5
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    logits, task_loss, ml_parts, total = train_step(
        model, optimizer, focal, images, labels
    )
    if logits.shape != (args.batch, 5):
        raise RuntimeError(f"unexpected logits shape: {tuple(logits.shape)}")
    if grad_norm([model.pre_adapters[0].up.weight]) <= 0:
        raise RuntimeError("task loss did not update the DenseBus adapter path")
    if model.instance_generator is None or grad_norm(model.instance_generator.parameters()) <= 0:
        raise RuntimeError("task loss did not update the image instance generator")

    # The adapters start with zero up-projections. A second update verifies that
    # the learned full-history weighted-sum bus receives gradients once they move.
    del logits, task_loss, ml_parts, total
    logits, task_loss, ml_parts, total = train_step(
        model, optimizer, focal, images, labels
    )
    for name in ("pre_dense_W", "post_dense_W"):
        parameter = getattr(model, name)
        if parameter is None or parameter.grad is None:
            raise RuntimeError(f"DenseBus {name} did not receive gradients")
        if not torch.isfinite(parameter.grad).all() or not torch.count_nonzero(parameter.grad):
            raise RuntimeError(f"DenseBus {name} gradient is non-finite or zero")

    with tempfile.TemporaryDirectory() as directory:
        path = f"{directory}/fusion_smoke.pt"
        save_checkpoint(
            model, optimizer, None, 0, float(total), float(total),
            {"accuracy": 0.0}, {"accuracy": 0.0, "kappa": 0.0}, path,
        )
        load_checkpoint(model, path, device=device, strict=True, verbose=False)

    print(
        "PASS DenseBus weighted-sum + image-dominant DA-VPT fusion smoke "
        f"B={args.batch} logits={tuple(logits.shape)} "
        f"task={float(task_loss):.6f} ml={float(ml_parts['total']):.6f} "
        f"dense_pre_grad={grad_norm([model.pre_dense_W]):.6e} "
        f"dense_post_grad={grad_norm([model.post_dense_W]):.6e} "
        f"peak_alloc_gb={torch.cuda.max_memory_allocated() / 1024**3:.2f}"
    )


if __name__ == "__main__":
    main()
