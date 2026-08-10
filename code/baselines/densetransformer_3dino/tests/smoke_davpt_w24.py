"""One-batch native-3DINO BF16 smoke for the most memory-heavy sweep shape."""

import argparse
import tempfile

import torch
import torch.nn.functional as F
from focal_loss.focal_loss import FocalLoss

from common.checkpoint import load_checkpoint, save_checkpoint
from densetransformer_3dino.src.model import DenseTransformer3DINO


def norm(parameters):
    total = 0.0
    for parameter in parameters:
        if parameter.grad is not None:
            total += float(parameter.grad.detach().float().square().sum().cpu())
    return total ** 0.5


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrained_path", required=True)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the BF16 protocol smoke")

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
        num_prompts=10,
        guided_prompts=5,
        use_prompt_ml=True,
        ml_beta=0.075,
        ml_lambda=0.075,
        ml_pool="mean",
        ml_last_n=9,
        task_grad_to_prompt=False,
        last_prompt_to_head=True,
    ).to(device)
    model.train()
    optimizer = torch.optim.Adam(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=1e-4,
    )
    focal = FocalLoss(gamma=1.2)
    images = torch.rand(args.batch, 1, 120, 160, 160, device=device)
    labels = torch.arange(args.batch, device=device) % 5
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(images)
        task = focal(F.softmax(logits.float(), dim=-1), labels)
        parts = model.ml_loss_components(labels)
        total = task + parts["total"]
    if not torch.isfinite(total):
        raise RuntimeError(f"non-finite smoke loss: {float(total)}")

    task.backward(retain_graph=True)
    task_prompt_norm = norm(model.prompt_parameters())
    for parameter in model.prompt_parameters():
        parameter.grad = None
    parts["total"].backward()
    ml_prompt_norm = norm(model.prompt_parameters())
    if task_prompt_norm <= 0 or ml_prompt_norm <= 0:
        raise RuntimeError(
            f"invalid source gradients task={task_prompt_norm} ml={ml_prompt_norm}"
        )
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    with tempfile.TemporaryDirectory() as directory:
        path = f"{directory}/smoke.pt"
        save_checkpoint(
            model, optimizer, None, 0, float(total), float(total),
            {"accuracy": 0.0}, {"accuracy": 0.0, "kappa": 0.0}, path,
        )
        load_checkpoint(model, path, device=device, strict=True, verbose=False)

    print(
        "PASS native-3DINO BF16 smoke "
        f"B={args.batch} logits={tuple(logits.shape)} guided_layers={parts['guided_layers']} "
        f"task={float(task):.6f} patch_raw={float(parts['patch_raw']):.6f} "
        f"cls_raw={float(parts['cls_raw']):.6f} total={float(total):.6f} "
        f"task_prompt_grad={task_prompt_norm:.6e} ml_prompt_grad={ml_prompt_norm:.6e} "
        f"peak_alloc_gb={torch.cuda.max_memory_allocated() / 1024**3:.2f}"
    )


if __name__ == "__main__":
    main()
