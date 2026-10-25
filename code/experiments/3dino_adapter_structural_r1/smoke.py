"""GPU admission smoke for the isolated native-3DINO structural variants."""

from __future__ import annotations

import argparse
import tempfile
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from common.checkpoint import load_checkpoint, save_checkpoint
from isolated_model import build_model


VARIANTS = (
    "two_adapters_no_densebus",
    "pre_adapter_dvpt_no_densebus",
    "dual_pre_adapter_densebus_concat",
)


def grad_norm(parameters) -> float:
    total = 0.0
    for parameter in parameters:
        if parameter.grad is not None:
            total += float(parameter.grad.detach().float().square().sum().cpu())
    return total ** 0.5


def build_smoke_model(pretrained_path: str, variant: str):
    prompt_mode = "dvpt" if variant == "pre_adapter_dvpt_no_densebus" else "none"
    num_prompts = 50 if prompt_mode == "dvpt" else 5
    cfg = SimpleNamespace(
        pretrained_path=pretrained_path,
        num_classes=5,
        model_kwargs={
            "conv_dim": 16,
            "window": 0,
            "dropout_adapter": 0.3,
            "dense_mix": "concat",
            "adapter_mode": "v3_legacy_exact",
            "prompt_mode": prompt_mode,
            "num_prompts": num_prompts,
            "guided_prompts": 5,
            "dvpt_latent_dim": 20,
            "structural_variant": variant,
        },
    )
    return build_model(cfg)


def one_step(model, images, labels, optimizer):
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(images)
        loss = F.cross_entropy(logits.float(), labels)
    if logits.shape != (images.shape[0], 5) or not torch.isfinite(loss):
        raise RuntimeError(f"invalid logits/loss shape={tuple(logits.shape)} loss={float(loss)}")
    loss.backward()
    optimizer.step()
    return logits, loss


def validate_variant(pretrained_path: str, variant: str, batch: int) -> str:
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    model = build_smoke_model(pretrained_path, variant).cuda()
    model.train()
    optimizer = torch.optim.Adam(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=1e-4,
    )
    images = torch.rand(batch, 1, 120, 160, 160, device="cuda")
    labels = torch.arange(batch, device="cuda") % 5

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    logits, loss = one_step(model, images, labels, optimizer)

    if variant == "two_adapters_no_densebus":
        pre, post = model.pre_adapters[0], model.post_adapters[0]
        if pre.use_dense_connections or post.use_dense_connections:
            raise RuntimeError("no-DenseBus variant unexpectedly allocated history inputs")
        checked = [pre.up.weight, post.up.weight]
    elif variant == "pre_adapter_dvpt_no_densebus":
        pre = model.pre_adapters[0]
        if pre.use_dense_connections:
            raise RuntimeError("pre-only no-DenseBus variant unexpectedly has history inputs")
        if model.dvpt_prompt_embeddings.grad is None or not torch.count_nonzero(model.dvpt_prompt_embeddings.grad):
            raise RuntimeError("vanilla DVPT prompt embeddings received no task gradient")
        checked = [pre.up.weight]
    else:
        pair = model.pre_adapters[0]
        if pair.channel_adapter is pair.spatial_adapter:
            raise RuntimeError("the colocated adapter branches must have independent weights")
        if pair.channel_adapter.window != model.depth or pair.spatial_adapter.window != model.depth:
            raise RuntimeError("each colocated adapter must retain full-history concat")
        expected_input_dim = model.dim + model.depth * pair.channel_adapter.conv_dim
        if (pair.channel_adapter.down.in_features != expected_input_dim
                or pair.spatial_adapter.down.in_features != expected_input_dim):
            raise RuntimeError("each colocated adapter must allocate its own full-history concat input")
        if len(model.post_adapters.state_dict()) != 0:
            raise RuntimeError("the old post-adapter location must be empty")
        checked = [pair.channel_adapter.up.weight, pair.spatial_adapter.up.weight]

    if any(parameter.grad is None or not torch.isfinite(parameter.grad).all()
           or not torch.count_nonzero(parameter.grad) for parameter in checked):
        raise RuntimeError(f"adapter output projection did not receive finite gradients: {variant}")

    if variant == "dual_pre_adapter_densebus_concat":
        # A second update makes each branch's history path differentiable through
        # the now nonzero up-projections, checking the two private history banks.
        branch_calls = {}

        def capture_branch_input(name):
            def capture(_module, inputs):
                branch_calls[name] = (inputs[0], inputs[1])
            return capture

        pair = model.pre_adapters[1]
        handles = [
            pair.channel_adapter.register_forward_pre_hook(capture_branch_input("channel")),
            pair.spatial_adapter.register_forward_pre_hook(capture_branch_input("spatial")),
        ]
        logits, loss = one_step(model, images, labels, optimizer)
        for handle in handles:
            handle.remove()
        if set(branch_calls) != {"channel", "spatial"}:
            raise RuntimeError("both colocated adapter branches must execute")
        channel_input, channel_history = branch_calls["channel"]
        spatial_input, spatial_history = branch_calls["spatial"]
        if channel_input is not spatial_input:
            raise RuntimeError("both colocated adapters must receive the identical norm1 tensor")
        if (channel_history is spatial_history or len(channel_history) != 1
                or len(spatial_history) != 1 or channel_history[0] is spatial_history[0]):
            raise RuntimeError("the two adapters must receive separate DenseBus history tensors")

        down_gradients = (pair.channel_adapter.down.weight.grad, pair.spatial_adapter.down.weight.grad)
        if any(gradient is None for gradient in down_gradients):
            raise RuntimeError("one or both private DenseBus concat inputs received no gradient")
        history_gradients = (
            down_gradients[0][:, -pair.channel_adapter.conv_dim:],
            down_gradients[1][:, -pair.spatial_adapter.conv_dim:],
        )
        if any(not torch.isfinite(gradient).all() or not torch.count_nonzero(gradient)
               for gradient in history_gradients):
            raise RuntimeError("one or both private DenseBus concat inputs received no gradient")

    with tempfile.TemporaryDirectory() as directory:
        checkpoint = f"{directory}/isolated_smoke.pt"
        save_checkpoint(
            model, optimizer, None, 0, float(loss), float(loss),
            {"accuracy": 0.0}, {"accuracy": 0.0, "kappa": 0.0}, checkpoint,
        )
        load_checkpoint(model, checkpoint, device="cuda", strict=True, verbose=False)

    peak = torch.cuda.max_memory_allocated() / (1024 ** 3)
    result = (
        f"PASS {variant} batch={batch} logits={tuple(logits.shape)} "
        f"trainable={sum(p.numel() for p in model.parameters() if p.requires_grad):,} "
        f"peak_alloc_gb={peak:.2f}"
    )
    del model, optimizer, images, labels, logits, loss
    torch.cuda.empty_cache()
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrained_path", required=True)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with BF16 support is required for the structural smoke")
    for variant in VARIANTS:
        print(validate_variant(args.pretrained_path, variant, args.batch), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
