"""Verify every shared trainable tensor is identical with prompts disabled/enabled."""

import argparse
import gc
import hashlib

import torch

from densetransformer_3dino.src.model import DenseTransformer3DINO


def build(path, prompt_mode):
    torch.manual_seed(42)
    return DenseTransformer3DINO(
        pretrained_path=path,
        num_classes=5,
        conv_dim=16,
        window=0,
        dropout_adapter=0.3,
        dense_mix="weighted_sum",
        prompt_mode=prompt_mode,
        num_prompts=5,
        guided_prompts=5,
        use_prompt_ml=False,
    )


def digest(tensor):
    value = tensor.detach().cpu().contiguous().numpy().tobytes()
    return hashlib.sha256(value).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrained_path", required=True)
    args = parser.parse_args()

    anchor = build(args.pretrained_path, "none")
    expected = {
        name: (tuple(parameter.shape), digest(parameter))
        for name, parameter in anchor.named_parameters()
        if parameter.requires_grad
    }
    del anchor
    gc.collect()

    prompted = build(args.pretrained_path, "davpt")
    observed = {
        name: (tuple(parameter.shape), digest(parameter))
        for name, parameter in prompted.named_parameters()
        if parameter.requires_grad and not name.startswith("raw_prompts.")
    }
    if expected != observed:
        missing = sorted(set(expected) - set(observed))
        extra = sorted(set(observed) - set(expected))
        changed = sorted(
            name for name in set(expected) & set(observed)
            if expected[name] != observed[name]
        )
        raise RuntimeError(
            f"shared init mismatch missing={missing[:5]} extra={extra[:5]} changed={changed[:5]}"
        )
    print(
        f"PASS shared initialization: {len(expected)} trainable tensors, "
        f"{sum(p.numel() for p in prompted.parameters() if p.requires_grad and p is not prompted.raw_prompts.prompt):,} "
        "shared trainable values are byte-identical"
    )


if __name__ == "__main__":
    main()
