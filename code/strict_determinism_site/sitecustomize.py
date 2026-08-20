"""Opt-in, process-start determinism guard for reproducibility audits only."""
import os

if os.environ.get("EVK_STRICT_DETERMINISM") == "1":
    import torch

    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    print(
        "[strict-determinism] enabled "
        f"algorithms={torch.are_deterministic_algorithms_enabled()} "
        f"cudnn_deterministic={torch.backends.cudnn.deterministic}",
        flush=True,
    )
