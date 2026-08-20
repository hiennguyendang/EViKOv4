"""Opt-in knobs used only to attribute CUDA reproducibility controls."""
import os
import torch

if os.environ.get("EVK_PROBE_DETERMINISTIC_ALGORITHMS") == "1":
    torch.use_deterministic_algorithms(True, warn_only=False)
if os.environ.get("EVK_PROBE_CUDNN_DETERMINISTIC") == "1":
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
if os.environ.get("EVK_PROBE_DISABLE_TF32") == "1":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
print("[gpu-probe] det_alg=%s cudnn_det=%s tf32_matmul=%s tf32_cudnn=%s" % (
    torch.are_deterministic_algorithms_enabled(), torch.backends.cudnn.deterministic,
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32), flush=True)
