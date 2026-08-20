"""Fail-closed native-3DINO B8 preflight for identifiable true-mix attention fusion."""

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone

import torch
import torch.nn.functional as F

ROOT = "/network-volume/hungph-data/evk"
sys.path[:0] = [f"{ROOT}/code"]
from eviko_conv.factory import build_eviko_model
from eviko_conv.run_config import RunConfig


def now(): return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""): h.update(b)
    return h.hexdigest()

def write(path, value):
    tmp = path + ".tmp." + str(os.getpid())
    with open(tmp, "w") as f: json.dump(value, f, indent=2, sort_keys=True); f.write("\n")
    os.replace(tmp, path)

def finite(name, tensor):
    if not torch.isfinite(tensor).all(): raise RuntimeError(f"non-finite {name}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pretrained_path", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()
    if not torch.cuda.is_available(): raise RuntimeError("CUDA is required")
    if args.batch != 8: raise ValueError("protocol preflight requires batch=8")
    os.makedirs(args.out_dir, exist_ok=True)
    manifest = {"status":"RUNNING", "started_at":now(), "checkpoint":{"path":args.pretrained_path,
        "file_size_bytes":os.path.getsize(args.pretrained_path), "sha256":digest(args.pretrained_path)},
        "architecture":{"backbone":"native_3dino_vit_large_24", "dense":"W24 weighted_sum dp16",
        "generator":"attention_pool", "source":"dualbus_gated", "fusion":"true_mix",
        "formula":"W_gen(g*c_pre + (1-g)*c_post)", "decoder":"no_share", "base":"no_base"}}
    write(f"{args.out_dir}/manifest.json", manifest)
    try:
        cfg = RunConfig(backbone="vit_3dino", loss_type="focal", pretrained_path=args.pretrained_path,
                        train_bs=8, num_workers=8, seed=42).validate()
        model, adapter = build_eviko_model(cfg, dp=16, dense_mode="full", dense_mix="weighted_sum",
            use_adapter=True, use_vpt=True, vpt_len=5, vpt_ctx="dualbus_gated", vpt_share_up=False,
            vpt_pool="attn", vpt_dualbus_fusion="true_mix", vpt_mode="context", vpt_base_mode="no_base",
            use_ml=False)
        if model.vpt_gate is None or model.vpt_dualbus_fusion != "true_mix":
            raise RuntimeError("true-mix gate was not constructed")
        if model.vpt_gen.W_gen[0].in_features != 16:
            raise RuntimeError("true-mix decoder must receive one dp-dimensional mixture")
        if model.vpt_gen.P_base is not None or any(x.bias is not None for x in model.vpt_gen.W_gen):
            raise RuntimeError("no-base true-mix has forbidden static prompt or generator bias")
        audit = getattr(model.backbone, "pretrain_load_audit", None)
        if not audit or audit.get("backbone_random_fallback"):
            raise RuntimeError("native backbone load audit missing or random fallback reported")
        device=torch.device("cuda"); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
        model=model.to(device).train(); x=torch.rand(8,1,120,160,160,device=device); y=torch.arange(8,device=device)%5
        model.reset_generator_stats(); model.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16): logits=model(x); loss=F.cross_entropy(logits.float(),y)
        finite("logits",logits); finite("loss",loss); loss.backward(); model.capture_generator_gradients()
        grads=0
        for p in model.parameters():
            if p.requires_grad and p.grad is not None: finite("gradient",p.grad); grads+=1
        if not grads: raise RuntimeError("no trainable gradients")
        torch.cuda.synchronize(device)
        manifest.update({"status":"PASS", "finished_at":now(), "adapter_dim":adapter.dim, "adapter_depth":adapter.depth,
            "input_shape":list(x.shape), "logits_shape":list(logits.shape), "loss":float(loss.detach().cpu()),
            "finite_logits_loss_gradients":True, "trainable_gradient_tensors":grads,
            "pretrain_load_audit":audit, "generator_diagnostics":model.generator_diagnostics(),
            "peak_allocated_bytes":int(torch.cuda.max_memory_allocated(device)),
            "peak_reserved_bytes":int(torch.cuda.max_memory_reserved(device))})
        write(f"{args.out_dir}/manifest.json",manifest)
        with open(f"{args.out_dir}/PASS","w") as f: f.write(manifest["checkpoint"]["sha256"]+"\n")
    except Exception as exc:
        manifest.update({"status":"BLOCKED","finished_at":now(),"block_reason":f"{type(exc).__name__}: {exc}"})
        write(f"{args.out_dir}/manifest.json",manifest); raise

if __name__ == "__main__": main()
