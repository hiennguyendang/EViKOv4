"""DenseTransformer-v3 adapters wrapped around the native 3DINO ViT backbone.

This is the requested backbone-only experiment.  The frozen transformer is the
native 3DINO ViT-L (including LayerScale and native 3D patch pretraining), while
the two trainable bypass branches are instantiated directly from v3's
``UnifiedDenseAdapter`` with its legacy settings:

* pre = Conv3D + channel attention; post = Conv3D + spatial attention;
* full-history concat over all tokens;
* legacy two-stage down projection and one Conv3D;
* post-dropout bus tap and adapter dropout 0.3.

No EViKO-v4 DenseBranch implementation is used here.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from densetransformer.src.model import (
    RawDeepPrompts,
    UnifiedDenseAdapter,
    semantic_proxy_anchor_loss,
)
from densetransformer_3dino.src.native_peft import _DVPTShareMLP
from eviko_conv.backbone import build_3dino_backbone, inspect_3dino_ckpt


class DenseTransformer3DINO(nn.Module):
    def __init__(self, pretrained_path: str, num_classes: int = 5,
                 conv_dim: int = 16, window: int | None = None,
                 dropout_adapter: float = 0.3,
                 dense_mix: str = "concat",
                 dense_weight_init: str = "legacy_uniform",
                 dense_history_init_mass: float = 0.2,
                 dense_history_decay: float = 0.8,
                 dense_scalar_schedule: str = "none",
                 dense_scalar_lr_mult: float = 1.0,
                 dense_schedule_warmup_epochs: int = 10,
                 dense_temperature_start: float = 1.0,
                 dense_temperature_end: float = 1.0,
                 dense_schedule_history_start_mass: float = 0.4,
                 prompt_mode: str = "none",
                 num_prompts: int = 5,
                 guided_prompts: int | None = None,
                 use_prompt_ml: bool = False,
                 ml_beta: float = 0.05,
                 ml_lambda: float = 0.05,
                 ml_margin: float = 0.1,
                 ml_alpha: float = 32.0,
                 ml_pool: str = "mean",
                 ml_last_n: int = 1,
                 task_grad_to_prompt: bool = True,
                 last_prompt_to_head: bool = False,
                 prompt_head_mode: str = "cls",
                 dvpt_latent_dim: int = 20,
                 adapter_mode: str = "v3_legacy_exact",
                 full_finetune: bool = False):
        super().__init__()
        if full_finetune and (
            adapter_mode != "none" or prompt_mode != "none" or use_prompt_ml
            or last_prompt_to_head or prompt_head_mode != "cls"
        ):
            raise ValueError(
                "native 3DINO full fine-tuning requires no adapters/prompts/metric guidance "
                "and a CLS softmax head"
            )
        if dense_mix not in {"concat", "weighted_sum", "mean"}:
            raise ValueError(f"dense_mix must be concat|weighted_sum|mean, got {dense_mix}")
        meta = inspect_3dino_ckpt(pretrained_path)
        if full_finetune and (int(meta.get("dim", -1)), int(meta.get("depth", -1))) != (1024, 24):
            raise ValueError(
                "native 3DINO ViT-L full fine-tuning requires dim=1024/depth=24, "
                f"got dim={meta.get('dim')} depth={meta.get('depth')}"
            )
        self.backbone, _ = build_3dino_backbone(
            pretrained_path,
            in_ch=1,
            patch=(12, 16, 16),
            num_patches=1000,
            frame_patch=12,
        )
        # The native loader attaches this audit.  Keep the model usable with
        # lightweight test doubles and third-party backbone wrappers that do
        # not expose optional provenance metadata.
        self.pretrain_load_audit = dict(getattr(self.backbone, "pretrain_load_audit", {}))
        self.dim = int(meta["dim"])
        self.depth = int(meta["depth"])
        self.num_classes = int(num_classes)
        # v3 has window=depth=12, i.e. all earlier layers.  Preserve that
        # semantic invariant after swapping to the 24-block 3DINO backbone.
        self.window = self.depth if window is None or int(window) <= 0 else int(window)
        self.dense_mix = dense_mix
        if dense_weight_init not in {"legacy_uniform", "self_recency_softmax"}:
            raise ValueError("dense_weight_init must be legacy_uniform|self_recency_softmax")
        if not 0.0 < dense_history_init_mass < 1.0:
            raise ValueError("dense_history_init_mass must be in (0, 1)")
        if not 0.0 < dense_history_decay < 1.0:
            raise ValueError("dense_history_decay must be in (0, 1)")
        self.dense_weight_init = dense_weight_init
        self.dense_history_init_mass = float(dense_history_init_mass)
        self.dense_history_decay = float(dense_history_decay)
        if dense_scalar_schedule not in {"none", "explore_commit"}:
            raise ValueError("dense_scalar_schedule must be none|explore_commit")
        if dense_scalar_lr_mult <= 0:
            raise ValueError("dense_scalar_lr_mult must be positive")
        if dense_schedule_warmup_epochs < 0:
            raise ValueError("dense_schedule_warmup_epochs must be non-negative")
        if dense_temperature_start <= 0 or dense_temperature_end <= 0:
            raise ValueError("dense temperatures must be positive")
        self.dense_scalar_schedule = dense_scalar_schedule
        self.dense_scalar_lr_mult = float(dense_scalar_lr_mult)
        self.dense_schedule_warmup_epochs = int(dense_schedule_warmup_epochs)
        self.dense_temperature_start = float(dense_temperature_start)
        self.dense_temperature_end = float(dense_temperature_end)
        if not 0.0 < dense_schedule_history_start_mass < 1.0:
            raise ValueError("dense_schedule_history_start_mass must be in (0, 1)")
        self.dense_schedule_history_start_mass = float(dense_schedule_history_start_mass)
        if adapter_mode not in {"v3_legacy_exact", "none"}:
            raise ValueError("adapter_mode must be v3_legacy_exact|none")
        self.adapter_mode = adapter_mode
        self.use_adapters = adapter_mode != "none"
        self.full_finetune = bool(full_finetune)
        if self.window > self.depth:
            raise ValueError(f"window={self.window} exceeds backbone depth={self.depth}")

        common = dict(
            D=self.dim,
            conv_dim=conv_dim,
            window_size=self.window,
            dropout_adapter=dropout_adapter,
            channel_reduction_ratio=2,
            spatial_kernel_size=7,
            use_pre_activation=True,
            use_post_activation=False,
            patch_size=(10, 10, 10),
            dense_mix=dense_mix,
            dense_token_scope="all",
            down_style="legacy_two_stage",
            conv_style="single",
            activation_style="legacy",
            bus_tap="post_dropout",
        )
        self.pre_adapters = nn.ModuleList([
            UnifiedDenseAdapter(mode="conv_channel", **common)
            for _ in range(self.depth)
        ]) if self.use_adapters else nn.ModuleList()
        self.post_adapters = nn.ModuleList([
            UnifiedDenseAdapter(mode="conv_spatial", **common)
            for _ in range(self.depth)
        ]) if self.use_adapters else nn.ModuleList()
        if self.use_adapters and dense_mix == "weighted_sum":
            # Same learned, zero-initialized (therefore initially uniform after
            # softmax) full-history mixer as DenseTransformer-v3.
            self.pre_dense_W = nn.Parameter(torch.zeros(self.depth, self.depth))
            self.post_dense_W = nn.Parameter(torch.zeros(self.depth, self.depth))
            if dense_weight_init == "self_recency_softmax":
                self.pre_dense_self_logit = nn.Parameter(torch.zeros(self.depth))
                self.post_dense_self_logit = nn.Parameter(torch.zeros(self.depth))
                if dense_scalar_schedule == "explore_commit":
                    # Learned tensors are offsets; the scheduled prior is a buffer
                    # so the optimizer cannot erase the 60/40 -> 80/20 curriculum.
                    self.register_buffer("pre_dense_prior_W", torch.zeros(self.depth, self.depth))
                    self.register_buffer("post_dense_prior_W", torch.zeros(self.depth, self.depth))
                    self.register_buffer("pre_dense_prior_self_logit", torch.zeros(self.depth))
                    self.register_buffer("post_dense_prior_self_logit", torch.zeros(self.depth))
                    self.register_buffer("dense_mix_temperature", torch.tensor(1.0))
                    self.set_dense_scalar_schedule(0, 1)
                else:
                    self.register_buffer("dense_mix_temperature", torch.tensor(1.0))
                    self._init_self_recency_logits()
            else:
                self.register_parameter("pre_dense_self_logit", None)
                self.register_parameter("post_dense_self_logit", None)
                self.register_buffer("pre_dense_prior_W", None)
                self.register_buffer("post_dense_prior_W", None)
                self.register_buffer("pre_dense_prior_self_logit", None)
                self.register_buffer("post_dense_prior_self_logit", None)
                self.register_buffer("dense_mix_temperature", torch.tensor(1.0))
        else:
            self.register_parameter("pre_dense_W", None)
            self.register_parameter("post_dense_W", None)
            self.register_parameter("pre_dense_self_logit", None)
            self.register_parameter("post_dense_self_logit", None)
            self.register_buffer("pre_dense_prior_W", None)
            self.register_buffer("post_dense_prior_W", None)
            self.register_buffer("pre_dense_prior_self_logit", None)
            self.register_buffer("post_dense_prior_self_logit", None)
            self.register_buffer("dense_mix_temperature", torch.tensor(1.0))
        # Validate the prompt-head shape before creating the shared head.  It
        # must be initialized before raw prompts to preserve the documented
        # seed-42 shared-parameter ordering.
        if prompt_mode not in {"none", "davpt", "dvpt"}:
            raise ValueError(f"prompt_mode must be none|davpt|dvpt, got {prompt_mode}")
        if num_prompts < 1:
            raise ValueError("num_prompts must be positive")
        if dvpt_latent_dim < 1:
            raise ValueError("dvpt_latent_dim must be positive")
        if prompt_head_mode not in {"cls", "mean", "concat"}:
            raise ValueError("prompt_head_mode must be cls|mean|concat")
        if last_prompt_to_head and prompt_head_mode == "cls":
            prompt_head_mode = "mean"
        if prompt_head_mode != "cls" and prompt_mode != "davpt":
            raise ValueError("prompt_head_mode mean|concat requires prompt_mode=davpt")
        if prompt_mode == "dvpt" and (use_prompt_ml or last_prompt_to_head):
            raise ValueError("prompt_mode=dvpt uses native DVPT prompt updates, not DA-VPT metric guidance")
        self.prompt_head_mode = prompt_head_mode
        self.last_prompt_to_head = self.prompt_head_mode != "cls"
        head_dim = self.dim * (num_prompts + 1) if prompt_head_mode == "concat" else self.dim
        self.head = nn.Linear(head_dim, num_classes)
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)

        # IMPORTANT: prompt parameters are intentionally constructed only after
        # adapters, dense weights, and head.  Seed-42 shared tensors therefore
        # remain identical to the audited prompt-free decision-4 anchor.
        if prompt_mode == "dvpt":
            guided = 0
        else:
            guided = num_prompts if guided_prompts is None else int(guided_prompts)
            if not 1 <= guided <= min(num_prompts, num_classes):
                raise ValueError(
                    "guided_prompts must be in [1, min(num_prompts, num_classes)], "
                    f"got guided={guided}, prompts={num_prompts}, classes={num_classes}"
                )
        if use_prompt_ml and prompt_mode == "none":
            raise ValueError("semantic ML requires prompt_mode=davpt")
        if ml_pool != "mean":
            raise ValueError("3DINO W24 sweep fixes ml_pool=mean")
        if not 1 <= int(ml_last_n) <= self.depth:
            raise ValueError(f"ml_last_n must be in [1,{self.depth}], got {ml_last_n}")

        self.prompt_mode = prompt_mode
        self.num_prompts = int(num_prompts)
        self.guided_prompts = guided
        self.use_prompt_ml = bool(use_prompt_ml)
        self.ml_beta = float(ml_beta)
        self.ml_lambda = float(ml_lambda)
        self.ml_margin = float(ml_margin)
        self.ml_alpha = float(ml_alpha)
        self.ml_pool = ml_pool
        self.ml_last_n = int(ml_last_n)
        self._ml_active = set(range(self.depth - self.ml_last_n, self.depth))
        self.task_grad_to_prompt = bool(task_grad_to_prompt)
        self.raw_prompts = (
            RawDeepPrompts(self.depth, self.num_prompts, self.dim)
            if self.prompt_mode == "davpt" else None
        )
        self.dvpt_prompt_embeddings = None
        self.dvpt_prompt_positional_embedding = None
        self.dvpt_prompt_updates = nn.ModuleList()
        if self.prompt_mode == "dvpt":
            self.dvpt_num_prompts = int(num_prompts)
            self.dvpt_latent_dim = int(dvpt_latent_dim)
            scale = self.dim ** -0.5
            self.dvpt_prompt_positional_embedding = nn.Parameter(
                scale * torch.randn(1, self.dvpt_num_prompts, self.dim)
            )
            self.dvpt_prompt_embeddings = nn.Parameter(
                torch.randn(1, self.dvpt_num_prompts, self.dim)
            )
            self.dvpt_prompt_updates = nn.ModuleList([
                _DVPTShareMLP(self.dim, self.dvpt_num_prompts, self.dvpt_latent_dim)
                for _ in range(self.depth)
            ])
        initial_mapping = torch.zeros(self.guided_prompts, num_classes, dtype=torch.bool)
        if self.guided_prompts:
            for class_idx in range(num_classes):
                prompt_idx = min(
                    class_idx * self.guided_prompts // num_classes,
                    self.guided_prompts - 1,
                )
                initial_mapping[prompt_idx, class_idx] = True
        self.register_buffer("prompt_class_mask", initial_mapping)
        self.register_buffer(
            "semantic_centers", torch.zeros(self.guided_prompts, self.dim)
        )
        self.register_buffer("semantic_centers_valid", torch.tensor(False))
        self.register_buffer(
            "_semantic_sum", torch.zeros(num_classes, self.dim), persistent=False
        )
        self.register_buffer(
            "_semantic_count", torch.zeros(num_classes), persistent=False
        )
        self._ml_cache = []
        self._last_cls = None

        # PEFT rebuilds its frozen backbone from pretrained_path. Full-FT must
        # save the complete backbone and classifier in every model checkpoint.
        self.checkpoint_trainable_only = not self.full_finetune
        for parameter in self.backbone.parameters():
            parameter.requires_grad = self.full_finetune

    def train(self, mode: bool = True):
        super().train(mode)
        if mode:
            self.backbone.train(self.full_finetune)
            if self.use_adapters:
                self.pre_adapters.train()
                self.post_adapters.train()
            self.head.train()
            if self.raw_prompts is not None:
                self.raw_prompts.train()
        return self

    def prompt_parameters(self):
        """Raw-prompt parameters affected by the task-gradient surgery."""
        if self.raw_prompts is None:
            return []
        return [p for p in self.raw_prompts.parameters() if p.requires_grad]

    def adapter_parameters(self):
        """Trainable feature-path parameters used for ML gradient diagnostics."""
        params = [
            p for module in (self.pre_adapters, self.post_adapters)
            for p in module.parameters() if p.requires_grad
        ]
        for p in (
            self.pre_dense_W,
            self.post_dense_W,
            self.pre_dense_self_logit,
            self.post_dense_self_logit,
        ):
            if p is not None and p.requires_grad:
                params.append(p)
        return params

    def _init_self_recency_logits(self):
        eps = self.dense_history_init_mass
        log_decay = math.log(self.dense_history_decay)
        with torch.no_grad():
            for layer_idx in range(1, self.depth):
                n = layer_idx
                history_logits = torch.arange(
                    n - 1, -1, -1,
                    device=self.pre_dense_W.device,
                    dtype=self.pre_dense_W.dtype,
                ) * log_decay
                self.pre_dense_W[layer_idx, :n].copy_(history_logits)
                self.post_dense_W[layer_idx, :n].copy_(history_logits)
                self_logit = torch.logsumexp(history_logits, dim=0) + math.log((1.0 - eps) / eps)
                self.pre_dense_self_logit[layer_idx].copy_(self_logit)
                self.post_dense_self_logit[layer_idx].copy_(self_logit)

    @staticmethod
    def _recency_logits(depth: int, history_mass: float, decay: float, temperature: float,
                        device, dtype):
        """Logits whose temperature-softmax equals a self+recency target prior."""
        history = torch.zeros(depth, depth, device=device, dtype=dtype)
        self_logits = torch.zeros(depth, device=device, dtype=dtype)
        for layer_idx in range(1, depth):
            n = layer_idx
            powers = torch.arange(n - 1, -1, -1, device=device, dtype=dtype)
            probs = history_mass * (1.0 - decay) * torch.pow(
                torch.tensor(decay, device=device, dtype=dtype), powers
            ) / (1.0 - decay ** n)
            history[layer_idx, :n] = float(temperature) * probs.log()
            self_logits[layer_idx] = float(temperature) * math.log(1.0 - history_mass)
        return history, self_logits

    @torch.no_grad()
    def set_dense_scalar_schedule(self, epoch: int, total_epochs: int):
        """Apply the opt-in 60/40 exploration -> 80/20 commit prior for one epoch."""
        if self.dense_scalar_schedule != "explore_commit":
            return None
        if total_epochs < 1:
            raise ValueError("total_epochs must be positive")
        warmup = min(self.dense_schedule_warmup_epochs, max(0, total_epochs - 1))
        if epoch < warmup:
            progress = 0.0
        else:
            progress = 1.0 if total_epochs <= warmup else (epoch - warmup + 1) / (total_epochs - warmup)
        history_mass = self.dense_schedule_history_start_mass + (
            self.dense_history_init_mass - self.dense_schedule_history_start_mass
        ) * progress
        temp_progress = epoch / max(1, total_epochs - 1)
        temperature = self.dense_temperature_start + (
            self.dense_temperature_end - self.dense_temperature_start
        ) * temp_progress
        W, self_logits = self._recency_logits(
            self.depth, history_mass, self.dense_history_decay, temperature,
            self.pre_dense_W.device, self.pre_dense_W.dtype,
        )
        self.pre_dense_prior_W.copy_(W)
        self.post_dense_prior_W.copy_(W)
        self.pre_dense_prior_self_logit.copy_(self_logits)
        self.post_dense_prior_self_logit.copy_(self_logits)
        self.dense_mix_temperature.fill_(temperature)
        return {"epoch": int(epoch), "history_mass": history_mass, "self_mass": 1.0 - history_mass,
                "temperature": temperature, "phase": "explore" if progress == 0 else "anneal"}

    def dense_scalar_parameters(self):
        if self.dense_scalar_schedule != "explore_commit":
            return []
        return [self.pre_dense_W, self.post_dense_W,
                self.pre_dense_self_logit, self.post_dense_self_logit]

    def effective_dense_weight_logits(self):
        """Effective (prior + learned offset) logits for auditable scheduled runs."""
        if self.dense_scalar_schedule != "explore_commit":
            return None
        return {
            "pre_W": self.pre_dense_W + self.pre_dense_prior_W,
            "post_W": self.post_dense_W + self.post_dense_prior_W,
            "pre_self": self.pre_dense_self_logit + self.pre_dense_prior_self_logit,
            "post_self": self.post_dense_self_logit + self.post_dense_prior_self_logit,
            "temperature": float(self.dense_mix_temperature.detach().cpu()),
            "schedule": self.dense_scalar_schedule,
        }

    @staticmethod
    def _weighted_history(history: list, layer_idx: int, weights: torch.Tensor):
        if layer_idx == 0 or not history:
            return None
        n = len(history)
        alpha = torch.softmax(weights[layer_idx, :n], dim=0)
        mixed = alpha[0] * history[0]
        for previous_idx in range(1, n):
            mixed = mixed + alpha[previous_idx] * history[previous_idx]
        return mixed

    @staticmethod
    def _mean_history(history: list, layer_idx: int):
        """Fixed causal arithmetic mean of earlier buses; no learned scalars."""
        if layer_idx == 0 or not history:
            return None
        mixed = history[0]
        for previous in history[1:]:
            mixed = mixed + previous
        return mixed / len(history)

    def _weighted_history_with_self(self, history: list, layer_idx: int, weights: torch.Tensor,
                                    self_logits: torch.Tensor):
        if layer_idx == 0 or not history:
            return None, None
        n = len(history)
        temperature = self.dense_mix_temperature.to(device=weights.device, dtype=weights.dtype)
        alpha = torch.softmax(
            torch.cat([self_logits[layer_idx:layer_idx + 1], weights[layer_idx, :n]]) / temperature, dim=0
        )
        self_weight, alpha = alpha[:1], alpha[1:]
        mixed = alpha[0] * history[0]
        for previous_idx in range(1, n):
            mixed = mixed + alpha[previous_idx] * history[previous_idx]
        return mixed, self_weight

    @torch.no_grad()
    def reset_semantic_stats(self):
        self._semantic_sum.zero_()
        self._semantic_count.zero_()

    @torch.no_grad()
    def accumulate_semantic_stats(self, labels):
        if not self.use_prompt_ml or self._last_cls is None:
            return
        features = self._last_cls.float()
        for class_idx in range(self.num_classes):
            selected = labels == class_idx
            if selected.any():
                self._semantic_sum[class_idx].add_(features[selected].sum(dim=0))
                self._semantic_count[class_idx].add_(selected.sum())

    @torch.no_grad()
    def refresh_prompt_mapping(self):
        if not self.use_prompt_ml or not bool((self._semantic_count > 0).all()):
            return
        reps = F.normalize(
            self._semantic_sum / self._semantic_count.unsqueeze(1), dim=-1
        )
        if self.guided_prompts == self.num_classes:
            assignments = torch.arange(self.num_classes, device=reps.device)
            centers = reps
        else:
            if bool(self.semantic_centers_valid):
                centers = F.normalize(self.semantic_centers.float(), dim=-1)
            else:
                chosen = [0]
                while len(chosen) < self.guided_prompts:
                    distance = 1.0 - reps @ reps[chosen].t()
                    nearest = distance.min(dim=1).values
                    nearest[torch.tensor(chosen, device=reps.device)] = -1
                    chosen.append(int(nearest.argmax()))
                centers = reps[chosen]
            for _ in range(25):
                assignments = torch.argmax(reps @ centers.t(), dim=1)
                updated = []
                for prompt_idx in range(self.guided_prompts):
                    members = reps[assignments == prompt_idx]
                    updated.append(
                        F.normalize(members.mean(dim=0), dim=0)
                        if members.numel() else centers[prompt_idx]
                    )
                new_centers = torch.stack(updated)
                if torch.allclose(new_centers, centers, atol=1e-5, rtol=1e-4):
                    centers = new_centers
                    break
                centers = new_centers
        mapping = torch.zeros_like(self.prompt_class_mask)
        mapping[assignments, torch.arange(self.num_classes, device=reps.device)] = True
        self.prompt_class_mask.copy_(mapping)
        self.semantic_centers.copy_(centers.to(self.semantic_centers.dtype))
        self.semantic_centers_valid.fill_(True)

    def ml_loss_components(self, labels):
        """Return raw and weighted DA-VPT terms, averaged across guided blocks."""
        zero = torch.zeros((), device=labels.device, dtype=torch.float32)
        result = {
            "patch_raw": zero,
            "cls_raw": zero,
            "patch_weighted": zero,
            "cls_weighted": zero,
            "total": zero,
            "guided_layers": len(self._ml_cache),
        }
        if not self.use_prompt_ml or not self._ml_cache:
            return result
        patch_total, cls_total = zero, zero
        for proxy_q, token_features in self._ml_cache:
            cls_features = token_features[:, 0]
            patch_samples = token_features[:, 1:].mean(dim=1)
            patch_total = patch_total + semantic_proxy_anchor_loss(
                proxy_q[:self.guided_prompts], patch_samples, labels,
                self.prompt_class_mask, self.ml_margin, self.ml_alpha,
            )
            cls_total = cls_total + semantic_proxy_anchor_loss(
                proxy_q[:self.guided_prompts], cls_features, labels,
                self.prompt_class_mask, self.ml_margin, self.ml_alpha,
            )
        count = len(self._ml_cache)
        patch_raw = patch_total / count
        cls_raw = cls_total / count
        patch_weighted = self.ml_beta * patch_raw
        cls_weighted = self.ml_lambda * cls_raw
        return {
            "patch_raw": patch_raw,
            "cls_raw": cls_raw,
            "patch_weighted": patch_weighted,
            "cls_weighted": cls_weighted,
            "total": patch_weighted + cls_weighted,
            "guided_layers": count,
        }

    def ml_loss(self, labels):
        return self.ml_loss_components(labels)["total"]

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        bb = self.backbone
        x = bb.patch_embed(image)
        batch = x.shape[0]
        x = torch.cat([bb.cls_token.expand(batch, -1, -1), x], dim=1)
        x = x + bb.pos_embed
        dvpt_prompts = None
        if self.prompt_mode == "dvpt":
            dvpt_prompts = self.dvpt_prompt_embeddings.expand(batch, -1, -1)
            dvpt_prompts = dvpt_prompts + self.dvpt_prompt_positional_embedding

        history_pre, history_post = [], []
        self._ml_cache = []
        final_prompt_output = None
        scheduled = self.effective_dense_weight_logits()
        pre_W = scheduled["pre_W"] if scheduled is not None else self.pre_dense_W
        post_W = scheduled["post_W"] if scheduled is not None else self.post_dense_W
        pre_self = scheduled["pre_self"] if scheduled is not None else self.pre_dense_self_logit
        post_self = scheduled["post_self"] if scheduled is not None else self.post_dense_self_logit
        for layer_idx, block in enumerate(bb.blocks):
            x_norm = block.norm1(x)
            if self.use_adapters and self.dense_mix == "weighted_sum" and pre_self is not None:
                dense_pre, dense_pre_self = self._weighted_history_with_self(
                    history_pre, layer_idx, pre_W, pre_self
                )
            elif self.use_adapters and self.dense_mix == "mean":
                dense_pre = self._mean_history(history_pre, layer_idx)
                dense_pre_self = None
            else:
                dense_pre = self._weighted_history(history_pre, layer_idx, self.pre_dense_W) \
                    if self.use_adapters and self.dense_mix == "weighted_sum" else None
                dense_pre_self = None
            if self.use_adapters:
                pre_kwargs = {"dense_in": dense_pre}
                if dense_pre_self is not None:
                    pre_kwargs["dense_self_weight"] = dense_pre_self
                a_pre, up_pre = self.pre_adapters[layer_idx](x_norm, history_pre, **pre_kwargs)
                history_pre.append(a_pre)
            else:
                up_pre = 0.0

            prompt_attention = None
            if self.prompt_mode == "dvpt":
                norm_prompt = block.norm1(dvpt_prompts)
                prompted_attention = block.attn(torch.cat([norm_prompt, x_norm], dim=1))
                prompt_attention = prompted_attention[:, :self.dvpt_num_prompts]
                attention = prompted_attention[:, self.dvpt_num_prompts:]
            elif self.raw_prompts is None:
                attention = block.attn(x_norm)
            else:
                raw_prompt = self.raw_prompts.layer(layer_idx, batch)
                # The v3 Attention normalizes the concatenated prompt+tokens
                # internally. Native 3DINO receives already-normalized tokens,
                # so apply the same frozen norm to raw prompts explicitly.
                norm_prompt = block.norm1(raw_prompt)
                prompted_attention = block.attn(torch.cat([norm_prompt, x_norm], dim=1))
                prompt_attention = prompted_attention[:, :self.num_prompts]
                attention = prompted_attention[:, self.num_prompts:]
                if self.use_prompt_ml and layer_idx in self._ml_active:
                    proxy_qkv = block.attn.qkv(norm_prompt[0])
                    proxy_q = proxy_qkv[..., :self.dim]
                    self._ml_cache.append((proxy_q, attention))
                if layer_idx == self.depth - 1:
                    final_prompt_output = prompt_attention
            if block.ls1 is not None:
                attention = block.ls1(attention)
                if prompt_attention is not None:
                    prompt_attention = block.ls1(prompt_attention)
                if final_prompt_output is not None and layer_idx == self.depth - 1:
                    final_prompt_output = block.ls1(final_prompt_output)
            x = x + attention + up_pre
            if dvpt_prompts is not None:
                dvpt_prompts = dvpt_prompts + prompt_attention
                dvpt_update = self.dvpt_prompt_updates[layer_idx](
                    torch.cat([dvpt_prompts, x], dim=1)
                )
                dvpt_prompts = dvpt_prompts + dvpt_update[:, :self.dvpt_num_prompts]
                x = x + dvpt_update[:, self.dvpt_num_prompts:]

            x_norm2 = block.norm2(x)
            if self.use_adapters and self.dense_mix == "weighted_sum" and post_self is not None:
                dense_post, dense_post_self = self._weighted_history_with_self(
                    history_post, layer_idx, post_W, post_self
                )
            elif self.use_adapters and self.dense_mix == "mean":
                dense_post = self._mean_history(history_post, layer_idx)
                dense_post_self = None
            else:
                dense_post = self._weighted_history(history_post, layer_idx, self.post_dense_W) \
                    if self.use_adapters and self.dense_mix == "weighted_sum" else None
                dense_post_self = None
            if self.use_adapters:
                post_kwargs = {"dense_in": dense_post}
                if dense_post_self is not None:
                    post_kwargs["dense_self_weight"] = dense_post_self
                a_post, up_post = self.post_adapters[layer_idx](x_norm2, history_post, **post_kwargs)
                history_post.append(a_post)
            else:
                up_post = 0.0

            mlp = block.mlp(x_norm2)
            if block.ls2 is not None:
                mlp = block.ls2(mlp)
            x = x + mlp + up_post
            if dvpt_prompts is not None:
                prompt_mlp = block.mlp(block.norm2(dvpt_prompts))
                if block.ls2 is not None:
                    prompt_mlp = block.ls2(prompt_mlp)
                dvpt_prompts = dvpt_prompts + prompt_mlp

            if self.use_adapters and len(history_pre) > self.window:
                history_pre = history_pre[-self.window:]
            if len(history_post) > self.window:
                history_post = history_post[-self.window:]

        if dvpt_prompts is not None:
            x = bb.norm(x)
            dvpt_prompts = bb.norm(dvpt_prompts)
            self._last_cls = x[:, 0].detach()
            pooled = torch.cat([dvpt_prompts, x[:, :1]], dim=1).mean(dim=1)
            return self.head(pooled)
        x = bb.norm(x)
        self._last_cls = x[:, 0].detach()
        pooled = x[:, 0]
        if self.last_prompt_to_head:
            if final_prompt_output is None:
                raise RuntimeError("last_prompt_to_head requires prompt_mode=davpt")
            final_prompt_output = bb.norm(final_prompt_output)
            head_tokens = torch.cat([pooled.unsqueeze(1), final_prompt_output], dim=1)
            pooled = head_tokens.mean(dim=1) if self.prompt_head_mode == "mean" else head_tokens.flatten(1)
        return self.head(pooled)


def build_model(cfg):
    kwargs = cfg.model_kwargs or {}
    return DenseTransformer3DINO(
        pretrained_path=cfg.pretrained_path,
        num_classes=cfg.num_classes,
        conv_dim=int(kwargs.get("conv_dim", 16)),
        window=kwargs.get("window"),
        dropout_adapter=float(kwargs.get("dropout_adapter", 0.3)),
        dense_mix=str(kwargs.get("dense_mix", "concat")),
        dense_weight_init=str(kwargs.get("dense_weight_init", "legacy_uniform")),
        dense_history_init_mass=float(kwargs.get("dense_history_init_mass", 0.2)),
        dense_history_decay=float(kwargs.get("dense_history_decay", 0.8)),
        dense_scalar_schedule=str(kwargs.get("dense_scalar_schedule", "none")),
        dense_scalar_lr_mult=float(kwargs.get("dense_scalar_lr_mult", 1.0)),
        dense_schedule_warmup_epochs=int(kwargs.get("dense_schedule_warmup_epochs", 10)),
        dense_temperature_start=float(kwargs.get("dense_temperature_start", 1.0)),
        dense_temperature_end=float(kwargs.get("dense_temperature_end", 1.0)),
        dense_schedule_history_start_mass=float(kwargs.get("dense_schedule_history_start_mass", 0.4)),
        prompt_mode=str(kwargs.get("prompt_mode", "none")),
        num_prompts=int(kwargs.get("num_prompts", 5)),
        guided_prompts=kwargs.get("guided_prompts"),
        use_prompt_ml=bool(kwargs.get("use_prompt_ml", False)),
        ml_beta=float(kwargs.get("ml_beta", 0.05)),
        ml_lambda=float(kwargs.get("ml_lambda", 0.05)),
        ml_margin=float(kwargs.get("ml_margin", 0.1)),
        ml_alpha=float(kwargs.get("ml_alpha", 32.0)),
        ml_pool=str(kwargs.get("ml_pool", "mean")),
        ml_last_n=int(kwargs.get("ml_last_n", 1)),
        task_grad_to_prompt=bool(kwargs.get("task_grad_to_prompt", True)),
        last_prompt_to_head=bool(kwargs.get("last_prompt_to_head", False)),
        prompt_head_mode=str(kwargs.get("prompt_head_mode", "cls")),
        dvpt_latent_dim=int(kwargs.get("dvpt_latent_dim", 20)),
        adapter_mode=str(kwargs.get("adapter_mode", "v3_legacy_exact")),
        full_finetune=bool(kwargs.get("full_finetune", False)),
    )
