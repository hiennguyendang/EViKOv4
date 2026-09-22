"""Faithful ViaPT components and explicit project hybrids.

The module is deliberately independent from the EViKO model.  A controller
receives the image-token signal, a semantic base prompt, and optional DenseBus
context, then returns a prompt for the current transformer block.  Prompt
outputs are kept in the caller so memory is a per-forward state, never a
hidden recurrent state shared between patients or batches.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


_MODES = {"static", "c1", "c2", "c3", "c4", "c5", "c6"}
_MEMORIES = {"none", "full_output", "generated_delta"}
_UPDATES = {"base", "scalar", "gru_no_replace", "gru_replace"}


def _inverse_softplus(value: float) -> float:
    return math.log(math.expm1(value))


class GaussianPromptGenerator(nn.Module):
    """Generate ``lambda`` instance prompts from one image-conditioned Gaussian.

    ViaPT predicts one ``(mu, sigma)`` pair in ``R^D`` and samples that same
    distribution ``lambda`` times.  The fixed inference bank is therefore
    shaped ``[lambda, D]`` and is broadcast to every image, as specified by
    the paper; it must not be indexed by batch position.
    """

    def __init__(self, dim, prompt_len, patch_grid=(10, 10, 10), arch="conv3d",
                 fixed_batch=None):
        super().__init__()
        if arch not in {"conv3d", "conv1d", "mlp"}:
            raise ValueError("generator arch must be conv3d|conv1d|mlp")
        self.dim = int(dim)
        self.prompt_len = int(prompt_len)
        self.patch_grid = tuple(int(x) for x in patch_grid)
        self.arch = arch
        # Kept only as a backward-compatible constructor argument.  Fixed
        # sampling no longer depends on a configured batch size.
        self.fixed_batch = None if fixed_batch is None else max(1, int(fixed_batch))
        hidden = max(16, self.dim // 4)

        if arch == "conv3d":
            self.encoder = nn.Sequential(
                nn.Conv3d(self.dim, self.dim, 3, padding=1, groups=self.dim, bias=False),
                nn.GELU(),
                nn.Conv3d(self.dim, self.dim, 1, bias=True),
                nn.GELU(),
            )
        elif arch == "conv1d":
            self.encoder = nn.Sequential(
                nn.Conv1d(self.dim, self.dim, 1, groups=self.dim, bias=False),
                nn.GELU(),
                nn.Conv1d(self.dim, self.dim, 1, bias=True),
                nn.GELU(),
            )
        else:
            self.encoder = nn.Sequential(
                nn.Linear(self.dim, hidden),
                nn.GELU(),
                nn.Linear(hidden, self.dim),
                nn.GELU(),
            )
        self.output = nn.Linear(self.dim, 2 * self.dim)
        nn.init.zeros_(self.output.weight)
        with torch.no_grad():
            self.output.bias[: self.dim].zero_()
            self.output.bias[self.dim :].fill_(_inverse_softplus(1.0))

        gen = torch.Generator(device="cpu")
        gen.manual_seed(1729)
        self.register_buffer(
            "epsilon_bank",
            torch.randn(self.prompt_len, self.dim, generator=gen),
        )
        self.forward_calls = 0
        self.last = None

    def _summary(self, tokens):
        if tokens.ndim != 3:
            raise ValueError(f"expected patch tokens (B,N,D), got {tuple(tokens.shape)}")
        batch, n_tokens, dim = tokens.shape
        if dim != self.dim:
            raise ValueError(f"token dim {dim} != generator dim {self.dim}")
        if self.arch == "conv3d":
            if n_tokens != math.prod(self.patch_grid):
                raise ValueError(
                    f"conv3d generator expected {math.prod(self.patch_grid)} patch tokens, "
                    f"got {n_tokens}"
                )
            d, h, w = self.patch_grid
            x = tokens.transpose(1, 2).reshape(batch, self.dim, d, h, w)
            return self.encoder(x).mean(dim=(2, 3, 4))
        if self.arch == "conv1d":
            x = self.encoder(tokens.transpose(1, 2))
            return x.mean(dim=-1)
        return self.encoder(tokens.mean(dim=1))

    def _fixed_epsilon(self, batch, device, dtype):
        # The same lambda Gaussian draws are used for every input image.
        return self.epsilon_bank.to(device=device, dtype=dtype).unsqueeze(0).expand(
            batch, -1, -1
        )

    def forward(self, tokens, sample_mode="fixed", epsilon=None):
        if sample_mode not in {"deterministic", "fixed", "random"}:
            raise ValueError("sample_mode must be deterministic|fixed|random")
        summary = self._summary(tokens)
        params = self.output(summary)
        mu, raw_sigma = params.split(self.dim, dim=-1)
        sigma = F.softplus(raw_sigma) + 1e-6
        if epsilon is not None:
            eps = epsilon.to(device=mu.device, dtype=mu.dtype)
            if eps.ndim == 2:
                eps = eps.unsqueeze(0).expand(tokens.shape[0], -1, -1)
            if eps.shape != (tokens.shape[0], self.prompt_len, self.dim):
                raise ValueError(
                    "epsilon must have shape [lambda,D] or [B,lambda,D], "
                    f"got {tuple(eps.shape)}"
                )
        elif sample_mode == "deterministic":
            eps = torch.zeros(
                tokens.shape[0], self.prompt_len, self.dim,
                device=mu.device, dtype=mu.dtype,
            )
        elif sample_mode == "fixed":
            # Training follows the paper's reparameterized random sampling;
            # evaluation uses the paper's deterministic fixed-sampling option.
            eps = (torch.randn(
                tokens.shape[0], self.prompt_len, self.dim,
                device=mu.device, dtype=mu.dtype,
            ) if self.training else self._fixed_epsilon(tokens.shape[0], tokens.device, mu.dtype))
        else:
            eps = torch.randn(
                tokens.shape[0], self.prompt_len, self.dim,
                device=mu.device, dtype=mu.dtype,
            )
        sample = mu.unsqueeze(1) + sigma.unsqueeze(1) * eps
        kl = 0.5 * (mu.float().square() + sigma.float().square() - 1.0
                     - sigma.float().square().log()).mean()
        self.forward_calls += 1
        self.last = {"mu": mu, "sigma": sigma, "sample": sample, "kl": kl.detach()}
        return sample, mu, sigma, kl


class PCAPropagator(nn.Module):
    """Train-only PCA state used to propagate post-MHSA prompt outputs."""

    def __init__(self, dim, components):
        super().__init__()
        dim, components = int(dim), int(components)
        if not 0 <= components <= dim:
            raise ValueError(f"PCA dimension must be in [0,{dim}], got {components}")
        self.dim = dim
        self.components = components
        self.register_buffer("basis", torch.eye(dim, max(components, 1))[:, :components])
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("explained_variance", torch.zeros(components))
        self.register_buffer("fitted", torch.tensor(False))

    @torch.no_grad()
    def fit(self, states):
        if isinstance(states, (list, tuple)):
            states = torch.cat([s.detach().float().reshape(-1, self.dim) for s in states], dim=0)
        else:
            states = states.detach().float().reshape(-1, self.dim)
        if states.numel() == 0:
            raise ValueError("cannot fit PCA on empty prompt states")
        states = states.cpu()
        self.mean.copy_(states.mean(dim=0).to(self.mean.device))
        if self.components == 0:
            self.explained_variance.zero_()
            self.fitted.fill_(True)
            return self
        centered = states - states.mean(dim=0, keepdim=True)
        q = min(self.components, centered.shape[0], centered.shape[1])
        if q > 0 and centered.shape[0] > 1:
            _, singular, v = torch.pca_lowrank(centered, q=q, center=False, niter=2)
            basis = v[:, :q]
            variance = singular[:q].square() / max(centered.shape[0] - 1, 1)
        else:
            basis = centered.new_zeros(self.dim, 0)
            variance = centered.new_zeros(0)
        full_basis = centered.new_zeros(self.dim, self.components)
        full_var = centered.new_zeros(self.components)
        if q:
            full_basis[:, :q] = basis
            full_var[:q] = variance
        # Very small synthetic probes can have fewer observations than m.  The
        # identity padding keeps the output contract valid for endpoint tests.
        if q < self.components:
            eye = torch.eye(self.dim)
            full_basis[:, q:] = eye[:, : self.components - q]
        self.basis.copy_(full_basis.to(self.basis.device, self.basis.dtype))
        self.explained_variance.copy_(full_var.to(self.explained_variance.device))
        self.fitted.fill_(True)
        return self

    def project(self, states):
        if self.components == 0:
            return states[..., :0]
        return (states - self.mean.to(states)) @ self.basis.to(states)

    def compose(self, coordinates, tail):
        if self.components == self.dim:
            return coordinates + self.mean.to(coordinates)
        if self.components == 0:
            return tail
        return torch.cat([coordinates, tail], dim=-1)


class ViaPTController(nn.Module):
    """Prompt controller for faithful ViaPT and named EViKO hybrids."""

    def __init__(self, depth, dim, dp, prompt_len, mode="c3", generator_arch="conv3d",
                 patch_grid=(10, 10, 10), memory="none", pca_dim=128,
                 sample_mode="fixed", update="base", up_proj=None,
                 instance_prompt_len=3):
        super().__init__()
        if mode not in _MODES:
            raise ValueError(f"viapt mode must be one of {sorted(_MODES)}, got {mode}")
        if memory not in _MEMORIES:
            raise ValueError(f"invalid ViaPT memory={memory}")
        if update not in _UPDATES:
            raise ValueError(f"invalid ViaPT update={update}")
        if sample_mode not in {"deterministic", "fixed", "random"}:
            raise ValueError("invalid ViaPT sample mode")
        self.depth, self.dim, self.dp, self.prompt_len = depth, dim, dp, prompt_len
        self.instance_prompt_len = int(instance_prompt_len)
        if not 1 <= self.instance_prompt_len <= self.prompt_len:
            raise ValueError(
                f"instance_prompt_len must be in [1,{self.prompt_len}], "
                f"got {self.instance_prompt_len}"
            )
        self.domain_prompt_len = self.prompt_len - self.instance_prompt_len
        self.mode, self.memory, self.sample_mode, self.update = mode, memory, sample_mode, update
        self.pca_dim = int(pca_dim)
        needs_pca = mode in {"c2", "c3", "c4"} or (mode == "c5" and memory == "full_output")
        self.pca = PCAPropagator(dim, pca_dim) if needs_pca else None
        self.pca_tail = None
        if mode in {"c2", "c3"} and pca_dim < dim:
            # Layer 0 has the initial prompt set; learnable tails exist only
            # for the subsequent depth-1 PCA-propagated prompt inputs.
            self.pca_tail = nn.Parameter(torch.empty(max(0, depth - 1), prompt_len,
                                                     dim - pca_dim))
            # ViaPT specifies randomly initialized learnable D-m tails.  Use
            # the same small prompt scale as VPT and the run seed controls it.
            nn.init.trunc_normal_(self.pca_tail, std=0.02)

        self.gaussian = None
        if mode in {"c1", "c3", "c6"}:
            self.gaussian = GaussianPromptGenerator(
                dim, self.instance_prompt_len, patch_grid, generator_arch
            )

        self.tail_gen = None
        if mode == "c4" and pca_dim < dim:
            self.tail_gen = nn.ModuleList([nn.Linear(dp, prompt_len * (dim - pca_dim), bias=False)
                                           for _ in range(depth)])
            for layer in self.tail_gen:
                nn.init.zeros_(layer.weight)

        # Faithful ViaPT emits D-dimensional prompts directly.  A dp->D
        # decoder is only needed by the project hybrids that generate a
        # bottleneck delta (c5/c6).
        needs_up = mode in {"c5", "c6"}
        self.up = up_proj if needs_up and up_proj is not None else (
            nn.Linear(dp, dim) if needs_up else None
        )
        self._own_up = needs_up and up_proj is None
        if self._own_up:
            nn.init.xavier_uniform_(self.up.weight)
            nn.init.zeros_(self.up.bias)

        self.c5_gen = None
        self.memory_full = None
        self.memory_delta = None
        if mode == "c5":
            self.c5_gen = nn.ModuleList([
                nn.Linear((prompt_len + 1) * dp, prompt_len * dp, bias=False)
                for _ in range(depth)
            ])
            for layer in self.c5_gen:
                nn.init.zeros_(layer.weight)
            if memory == "full_output":
                self.memory_full = nn.ModuleList([nn.Linear(pca_dim, dp, bias=False)
                                                  for _ in range(depth)])
            elif memory == "generated_delta":
                self.memory_delta = nn.ModuleList([nn.Linear(dim, dp, bias=False)
                                                   for _ in range(depth)])

        self.c6_gen = None
        if mode == "c6":
            self.c6_gen = nn.ModuleList([
                nn.Linear(dim + dp, prompt_len * dp, bias=False) for _ in range(depth)
            ])
            for layer in self.c6_gen:
                nn.init.zeros_(layer.weight)

        self.rho = nn.Parameter(torch.full((depth,), math.log(0.05 / 0.95))) \
            if update == "scalar" else None
        self.gru_reset = nn.ModuleList([nn.Linear(4, 1) for _ in range(depth)]) \
            if update.startswith("gru_") else None
        self.gru_update = nn.ModuleList([nn.Linear(4, 1) for _ in range(depth)]) \
            if update.startswith("gru_") else None
        if self.gru_reset is not None:
            for layer in self.gru_reset:
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)
            for layer in self.gru_update:
                nn.init.zeros_(layer.weight)
                nn.init.constant_(layer.bias, math.log(0.1 / 0.9))

        self.phase_schedule = "one_phase"
        self.phase1_end = 10
        self.phase2_end = 20
        self.da_schedule = "off"
        self.da_warmup_end = 10
        self.phase = 3
        self.dynamic_active = True
        self.memory_active = True
        self.da_active = False
        self._global_prompt = None
        self._kl = None
        self._diag = None

    @property
    def needs_pca(self):
        return self.pca is not None

    @property
    def pca_ready(self):
        return self.pca is not None and bool(self.pca.fitted)

    def configure_schedule(self, schedule="one_phase", phase1_end=10, phase2_end=20,
                           da_schedule="off", da_warmup_end=10):
        if schedule not in {"one_phase", "e1", "e2"}:
            raise ValueError("phase schedule must be one_phase|e1|e2")
        if da_schedule not in {"off", "always", "warmup"}:
            raise ValueError("DA schedule must be off|always|warmup")
        self.phase_schedule = schedule
        self.phase1_end = int(phase1_end)
        self.phase2_end = int(phase2_end)
        self.da_schedule = da_schedule
        self.da_warmup_end = int(da_warmup_end)
        return self

    def set_epoch(self, epoch):
        epoch = int(epoch)
        if self.phase_schedule == "one_phase":
            phase = 3
        elif self.phase_schedule == "e1":
            phase = 1 if epoch <= self.phase1_end else 2
        else:
            phase = 1 if epoch <= self.phase1_end else 2 if epoch <= self.phase2_end else 3
        self.phase = phase
        self.dynamic_active = phase >= 2
        self.memory_active = phase >= (3 if self.phase_schedule == "e2" else 2)
        self.da_active = self.da_schedule == "always" or (
            self.da_schedule == "warmup" and epoch <= self.da_warmup_end
        )

    def begin_forward(self):
        self._global_prompt = None
        self._kl = None
        if self._diag is None:
            self.reset_epoch_stats()

    def reset_epoch_stats(self):
        self._diag = {
            "layers": 0, "base_norm": 0.0, "delta_norm": 0.0,
            "prompt_norm": 0.0, "memory_norm": 0.0, "update_ratio": 0.0,
            "gate": 0.0, "memory_count": 0,
            "grad_generator": 0.0, "grad_base": 0.0, "grad_up": 0.0,
            "grad_count": 0, "pool_entropy": 0.0, "pool_count": 0,
        }
        if self.gaussian is not None:
            self.gaussian.forward_calls = 0

    def _zero_delta(self, base):
        return torch.zeros_like(base)

    def _pca_tail(self, layer, batch, ref):
        if self.pca_tail is None:
            return ref.new_zeros(batch, self.prompt_len, 0)
        if not 1 <= layer < self.depth:
            raise ValueError(f"PCA tail requested for invalid non-initial layer {layer}")
        return self.pca_tail[layer - 1].unsqueeze(0).expand(batch, -1, -1)

    def _compose_initial(self, e0, base):
        """Build P0 = [instance-aware prompts, dataset-level prompts]."""
        if self.gaussian is None:
            raise RuntimeError("this ViaPT mode has no Gaussian generator")
        if base.ndim != 3 or base.shape[1:] != (self.prompt_len, self.dim):
            raise ValueError(
                f"base prompts must have shape [B,{self.prompt_len},{self.dim}], "
                f"got {tuple(base.shape)}"
            )
        sample, _, _, kl = self.gaussian(e0, self.sample_mode)
        if self.domain_prompt_len:
            prompt = torch.cat([sample, base[:, self.instance_prompt_len:, :]], dim=1)
        else:
            prompt = sample
        self._kl = kl
        return prompt

    def _sample_global(self, e0, base):
        if self._global_prompt is None:
            self._global_prompt = self._compose_initial(e0, base)
        return self._global_prompt

    def _memory(self, layer, prev_output, prev_delta, batch, device, dtype):
        if not self.memory_active or self.memory == "none" or layer == 0:
            return torch.zeros(batch, self.prompt_len, self.dp, device=device, dtype=dtype)
        if self.memory == "full_output":
            if prev_output is None:
                return torch.zeros(batch, self.prompt_len, self.dp, device=device, dtype=dtype)
            coords = self.pca.project(prev_output.float())
            return self.memory_full[layer](coords).to(dtype)
        if prev_delta is None:
            return torch.zeros(batch, self.prompt_len, self.dp, device=device, dtype=dtype)
        return self.memory_delta[layer](prev_delta.float()).to(dtype)

    def _apply_update(self, layer, base, delta):
        gate = None
        if self.update == "base":
            prompt = base + delta
        elif self.update == "scalar":
            gate = torch.sigmoid(self.rho[layer]).view(1, 1, 1)
            prompt = base + gate * delta
        else:
            stats = torch.stack([
                base.float().mean(dim=-1), delta.float().mean(dim=-1),
                base.float().norm(dim=-1), delta.float().norm(dim=-1),
            ], dim=-1)
            reset = torch.sigmoid(self.gru_reset[layer](stats))
            gate = torch.sigmoid(self.gru_update[layer](stats))
            candidate = reset * delta
            if self.update == "gru_no_replace":
                prompt = base + gate * candidate
            else:
                prompt = (1.0 - gate) * base + gate * candidate
        return prompt, gate

    @torch.no_grad()
    def _record(self, base, prompt, delta, memory=None, gate=None):
        if self._diag is None:
            return
        d = self._diag
        d["layers"] += 1
        d["base_norm"] += float(base.float().norm(dim=-1).mean().cpu())
        d["delta_norm"] += float(delta.float().norm(dim=-1).mean().cpu())
        d["prompt_norm"] += float(prompt.float().norm(dim=-1).mean().cpu())
        d["update_ratio"] += float(delta.float().norm(dim=-1).mean().cpu() /
                                      max(float(base.float().norm(dim=-1).mean().cpu()), 1e-12))
        if memory is not None:
            d["memory_norm"] += float(memory.float().norm(dim=-1).mean().cpu())
            d["memory_count"] += 1
        if gate is not None:
            d["gate"] += float(gate.float().mean().cpu())

    def forward(self, layer, e0, base, context, prev_output=None, prev_delta=None):
        if self._diag is None:
            self.begin_forward()
        if not 0 <= layer < self.depth:
            raise ValueError(f"layer must be in [0,{self.depth}), got {layer}")
        if base.ndim != 3 or base.shape[1:] != (self.prompt_len, self.dim):
            raise ValueError(
                f"base prompts must have shape [B,{self.prompt_len},{self.dim}], "
                f"got {tuple(base.shape)}"
            )
        if e0.ndim != 3 or e0.shape[0] != base.shape[0] or e0.shape[-1] != self.dim:
            raise ValueError(
                f"image tokens must have shape [B,N,{self.dim}], got {tuple(e0.shape)}"
            )
        batch = base.shape[0]
        context = context if context is not None else base.new_zeros(batch, self.dp)
        zero = self._zero_delta(base)
        if not self.dynamic_active or self.mode == "static":
            prompt, delta = base, zero
        elif self.mode == "c1":
            prompt = self._sample_global(e0, base) if layer == 0 else base
            delta = zero
        elif self.mode == "c2":
            if layer == 0:
                prompt = base
            else:
                coords = self.pca.project(prev_output.float()) if prev_output is not None \
                    else base.new_zeros(batch, self.prompt_len, self.pca_dim)
                tail = self._pca_tail(layer, batch, base)
                prompt = self.pca.compose(coords.to(base), tail).to(base)
            delta = prompt - base
        elif self.mode == "c3":
            if layer == 0:
                prompt = self._sample_global(e0, base)
            else:
                coords = self.pca.project(prev_output.float()) if prev_output is not None \
                    else base.new_zeros(batch, self.prompt_len, self.pca_dim)
                tail = self._pca_tail(layer, batch, base)
                prompt = self.pca.compose(coords.to(base), tail).to(base)
            delta = prompt - base
        elif self.mode == "c4":
            coords = self.pca.project(prev_output.float()) if prev_output is not None \
                else base.new_zeros(batch, self.prompt_len, self.pca_dim)
            if self.pca_dim < self.dim:
                tail = self.tail_gen[layer](context).view(batch, self.prompt_len, self.dim - self.pca_dim)
            else:
                tail = base.new_zeros(batch, self.prompt_len, 0)
            prompt = self.pca.compose(coords.to(base), tail.to(base)).to(base)
            delta = prompt - base
        elif self.mode == "c5":
            mem = self._memory(layer, prev_output, prev_delta, batch, base.device, base.dtype)
            # C5 conditions one prompt update on one pooled DenseBus context
            # plus the flattened prompt-memory state.  The constructor above
            # therefore expects (prompt_len + 1) * dp inputs.  Expanding the
            # context across every prompt would silently change that contract
            # to 2 * prompt_len * dp and makes the declared linear layer
            # unusable for every prompt_len > 1.
            inp = torch.cat([context, mem.reshape(batch, -1)], dim=-1)
            latent = self.c5_gen[layer](inp.reshape(batch, -1)).view(batch, self.prompt_len, self.dp)
            delta = self.up(latent)
            prompt, gate = self._apply_update(layer, base, delta)
            self._record(base, prompt, delta, mem, gate)
            return prompt, delta, {"memory": mem, "gate": gate, "phase": self.phase}
        elif self.mode == "c6":
            global_prompt = self._sample_global(e0, base)
            global_summary = global_prompt.mean(dim=1)
            latent = self.c6_gen[layer](torch.cat([global_summary, context], dim=-1))
            delta = self.up(latent.view(batch, self.prompt_len, self.dp))
            prompt, gate = self._apply_update(layer, global_prompt, delta)
            self._record(global_prompt, prompt, delta, None, gate)
            return prompt, delta, {"memory": None, "gate": gate, "phase": self.phase}
        else:
            raise RuntimeError(f"unhandled ViaPT mode {self.mode}")
        self._record(base, prompt, delta)
        return prompt, delta, {"memory": None, "gate": None, "phase": self.phase}

    def kl_loss(self):
        if self._kl is None:
            reference = next(self.parameters(), None)
            if reference is None:
                reference = next(self.buffers(), torch.empty((), device="cpu"))
            return torch.zeros((), device=reference.device)
        return self._kl

    def capture_gradients(self):
        if self._diag is None:
            return
        groups = {
            "grad_generator": [self.gaussian, self.tail_gen, self.c5_gen, self.c6_gen],
            "grad_base": [self.pca_tail],
            "grad_up": [self.up],
        }
        values = {}
        for name, modules in groups.items():
            total = 0.0
            found = False
            for module in modules:
                if module is None:
                    continue
                params = module.parameters() if hasattr(module, "parameters") else [module]
                for param in params:
                    if param.grad is not None:
                        total += float(param.grad.detach().float().square().sum().sqrt().cpu())
                        found = True
            if found:
                values[name] = total
        if values:
            self._diag["grad_count"] += 1
            for name, value in values.items():
                self._diag[name] += value

    def record_pool_entropy(self, value):
        if self._diag is not None:
            self._diag["pool_entropy"] += float(value)
            self._diag["pool_count"] += 1

    @torch.no_grad()
    def diagnostics(self):
        if self._diag is None or self._diag["layers"] == 0:
            return None
        d = self._diag
        n = max(1, d["layers"])
        out = {
            "mode": self.mode,
            "memory": self.memory,
            "sample_mode": self.sample_mode,
            "prompt_len": self.prompt_len,
            "instance_prompt_len": self.instance_prompt_len,
            "domain_prompt_len": self.domain_prompt_len,
            "fixed_sampling": self.sample_mode == "fixed",
            "phase": self.phase,
            "dynamic_active": self.dynamic_active,
            "memory_active": self.memory_active,
            "layers": d["layers"],
            "base_norm": d["base_norm"] / n,
            "delta_norm": d["delta_norm"] / n,
            "prompt_norm": d["prompt_norm"] / n,
            "delta_base_ratio": d["update_ratio"] / n,
            "memory_norm": d["memory_norm"] / max(1, d["memory_count"]),
            "gate": d["gate"] / n,
            "pool_entropy": d["pool_entropy"] / max(1, d["pool_count"]),
            "grad_generator": d["grad_generator"] / max(1, d["grad_count"]),
            "grad_base": d["grad_base"] / max(1, d["grad_count"]),
            "grad_up": d["grad_up"] / max(1, d["grad_count"]),
            "gaussian_calls": self.gaussian.forward_calls if self.gaussian is not None else 0,
            "gaussian_kl": float(self._kl.cpu()) if self._kl is not None else 0.0,
            "pca_fitted": bool(self.pca.fitted) if self.pca is not None else False,
            "pca_dim": self.pca_dim,
            "pca_explained_variance": (
                float(self.pca.explained_variance.sum().cpu()) if self.pca is not None else 0.0
            ),
        }
        return out


__all__ = ["GaussianPromptGenerator", "PCAPropagator", "ViaPTController"]
