import torch

from eviko_conv.ext.viapt import GaussianPromptGenerator, PCAPropagator, ViaPTController


def _inputs(batch=2, m=2, d=8, dp=4):
    e0 = torch.randn(batch, 8, d)
    base = torch.randn(batch, m, d)
    context = torch.randn(batch, dp)
    return e0, base, context


def test_gaussian_generator_contract_and_fixed_sampling():
    for arch in ("conv3d", "conv1d", "mlp"):
        gen = GaussianPromptGenerator(8, 3, patch_grid=(2, 2, 2), arch=arch, fixed_batch=4)
        e0, _, _ = _inputs(batch=2, m=5)
        with torch.no_grad():
            gen.output.weight.normal_()
        gen.train()
        p1, mu, sigma, kl = gen(e0, "fixed")
        p2, _, _, kl2 = gen(e0, "fixed")
        assert p1.shape == (2, 3, 8)
        assert mu.shape == sigma.shape == (2, 8)
        assert torch.all(sigma > 0)
        assert torch.isfinite(kl) and torch.isfinite(kl2)
        assert not torch.equal(p1, p2)
        gen.eval()
        fixed = gen(e0, "fixed")[0]
        fixed_single = gen(e0[:1], "fixed")[0]
        # The fixed epsilon bank is invariant to batch/order.  Batch GEMM or
        # convolution kernels may accumulate in a different order, so compare
        # numerical values rather than requiring bitwise-identical floats.
        assert torch.allclose(fixed[0], fixed_single[0])
        fixed_reordered = gen(e0[[1, 0]], "fixed")[0]
        assert torch.allclose(fixed[[1, 0]], fixed_reordered)
        assert gen(e0, "deterministic")[0].shape == p1.shape


def test_pca_fit_and_endpoint_contracts():
    states = torch.randn(32, 8)
    for m in (0, 3, 8):
        pca = PCAPropagator(8, m).fit(states)
        x = torch.randn(2, 2, 8)
        coords = pca.project(x)
        assert coords.shape == (2, 2, m)
        tail = torch.randn(2, 2, 8 - m)
        out = pca.compose(coords, tail)
        assert out.shape == x.shape
        assert torch.isfinite(out).all()


def test_c1_c2_c3_state_flow_and_gaussian_is_layer_zero_only():
    e0, base, context = _inputs(m=5)
    for mode in ("c1", "c2", "c3"):
        ctl = ViaPTController(3, 8, 4, 5, mode=mode, patch_grid=(2, 2, 2), pca_dim=3,
                              instance_prompt_len=3)
        ctl.eval()
        ctl.begin_forward()
        prev = None
        for layer in range(3):
            prompt, delta, _ = ctl(layer, e0, base, context, prev_output=prev)
            assert prompt.shape == base.shape
            assert delta.shape == base.shape
            if mode == "c3" and layer == 0:
                assert torch.equal(prompt[:, 3:], base[:, 3:])
            if layer == 0:
                # This is the post-MHSA prompt state passed by the model, not
                # the prompt input itself.
                prev = prompt + 0.25
            else:
                prev = prompt + 0.25
        calls = ctl.gaussian.forward_calls if ctl.gaussian is not None else 0
        assert calls == (1 if mode in {"c1", "c3"} else 0)


def test_c3_pca_tail_is_random_initialized_and_uses_post_mhsa_state():
    torch.manual_seed(7)
    ctl = ViaPTController(3, 8, 4, 5, mode="c3", patch_grid=(2, 2, 2), pca_dim=3,
                          instance_prompt_len=3)
    assert ctl.pca_tail.shape == (2, 5, 5)
    assert torch.count_nonzero(ctl.pca_tail).item() > 0
    ctl.pca.fit(torch.randn(64, 8))
    e0, base, context = _inputs(m=5)
    ctl.eval()
    ctl.begin_forward()
    p0, _, _ = ctl(0, e0, base, context)
    post_mhsa = p0 + torch.randn_like(p0)
    p1, _, _ = ctl(1, e0, base, context, prev_output=post_mhsa)
    ctl.begin_forward()
    p0_again, _, _ = ctl(0, e0, base, context)
    p1_from_prompt, _, _ = ctl(1, e0, base, context, prev_output=p0_again)
    assert not torch.allclose(p1, p1_from_prompt)


def test_c5_full_and_delta_memory_are_distinct():
    e0, base, context = _inputs(m=5)
    prev_output = torch.randn_like(base)
    prev_delta = torch.randn_like(base)
    full = ViaPTController(3, 8, 4, 5, mode="c5", memory="full_output", pca_dim=3)
    delta = ViaPTController(3, 8, 4, 5, mode="c5", memory="generated_delta", pca_dim=3)
    full.pca.fit(torch.randn(32, 8))
    with torch.no_grad():
        full.c5_gen[1].weight.normal_()
        delta.c5_gen[1].weight.normal_()
        full.memory_full[1].weight.normal_()
        delta.memory_delta[1].weight.normal_()
    full.begin_forward()
    delta.begin_forward()
    full_p, _, _ = full(1, e0, base, context, prev_output, prev_delta)
    delta_p, _, _ = delta(1, e0, base, context, prev_output, prev_delta)
    assert not torch.allclose(full_p, delta_p)


def test_c6_caches_one_global_gaussian_state_and_phase_schedule():
    e0, base, context = _inputs(m=5)
    ctl = ViaPTController(3, 8, 4, 5, mode="c6", patch_grid=(2, 2, 2),
                          instance_prompt_len=3)
    ctl.configure_schedule("e2", phase1_end=1, phase2_end=2, da_schedule="warmup", da_warmup_end=1)
    ctl.set_epoch(1)
    assert not ctl.dynamic_active and ctl.da_active
    ctl.set_epoch(3)
    assert ctl.dynamic_active and ctl.memory_active and not ctl.da_active
    ctl.begin_forward()
    for layer in range(3):
        ctl(layer, e0, base, context)
    assert ctl.gaussian.forward_calls == 1
