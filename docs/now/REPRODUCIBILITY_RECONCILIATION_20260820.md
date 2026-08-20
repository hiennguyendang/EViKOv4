# Reproducibility reconciliation: protocol, B2 DA-VPT, DenseTransformer and DenseNet

Updated: **2026-08-20**

This note consolidates the reproducibility evidence found in the current
workspace and the relevant historical handoffs. It separates computational
repeatability from statistical replication and from exact reproduction of the
DA-VPT paper. It does not replace run manifests, commands, source hashes or
artifacts.

## 1. Executive conclusion

The historical production protocol is not guaranteed to be bitwise
reproducible. A current-source B2 DA-VPT replay diverged at E1, and a legacy
3DINO weighted control also showed a difference between two non-strict E1
replays. However, the evidence does not identify DA-VPT, ML, weighted sum or a
particular source change as the unique cause.

Strict controls have reproduced the current EViKO G1 path bit-for-bit at E1.
Therefore the strongest current interpretation is **operational
non-determinism under the historical non-strict protocol**, combined with
possible source/pre-pass drift in the B2 historical comparison.

The DenseTransformer `dual_a`/`dual_b`/`solo` E1-E15 match is reported by the
historical handoff and `PROJECT_STATE.md`, but its old `repro_concurrency/`
artifacts are not present in the current `output/` tree. DenseNet has a
historical cross-server comparison, not a controlled same-server A/B/solo
replay.

## 2. Common production protocol

The official protocol in [`code/PROTOCOL.md`](../../code/PROTOCOL.md) is:

- physical train batch 8, evaluation batch 4;
- BF16 AMP;
- train workers 8, evaluation workers 4;
- seed 42;
- 30 epochs, patience 10;
- Adam, learning rate `1e-4`, weight decay 0;
- OneCycleLR, max LR `3e-4`, `pct_start=.2`, `div_factor=10`,
  `final_div_factor=1000`, cosine schedule;
- gradient clipping 1;
- focal gamma `1.2`;
- early stopping by validation Accuracy while retaining best-validation-QWK;
- no gradient accumulation.

For ML runs, physical B8 is required. Proxy-Anchor-style sums are inside a
log, so four independent B8 updates are not equivalent to one B32 metric loss.

This production protocol is **not** the strict diagnostic protocol. Historical
runs generally used BF16, NW8, seed 42 without
`torch.use_deterministic_algorithms(True)`, without pinned
`CUBLAS_WORKSPACE_CONFIG`, and without TF32-off controls.

## 3. B2 DA-VPT reproduction evidence

### 3.1 Historical B2 versus current-source E1-E10 attempt

The historical run is:

```text
davpt_3dino_w24/runs/B2_c050
```

Its E1 log was:

```text
train 1.8801 / 0.3907
val   0.9699 / 0.4663
QWK   0.4252
```

The current-source E1-E10 reproduction was stopped by
[`b2_exact_watch.log`](../../output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/phase1_phase2_20260814/repro_current_env_e10/b2_exact_watch.log)
at E1:

```text
train 1.8804 / 0.3915
val   0.9700 / 0.4663
QWK   0.4272
```

This is evidence of a mismatch, but not a clean test of stochastic
reproducibility because the historical and current runs are not identical in
all relevant details:

- the historical B2 log used a semantic pre-pass;
- the current M5 replay skipped the pre-pass because `M=C=5` uses the fixed
  one-grade-per-prompt mapping;
- the historical launcher command contains `--resume`, while the current
  reproduction command did not;
- source defaults and source hashes changed between the historical B2 run and
  the later audit; the old run has an aggregate source hash rather than a
  complete per-file manifest.

The batch-0 task/ML values are equal to six decimal places in the historical
and current logs, which argues against a gross initialization or data mismatch,
but the gradient values differ slightly and the epoch aggregate diverges.

### 3.2 B2 historical-gap factorial E1 audit

The audit was run serially on one GPU by
[`run_b2_historical_gap_audit.sh`](../../code/run_b2_historical_gap_audit.sh).
Results are in [`b2_historical_gap_audit_20260817/metrics.txt`](../../output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/phase1_phase2_20260814/b2_historical_gap_audit_20260817/metrics.txt):

| Run | Strict | Pre-pass | Val Accuracy | QWK |
|---|---:|---|---:|---:|
| `n1` | no | skip/auto | 46.75% | .4270 |
| `n2` | no | skip/auto | 46.75% | .4268 |
| `s1` | yes | force | 46.50% | .4261 |
| `n3` | no | force | 46.75% | .4270 |

Interpretation:

- `n1` and `n2` have the same rounded Accuracy but different QWK, so a
  non-strict same-config repeat is not exact;
- `s1` versus `n3` is suggestive of a strictness effect, but there is only one
  run in each condition, so it is not a replicated strict/non-strict contrast;
- forcing the pre-pass does not return the historical B2 E1 values, so the
  pre-pass mismatch alone does not explain the historical gap;
- the audit is therefore diagnostic evidence, not a validated reconstruction of
  the historical B2 run.

### 3.3 Current-source DA-VPT repeat audit

[`repro_audit_20260817/metrics.txt`](../../output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/phase1_phase2_20260814/repro_audit_20260817/metrics.txt)
compared two current-source skip-pre-pass E1 runs:

```text
reference:  val 0.4663, QWK 0.4272
repeat:     val 0.4650, QWK 0.4244
```

The audit stopped after this mismatch and did not run the forced-pre-pass arm.
This is cleaner evidence for current non-strict repeatability than the
historical comparison, but it is still only an E1 metric comparison; it did not
compare canonical tensor digests, batch indices or augmented-input hashes.

## 4. Other replay evidence

### 4.1 Legacy 3DINO weighted focal control

The control removes prompts and ML. The audit script is
[`run_legacy_3dino_weighted_repro_audit.sh`](../../code/run_legacy_3dino_weighted_repro_audit.sh),
with results in
[`legacy_3dino_weighted_repro_audit_20260817/metrics.txt`](../../output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/phase1_phase2_20260814/legacy_3dino_weighted_repro_audit_20260817/metrics.txt):

```text
historical: E1 val Accuracy 46.26%, QWK .4268
replay A:   E1 val Accuracy 46.26%, QWK .4268
replay B:   E1 val Accuracy 46.13%, QWK .4236
```

This supports the view that the drift is not specific to DA-VPT or the ML
gradient. It is still only a non-strict E1 audit.

### 4.2 Strict EViKO G1 replay

Two strict E1 replays of the current EViKO G1 path passed with byte-identical
E1 summaries in
[`eviko_g1_strict_replay_audit_20260817/RESULT.txt`](../../output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/phase1_phase2_20260814/eviko_g1_strict_replay_audit_20260817/RESULT.txt).

This is the strongest direct evidence that the current source can reproduce
under strict controls. It is not a strict B2 DA-VPT replay, so it should not be
transferred to B2 without testing B2 itself.

### 4.3 DenseTransformer concurrency controls

The historical handoff reports:

```text
dual_a E1-E15 = dual_b E1-E15 = solo E1-E15
```

and concludes that concurrent execution did not automatically change fresh
DenseTransformer results on hungph. The current `PROJECT_STATE.md` repeats this
finding. However, the generated live table still labels those rows pending and
the old `repro_concurrency/` directory is not currently present. Keep this as
documented historical evidence, not as an artifact that has been freshly
re-verified in this workspace.

## 5. DenseNet evidence

[`docs/past/SERVER_COMPARISON_HUNGPH_20260721.md`](../past/SERVER_COMPARISON_HUNGPH_20260721.md)
records a hungph versus server-20/hieupt comparison. It is not a same-run
replay because the server-20 data, source and environment fingerprints were
not available.

Selected validation snapshots:

| Epoch | hungph | server 20/hieupt |
|---|---|---|
| E1 | 38.53% / QWK .3940 | 31.78% / .3125 |
| E6 | 59.14% / .7172 | 59.63% / .7173 |
| E7 | 45.52% / .4917 | 34.85% / .3404 |
| E9 | 61.72% / .7486 | 61.10% / .7400 |

The alternating close/divergent epochs suggest both training sensitivity and a
strong validation fluctuation component. DenseNet BatchNorm and full
fine-tuning may amplify small input or kernel differences. They do not prove a
server-specific cause.

No controlled same-server DenseNet `A/B/solo` replay artifact was found in the
current output tree. The two final DenseNet logs are independent runs, not an
exact reproduction pair.

## 6. Current interpretation

The evidence supports these claims:

1. The historical non-strict production protocol is not guaranteed to be
   bitwise reproducible.
2. Strict controls can stabilize at least the current EViKO G1 source path.
3. DA-VPT is not yet shown to be the unique cause of replay divergence; a
   no-prompt weighted control also drifted.
4. The B2 historical gap is confounded by source/config/pre-pass differences,
   so it cannot be used alone as a clean stochasticity estimate.
5. Same-seed one-run test results are screening evidence, not statistical
   replication.
6. The historical DA-VPT runs are also not exact reproductions of the CVPR
   DA-VPT benchmark protocol; that is a method/protocol issue separate from
   runtime repeatability.

## 7. Tests needed for the correct reproducibility view

The executable order, complete acceptance criteria, manifest contract and
historical-result decision gate are now in
[`REPRODUCIBILITY_QUALIFICATION_PROTOCOL_20260820.md`](REPRODUCIBILITY_QUALIFICATION_PROTOCOL_20260820.md).
In particular, an E1 log-line match is no longer sufficient: strict audits
must compare full checkpoint semantics and ordered data/prediction traces.
Current checkpoints do not yet establish exact NW8 interruption/resume because
worker augmentation progression is not checkpointed.

### A. Reconstruct B2 before comparing it

Recover or freeze the historical B2 per-file source manifest, exact command,
pre-pass behavior, `--resume` behavior, environment overlay, CSV/NPZ manifest
and pretrained hash. Without this, call the experiment “current-source B2
replay”, not “historical B2 reproduction”.

### B. Complete the B2 strictness/pre-pass matrix

Run two independent E1 repeats for each condition:

1. skip pre-pass, non-strict;
2. skip pre-pass, strict;
3. force pre-pass, non-strict;
4. force pre-pass, strict.

Compare batch indices, augmented-input hashes, batch-0 logits/loss/gradients,
canonical state-tensor digests after step 1 and after E1. Formatted epoch metrics
alone are not enough.

### C. Separate model determinism from DataLoader determinism

Use a fixed initial state and saved augmented tensors for a one-step/one-epoch
model test. Separately test the production loader under NW0 and NW8, recording
sample order, worker seeds and augmentation hashes. Then compare one-job versus
two-job execution while keeping the official NW8 protocol unchanged for the
production arm.

### D. Run DenseNet fresh A/B/solo on hungph

Use identical source/data/environment fingerprints and no unrelated jobs for
the solo arm. Compare BN running statistics and E1 batch-level state, not only
best validation/test metrics. Only after this should server-20 differences be
attributed to hardware or environment.

### E. Test scientific reproducibility after computational control

Repeat raw VPT, B2 DA-VPT and the chosen control across at least three seeds.
Use a validation-declared checkpoint rule, paired subject-level predictions and
seed-wise deltas. Do not use test-oracle selection to decide the architecture or
checkpoint during this stage.

## 8. Reporting rule

Until these tests are complete, report the result as:

> Historical DA-VPT/3DINO runs were conducted under a non-strict B8/BF16/NW8
> protocol. Current-source replay audits show E1 operational variation, while
> strict current-source EViKO replay is bitwise stable. The available evidence
> does not isolate DA-VPT as the cause, and statistical reproducibility across
> seeds has not been established.
