# Convpass + DA-VPT B2 R1 seed 42 — execution record

- **Queue placement:** Follow-on added after the prior configured stages; current stage state is in “Live status” below.
- **Prepared (UTC):** 2026-10-08T11:36:00Z
- **Follow-on controller:** `/network-volume/evk/output/migration_20gb_20260917/controllers/convpass_davpt_b2_r1_seed42/followon_controller.py`
- **Follow-on PID/log/state:** `/network-volume/evk/output/migration_20gb_20260917/controllers/convpass_davpt_b2_r1_seed42/followon.pid`, `/network-volume/evk/output/migration_20gb_20260917/controllers/convpass_davpt_b2_r1_seed42/followon.log`, `/network-volume/evk/output/migration_20gb_20260917/controllers/convpass_davpt_b2_r1_seed42/followon_state.json`
- **Run output:** `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_convpass_davpt_b2_c050_r1_seed42`
- **Admission:** `/network-volume/evk/output/migration_20gb_20260917/controllers/convpass_davpt_b2_r1_seed42/admission/convpass_davpt_b2/`

## Architecture and configuration

This is **one combined run**. Native Convpass pre/post branches are active around the 3DINO attention/MLP blocks and replace the DenseBus adapters. The DA-VPT B2 mechanism remains active: M=5 prompts and 5 guided proxies, beta=lambda=0.050, mean-pool metric loss on the last block, task gradient to prompts enabled, prompt-to-head disabled, and CLS classifier head. It is not two separately trained runs. `dense_mix=weighted_sum` is retained as the B2 profile flag; `adapter_mode=none` disables DenseBus in this hybrid.

R1 training settings: seed 42, true batch 8/eval batch 4, BF16 AMP, workers 4/2, 30 epochs, patience 10 with no early stop before epoch 25, Adam at 1e-4, OneCycle max LR 3e-4 with pct_start 0.2, weight decay 0, gradient clipping 1, focal gamma 1.2, validation Accuracy checkpoint selection, separate best-Accuracy and best-QWK checkpoints, and test evaluation only after selection. Data pipeline: `ijepa_r1`. No resume.

## Queue gate

All configured R1 stages before MobileNetV2 are complete. The queue controller then stopped at the MobileNetV2 MoCo pilot admission: reserved VRAM was 17.980 GiB of 19.62 GiB visible, leaving 1.640 GiB, below the 2 GiB admission margin; MobileNetV2 E100 and full fine-tuning remain blocked. This separate native-3DINO hybrid is the user-requested follow-on. It proceeds only after its own fresh B8/BF16 admission passes with at least 2 GiB headroom. The detached controller acquires the shared `GPU_TRAIN.lock`, rechecks source/data/checkpoint hashes and process/GPU state, and never resumes or overwrites an existing output.

## Implementation provenance

- Accepted canonical source SHA256: `59f19793c9444f2b5e7ab791dc1e0ef873f855eb687f843af4bf3c31a00fa750`
- Native 3DINO checkpoint: `/network-volume/pretrained/3dino_vit_weights.pth`
- Checkpoint SHA256: `b68dde2e435648bdf72edae70f970b07e4a903a8122c5be9e360bdb076cf695c`
- CSV SHA256: `b7ee25a9e3535ec407d04302427abfb8535dd2ef7e8630c7f0c6e5a8310e557a`
- Dataset manifest SHA256: `8950f13e1e6e7a4e30a1500f2a0817accf151aafb8e018e1c6dc3734372218d4`
- Overlay manifest SHA256: `7eb05ef5f18351dc2484396346b562f118f09eb1975e15231a3940cb9ad8bcc4` (`/network-volume/evk/output/migration_20gb_20260917/controllers/convpass_davpt_b2_r1_seed42/overlay_manifest.json`)
- Exact launch command: `/network-volume/evk/output/migration_20gb_20260917/controllers/convpass_davpt_b2_r1_seed42/command.txt`

## Artifacts and result reporting

Required completion gate: `best_acc.pt`, `best_kappa.pt`, `meta.json`, `run_provenance.json`, training log/curves, test metrics bundle, predictions and probabilities, confusion matrix, per-class and macro AUC/F1, ECE/reliability, trainable parameter count, and peak VRAM. The detached controller records admission, preflight, command, config, source/data/pretrained/overlay hashes, trainer PID, log and terminal status here and in the run directory.

## Live status


- **State:** `COMPLETE`
- **Phase:** artifact_validation
- **Updated (UTC):** `2026-10-08T14:22:37Z`
- **Follow-on PID:** `108335`
- **Last event:** Run completed and required output bundle passed controller validation
- **Upstream State:** `{'upstream_status': 'BLOCKED_ADMISSION_HEADROOM', 'controller_pid': 105245, 'unfinished_prior_stages': {}, 'upstream_blocker': {'stage': 'mobilenetv2_moco_pilot_seed42', 'status': 'BLOCKED_ADMISSION_HEADROOM', 'reason': 'MoCo peak reserved VRAM leaves less than 2 GiB headroom', 'details': {'allocated_bytes': 16257840640, 'allocated_gb': 15.141294002532959, 'reserved_bytes': 19306381312, 'reserved_gb': 17.98046875}, 'policy': 'this separate native-3DINO run proceeds only after its own fresh admission passes'}}`
- **Admission Status:** `PASS`
- **Admission Peak Reserved Gib:** `7.548828125`
- **Output Status:** `COMPLETE`
