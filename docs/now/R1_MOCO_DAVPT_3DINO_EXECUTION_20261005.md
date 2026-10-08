# R1 MoCo / DA-VPT / native 3DINO queue execution

Controller started: `2026-10-08T10:52:09Z`; PID `105245`.
Current controller state: **BLOCKED_ADMISSION_HEADROOM**. Last update: `2026-10-08T14:22:37Z`.

## Accepted run snapshot and preflight record

The user explicitly instructed the queue to start. This controller records the audited portable source snapshot as the run baseline; it does not edit source code, the startup checker defaults, historical decision documents, or input paths.

- Source manifest SHA256: `59f19793c9444f2b5e7ab791dc1e0ef873f855eb687f843af4bf3c31a00fa750` (237 source entries in the audit).
- Prior startup default: `a489e915b5399909becfd3ac2f0831faffe87c20cb41d292978c5c0ed72e4fca`; older migration decision: `188ef2cfbd8bca25ae6a27d10fc0ce11434c99d2b520f454adc2d9acf3eccab7`. Both mismatches are retained as lineage notes. Startup gate receives the accepted fingerprint through its process environment only.
- Checkout is a portable bundle without a verifiable Git branch/commit; presence of commit `69d99fd` cannot be established.
- CSV: `/network-volume/data/unified_xray_mri_label.csv` SHA256 `b7ee25a9e3535ec407d04302427abfb8535dd2ef7e8630c7f0c6e5a8310e557a`.
- MRI root: `/network-volume/data/SAG_3D_DESS_v2_full/MRI_Numpy`; the audit found 8,149 referenced rows present. Per-run dataset manifests record the CSV, path/size manifest, and split preflight.
- Native 3DINO: `/network-volume/pretrained/3dino_vit_weights.pth` SHA256 `b68dde2e435648bdf72edae70f970b07e4a903a8122c5be9e360bdb076cf695c`.
- Shared MoCo E100 seed-42 encoder: `/network-volume/evk/output/migration_20gb_20260917/baselines/densenet_moco_r1_ssl_seed42_continue_to100/encoder_q_only.pt` SHA256 `57fe3764453650e4efa3120841e50ead8965fa8e0c687d699db64b42688a8c7d`. Its artifact hash is verified; its historical source manifest differs from this snapshot in 11/233 files, recorded in downstream run provenance.
- Runtime from audit: `/network-volume/evk/.venv/bin/python`, PyTorch 2.3.1+cu121, CUDA 12.1, BF16 supported, H100 MIG 2g.20gb (19.62 GiB), 4 CPU quota, supervised workers 4/2.
- Requested test suites and compileall passed in that server environment before queue start. A fresh startup gate and per-family admissions are still required here.
- Existing R1 B2 seed-42 is read only for exploratory cWinner routing. Its Accuracy is used with an explicit incomplete-provenance caveat; it is not resumed, completed, or modified.
- The interrupted historical B2 seed-44 output is outside the fresh target paths and is untouched. No queue stage uses gradient accumulation; supervised physical batches stay 8/4, BF16, 30 epochs, patience 10/E25 floor, Adam `1e-4`, OneCycle `3e-4`/`pct_start=.2`, zero weight decay, clip 1, focal gamma 1.2, validation Accuracy selection, and separate best-Accuracy/best-QWK checkpoints.
- User-requested insertion after ResNet18 MoCo full fine-tuning: B2_c050 seeds 44/45/46, then F1_prompt3_c050 seeds 43/44/45/46, before the MobileNetV2 pilot. B2 seed 44 uses a fresh dated directory because its old E14 artifact is incomplete; the old folder remains untouched.
- The live results watcher aggregates B2_c050 with the earlier completed seeds 42/43 and F1_prompt3_c050 with earlier seed 42. It reports mean ± sample SD over completed seeds; B2's historical source-provenance differences are called out in the table.
- After F1 seeds 43–46, the queue resumes existing F1 seed45 and then B2 seed45 from their verified E25 `last.pt` checkpoints to E30, preserving optimizer/scheduler/RNG state. Each checkpoint SHA256, source/config provenance, and pre-resume artifacts are recorded; each full E25 snapshot is archived before that canonical folder is updated. The training code rejects patience=0, so each continuation uses effective patience=31 to run the remaining five epochs without early stopping. Each test bundle is regenerated in place, and the watcher updates the existing seed45 row and group mean ± sample SD.

## Queue state

| Stage | Requested work | State |
|---|---|---|
| `admission_davpt_b1_c025` | admission_davpt_b1_c025 | **SKIPPED_COMPLETE** |
| `admission_densenet_moco_full_ft` | admission_densenet_moco_full_ft | **SKIPPED_COMPLETE** |
| `admission_native_convpass_3dino` | admission_native_convpass_3dino | **SKIPPED_COMPLETE** |
| `admission_native_ssf_3dino` | admission_native_ssf_3dino | **SKIPPED_COMPLETE** |
| `cWinner_routing` | Exploratory cWinner routing from B1/B2/B3 test Accuracy | **COMPLETE_ROUTING_ONLY** |
| `custom_above_winner_seed42_46` | Custom above-winner seeds 42/43/44/45/46 | **WAITING_FOR_CUSTOM_CONFIG** |
| `davpt_a1_raw_m5_seed42` | Native 3DINO weighted-sum DA-VPT A1_raw_m5 (M5, ML off) seed 42 | **SKIPPED_COMPLETE** |
| `davpt_b1_c025_seed42` | Native 3DINO weighted-sum DA-VPT B1_c025 seed 42 | **SKIPPED_COMPLETE** |
| `davpt_b2_c050_seed44` | Native 3DINO weighted-sum DA-VPT B2_c050 seed 44 | **SKIPPED_COMPLETE** |
| `davpt_b2_c050_seed45` | Native 3DINO weighted-sum DA-VPT B2_c050 seed 45 | **SKIPPED_COMPLETE** |
| `davpt_b2_c050_seed45_resume_to30` | Resume existing B2_c050 seed 45 checkpoint from E25 through E30 | **COMPLETE** — {'best_val_accuracy': 0.652760736196319, 'best_val_qwk': 0.8078211081245141, 'epochs_recorded': 30, 'last_epoch': 30, 'peak_vram': {'alloc_gb': 7.5106120109558105, 'reserved_gb': 8.166015625}, 'reliability': {'bins_path': '/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_weighted_sum_davpt_b2_c050_r1_seed45/test_evaluation/reliability_bins.json', 'ece': 0.04315319511593115, 'sample_count': 1636}, 'test_accuracy': 0.6729828850855746, 'test_metrics_sha256': '25780c597baad2c43a6f67630bd86fb4bc1fef0fd480afe5dcf4cae658ae49da', 'test_qwk': 0.8149617217325824, 'trainable_params': 2919637, 'validation_checkpoint_sha256': {'best_acc.pt': 'c8c510be24805a569f213d4b59469193e1e52659bb6591fdfb923f54a083a939', 'best_kappa.pt': '8952b3dd06446a779d23889e8d6c022818585d7db4584f11cb6ac3b1f8e4b6d1'}} |
| `davpt_b2_c050_seed46` | Native 3DINO weighted-sum DA-VPT B2_c050 seed 46 | **SKIPPED_COMPLETE** |
| `davpt_b3_c075_seed42` | Native 3DINO weighted-sum DA-VPT B3_c075 seed 42 | **SKIPPED_COMPLETE** |
| `davpt_d1_cWinner_seed42` | DA-VPT D1_cWinner seed 42 | **SKIPPED_COMPLETE** |
| `davpt_e2_cWinner_seed42` | DA-VPT E2_ml_last6_cWinner seed 42 | **SKIPPED_COMPLETE** |
| `davpt_e3_cWinner_seed42` | DA-VPT E3_ml_last9_cWinner seed 42 | **SKIPPED_COMPLETE** |
| `davpt_f1_prompt3_seed42` | Native 3DINO weighted-sum DA-VPT F1_prompt3 (M3, c=.050) seed 42 | **SKIPPED_COMPLETE** |
| `davpt_f1_prompt3_seed43` | Native 3DINO weighted-sum DA-VPT F1_prompt3 (M3, c=.050) seed 43 | **SKIPPED_COMPLETE** |
| `davpt_f1_prompt3_seed44` | Native 3DINO weighted-sum DA-VPT F1_prompt3 (M3, c=.050) seed 44 | **SKIPPED_COMPLETE** |
| `davpt_f1_prompt3_seed45` | Native 3DINO weighted-sum DA-VPT F1_prompt3 (M3, c=.050) seed 45 | **SKIPPED_COMPLETE** |
| `davpt_f1_prompt3_seed45_resume_to30` | Resume existing F1_prompt3_c050 seed 45 checkpoint from E25 through E30 | **SKIPPED_COMPLETE** — {'best_val_accuracy': 0.6552147239263804, 'best_val_qwk': 0.7985299541922031, 'epochs_recorded': 30, 'last_epoch': 30, 'peak_vram': {'alloc_gb': 7.501506328582764, 'reserved_gb': 8.216796875}, 'reliability': {'bins_path': '/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_davpt_f1_prompt3_c050_seed45/test_evaluation/reliability_bins.json', 'ece': 0.03712926795911089, 'sample_count': 1636}, 'test_accuracy': 0.6644254278728606, 'test_metrics_sha256': '85f99e575d13f6b7a18911dde410bc9c55651e7b25117026044996813aebef9b', 'test_qwk': 0.8143088688529091, 'trainable_params': 2870485, 'validation_checkpoint_sha256': {'best_acc.pt': '65ba6e926b750ad2e655b28ad5b492403a4c1530147c59b5bf7e74f8db6f8b85', 'best_kappa.pt': '9ff7b539fb54add446076d8a5746fcffef0186312ab9f2476813354b13703b58'}} |
| `davpt_f1_prompt3_seed46` | Native 3DINO weighted-sum DA-VPT F1_prompt3 (M3, c=.050) seed 46 | **SKIPPED_COMPLETE** |
| `densenet_seed43` | DenseNet121 MoCo E100 full fine-tuning seed 43 | **SKIPPED_COMPLETE** |
| `densenet_seed44` | DenseNet121 MoCo E100 full fine-tuning seed 44 | **SKIPPED_COMPLETE** |
| `densenet_seed45` | DenseNet121 MoCo E100 full fine-tuning seed 45 | **SKIPPED_COMPLETE** |
| `densenet_seed46` | DenseNet121 MoCo E100 full fine-tuning seed 46 | **SKIPPED_COMPLETE** |
| `mobilenetv2_full_ft_seed42` | MobileNetV2 MoCo full fine-tuning seed 42 | **BLOCKED** |
| `mobilenetv2_moco_e100_seed42` | MobileNetV2 MoCo E100 seed 42 | **BLOCKED** |
| `mobilenetv2_moco_pilot_seed42` | MobileNetV2 MoCo one-epoch admission pilot seed 42 | **BLOCKED_ADMISSION_HEADROOM** |
| `native_convpass_seed42` | Native 3DINO ConvPass seed 42 | **SKIPPED_COMPLETE** |
| `native_ssf_seed42` | Native 3DINO SSF seed 42 | **SKIPPED_COMPLETE** |
| `resnet18_full_ft_seed42` | ResNet18 MoCo full fine-tuning seed 42 | **SKIPPED_COMPLETE** |
| `resnet18_moco_e100_seed42` | ResNet18 MoCo E100 seed 42 | **SKIPPED_COMPLETE** |
| `resnet18_moco_pilot_seed42` | ResNet18 MoCo one-epoch admission pilot seed 42 | **PILOT_ONLY** |
| `startup_gate` | startup_gate | **COMPLETE** |
| `admission_convpass_davpt_b2_seed42` | admission_convpass_davpt_b2_seed42 | **COMPLETE** |
| `convpass_davpt_b2_c050_seed42` | convpass_davpt_b2_c050_seed42 | **COMPLETE** — {'test_accuracy': 0.6729828850855746, 'test_qwk': 0.8160617970162543, 'best_val_accuracy': 0.656441717791411, 'best_val_qwk': 0.7908171726423591, 'epochs_recorded': 30, 'last_epoch': 30, 'trainable_params': 2083333, 'peak_vram': {'alloc_gb': 7.377659797668457, 'reserved_gb': 8.0234375}, 'test_metrics_sha256': '26a6eeade9a59f77a7625ee625262fec1b1c05a6ca28c9edb596d9865e3fa1ea', 'validation_checkpoint_sha256': {'best_acc.pt': 'edc7cce75a14aeb2ba0849da38bd646382fdd5bf0ec03e9f3cb894bbe5fc155f', 'best_kappa.pt': '0b87c948de4f74ed7afbf9520d5d4c83c8203bab598a472afee1a8efc4b4da44'}, 'reliability': {'ece': 0.052107906228609946, 'sample_count': 1636, 'bins_path': '/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_convpass_davpt_b2_c050_r1_seed42/test_evaluation/reliability_bins.json'}} |

## Latest event

stage convpass_davpt_b2_c050_seed42: COMPLETE | {"output_dir": "/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_convpass_davpt_b2_c050_r1_seed42", "result": {"best_val_accuracy": 0.656441717791411, "best_val_qwk": 0.7908171726423591, "epochs_recorded": 30, "last_epoch": 30, "peak_vram": {"alloc_gb": 7.377659797668457, "reserved_gb": 8.0234375}, "reliability": {"bins_path": "/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_convpass_davpt_b2_c050_r1_seed42/test_evaluation/reliability_bins.json", "ece": 0.052107906228609946, "sample_count": 1636}, "test_accuracy": 0.6729828850855746, "test_metrics_sha256": "26a6eeade9a59f77a7625ee625262fec1b1c05a6ca28c9edb596d9865e3fa1ea", "test_qwk": 0.8160617970162543, "trainable_params": 2083333, "validation_checkpoint_sha256": {"best_acc.pt": "edc7cce75a14aeb2ba0849da38bd646382fdd5bf0ec03e9f3cb894bbe5fc155f", "best_kappa.pt": "0b87c948de4f74ed7afbf9520d5d4c83c8203bab598a472afee1a8efc4b4da44"}}}

## Durable execution records

- Controller/state/log directory: `/network-volume/evk/output/migration_20gb_20260917/controllers/r1_moco_davpt_3dino_20261005`.
- Shared GPU lock: `/network-volume/evk/output/migration_20gb_20260917/GPU_TRAIN.lock`.
- Append-only event log: `/network-volume/evk/output/migration_20gb_20260917/controllers/r1_moco_davpt_3dino_20261005/execution.jsonl`.
- Each fresh run directory receives `command.txt`, `source.sha256`, `source_manifest.json`, `dataset_manifest.json`, `preflight.json`, `run_provenance.json`, and a persistent trainer log.
- After supervised training, the controller creates a reliability diagram/data file from the saved test probabilities and validation history JSON from the trainer log; it verifies the full required metric/checkpoint bundle before marking the stage complete.
- The custom above-winner architecture remains deferred until its exact configuration is recorded; EfficientNet-B0 remains outside this queue.
