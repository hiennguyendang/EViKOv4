# EViKO analysis bundle — 2026-07-28

This bundle is a portable snapshot for offline analysis after access to the
`hungph` server expires.

## Start here

1. `docs/PROJECT_HANDOFF_20260728.md` — complete project handoff and current
   conclusions.
2. `docs/DAVPT_GENERATOR_DIAGNOSIS_WITH_REFERENCES.md` — DA-VPT/context
   generator diagnosis, with every statement labelled as paper evidence, code,
   measurement, or inference.
3. `docs/HUNGPH_LIVE_RESULTS.md` and `.csv` — current result table.
4. `code/PROTOCOL.md` — canonical experiment protocol.

## Included

- `code/`: source, notebooks, launchers, configs, and tests.
- `docs/`: project notes, result tables, figures, papers, and design material.
- `output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/`: logs, command
  metadata, JSON/CSV/TXT reports, plots, and prediction/evaluation artifacts.
- `MANIFEST.txt`: inventory and exclusion audit.
- `SHA256SUMS.txt`: checksums for integrity verification.

## Deliberately excluded

- Model weights/checkpoints: `*.pt`, `*.pth`, `*.ckpt`, `*.bin`, and
  `*.safetensors`.
- MRI dataset and pretrained backbone files.
- Generated `__pycache__` and `.ipynb_checkpoints` directories.

Weights remain on server storage. This package supports inspection and result
analysis, but cannot resume training by itself.

The staging tree may use hard links internally to avoid duplicating data on a
nearly-full network volume. The ZIP archive is self-contained: extracting it
on a local machine creates ordinary independent files.

