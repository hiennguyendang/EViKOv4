#!/usr/bin/env bash
# Machine-local environment for the 20GB migration host.
# Use: source /network-volume/evk/code/env_20gb.sh

export EVK_ROOT="${EVK_ROOT:-/network-volume/evk}"
export EVK_PYTHON="${EVK_PYTHON:-$EVK_ROOT/.venv/bin/python}"

export EVK_DATA_DIR="${EVK_DATA_DIR:-/network-volume/data}"
export EVK_CSV="${EVK_CSV:-$EVK_DATA_DIR/unified_xray_mri_label.csv}"
export EVK_DATA_ROOT="${EVK_DATA_ROOT:-$EVK_DATA_DIR/SAG_3D_DESS_v2_full/MRI_Numpy/}"

export EVK_PRETRAINED_DIR="${EVK_PRETRAINED_DIR:-/network-volume/pretrained}"
export EVK_DINO="${EVK_DINO:-$EVK_PRETRAINED_DIR/3dino_vit_weights.pth}"
export EVK_VITB="${EVK_VITB:-$EVK_PRETRAINED_DIR/vit_base_patch16_224_in21k.pth}"
# The .pth.tar file is the original PyTorch checkpoint.  The extracted .pth
# copy is byte-identical and remains a valid override via EVK_IJEPA.
export EVK_IJEPA="${EVK_IJEPA:-$EVK_PRETRAINED_DIR/mri_vit_base_R1_flip-3_ep300.pth.tar}"

# The historical server used an external overlay for a small set of runtime
# packages. This host has a self-contained venv with the same pinned versions;
# keep the overlay optional and explicit rather than inventing a replacement.
export EVK_PROTOCOL_SITE="${EVK_PROTOCOL_SITE:-}"
export EVK_ALLOW_NO_PROTOCOL_SITE="${EVK_ALLOW_NO_PROTOCOL_SITE:-1}"
if [[ -n "$EVK_PROTOCOL_SITE" ]]; then
  export EVK_PROTOCOL_SITE_MODE="${EVK_PROTOCOL_SITE_MODE:-external_overlay}"
  export PYTHONPATH="$EVK_PROTOCOL_SITE:$EVK_ROOT/code:$EVK_ROOT/code/baselines${PYTHONPATH:+:$PYTHONPATH}"
else
  export EVK_PROTOCOL_SITE_MODE="${EVK_PROTOCOL_SITE_MODE:-self_contained_venv}"
  export PYTHONPATH="$EVK_ROOT/code:$EVK_ROOT/code/baselines${PYTHONPATH:+:$PYTHONPATH}"
fi
export EVK_OUTPUT_ROOT="${EVK_OUTPUT_ROOT:-$EVK_ROOT/output/migration_20gb_20260917}"

export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False
# This host has 4 CPUs rather than the historical 8-CPU quota. Keep the
# mismatch visible as a warning and record cpu.max in every run manifest.
export EVK_ALLOW_CPU_QUOTA_MISMATCH="${EVK_ALLOW_CPU_QUOTA_MISMATCH:-1}"

if [[ -f "${EVK_PYTHON%/bin/python}/bin/activate" ]]; then
  # shellcheck disable=SC1090
  source "${EVK_PYTHON%/bin/python}/bin/activate"
fi
